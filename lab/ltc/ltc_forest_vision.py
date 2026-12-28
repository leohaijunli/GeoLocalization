"""Recover camera poses in a fixed forest search region without navigation labels."""

from argparse import ArgumentParser
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from .ltc_forest_cases import MAP_CRS, ORIGINAL, case_for
from .io_utils import fingerprint, write_json
from trailfix.core.map_store import MapStore
from trailfix.core.matcher import (
    MAX_MEDIAN_PX, MAX_REPROJECT_PX, MIN_GRID_CELLS, MIN_HULL_COVERAGE, MIN_INLIER_RATIO,
    MIN_INLIERS, QUERY_MODEL_PX, RACO_ALIKED_MODELS as MODELS,
    RaCoAlikedLightGlueMatcher as Matcher, SOFT_MAX_MEDIAN_PX, SOFT_MIN_GRID_CELLS,
    SOFT_MIN_HULL, SOFT_MIN_INLIER_RATIO, Se2LoFtrMatcher, TILE_MODEL_PX,
    horizontal_covariance, extract_reference_tiles, prior_search_plan, solve_pose as _solve_pose,
    solve_pose_info, solve_pose_joint, solve_pose_relaxed, source_pixels, tile_bounds,
    tile_starts as starts,
)
from trailfix.core.merge_gain import dominates, predict_gain, worst_sigma
from trailfix.core.pregate import assess_matchability
from trailfix.core.types import Features, Pose, PriorHint, Surface


TILE_METERS = 550
STRIDE_METERS = 275
ROTATIONS = (0, 2, 1, 3)  # Explore all four angles; do not take heading from labels.
AMBIG_DISTANCE_M = 25.
AMBIG_SCORE = .72
SEED = 43
# Stage12 Phase 1: retain a small, position-deduplicated candidate set so the
# online fuser can moment-match multiple plausible hypotheses instead of
# trusting one winner. 5 m removes near-duplicate tile/rotation solutions
# while keeping genuinely distinct modes.
MULTI_CANDIDATE_MAX = 4
MULTI_CANDIDATE_DEDUP_M = 5.
# Derived, behavior-preserving acceptance scales. Expressing these as multiples
# of base geometry/inlier units keeps the defaults unchanged (20 m, 60 inliers
# at MIN_INLIERS=20) while documenting how to rescale for other maps/matchers.
CONSENSUS_RADIUS_M = 4.0 * MULTI_CANDIDATE_DEDUP_M
CONFIDENT_STRICT_INLIER_FACTOR = 3


def resolve_inlier_threshold(minimum_inliers: int, override: int | None) -> int:
    """Resolve a strict-inlier count gate against the configured minimum.

    ``None`` uses the confident-strict rule ``factor * minimum_inliers``
    (default 3 x 20 = 60); an explicit override is respected verbatim. Used
    for both conditional-merge skipping and fast-search early exit.
    """
    if override is None:
        return int(CONFIDENT_STRICT_INLIER_FACTOR * int(minimum_inliers))
    return int(override)


@dataclass(frozen=True)
class AdaptiveAcceptance:
    """Stage12 Phase 4 relaxed acceptance gated by prior consistency / consensus."""

    enabled: bool = False
    use_consensus: bool = True
    use_prior: bool = True
    consensus_radius_m: float = CONSENSUS_RADIUS_M
    min_consensus_tiles: int = 2
    require_strict_geometry: bool = True
    prior_k_sigma: float = 3.0
    prior_min_radius_m: float = 50.0
    # The ESKF position covariance is often overconfident after long visual
    # coasting, so keep a conservative sigma floor for the soft gate.
    prior_min_sigma_m: float = 40.0
    prior_max_radius_m: float = 100.0
    prior_heading_k_sigma: float = 2.0
    prior_min_heading_deg: float = 10.0
    prior_search_k_sigma: float = 3.0
    prior_max_tiles: int = 4
    # P1: a prior-only local soft fix may skip the expensive global fallback
    # only when its geometry coverage is strong; low-hull prior-only poses
    # are known to lock onto a wrong tile when the causal prior has drifted
    # (e.g. cross-season suburb). Consensus-gated soft fixes are always strong.
    fallback_skip_min_hull: float = 0.30
    min_inlier_ratio: float = SOFT_MIN_INLIER_RATIO
    max_median_px: float = SOFT_MAX_MEDIAN_PX
    min_hull: float = SOFT_MIN_HULL
    min_cells: int = SOFT_MIN_GRID_CELLS
    # when False, replace the hard binary centre_in gate (which
    # rejects high-inlier single-sided shoreline frames) with Schur-complement
    # PnP observability validation (observability_rank >= min_pos_rank).
    require_centre_in: bool = True
    horizontal_limit_m: float | None = None
    merge_limit_m: float | None = None
    auto_geometry: bool = False
    anchor_policy: str = "off"
    min_merge_gain: float | None = None
    min_realized_gain: float | None = None
    prior_chi2: float | None = None


def solve_pose(source, xy, surface, camera, bounds=ORIGINAL.bounds, minimum_inliers=MIN_INLIERS):
    return _solve_pose(source, xy, surface, camera, bounds, minimum_inliers)


def load_grid(root, info, bounds):
    store = MapStore(root / "ortho.tif", root / "dsm.tif", expected_crs=MAP_CRS,
                     expected_bounds=bounds, expected_ortho_sha256=info["ortho"]["sha256"],
                     expected_dsm_sha256=info["dsm"]["sha256"])
    gray, affine = store.load_ortho()
    return gray, affine, store.load_surface()


def reference_grid(image, affine, detector):
    return extract_reference_tiles(image, affine, detector, TILE_METERS, STRIDE_METERS, TILE_MODEL_PX)


def _reference_crops(image, affine):
    h, w = image.shape
    side, stride = round(TILE_METERS / affine.a), round(STRIDE_METERS / affine.a)
    return [(image[v:v + side, u:u + side],
             type(affine)(affine.a, affine.b, *(affine * (u, v))[0:1], affine.d, affine.e, (affine * (u, v))[1]))
            for v in starts(h, side, stride) for u in starts(w, side, stride)]


def _strict_attempt(attempt, allow_partial_geometry: bool, min_pos_rank: int) -> bool:
    """Exact Stage11 strict-eligibility check on a relaxed PnP attempt.

    ``solve_pose_relaxed`` defers the strict raw-RANSAC ratio gate so the same
    PnP run can also describe a near-miss.  Re-apply the raw gate here so the
    strict set under adaptive acceptance is identical to the pre-Phase4 path
    (which rejects raw ratio < 0.30 before LM refinement).
    """
    if attempt.pose is None or not attempt.physical_ok:
        return False
    if attempt.total <= 0:
        return False
    if (attempt.raw_inliers / attempt.total < MIN_INLIER_RATIO
            or attempt.count / attempt.total < MIN_INLIER_RATIO):
        return False
    if attempt.median_px > MAX_MEDIAN_PX:
        return False
    if (attempt.hull_fraction >= MIN_HULL_COVERAGE and attempt.grid_cells >= MIN_GRID_CELLS
            and attempt.centre_in):
        return True
    if allow_partial_geometry:
        rank = attempt.pose.observability_rank
        return rank is not None and rank >= min_pos_rank
    return False


def _observable(pose, limit):
    if limit is None:
        return True
    cov = horizontal_covariance(pose.info_6x6)
    return cov is not None and np.linalg.eigvalsh(cov)[-1] <= limit**2


def _strict_pose_since(poses, start=0, min_inliers: int = 0, limit=None) -> bool:
    """Whether a strict pose with at least ``min_inliers`` was appended at/after ``start``."""
    return any(
        getattr(p, "acceptance_mode", "strict") in ("", "strict")
        and int(p.inliers) >= min_inliers and _observable(p, limit)
        for p in poses[start:]
    )


# Algorithmic global-pair pruning (opt-in).  A full-tile global search evaluates
# every (rotation, tile) pair with LightGlue (e.g. 4 x 25 = 100 pairs, ~87 s on
# CPU).  Before paying for that, rank the pairs with a cheap descriptor
# mutual-NN test and a RANSAC homography consistency check, then run LightGlue
# only on the top-ranked pairs.  If they yield no pose at all, the remaining
# pairs are searched normally.
PRUNE_TOP_K = 8
PRUNE_NN_CANDIDATES = 40
PRUNE_RANSAC_ITERS = 400
PRUNE_RANSAC_PX = 5.0


def _rank_global_pairs(queries, refs, rotations, indices, tried):
    """Cheaply rank (rotation, tile) pairs for a full-tile global search.

    Uses RaCo-ALIKED descriptors of the already-extracted query features and the
    cached reference tiles: mutual nearest-neighbour matches, followed by a
    RANSAC homography (query pixels -> map metres) on the best NN candidates.
    No ONNX inference or PnP is run here.
    """
    entries = []
    for turns in rotations:
        q = queries[turns]
        qd = np.asarray(q.desc).reshape(-1, q.desc.shape[-1]).astype(np.float32)
        qd /= np.maximum(np.linalg.norm(qd, axis=1, keepdims=True), 1e-9)
        qxy = np.asarray(q.xy, dtype=np.float32).reshape(-1, 2)
        for i in indices:
            if (turns, i) in tried:
                continue
            r = refs[i]
            rd = np.asarray(r.desc).reshape(-1, r.desc.shape[-1]).astype(np.float32)
            rd /= np.maximum(np.linalg.norm(rd, axis=1, keepdims=True), 1e-9)
            sim = qd @ rd.T
            best = sim.argmax(1)
            rev = sim.argmax(0)
            mutual = rev[best] == np.arange(len(best))
            idx = np.flatnonzero(mutual)
            entries.append({
                "turns": turns, "tile": i, "nn": int(idx.size),
                "src": qxy[idx],
                "dst": np.asarray(r.xy, dtype=np.float32)[best[idx]],
                "geom": 0,
            })
    if not entries:
        return []
    entries.sort(key=lambda e: -e["nn"])
    shortlisted = entries[:PRUNE_NN_CANDIDATES]
    for e in shortlisted:
        if len(e["src"]) >= 8:
            _, mask = cv2.findHomography(
                e["src"], e["dst"], cv2.RANSAC, PRUNE_RANSAC_PX,
                maxIters=PRUNE_RANSAC_ITERS, confidence=0.99)
            if mask is not None:
                e["geom"] = int(mask.sum())
    shortlisted.sort(key=lambda e: (-e["geom"], -e["nn"]))
    return [(e["turns"], e["tile"]) for e in shortlisted]


def _run_search(gray, refs, detector, surface, camera, bounds, minimum_inliers, rotations,
                tile_indices, allow_partial_geometry, min_pos_rank, *, query_cache=None, tried=None,
                adaptive: AdaptiveAcceptance | None = None,
                merge_tile_correspondences: bool = False,
                merge_only_on_weak: bool = True,
                merge_skip_min_inliers: int | None = None,
                dsm_sigma_m: float = 0.0,
                early_exit_on_strict: bool = False,
                early_exit_min_inliers: int | None = None,
                prune_global_pairs: bool = False,
                prune_top_k: int | None = None,
                prior: PriorHint | None = None, merge_audit=None):
    poses, soft_records = [], []
    max_pairs = max_inliers = pairs_evaluated = 0
    indices = range(len(refs)) if tile_indices is None else tile_indices
    query_cache = {} if query_cache is None else query_cache
    tried = set() if tried is None else tried
    adaptive_on = adaptive is not None and adaptive.enabled
    # Only stop on a confident strict pose; a weak strict solution (e.g. a
    # 28-inlier false lock on a no-prior global frame) must not short-circuit
    # the rest of the search.
    early_exit_inliers = resolve_inlier_threshold(minimum_inliers, early_exit_min_inliers)

    limit = adaptive.merge_limit_m if adaptive_on else None
    gain_min = adaptive.min_merge_gain if adaptive_on else None
    realized_min = adaptive.min_realized_gain if adaptive_on else None
    auto = adaptive_on and adaptive.auto_geometry
    if auto:
        # Do not let count-based early stopping preempt the geometry decision.
        early_exit_on_strict = False
    anchor_sources = {}

    def _solve(src, dst):
        if allow_partial_geometry:
            return solve_pose_info(src, dst, surface, camera, bounds, minimum_inliers,
                                   allow_partial_geometry=True, min_pos_rank=min_pos_rank,
                                   dsm_sigma_m=dsm_sigma_m)
        return solve_pose(src, dst, surface, camera, bounds, minimum_inliers)

    def _classify_attempt(pose, attempt, turns, i, *, is_joint: bool = False):
        nonlocal max_inliers
        max_inliers = max(max_inliers, attempt.count)
        if pose is None:
            return
        if _strict_attempt(attempt, allow_partial_geometry, min_pos_rank):
            if adaptive.anchor_policy != "off":
                pose.joint = is_joint
            pose.acceptance_mode = "strict"
            poses.append(pose)
        else:
            pose.acceptance_mode = "soft"
            soft_records.append({"pose": pose, "turns": turns, "tile": i,
                                 "attempt": attempt, "joint": is_joint})

    def _record(src, dst, turns, i):
        nonlocal max_pairs, max_inliers, pairs_evaluated
        pairs_evaluated += 1
        max_pairs = max(max_pairs, len(src))
        if adaptive_on:
            # When partial geometry is explicitly requested, preserve the old
            # behavior of accepting low-coverage poses by PnP observability;
            # soft filtering below still applies the configured relaxed floor.
            hull_floor = 0.0 if allow_partial_geometry else adaptive.min_hull
            cells_floor = 1 if allow_partial_geometry else adaptive.min_cells
            enforce_geom = bool(adaptive.require_centre_in and not allow_partial_geometry)
            pose, attempt = solve_pose_relaxed(
                src, dst, surface, camera, bounds, minimum_inliers,
                min_inlier_ratio=adaptive.min_inlier_ratio,
                max_median_px=adaptive.max_median_px,
                min_hull=hull_floor, min_cells=cells_floor,
                min_pos_rank=min_pos_rank,
                enforce_geometry_gate=enforce_geom,
                dsm_sigma_m=dsm_sigma_m)
            _classify_attempt(pose, attempt, turns, i)
        else:
            pose, inliers = _solve(src, dst)
            max_inliers = max(max_inliers, inliers)
            if pose is not None:
                poses.append(pose)

    def _record_joint(rot_pairs, turns, *, has_rot_strict: bool = False):
        nonlocal max_pairs, max_inliers
        if not merge_tile_correspondences or len(rot_pairs) < 2:
            return
        if merge_only_on_weak and has_rot_strict:
            return
        if adaptive_on:
            hull_floor = 0.0 if allow_partial_geometry else adaptive.min_hull
            cells_floor = 1 if allow_partial_geometry else adaptive.min_cells
            enforce_geom = bool(adaptive.require_centre_in and not allow_partial_geometry)
            pose, attempt = solve_pose_joint(
                rot_pairs, surface, camera, bounds, minimum_inliers,
                min_inlier_ratio=adaptive.min_inlier_ratio,
                max_median_px=adaptive.max_median_px,
                min_hull=hull_floor, min_cells=cells_floor,
                allow_partial_geometry=True,
                enforce_geometry_gate=enforce_geom,
                min_pos_rank=min_pos_rank,
                dsm_sigma_m=dsm_sigma_m,
            )
            max_pairs = max(max_pairs, attempt.total)
            _classify_attempt(pose, attempt, turns, -1, is_joint=True)
        else:
            pose, attempt = solve_pose_joint(
                rot_pairs, surface, camera, bounds, minimum_inliers,
                allow_partial_geometry=allow_partial_geometry,
                enforce_geometry_gate=not allow_partial_geometry,
                min_pos_rank=min_pos_rank,
                dsm_sigma_m=dsm_sigma_m,
            )
            max_pairs = max(max_pairs, attempt.total)
            max_inliers = max(max_inliers, attempt.count)
            if pose is not None:
                poses.append(pose)

    # Accumulate per-rotation correspondences across pruned shortlist + fallback
    # passes so joint-PnP always pools the full tile set instead of splitting a
    # rotation into two isolated chunks (e.g. top-8 vs remaining-20).
    rot_pairs_by_turn: dict[int, list] = {}

    def _run_plan(plan):
        """Run one (rotation, pending tiles) plan; True means early exit fired."""
        for turns, pending in plan:
            if not pending:
                continue
            rot_pairs = []
            rot_poses_before = len(poses)
            if isinstance(detector, Se2LoFtrMatcher):
                for i in pending:
                    tried.add((turns, i))
                    crop, crop_affine = refs[i]
                    src, dst = detector.pairs_dense(gray, crop, crop_affine, QUERY_MODEL_PX, TILE_MODEL_PX, turns)
                    rot_pairs.append((src, dst))
                    n_before = len(poses)
                    _record(src, dst, turns, i)
                    if (auto or gain_min is not None) and len(poses) > n_before:
                        anchor_sources[id(poses[-1])] = src
                    if early_exit_on_strict and _strict_pose_since(poses, rot_poses_before, early_exit_inliers, limit):
                        break
            else:
                if turns not in query_cache:
                    query_cache[turns] = detector.features(gray, QUERY_MODEL_PX, turns)
                query = query_cache[turns]
                for i in pending:
                    tried.add((turns, i))
                    src, dst = detector.pairs(query, refs[i])
                    rot_pairs.append((src, dst))
                    n_before = len(poses)
                    _record(src, dst, turns, i)
                    if (auto or gain_min is not None) and len(poses) > n_before:
                        anchor_sources[id(poses[-1])] = src
                    if early_exit_on_strict and _strict_pose_since(poses, rot_poses_before, early_exit_inliers, limit):
                        break
            skip_inliers = resolve_inlier_threshold(minimum_inliers, merge_skip_min_inliers)
            has_rot_strict = _strict_pose_since(poses, rot_poses_before, skip_inliers, limit)
            pooled_pairs = rot_pairs_by_turn.setdefault(turns, [])
            pooled_pairs.extend(rot_pairs)
            before = len(poses)
            singles = poses[rot_poses_before:before]
            called = (merge_tile_correspondences and len(pooled_pairs) >= 2
                      and not (merge_only_on_weak and has_rot_strict and not auto))
            audit = {}
            anchor = max(singles, key=Pose.key) if singles else None
            if called and anchor is not None and (auto or gain_min is not None):
                audit = predict_gain(anchor, anchor_sources[id(anchor)], pooled_pairs,
                                     surface, camera, dsm_sigma_m)
                if audit["gain"] is not None and (
                        audit["gain"] <= 0 if auto else audit["gain"] < gain_min):
                    called = False
                    audit["reason"] = "low_predicted_gain"
            if called:
                _record_joint(pooled_pairs, turns, has_rot_strict=has_rot_strict and not auto)
                if anchor is not None and (auto or realized_min is not None) and len(poses) > before:
                    old = worst_sigma(anchor.info_6x6)
                    new = worst_sigma(poses[-1].info_6x6)
                    realized = None if old is None or new is None else 1-new/old
                    audit["realized"] = realized
                    reject = (not dominates(anchor, poses[-1]) if auto else
                              new is None or (realized is not None and realized < realized_min))
                    if reject:
                        poses.pop()
                        audit["reason"] = "low_realized_gain"
            if merge_audit is not None and len(pooled_pairs) >= 2:
                entry = dict(gain_audit=audit, rotation=int(turns), groups=len(pooled_pairs), called=bool(called),
                             high_count=_strict_pose_since(singles, 0, skip_inliers),
                             sufficient=bool(has_rot_strict), strict_joint=len(poses) > before)
                if called and entry["high_count"] and not has_rot_strict:
                    entry["before"] = _strict_choice(singles)
                    entry["after"] = _strict_choice(poses[rot_poses_before:])
                    entry["high_sigma_m"] = []
                    for pose in singles:
                        if pose.inliers >= skip_inliers:
                            cov = horizontal_covariance(pose.info_6x6)
                            entry["high_sigma_m"].append(
                                None if cov is None else float(np.sqrt(np.linalg.eigvalsh(cov)[-1])))
                merge_audit.append(entry)
            if early_exit_on_strict and _strict_pose_since(poses, rot_poses_before, early_exit_inliers, limit):
                return True
        return False

    prune = (
        prune_global_pairs
        and tile_indices is None
        and not isinstance(detector, Se2LoFtrMatcher)
    )
    if prune:
        for turns in rotations:
            if turns not in query_cache:
                query_cache[turns] = detector.features(gray, QUERY_MODEL_PX, turns)
        ranked = _rank_global_pairs(query_cache, refs, rotations, indices, tried)
        top_k = PRUNE_TOP_K if prune_top_k is None else int(prune_top_k)
        chosen = ranked[:top_k]
        # Keep the per-rotation joint-merge contract: all chosen tiles of one
        # rotation are evaluated together, rotations ordered by best rank.
        plan, by_turns = [], {}
        for turns, i in chosen:
            if turns not in by_turns:
                by_turns[turns] = []
                plan.append((turns, by_turns[turns]))
            by_turns[turns].append(i)
        stopped = _run_plan(plan)
        if not stopped and not poses:
            has_usable_soft = False
            if adaptive_on and soft_records:
                # Only skip the remaining pairs when the shortlist produced at
                # least one *accepted* soft candidate. Rejected near-misses
                # (e.g. water_long_31s 75750, forest_long_31s 109500) must not
                # block fallback to the full search.
                accepted_soft, _ = _accept_soft_records(
                    soft_records, prior, adaptive, min_pos_rank=min_pos_rank
                )
                has_usable_soft = bool(accepted_soft)
            if not has_usable_soft:
                remaining = [(turns, [i for i in indices if (turns, i) not in tried])
                             for turns in rotations]
                _run_plan(remaining)
    else:
        plan = [(turns, [i for i in indices if (turns, i) not in tried])
                for turns in rotations]
        _run_plan(plan)
    return poses, max_pairs, max_inliers, pairs_evaluated, soft_records


def _pose_dict(pose: Pose) -> dict:
    out = {
        "enu_m": pose.easting_northing_height.tolist(),
        "r_world_camera": pose.r_world_camera.tolist(),
        "inliers": pose.inliers,
        "hull_fraction": pose.hull_fraction,
        "median_px": pose.median_px,
        "geometry_ok": bool(pose.geometry_ok),
        "acceptance_mode": pose.acceptance_mode,
    }
    if pose.info_6x6 is not None:
        out["info_6x6"] = pose.info_6x6.tolist()
        out["pixel_sigma"] = pose.pixel_sigma
        out["observability_rank"] = pose.observability_rank
        out["pos_sigma_range_m"] = [
            None if not np.isfinite(x) else x for x in pose.pos_sigma_range_m
        ]
    return out


def _prior_consistent(pose: Pose, prior: PriorHint, adaptive: AdaptiveAcceptance) -> bool:
    if adaptive.auto_geometry:
        # Missing uncertainty cannot establish prior support. Consensus remains available.
        if prior.cov_3x3 is None or adaptive.prior_chi2 is None:
            return False
        radius = adaptive.prior_max_radius_m
    else:
        sigma_m = max(float(prior.sigma_m), float(adaptive.prior_min_sigma_m))
        radius = min(adaptive.prior_max_radius_m,
                     max(adaptive.prior_min_radius_m, adaptive.prior_k_sigma * sigma_m))
    d_xy = float(np.linalg.norm((pose.easting_northing_height - prior.position_m)[:2]))
    if not np.isfinite(d_xy) or d_xy > radius:
        return False
    if adaptive.prior_chi2 is not None and prior.cov_3x3 is not None:
        cov = horizontal_covariance(pose.info_6x6)
        if cov is None:
            return False
        delta = (pose.easting_northing_height - prior.position_m)[:2]
        innovation = cov + prior.cov_3x3[:2, :2]
        try:
            white = np.linalg.solve(np.linalg.cholesky(innovation), delta)
        except np.linalg.LinAlgError:
            return False
        if not np.isfinite(white).all() or white @ white > adaptive.prior_chi2:
            return False
    r1, r2 = np.asarray(pose.r_world_camera, float), np.asarray(prior.rotation_world_camera, float)
    cos_angle = float(np.clip((np.trace(r1.T @ r2) - 1.0) * 0.5, -1.0, 1.0))
    angle_deg = math.degrees(math.acos(cos_angle))
    max_angle = max(adaptive.prior_min_heading_deg,
                    adaptive.prior_heading_k_sigma * prior.heading_sigma_deg)
    return angle_deg <= max_angle


def _accept_soft_records(records: list[dict], prior: PriorHint | None,
                         adaptive: AdaptiveAcceptance | None, *,
                         min_pos_rank: int = 2) -> tuple[list[Pose], dict]:
    """Cluster relaxed PnP near-misses and accept only prior- or consensus-gated modes."""
    summary = {"soft_records_raw": len(records), "soft_records_valid": 0,
               "soft_clusters": 0, "soft_accepted": 0, "soft_cluster_modes": [],
               "soft_suppressed_prior_only": 0}
    if not records or adaptive is None or not adaptive.enabled:
        return [], summary
    # geometry_ok includes centre_in. Never reapply it in observability mode.
    strict_geometry = adaptive.require_centre_in and adaptive.require_strict_geometry
    valid = []
    for rec in records:
        attempt, pose = rec["attempt"], rec["pose"]
        ratio = attempt.count / max(attempt.total, 1)
        obs_ok = (pose.observability_rank is not None and pose.observability_rank >= min_pos_rank
                  and pose.info_6x6 is not None)
        centre_ok = attempt.centre_in if adaptive.require_centre_in else obs_ok
        if (attempt.physical_ok and centre_ok and _observable(pose, adaptive.horizontal_limit_m)
                and ratio >= adaptive.min_inlier_ratio
                and attempt.median_px <= adaptive.max_median_px
                and attempt.hull_fraction >= adaptive.min_hull
                and attempt.grid_cells >= adaptive.min_cells
                and (pose.geometry_ok or not strict_geometry)):
            valid.append(rec)
    summary["soft_records_valid"] = len(valid)
    if not valid:
        return [], summary
    clusters: list[list[dict]] = []
    ordered = sorted(valid, key=lambda r: (
        bool(r["pose"].geometry_ok), r["pose"].inliers, r["pose"].hull_fraction,
        -r["pose"].median_px), reverse=True)
    for rec in ordered:
        p = rec["pose"].easting_northing_height
        for cluster in clusters:
            seed = cluster[0]["pose"].easting_northing_height
            if np.linalg.norm((p - seed)[:2]) <= adaptive.consensus_radius_m:
                cluster.append(rec)
                break
        else:
            clusters.append([rec])
    summary["soft_clusters"] = len(clusters)
    candidates: list[tuple[str, Pose, dict]] = []
    for cluster in clusters:
        eligible = cluster if not strict_geometry else [
            r for r in cluster if r["pose"].geometry_ok
        ]
        # A pooled pose is derived evidence, never an independent tile vote.
        tiles = {r["tile"] for r in eligible if not r.get("joint") and r["tile"] >= 0}
        consensus_ok = bool(
            adaptive.use_consensus and len(tiles) >= adaptive.min_consensus_tiles
            and bool(eligible)
        )
        prior_members = [
            r for r in eligible
            if prior is not None and adaptive.use_prior
            and _prior_consistent(r["pose"], prior, adaptive)
        ]
        prior_ok = bool(prior_members)
        if not (consensus_ok or prior_ok):
            summary["soft_cluster_modes"].append({
                "mode": "rejected", "tiles": len(tiles), "members": len(cluster),
                "best_inliers": max(r["pose"].inliers for r in cluster),
                "best_median_px": round(min(r["pose"].median_px for r in cluster), 3),
            })
            continue
        pool = prior_members if prior_ok else eligible
        best = max(pool, key=lambda r: r["pose"].key())
        mode = ("relaxed_prior_consensus" if prior_ok and consensus_ok
                else "relaxed_prior" if prior_ok else "relaxed_consensus")
        entry = {
            "mode": mode, "tiles": len(tiles), "members": len(cluster),
            "best_inliers": best["pose"].inliers,
            "best_median_px": round(best["pose"].median_px, 3),
            "enu_m": best["pose"].easting_northing_height.tolist(),
        }
        candidates.append((mode, best["pose"], entry))
    # A consensus-supported cluster is stronger evidence than a single-tile
    # prior-only near-miss; when both exist, suppress the weaker modes so the
    # frame is not needlessly ambiguous / multimodal in Phase 1 fusion.
    has_consensus = any(m in ("relaxed_consensus", "relaxed_prior_consensus")
                        for m, _, _ in candidates)
    accepted: list[Pose] = []
    for mode, pose, entry in candidates:
        is_consensus = mode in ("relaxed_consensus", "relaxed_prior_consensus")
        if has_consensus and not is_consensus:
            summary["soft_suppressed_prior_only"] += 1
            summary["soft_cluster_modes"].append({**entry, "mode": "suppressed_prior_only",
                                                  "original_mode": mode})
            continue
        pose.acceptance_mode = mode
        accepted.append(pose)
        summary["soft_cluster_modes"].append(entry)
    summary["soft_accepted"] = len(accepted)
    return accepted, summary


def _select_candidates(poses: list[Pose]) -> list[Pose]:
    """Rank by matcher key, then keep position-distinct modes only."""
    kept: list[Pose] = []
    for pose in sorted(poses, key=Pose.key, reverse=True):
        if any(np.linalg.norm((pose.easting_northing_height - q.easting_northing_height)[:2])
               < MULTI_CANDIDATE_DEDUP_M for q in kept):
            continue
        kept.append(pose)
        if len(kept) >= MULTI_CANDIDATE_MAX:
            break
    return kept


def _soft_strong_enough_to_skip_fallback(poses, cfg: AdaptiveAcceptance) -> bool:
    """Whether locally accepted soft poses may skip the global fallback.

    Consensus-backed soft modes are strong by construction. Prior-only soft
    modes must additionally have strong hull coverage; otherwise prior drift
    can trap the local search in a wrong tile and hide the strict global fix.
    """
    if not poses:
        return False
    min_hull = float(cfg.fallback_skip_min_hull)
    for pose in poses:
        mode = str(getattr(pose, "acceptance_mode", "") or "")
        if mode in ("relaxed_consensus", "relaxed_prior_consensus"):
            continue
        if float(getattr(pose, "hull_fraction", 0.0) or 0.0) < min_hull:
            return False
    return True


def protect_anchor(poses, min_inliers, policy):
    """Retain an unambiguous strict single-tile fix when merging is unreliable."""
    if policy not in ("single", "tiles", "residual"):
        raise ValueError(f"Invalid anchor policy {policy}")
    singles = [p for p in poses if not getattr(p, "joint", False)
               and p.geometry_ok and p.acceptance_mode == "strict"]
    if not singles:
        return poses, "no_strict_tile"
    anchor = max(singles, key=Pose.key)
    if anchor.inliers < min_inliers or _strict_choice(poses) is None or _strict_choice(singles) is None:
        return poses, "weak_or_ambiguous"
    if policy == "tiles":
        return singles, "tiles"
    best = max(poses, key=Pose.key)
    if policy == "residual" and best is not anchor and (
            best.median_px < anchor.median_px and best.hull_fraction >= anchor.hull_fraction):
        return poses, "joint_improved"
    return [anchor], "single"


def _strict_choice(poses):
    """Use the same ranking and ambiguity policy for live and paired decisions."""
    best = max(poses, key=Pose.key)
    if any(p.geometry_ok == best.geometry_ok and p.inliers >= AMBIG_SCORE * best.inliers and
           np.linalg.norm((p.easting_northing_height - best.easting_northing_height)[:2]) > AMBIG_DISTANCE_M
           for p in poses):
        return None
    return _pose_dict(best)


def visual_row(row, gray, refs, detector, surface, camera, bounds, minimum_inliers=MIN_INLIERS,
               rotations=ROTATIONS, *, prior: PriorHint | None = None, tile_boxes=None,
               allow_fallback: bool = True, allow_partial_geometry: bool = False, min_pos_rank: int = 2,
               use_pregate: bool = False, adaptive: AdaptiveAcceptance | None = None,
               merge_tile_correspondences: bool = False, merge_only_on_weak: bool = True,
               merge_skip_min_inliers: int | None = None,
               dsm_sigma_m: float = 0.0,
               fallback_detector=None, fallback_refs=None, cascade_on_low_hull: float = 0.0,
               early_exit_on_strict: bool = False,
               prior_heading_fallback_only: bool = False,
               prune_global_pairs: bool = False,
               prune_top_k: int | None = None, merge_audit=None, boundary=None):
    t0 = perf_counter()
    cfg = adaptive if adaptive is not None else AdaptiveAcceptance()
    adaptive_on = bool(cfg.enabled)
    cv2.setRNGSeed(SEED)
    gate = assess_matchability(gray) if use_pregate else None
    if gate is not None and not gate.matchable:
        return {"frame": row["frame"], "timestamp_us": row["timestamp_us"],
                "cov_forest": row["forest_fraction"], "status": "skipped_low_texture",
                "max_pairs": 0, "max_pnp_inliers": 0, "verified_windows_and_rotations": 0,
                "search_mode": "pregate_skip", "searched_tiles": 0, "searched_rotations": [],
                "query_extractions": 0, "pairs_evaluated": 0,
                "pregate": {"score": round(gate.score, 3), "reason": gate.reason,
                            "active_cell_fraction": round(gate.active_cell_fraction, 3),
                            "edge_density": round(gate.edge_density, 4),
                            "laplacian_var": round(gate.laplacian_var, 1)},
                "latency_ms": round((perf_counter() - t0) * 1000., 3), "camera_pose": None,
                "candidates": []}
    query_cache, tried = {}, set()
    if prior is not None and tile_boxes is not None:
        plan_rots, plan_tiles, _ = prior_search_plan(
            prior, tile_boxes, camera, surface, fallback_rotations=rotations,
            k_sigma=cfg.prior_search_k_sigma if adaptive_on else 3.0,
            max_tiles=cfg.prior_max_tiles if adaptive_on else 4)
        search_mode = "prior_local"
    else:
        plan_rots, plan_tiles, search_mode = tuple(rotations), None, "global"
    poses, max_pairs, max_inliers, pairs_eval, soft_records = _run_search(
        gray, refs, detector, surface, camera, bounds, minimum_inliers, plan_rots,
        plan_tiles, allow_partial_geometry, min_pos_rank, query_cache=query_cache, tried=tried,
        adaptive=cfg, merge_tile_correspondences=merge_tile_correspondences,
        merge_only_on_weak=merge_only_on_weak,
        merge_skip_min_inliers=merge_skip_min_inliers,
        dsm_sigma_m=dsm_sigma_m,
        early_exit_on_strict=early_exit_on_strict,
        prune_global_pairs=prune_global_pairs,
        prune_top_k=prune_top_k,
        prior=prior, merge_audit=merge_audit)
    adaptive_summary = None
    strict_count = len(poses)
    if adaptive_on:
        adaptive_summary = {"enabled": True, "strict_poses": strict_count,
                            "soft_records_raw": len(soft_records)}
        if not poses:
            accepted_soft, detail = _accept_soft_records(soft_records, prior, cfg,
                                                         min_pos_rank=min_pos_rank)
            adaptive_summary.update(detail)
            if accepted_soft:
                can_fallback = search_mode == "prior_local" and allow_fallback
                strong = _soft_strong_enough_to_skip_fallback(accepted_soft, cfg)
                if not can_fallback or strong:
                    poses.extend(accepted_soft)
                    if search_mode == "prior_local":
                        # A gated local soft fix is accepted instead of paying for
                        # a full global fallback; weak prior-only geometry still
                        # falls through so global search can correct prior drift.
                        adaptive_summary["fallback_skipped_soft"] = True
    if not poses and search_mode == "prior_local" and allow_fallback:
        search_mode = "fallback_global"
        # Reuse cached query features and skip every (rotation, tile) already tested.
        other_rots = ()
        if prior_heading_fallback_only and prior is not None:
            # The prior heading is well constrained (1-4 deg in the frozen
            # trajectories), so retry the same single heading over all tiles
            # instead of paying for the three other quarter-turns.
            rem_rots = tuple(plan_rots)
            other_rots = tuple(r for r in rotations if r not in plan_rots)
        else:
            rem_rots = tuple(plan_rots) + tuple(r for r in rotations if r not in plan_rots)
        poses, p2, i2, eval2, soft2 = _run_search(
            gray, refs, detector, surface, camera, bounds, minimum_inliers, rem_rots,
            None, allow_partial_geometry, min_pos_rank, query_cache=query_cache, tried=tried,
            adaptive=cfg, merge_tile_correspondences=merge_tile_correspondences,
            merge_only_on_weak=merge_only_on_weak,
            merge_skip_min_inliers=merge_skip_min_inliers,
            dsm_sigma_m=dsm_sigma_m,
            early_exit_on_strict=early_exit_on_strict,
            prune_global_pairs=prune_global_pairs,
            prune_top_k=prune_top_k,
            prior=prior, merge_audit=merge_audit)
        soft_records.extend(soft2)
        max_pairs, max_inliers = max(max_pairs, p2), max(max_inliers, i2)
        pairs_eval += eval2
        plan_rots = rem_rots
        if not poses and not soft_records and other_rots:
            # Prior-heading-only fallback found no candidate at all; escalate
            # to the remaining quarter-turns so recall matches a full fallback.
            # Frames that do produce soft near-misses keep the cheap single-turn
            # search (the water no_match frames are all of that kind).
            poses, p3, i3, eval3, soft3 = _run_search(
                gray, refs, detector, surface, camera, bounds, minimum_inliers, other_rots,
                None, allow_partial_geometry, min_pos_rank, query_cache=query_cache, tried=tried,
                adaptive=cfg, merge_tile_correspondences=merge_tile_correspondences,
                merge_only_on_weak=merge_only_on_weak,
                merge_skip_min_inliers=merge_skip_min_inliers,
                dsm_sigma_m=dsm_sigma_m,
                early_exit_on_strict=early_exit_on_strict,
                prune_global_pairs=prune_global_pairs,
                prune_top_k=prune_top_k,
                prior=prior, merge_audit=merge_audit)
            soft_records.extend(soft3)
            max_pairs, max_inliers = max(max_pairs, p3), max(max_inliers, i3)
            pairs_eval += eval3
            plan_rots = tuple(plan_rots) + tuple(other_rots)
        if adaptive_on and adaptive_summary is not None:
            adaptive_summary["soft_records_raw"] = len(soft_records)
            strict_count = len(poses)
            adaptive_summary["strict_poses"] = strict_count
            if not poses:
                accepted_soft, detail = _accept_soft_records(soft_records, prior, cfg,
                                                         min_pos_rank=min_pos_rank)
                adaptive_summary.update(detail)
                poses.extend(accepted_soft)
    if adaptive_on and adaptive_summary is not None and strict_count:
        # Soft near-misses are diagnostic only when a strict pose exists:
        # never let a relaxed candidate outrank or perturb a strict frame.
        adaptive_summary["soft_accepted"] = 0
        adaptive_summary["skipped_strict_present"] = True
    # Conditional cascade: invoke SE2-LoFTR only when primary yields
    # no pose or weak hull coverage, keeping easy frames fast.
    cascade_triggered = False
    matcher_used = getattr(detector, "model_id", "primary")
    best_hull = max((p.hull_fraction for p in poses), default=0.0)
    need_cascade = (
        fallback_detector is not None
        and fallback_refs is not None
        and (not poses or (cascade_on_low_hull > 0.0 and best_hull < cascade_on_low_hull))
    )
    if need_cascade:
        cascade_triggered = True
        fb_rots = (0,) if isinstance(fallback_detector, Se2LoFtrMatcher) else tuple(rotations)
        fb_poses, p_fb, i_fb, eval_fb, soft_fb = _run_search(
            gray, fallback_refs, fallback_detector, surface, camera, bounds,
            minimum_inliers, fb_rots, plan_tiles if prior is not None else None,
            allow_partial_geometry or not cfg.require_centre_in, min_pos_rank,
            query_cache={}, tried=set(), adaptive=cfg,
            merge_tile_correspondences=merge_tile_correspondences,
            merge_only_on_weak=merge_only_on_weak,
            merge_skip_min_inliers=merge_skip_min_inliers,
            dsm_sigma_m=dsm_sigma_m,
            early_exit_on_strict=early_exit_on_strict,
            prune_global_pairs=prune_global_pairs,
            prune_top_k=prune_top_k,
            prior=prior,
        )
        max_pairs = max(max_pairs, p_fb)
        max_inliers = max(max_inliers, i_fb)
        pairs_eval += eval_fb
        if fb_poses:
            poses = fb_poses if not poses else poses + fb_poses
            matcher_used = getattr(fallback_detector, "model_id", "fallback")
        elif adaptive_on and not poses and soft_fb:
            fb_soft, fb_detail = _accept_soft_records(
                soft_fb, prior, cfg, min_pos_rank=min_pos_rank
            )
            if fb_soft:
                poses.extend(fb_soft)
                matcher_used = getattr(fallback_detector, "model_id", "fallback")
                if adaptive_summary is not None:
                    adaptive_summary["cascade_soft_accepted"] = len(fb_soft)
                    adaptive_summary.update(fb_detail)

    searched_tiles = len({i for _, i in tried})
    result = {"frame": row["frame"], "timestamp_us": row["timestamp_us"], "cov_forest": row["forest_fraction"],
              "status": "no_match", "max_pairs": max_pairs, "max_pnp_inliers": max_inliers,
              "verified_windows_and_rotations": len(poses),
              "search_mode": search_mode, "searched_tiles": searched_tiles,
              "searched_rotations": list(plan_rots),
              "query_extractions": len(query_cache), "pairs_evaluated": pairs_eval,
              "cascade_triggered": cascade_triggered, "matcher_used": matcher_used,
              "latency_ms": round((perf_counter() - t0) * 1000., 3), "camera_pose": None,
              "candidates": []}
    if adaptive_summary is not None:
        result["adaptive"] = adaptive_summary
        if cfg.anchor_policy != "off":
            poses, result["anchor"] = protect_anchor(
                poses, resolve_inlier_threshold(minimum_inliers, merge_skip_min_inliers),
                cfg.anchor_policy)
    if boundary is not None:
        result["boundary"] = {"reason": "protected"}
        if len(poses) == 1 and prior is not None and not poses[0].geometry_ok:
            support = next((rec["attempt"].support for rec in soft_records
                            if rec["pose"] is poses[0]), None)
            if support is not None and poses[0].acceptance_mode.startswith("relaxed_"):
                proposal, audit = boundary.refine(gray, poses[0], support, prior, cfg, bounds)
                result["boundary"] = audit
                if proposal is not None:
                    poses = [proposal]
        result["latency_ms"] = round((perf_counter() - t0) * 1000., 3)
    if not poses:
        return result
    candidates = _select_candidates(poses)
    result["candidates"] = [_pose_dict(p) for p in candidates]
    best = _strict_choice(poses)
    if best is None:
        # Ambiguous frames keep their candidate set for the online fuser but
        # deliberately do not expose a single camera_pose.
        result["status"] = "ambiguous"
        return result
    result["status"] = "visual_fix" if best["geometry_ok"] else "partial_geometry_fix"
    result["camera_pose"] = best
    return result


def _load_causal_priors(path: Path | str | None, t_bc: np.ndarray, origin: np.ndarray) -> dict:
    if path is None:
        return {}
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    seq = doc.get("natural", doc.get("rows", []))
    priors, prev = {}, None
    for item in seq:
        if prev is not None:
            priors[item["frame"]] = prev
        g = item.get("guide_output")
        if g and g.get("position_m") is not None and g.get("rotation_world_body") is not None:
            r_wb = np.asarray(g["rotation_world_body"], dtype=float)
            p_wb = np.asarray(g["position_m"], dtype=float)
            cov3 = g.get("cov_3x3")
            cov6 = g.get("cov_6x6")
            ang_deg = 25.0
            if cov6 is not None:
                ca = np.asarray(cov6, dtype=float)[3:, 3:]
                ang_deg = float(np.degrees(np.sqrt(max(float(np.max(np.linalg.eigvalsh(.5 * (ca + ca.T)))), 0.))))
            prev = PriorHint(p_wb + r_wb @ t_bc[:3, 3] + origin, r_wb @ t_bc[:3, :3],
                             cov_3x3=cov3, heading_sigma_deg=ang_deg, source="causal_eskf")
        else:
            prev = None
    return priors


def estimate(data, models, out, threads, minimum_inliers=MIN_INLIERS, *,
             matcher_kind="raco-aliked", se2_model=None, se2_sha256=None, cache_dir=None, rotations=None,
             prior_trajectories=None, allow_fallback=True, allow_partial_geometry=False, min_pos_rank=2,
             use_pregate=False, adaptive: AdaptiveAcceptance | None = None,
             merge_tile_correspondences: bool = False, merge_only_on_weak: bool = True,
             merge_skip_min_inliers: int | None = None,
             dsm_sigma_m: float = 0.0,
             cascade_se2_loftr: bool = False, cascade_on_low_hull: float = 0.0,
             early_exit_on_strict: bool = False,
             prior_heading_fallback_only: bool = False,
             prune_global_pairs: bool = False,
             prune_top_k: int | None = None):
    if out.exists():
        raise FileExistsError(out)
    cfg = adaptive if adaptive is not None else AdaptiveAcceptance()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    manifest = json.loads((data / "inputs.json").read_bytes())
    case = case_for(manifest)
    map_info = json.loads((data / "map.json").read_bytes())
    if tuple(map_info["bounds_m"]) != case.bounds or tuple(manifest["map_bounds"]) != case.bounds:
        raise ValueError("Input and map manifests disagree with the fixed forest region")
    frames = manifest["camera"]["frames"]
    case.validate_timeline(frames)
    camera_path = data / "camera.json"
    if fingerprint(camera_path) != manifest["calibrations"][camera_path.name]["sha256"]:
        raise ValueError("Mismatched camera calibration")
    camera = json.loads(camera_path.read_bytes())
    if matcher_kind == "se2-loftr":
        matcher = Se2LoFtrMatcher(se2_model, expected_sha256=se2_sha256, threads=threads)
        chosen_rot = (0,) if rotations is None else tuple(rotations)
    else:
        matcher = Matcher(models, threads)
        chosen_rot = ROTATIONS if rotations is None else tuple(rotations)
    store = MapStore(data / "ortho.tif", data / "dsm.tif", expected_crs=MAP_CRS, expected_bounds=case.bounds,
                     expected_ortho_sha256=map_info["ortho"]["sha256"],
                     expected_dsm_sha256=map_info["dsm"]["sha256"], cache_dir=cache_dir)
    gray, affine = store.load_ortho()
    surface = store.load_surface()
    if isinstance(matcher, Se2LoFtrMatcher):
        refs, cache_hit = _reference_crops(gray, affine), False
    else:
        refs, cache_hit = store.load_or_extract_tiles(gray, affine, matcher, TILE_METERS, STRIDE_METERS, TILE_MODEL_PX)
    fallback_matcher = fallback_refs = None
    if cascade_se2_loftr and not isinstance(matcher, Se2LoFtrMatcher):
        if se2_model is None:
            raise ValueError("--cascade-se2-loftr requires --se2-model")
        fallback_matcher = Se2LoFtrMatcher(se2_model, expected_sha256=se2_sha256, threads=threads)
        fallback_refs = _reference_crops(gray, affine)
    boxes = tile_bounds(gray.shape, affine, TILE_METERS, STRIDE_METERS)
    priors = {}
    if prior_trajectories is not None:
        ext = json.loads((data / "extrinsics.json").read_bytes())
        priors = _load_causal_priors(prior_trajectories, np.asarray(ext["T_bc"], float),
                                     np.array([*case.bounds[:2], 0.]))
    print(f"Matcher={matcher.model_id} windows={len(refs)} rot={chosen_rot} cache_hit={cache_hit} "
          f"priors={len(priors)} partial_geom={allow_partial_geometry}", flush=True)
    rows = []
    for row in frames:
        path = data / f"{row['frame']}.png"
        if fingerprint(path) != row["sha256"]:
            raise ValueError(f"Unexpected camera bytes: {path.name}")
        gray = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
        if gray is None or gray.shape != (camera["height"], camera["width"]):
            raise ValueError(f"Unexpected camera frame dimensions: {path.name}")
        result = visual_row(row, gray, refs, matcher, surface, camera, case.bounds, minimum_inliers, chosen_rot,
                            prior=priors.get(row["frame"]), tile_boxes=boxes if priors else None,
                            allow_fallback=allow_fallback,
                            allow_partial_geometry=allow_partial_geometry, min_pos_rank=min_pos_rank,
                            use_pregate=use_pregate, adaptive=cfg,
                            merge_tile_correspondences=merge_tile_correspondences,
                            merge_only_on_weak=merge_only_on_weak,
                            merge_skip_min_inliers=merge_skip_min_inliers,
                            dsm_sigma_m=dsm_sigma_m,
                            fallback_detector=fallback_matcher, fallback_refs=fallback_refs,
                            cascade_on_low_hull=cascade_on_low_hull,
                            early_exit_on_strict=early_exit_on_strict,
                            prior_heading_fallback_only=prior_heading_fallback_only,
                            prune_global_pairs=prune_global_pairs,
                            prune_top_k=prune_top_k)
        rows.append(result)
        extra = ""
        if cfg.enabled:
            ad = result.get("adaptive", {})
            extra = (f"; {ad.get('soft_records_raw', 0)} soft, "
                     f"{ad.get('soft_accepted', 0)} accepted")
        print(f"{result['frame']}: {result['status']}; {result['max_pairs']} pairs, "
              f"{result['max_pnp_inliers']} max PnP inliers{extra}", flush=True)
    method = {
        "matcher_id": matcher.model_id, "reference_cache_hit": cache_hit, "reference_windows": len(refs),
        "tile_m": TILE_METERS, "max_stride_m": STRIDE_METERS,
        "query_long_edge_px": QUERY_MODEL_PX, "tile_edge_px": TILE_MODEL_PX,
        "quarter_turns_ccw": chosen_rot, "inliers_min": minimum_inliers,
        "inlier_ratio_min": MIN_INLIER_RATIO, "hull_min": MIN_HULL_COVERAGE,
        "ransac_reprojection_px": MAX_REPROJECT_PX, "median_reprojection_px": MAX_MEDIAN_PX,
        "ambiguous_distance_m": AMBIG_DISTANCE_M, "ambiguous_inliers_fraction": AMBIG_SCORE,
        "onnxruntime": matcher.runtime, "opencv": cv2.__version__,
    }
    if cfg.enabled:
        method["adaptive_acceptance"] = asdict(cfg)
    if merge_tile_correspondences:
        method["merge_tile_correspondences"] = True
        method["merge_only_on_weak"] = bool(merge_only_on_weak)
        method["merge_skip_min_inliers"] = (
            3 * int(minimum_inliers)
            if merge_skip_min_inliers is None
            else int(merge_skip_min_inliers)
        )
    if early_exit_on_strict or prior_heading_fallback_only:
        method["fast_search"] = {
            "early_exit_on_strict": bool(early_exit_on_strict),
            "prior_heading_fallback_only": bool(prior_heading_fallback_only),
        }
    if prune_global_pairs:
        method["prune_global_pairs"] = {
            "enabled": True,
            "top_k": PRUNE_TOP_K if prune_top_k is None else int(prune_top_k),
            "nn_candidates": PRUNE_NN_CANDIDATES,
            "ransac_iters": PRUNE_RANSAC_ITERS,
            "ransac_px": PRUNE_RANSAC_PX,
        }
    write_json(out, {
        "schema": "ltc-forest-visual-v1", "campaign": case.campaign, "horizontal_crs": MAP_CRS,
        **({} if case == ORIGINAL else {"case": case.name}),
        "inputs_sha256": fingerprint(data / "inputs.json"), "map_sha256": fingerprint(data / "map.json"),
        "code_sha256": fingerprint(Path(__file__)), "model_sha256": matcher.model_sha256,
        "method": method,
        "rows": rows,
    })
    print(f"Frozen visual estimates: {out} sha256 {fingerprint(out)}", flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--min-inliers", type=int, default=MIN_INLIERS)
    p.add_argument("--matcher", choices=("raco-aliked", "se2-loftr"), default="raco-aliked")
    p.add_argument("--se2-model", type=Path)
    p.add_argument("--se2-sha256")
    p.add_argument("--cache-dir", type=Path)
    p.add_argument("--rotations", type=int, nargs="+")
    p.add_argument("--prior-trajectories", type=Path)
    p.add_argument("--no-fallback", action="store_true", help="Do not fall back to global search on prior miss")
    p.add_argument("--pregate", action="store_true", help="Skip low-texture/canopy frames before matching")
    p.add_argument("--allow-partial-geometry", action="store_true")
    p.add_argument("--min-pos-rank", type=int, default=2)
    p.add_argument("--adaptive-acceptance", action="store_true",
                   help="Stage12 Phase4 relaxed near-miss acceptance gated by prior/consensus")
    p.add_argument("--adaptive-no-prior", action="store_true")
    p.add_argument("--adaptive-no-consensus", action="store_true")
    p.add_argument("--adaptive-min-tiles", type=int, default=2)
    p.add_argument("--adaptive-consensus-radius-m", type=float, default=20.0)
    p.add_argument("--adaptive-max-median-px", type=float, default=SOFT_MAX_MEDIAN_PX)
    p.add_argument("--adaptive-min-ratio", type=float, default=SOFT_MIN_INLIER_RATIO)
    p.add_argument("--adaptive-min-hull", type=float, default=SOFT_MIN_HULL)
    p.add_argument("--adaptive-min-cells", type=int, default=SOFT_MIN_GRID_CELLS)
    p.add_argument("--adaptive-prior-max-radius-m", type=float, default=100.0)
    p.add_argument("--adaptive-prior-min-radius-m", type=float, default=50.0)
    p.add_argument("--adaptive-prior-min-sigma-m", type=float, default=40.0)
    p.add_argument("--adaptive-prior-k-sigma", type=float, default=3.0)
    p.add_argument("--adaptive-prior-min-heading-deg", type=float, default=10.0)
    p.add_argument("--adaptive-fallback-skip-min-hull", type=float, default=0.30)
    p.add_argument("--adaptive-allow-partial-geometry", action="store_true",
                   help="Allow relaxed poses below strict hull/cell coverage after observability check")
    p.add_argument("--adaptive-no-centre-in", action="store_true",
                   help="replace hard centre_in check with Schur-complement PnP observability")
    p.add_argument("--merge-tile-correspondences", action="store_true",
                   help="pool 2D-3D correspondences across overlapping tiles before joint PnP")
    p.add_argument("--merge-always", action="store_true",
                   help="run joint PnP even when a strong strict single-tile pose exists")
    p.add_argument("--merge-skip-min-inliers", type=int, default=None,
                   help="skip joint PnP when a strict single-tile pose has at least this many inliers (default: 3 * min-inliers)")
    p.add_argument("--dsm-sigma-m", type=float, default=0.0,
                   help="propagate vertical DSM uncertainty (m) into pnp_information_matrix")
    p.add_argument("--cascade-se2-loftr", action="store_true",
                   help="conditionally fall back to SE2-LoFTR on no_match or low-hull frames")
    p.add_argument("--cascade-low-hull", type=float, default=0.0,
                   help="Trigger SE2-LoFTR cascade when primary hull fraction falls below this value")
    p.add_argument("--early-exit-on-strict", action="store_true",
                   help="Fast search: stop evaluating remaining tiles/rotations once a strict pose is found")
    p.add_argument("--prior-heading-fallback-only", action="store_true",
                   help="Fast search: during global fallback retry only the prior heading rotation")
    p.add_argument("--fast-search", action="store_true",
                   help="Enable both --early-exit-on-strict and --prior-heading-fallback-only")
    p.add_argument("--prune-global-pairs", action="store_true",
                   help="Algorithmic pruning: for full-tile global search rank (rotation, tile) pairs "
                        "with a cheap descriptor-NN + RANSAC homography prefilter and run LightGlue "
                        "only on the top --prune-top-k pairs (fallback to the rest if nothing found)")
    p.add_argument("--prune-top-k", type=int, default=None,
                   help=f"Number of top-ranked global pairs to evaluate (default {PRUNE_TOP_K})")
    args = p.parse_args()
    adaptive = AdaptiveAcceptance(
        enabled=args.adaptive_acceptance,
        use_prior=not args.adaptive_no_prior,
        use_consensus=not args.adaptive_no_consensus,
        min_consensus_tiles=args.adaptive_min_tiles,
        consensus_radius_m=args.adaptive_consensus_radius_m,
        max_median_px=args.adaptive_max_median_px,
        min_inlier_ratio=args.adaptive_min_ratio,
        min_hull=args.adaptive_min_hull,
        min_cells=args.adaptive_min_cells,
        prior_max_radius_m=args.adaptive_prior_max_radius_m,
        prior_min_radius_m=args.adaptive_prior_min_radius_m,
        prior_min_sigma_m=args.adaptive_prior_min_sigma_m,
        prior_k_sigma=args.adaptive_prior_k_sigma,
        prior_min_heading_deg=args.adaptive_prior_min_heading_deg,
        fallback_skip_min_hull=args.adaptive_fallback_skip_min_hull,
        require_strict_geometry=not args.adaptive_allow_partial_geometry,
        require_centre_in=not args.adaptive_no_centre_in,
    )
    estimate(args.data, args.models, args.out, args.threads, args.min_inliers,
             matcher_kind=args.matcher, se2_model=args.se2_model, se2_sha256=args.se2_sha256,
             cache_dir=args.cache_dir, rotations=args.rotations,
             prior_trajectories=args.prior_trajectories,
             allow_fallback=not args.no_fallback,
             allow_partial_geometry=args.allow_partial_geometry, min_pos_rank=args.min_pos_rank,
             use_pregate=args.pregate, adaptive=adaptive,
             merge_tile_correspondences=args.merge_tile_correspondences,
             merge_only_on_weak=not args.merge_always,
             merge_skip_min_inliers=args.merge_skip_min_inliers,
             dsm_sigma_m=args.dsm_sigma_m,
             cascade_se2_loftr=args.cascade_se2_loftr,
             cascade_on_low_hull=args.cascade_low_hull,
             early_exit_on_strict=(args.early_exit_on_strict or args.fast_search),
             prior_heading_fallback_only=(args.prior_heading_fallback_only or args.fast_search),
             prune_global_pairs=args.prune_global_pairs,
             prune_top_k=args.prune_top_k)
