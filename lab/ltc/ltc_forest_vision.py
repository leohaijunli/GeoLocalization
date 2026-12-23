"""Recover camera poses in a fixed forest search region without navigation labels."""

from argparse import ArgumentParser
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from .ltc_forest_cases import MAP_CRS, ORIGINAL, case_for
from .io_utils import fingerprint, write_json
from trailfix.core.map_store import MapStore
from trailfix.core.matcher import (
    MAX_MEDIAN_PX, MAX_REPROJECT_PX, MIN_HULL_COVERAGE, MIN_INLIER_RATIO, MIN_INLIERS,
    QUERY_MODEL_PX, RACO_ALIKED_MODELS as MODELS, RaCoAlikedLightGlueMatcher as Matcher,
    Se2LoFtrMatcher, TILE_MODEL_PX, extract_reference_tiles, prior_search_plan,
    solve_pose as _solve_pose, solve_pose_info, source_pixels, tile_bounds,
    tile_starts as starts,
)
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


def _run_search(gray, refs, detector, surface, camera, bounds, minimum_inliers, rotations,
                tile_indices, allow_partial_geometry, min_pos_rank, *, query_cache=None, tried=None):
    poses = []
    max_pairs = max_inliers = pairs_evaluated = 0
    indices = range(len(refs)) if tile_indices is None else tile_indices
    query_cache = {} if query_cache is None else query_cache
    tried = set() if tried is None else tried

    def _solve(src, dst):
        if allow_partial_geometry:
            return solve_pose_info(src, dst, surface, camera, bounds, minimum_inliers,
                                   allow_partial_geometry=True, min_pos_rank=min_pos_rank)
        return solve_pose(src, dst, surface, camera, bounds, minimum_inliers)

    for turns in rotations:
        pending = [i for i in indices if (turns, i) not in tried]
        if not pending:
            continue
        if isinstance(detector, Se2LoFtrMatcher):
            for i in pending:
                tried.add((turns, i))
                crop, crop_affine = refs[i]
                src, dst = detector.pairs_dense(gray, crop, crop_affine, QUERY_MODEL_PX, TILE_MODEL_PX, turns)
                pairs_evaluated += 1
                max_pairs = max(max_pairs, len(src))
                pose, inliers = _solve(src, dst)
                max_inliers = max(max_inliers, inliers)
                if pose is not None:
                    poses.append(pose)
        else:
            if turns not in query_cache:
                query_cache[turns] = detector.features(gray, QUERY_MODEL_PX, turns)
            query = query_cache[turns]
            for i in pending:
                tried.add((turns, i))
                src, dst = detector.pairs(query, refs[i])
                pairs_evaluated += 1
                max_pairs = max(max_pairs, len(src))
                pose, inliers = _solve(src, dst)
                max_inliers = max(max_inliers, inliers)
                if pose is not None:
                    poses.append(pose)
    return poses, max_pairs, max_inliers, pairs_evaluated


def _pose_dict(pose: Pose) -> dict:
    out = {
        "enu_m": pose.easting_northing_height.tolist(),
        "r_world_camera": pose.r_world_camera.tolist(),
        "inliers": pose.inliers,
        "hull_fraction": pose.hull_fraction,
        "median_px": pose.median_px,
        "geometry_ok": bool(pose.geometry_ok),
    }
    if pose.info_6x6 is not None:
        out["info_6x6"] = pose.info_6x6.tolist()
        out["pixel_sigma"] = pose.pixel_sigma
        out["observability_rank"] = pose.observability_rank
        out["pos_sigma_range_m"] = [
            None if not np.isfinite(x) else x for x in pose.pos_sigma_range_m
        ]
    return out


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


def visual_row(row, gray, refs, detector, surface, camera, bounds, minimum_inliers=MIN_INLIERS,
               rotations=ROTATIONS, *, prior: PriorHint | None = None, tile_boxes=None,
               allow_fallback: bool = True, allow_partial_geometry: bool = False, min_pos_rank: int = 2,
               use_pregate: bool = False):
    t0 = perf_counter()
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
        plan_rots, plan_tiles, _ = prior_search_plan(prior, tile_boxes, camera, surface,
                                                     fallback_rotations=rotations)
        search_mode = "prior_local"
    else:
        plan_rots, plan_tiles, search_mode = tuple(rotations), None, "global"
    poses, max_pairs, max_inliers, pairs_eval = _run_search(
        gray, refs, detector, surface, camera, bounds, minimum_inliers, plan_rots,
        plan_tiles, allow_partial_geometry, min_pos_rank, query_cache=query_cache, tried=tried)
    if not poses and search_mode == "prior_local" and allow_fallback:
        search_mode = "fallback_global"
        # Reuse cached query features and skip every (rotation, tile) already tested.
        rem_rots = tuple(plan_rots) + tuple(r for r in rotations if r not in plan_rots)
        poses, p2, i2, eval2 = _run_search(
            gray, refs, detector, surface, camera, bounds, minimum_inliers, rem_rots,
            None, allow_partial_geometry, min_pos_rank, query_cache=query_cache, tried=tried)
        max_pairs, max_inliers = max(max_pairs, p2), max(max_inliers, i2)
        pairs_eval += eval2
        plan_rots = rem_rots
    searched_tiles = len({i for _, i in tried})
    result = {"frame": row["frame"], "timestamp_us": row["timestamp_us"], "cov_forest": row["forest_fraction"],
              "status": "no_match", "max_pairs": max_pairs, "max_pnp_inliers": max_inliers,
              "verified_windows_and_rotations": len(poses),
              "search_mode": search_mode, "searched_tiles": searched_tiles,
              "searched_rotations": list(plan_rots),
              "query_extractions": len(query_cache), "pairs_evaluated": pairs_eval,
              "latency_ms": round((perf_counter() - t0) * 1000., 3), "camera_pose": None,
              "candidates": []}
    if not poses:
        return result
    candidates = _select_candidates(poses)
    result["candidates"] = [_pose_dict(p) for p in candidates]
    best = max(poses, key=Pose.key)
    if any(p.geometry_ok == best.geometry_ok and p.inliers >= AMBIG_SCORE * best.inliers and
           np.linalg.norm((p.easting_northing_height - best.easting_northing_height)[:2]) > AMBIG_DISTANCE_M
           for p in poses):
        # Ambiguous frames keep their candidate set for the online fuser but
        # deliberately do not expose a single camera_pose.
        result["status"] = "ambiguous"
        return result
    result["status"] = "visual_fix" if best.geometry_ok else "partial_geometry_fix"
    result["camera_pose"] = _pose_dict(best)
    return result


def _load_causal_priors(path: Path | None, t_bc: np.ndarray, origin: np.ndarray) -> dict:
    if path is None:
        return {}
    doc = json.loads(path.read_text(encoding="utf-8"))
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
             use_pregate=False):
    if out.exists():
        raise FileExistsError(out)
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
                            use_pregate=use_pregate)
        rows.append(result)
        print(f"{result['frame']}: {result['status']}; {result['max_pairs']} pairs, "
              f"{result['max_pnp_inliers']} max PnP inliers", flush=True)
    write_json(out, {
        "schema": "ltc-forest-visual-v1", "campaign": case.campaign, "horizontal_crs": MAP_CRS,
        **({} if case == ORIGINAL else {"case": case.name}),
        "inputs_sha256": fingerprint(data / "inputs.json"), "map_sha256": fingerprint(data / "map.json"),
        "code_sha256": fingerprint(Path(__file__)), "model_sha256": matcher.model_sha256,
        "method": {"matcher_id": matcher.model_id, "reference_cache_hit": cache_hit, "reference_windows": len(refs), "tile_m": TILE_METERS, "max_stride_m": STRIDE_METERS,
                   "query_long_edge_px": QUERY_MODEL_PX, "tile_edge_px": TILE_MODEL_PX,
                   "quarter_turns_ccw": chosen_rot, "inliers_min": minimum_inliers, "inlier_ratio_min": MIN_INLIER_RATIO,
                   "hull_min": MIN_HULL_COVERAGE, "ransac_reprojection_px": MAX_REPROJECT_PX,
                   "median_reprojection_px": MAX_MEDIAN_PX, "ambiguous_distance_m": AMBIG_DISTANCE_M,
                   "ambiguous_inliers_fraction": AMBIG_SCORE, "onnxruntime": matcher.runtime, "opencv": cv2.__version__},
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
    args = p.parse_args()
    estimate(args.data, args.models, args.out, args.threads, args.min_inliers,
             matcher_kind=args.matcher, se2_model=args.se2_model, se2_sha256=args.se2_sha256,
             cache_dir=args.cache_dir, rotations=args.rotations,
             prior_trajectories=args.prior_trajectories,
             allow_fallback=not args.no_fallback,
             allow_partial_geometry=args.allow_partial_geometry, min_pos_rank=args.min_pos_rank,
             use_pregate=args.pregate)
