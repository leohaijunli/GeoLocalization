"""Single-pass cross-terrain MNN->LightGlue cascade K-sweep & FAR safety evaluator.

Runs ALL `(rotation, tile)` pairs once per frame, records exact MNN rank, per-pair LightGlue
latency, PnP time, and verified Pose objects, then evaluates multiple Top-K cutoffs
(`K = 4, 6, 8, 10, 12, 16, ALL` + optional proportional caps) in zero extra inference time.

Crucially measures `ambiguous_to_fix`: frames that were `ambiguous` under full search but
silently turned into `visual_fix` because a distant competing tile fell below rank K.
"""

from __future__ import annotations

from argparse import ArgumentParser
import json
import math
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from .ltc_forest_cases import MAP_CRS, case_for
from lab.uav_visloc_check import fingerprint, write_json
from trailfix.core.map_store import MapStore
from trailfix.core.matcher import (
    MIN_INLIERS, QUERY_MODEL_PX, RaCoAlikedLightGlueMatcher, TILE_MODEL_PX, solve_pose,
)
from trailfix.core.types import Pose

TILE_METERS = 550
STRIDE_METERS = 275
ROTATIONS = (0, 2, 1, 3)
AMBIG_DISTANCE_M = 25.0
AMBIG_SCORE = 0.72
SEED = 43


def _pct(vals: list[float], q: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    pos = (len(s) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return round(s[lo] + (s[hi] - s[lo]) * (pos - lo), 3)


def _l2_norm(arr: np.ndarray) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float32)
    if x.ndim == 0 or x.size == 0:
        width = x.shape[-1] if x.ndim >= 2 else 0
        return np.empty((0, width), dtype=np.float32)
    if x.ndim == 1:
        x = x.reshape(1, -1)
    elif x.ndim > 2:
        # RaCo-ALIKED ONNX descriptors arrive as (1, N, D).
        x = x.reshape(-1, x.shape[-1])
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def mnn_pair_score(q_desc: np.ndarray, r_desc: np.ndarray, *, min_cos: float = 0.70,
                   top_m: int = 10) -> tuple[int, float, float]:
    q = _l2_norm(q_desc)
    r = _l2_norm(r_desc)
    if len(q) == 0 or len(r) == 0:
        return 0, 0.0, 0.0
    sim = q @ r.T
    best_r = np.argmax(sim, axis=1)
    best_cos_q = sim[np.arange(len(q)), best_r]
    best_q = np.argmax(sim, axis=0)
    mutual = (best_q[best_r] == np.arange(len(q))) & (best_cos_q >= float(min_cos))
    count = int(np.count_nonzero(mutual))
    sum_cos = float(np.sum(best_cos_q[mutual])) if count else 0.0
    m = min(int(top_m), len(best_cos_q))
    mean_top = float(np.mean(np.partition(best_cos_q, -m)[-m:])) if m > 0 else 0.0
    return count, sum_cos, mean_top


def rank_pairs_mnn(queries: dict, refs: list, rotations, *, min_cos: float = 0.70):
    scored = []
    for turns in rotations:
        qd = queries[turns].desc
        for tile_idx, ref in enumerate(refs):
            cnt, scos, mtop = mnn_pair_score(qd, ref.desc, min_cos=min_cos)
            scored.append(((cnt, scos, mtop), turns, tile_idx))
    scored.sort(key=lambda item: item[0], reverse=True)
    return scored


def _resolve_status(pose_records: list[dict]) -> tuple[str, dict | None]:
    """Select best pose and ambiguity flag from verified pair records."""
    verified = [rec for rec in pose_records if rec["pose"] is not None]
    if not verified:
        return "no_match", None
    best = max(verified, key=lambda r: (r["pose"]["inliers"], r["pose"]["hull_fraction"], -r["pose"]["median_px"]))
    bp = best["pose"]
    b_xy = bp["enu_m"][:2]
    ambiguous = any(
        rec["pose"]["inliers"] >= AMBIG_SCORE * bp["inliers"]
        and math.hypot(rec["pose"]["enu_m"][0] - b_xy[0], rec["pose"]["enu_m"][1] - b_xy[1]) > AMBIG_DISTANCE_M
        for rec in verified
    )
    if ambiguous:
        return "ambiguous", best
    return "visual_fix", best


def _rot_deg(r_a, r_b) -> float:
    a, b = np.asarray(r_a, dtype=float), np.asarray(r_b, dtype=float)
    tr = float(np.clip((np.trace(a.T @ b) - 1.0) * 0.5, -1.0, 1.0))
    return math.degrees(math.acos(tr))


def evaluate_k_cutoff(frame_records: list[dict], k_limit: int, *,
                      baseline_rows: dict[str, dict] | None = None) -> dict:
    """Project exact accuracy, FAR ambiguity flips, and latency for a Top-K pair cutoff."""
    ref_map = baseline_rows
    total_ms = 0.0
    latencies = []
    full_ms = 0.0
    fix_cnt = amb_cnt = status_same = amb_to_fix = missed_fix = pose_mismatch = 0
    pos_diffs, rot_diffs, winner_ranks = [], [], []

    for fr in frame_records:
        pairs = fr["pairs"]
        lim = len(pairs) if k_limit <= 0 else min(len(pairs), int(k_limit))
        sub = pairs[:lim]

        base_ms = fr["extract_ms"] + fr["rank_ms"]
        sub_ms = base_ms + sum(p["match_ms"] + p["pnp_ms"] for p in sub)
        all_ms = base_ms + sum(p["match_ms"] + p["pnp_ms"] for p in pairs)
        total_ms += sub_ms
        full_ms += all_ms
        latencies.append(sub_ms)

        st_k, best_k = _resolve_status(sub)
        if st_k == "visual_fix":
            fix_cnt += 1
        elif st_k == "ambiguous":
            amb_cnt += 1

        if ref_map is not None and fr["frame"] in ref_map:
            st_ref = ref_map[fr["frame"]]["status"]
            bp_ref = ref_map[fr["frame"]].get("camera_pose")
        else:
            st_ref, best_ref = _resolve_status(pairs)
            bp_ref = None if best_ref is None else best_ref["pose"]

        if st_k == st_ref:
            status_same += 1
        if st_ref == "ambiguous" and st_k == "visual_fix":
            amb_to_fix += 1
        if st_ref == "visual_fix" and st_k != "visual_fix":
            missed_fix += 1
        if st_k == "visual_fix" and st_ref == "visual_fix" and best_k is not None and bp_ref is not None:
            bp_k = best_k["pose"]
            d_m = math.hypot(bp_k["enu_m"][0] - bp_ref["enu_m"][0], bp_k["enu_m"][1] - bp_ref["enu_m"][1])
            d_deg = _rot_deg(bp_k["r_world_camera"], bp_ref["r_world_camera"])
            pos_diffs.append(d_m)
            rot_diffs.append(d_deg)
            if d_m > 1.0 or d_deg > 1.0:
                pose_mismatch += 1
            winner_ranks.append(best_k["rank"])

    n_pairs = frame_records[0]["total_pairs"] if frame_records else 0
    return {
        "k": "ALL" if k_limit <= 0 else int(k_limit),
        "n_pairs": n_pairs,
        "frames": len(frame_records),
        "visual_fix": fix_cnt,
        "ambiguous": amb_cnt,
        "status_agreement": status_same,
        "ambiguous_to_fix": amb_to_fix,
        "missed_fix": missed_fix,
        "pose_mismatch_gt_1m_1deg": pose_mismatch,
        "pose_diff_m_max": round(max(pos_diffs), 3) if pos_diffs else None,
        "rot_diff_deg_max": round(max(rot_diffs), 3) if rot_diffs else None,
        "total_s": round(total_ms / 1000.0, 3),
        "latency_ms_p50": _pct(latencies, 0.50),
        "latency_ms_p95": _pct(latencies, 0.95),
        "speedup_vs_all": round(full_ms / total_ms, 2) if total_ms > 0 else None,
        "winner_rank_max": max(winner_ranks) if winner_ranks else None,
    }


def main() -> None:
    p = ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cache-dir", type=Path)
    p.add_argument("--baseline-visual", type=Path)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--min-inliers", type=int, default=MIN_INLIERS)
    p.add_argument("--min-cos", type=float, default=0.70)
    p.add_argument("--ks", type=int, nargs="+", default=[4, 6, 8, 10, 12, 16, 0],
                   help="Top-K pair cutoffs to evaluate (0 = ALL pairs)")
    p.add_argument("--rotations", type=int, nargs="+")
    p.add_argument("--max-frames", type=int, help="Optional cap for quick smoke test")
    args = p.parse_args()

    if args.out.exists():
        raise FileExistsError(args.out)
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)

    manifest = json.loads((args.data / "inputs.json").read_bytes())
    case = case_for(manifest)
    map_info = json.loads((args.data / "map.json").read_bytes())
    frames = manifest["camera"]["frames"]
    case.validate_timeline(frames)
    if args.max_frames:
        frames = frames[:args.max_frames]
    camera = json.loads((args.data / "camera.json").read_bytes())
    chosen_rot = ROTATIONS if args.rotations is None else tuple(args.rotations)

    matcher = RaCoAlikedLightGlueMatcher(args.models, args.threads)
    store = MapStore(
        args.data / "ortho.tif", args.data / "dsm.tif",
        expected_crs=MAP_CRS, expected_bounds=case.bounds,
        expected_ortho_sha256=map_info["ortho"]["sha256"],
        expected_dsm_sha256=map_info["dsm"]["sha256"],
        cache_dir=args.cache_dir,
    )
    gray_ortho, affine = store.load_ortho()
    surface = store.load_surface()
    refs, cache_hit = store.load_or_extract_tiles(
        gray_ortho, affine, matcher, TILE_METERS, STRIDE_METERS, TILE_MODEL_PX
    )
    n_pairs = len(chosen_rot) * len(refs)
    print(f"Sweep case={case.name} frames={len(frames)} tiles={len(refs)} total_pairs={n_pairs} cache_hit={cache_hit}", flush=True)

    frame_records = []
    for row in frames:
        path = args.data / f"{row['frame']}.png"
        if fingerprint(path) != row["sha256"]:
            raise ValueError(f"Unexpected camera bytes: {path.name}")
        gray = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
        if gray is None or gray.shape != (camera["height"], camera["width"]):
            raise ValueError(f"Unexpected camera frame dimensions: {path.name}")

        cv2.setRNGSeed(SEED)
        t0 = perf_counter()
        queries = {turns: matcher.features(gray, QUERY_MODEL_PX, turns) for turns in chosen_rot}
        extract_ms = (perf_counter() - t0) * 1000.0
        t1 = perf_counter()
        ranked = rank_pairs_mnn(queries, refs, chosen_rot, min_cos=args.min_cos)
        rank_ms = (perf_counter() - t1) * 1000.0

        pair_recs = []
        for idx, (score, turns, tile_idx) in enumerate(ranked):
            tm = perf_counter()
            src, dst = matcher.pairs(queries[turns], refs[tile_idx])
            match_ms = (perf_counter() - tm) * 1000.0
            tp = perf_counter()
            pose, inliers = solve_pose(src, dst, surface, camera, case.bounds, args.min_inliers)
            pnp_ms = (perf_counter() - tp) * 1000.0
            pose_dict = None if pose is None else {
                "enu_m": pose.easting_northing_height.tolist(),
                "r_world_camera": pose.r_world_camera.tolist(),
                "inliers": int(pose.inliers),
                "hull_fraction": float(pose.hull_fraction),
                "median_px": float(pose.median_px),
            }
            pair_recs.append({
                "rank": idx + 1, "turns": turns, "tile_idx": tile_idx,
                "mnn_count": score[0], "mnn_sum_cos": round(score[1], 3),
                "pairs": int(len(src)), "inliers": int(inliers),
                "match_ms": round(match_ms, 3), "pnp_ms": round(pnp_ms, 3),
                "pose": pose_dict,
            })

        st_full, best_full = _resolve_status(pair_recs)
        rk = "-" if best_full is None else str(best_full["rank"])
        comp_ranks = sorted(r["rank"] for r in pair_recs if r["pose"] is not None)
        print(
            f"{row['frame']}: {st_full} winner_rank={rk} verified_ranks={comp_ranks[:6]} "
            f"ext={extract_ms:.0f}ms rnk={rank_ms:.0f}ms",
            flush=True,
        )
        frame_records.append({
            "frame": row["frame"],
            "timestamp_us": row["timestamp_us"],
            "total_pairs": n_pairs,
            "extract_ms": round(extract_ms, 3),
            "rank_ms": round(rank_ms, 3),
            "pairs": pair_recs,
        })

    base_rows = None
    if args.baseline_visual is not None:
        base_doc = json.loads(args.baseline_visual.read_text(encoding="utf-8"))
        base_rows = {r["frame"]: r for r in base_doc["rows"]}

    unique_ks = []
    for k in args.ks:
        eff = 0 if (k <= 0 or k >= n_pairs) else int(k)
        if eff not in unique_ks:
            unique_ks.append(eff)
    sweep = [evaluate_k_cutoff(frame_records, k, baseline_rows=base_rows) for k in unique_ks]
    for s in sweep:
        print(
            f"K={str(s['k']):>3} fix={s['visual_fix']:2d} amb={s['ambiguous']:2d} "
            f"agree={s['status_agreement']:2d}/{s['frames']} amb->fix={s['ambiguous_to_fix']} "
            f"miss={s['missed_fix']} max_rk={s['winner_rank_max']} "
            f"tot={s['total_s']:.1f}s P50={s['latency_ms_p50']}ms spd={s['speedup_vs_all']}x",
            flush=True,
        )

    write_json(args.out, {
        "schema": "ltc-cascade-ksweep-v1",
        "case": case.name,
        "campaign": case.campaign,
        "reference_tiles": len(refs),
        "total_pairs": n_pairs,
        "min_cos": args.min_cos,
        "cache_hit": cache_hit,
        "sweep": sweep,
        "frames": frame_records,
    })
    print(f"Saved sweep report: {args.out}", flush=True)


if __name__ == "__main__":
    main()
