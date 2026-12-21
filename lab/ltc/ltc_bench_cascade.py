"""Stage 5 benchmark: MNN->LightGlue cascade (ALIKED) and XFeat+LighterGlue.

Directly targets the measured `forest01` CPU bottleneck:
- RaCo-ALIKED + LightGlue: ~27.3 s/frame (extract ~4.5 s + LightGlue ~22.8 s across 24 pairs)
- RaCo-ALIKED + MNN:       ~4.64 s/frame (extract ~4.5 s + MNN ~0.13 s, but 0/14 fixes)
- XFeat-Torch:             extract ~0.58 s (8x faster than ALIKED), raw MNN 0/14 fixes

Two modes in one standalone script (zero changes to existing files):
1) `aliked-cascade`: reuses cached ALIKED tiles, ranks all `(rot, tile)` pairs in ~0.13 s via
   loose MNN cosine similarity (+ top-10 row-max cosine tie-breaker), then runs REAL LightGlue
   only on the Top-K pairs (`--top-k-pairs 6`, or `24` to probe exact winner MNN ranks!).
2) `xfeat-lighterglue`: uses `verlab/accelerated_features` (`torch.hub`) XFeat extractor (~0.58 s)
   paired with XFeat's learned `match_lighterglue` Transformer matcher (`--top-k 512` or `1024`).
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
    MAX_MEDIAN_PX, MAX_REPROJECT_PX, MIN_HULL_COVERAGE, MIN_INLIERS, MIN_INLIER_RATIO,
    QUERY_MODEL_PX, RaCoAlikedLightGlueMatcher, TILE_MODEL_PX, solve_pose,
    source_pixels, tile_starts,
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
    """Cheap descriptor-similarity score `(mutual_count, sum_cos, mean_top_m_cos)` for tile ranking."""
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
    """Score and rank all `(turns, tile_idx)` pairs descending by loose MNN evidence."""
    scored = []
    for turns in rotations:
        qd = queries[turns].desc
        for tile_idx, ref in enumerate(refs):
            cnt, scos, mtop = mnn_pair_score(qd, ref.desc, min_cos=min_cos)
            scored.append(((cnt, scos, mtop), turns, tile_idx))
    scored.sort(key=lambda item: item[0], reverse=True)
    return scored


def summarize_timings(rows: list[dict]) -> dict:
    keys = ("extract_ms", "rank_ms", "match_ms", "pnp_ms", "latency_ms")
    out: dict[str, float | None] = {
        "total_s": round(sum(float(r.get("latency_ms") or 0.0) for r in rows) / 1000.0, 3)
    }
    for k in keys:
        vals = [float(r[k]) for r in rows if r.get(k) is not None]
        out[f"{k}_p50"] = _pct(vals, 0.50)
        out[f"{k}_p95"] = _pct(vals, 0.95)
    return out


def _rot_deg(r_a, r_b) -> float:
    a, b = np.asarray(r_a, dtype=float), np.asarray(r_b, dtype=float)
    tr = float(np.clip((np.trace(a.T @ b) - 1.0) * 0.5, -1.0, 1.0))
    return math.degrees(math.acos(tr))


def compare_visuals(base: dict, cand: dict) -> dict:
    b_map = {r["frame"]: r for r in base["rows"]}
    c_map = {r["frame"]: r for r in cand["rows"]}
    frames = [r["frame"] for r in base["rows"] if r["frame"] in c_map]
    status_same = sum(1 for f in frames if b_map[f]["status"] == c_map[f]["status"])
    pos_errs, rot_errs = [], []
    both_fix = 0
    for f in frames:
        bp, cp = b_map[f].get("camera_pose"), c_map[f].get("camera_pose")
        if bp and cp:
            both_fix += 1
            pos_errs.append(float(np.linalg.norm(
                np.asarray(bp["enu_m"][:2]) - np.asarray(cp["enu_m"][:2]))))
            rot_errs.append(_rot_deg(bp["r_world_camera"], cp["r_world_camera"]))
    b_tot = sum(float(b_map[f].get("latency_ms") or 0.0) for f in frames)
    c_tot = sum(float(c_map[f].get("latency_ms") or 0.0) for f in frames)
    return {
        "frames": len(frames),
        "status_agreement": status_same,
        "both_visual_fix": both_fix,
        "baseline_fix_count": sum(1 for f in frames if b_map[f]["status"] == "visual_fix"),
        "candidate_fix_count": sum(1 for f in frames if c_map[f]["status"] == "visual_fix"),
        "pose_diff_m_median": _pct(pos_errs, 0.50),
        "pose_diff_m_max": round(max(pos_errs), 3) if pos_errs else None,
        "rot_diff_deg_max": round(max(rot_errs), 3) if rot_errs else None,
        "speedup_total": round(b_tot / c_tot, 2) if c_tot > 0 else None,
    }


def _finalize_row(row, poses, max_pairs, max_inliers, *, extract_ms, rank_ms, match_ms,
                  pnp_ms, latency_ms, pairs_eval, best_rank=None, winner_info=None):
    result = {
        "frame": row["frame"],
        "timestamp_us": row["timestamp_us"],
        "cov_forest": row["forest_fraction"],
        "status": "no_match",
        "max_pairs": max_pairs,
        "max_pnp_inliers": max_inliers,
        "verified_windows_and_rotations": len(poses),
        "pairs_evaluated": pairs_eval,
        "extract_ms": round(extract_ms, 3),
        "rank_ms": round(rank_ms, 3),
        "match_ms": round(match_ms, 3),
        "pnp_ms": round(pnp_ms, 3),
        "latency_ms": round(latency_ms, 3),
        "camera_pose": None,
    }
    if best_rank is not None:
        result["winner_mnn_rank"] = best_rank
    if winner_info is not None:
        result["winner_pair"] = winner_info
    if not poses:
        return result
    best_pose = max((p for p, _ in poses), key=Pose.key)
    best_meta = next(m for p, m in poses if p is best_pose)
    if "rank" in best_meta:
        result["winner_mnn_rank"] = best_meta["rank"]
    result["winner_pair"] = {k: v for k, v in best_meta.items() if k != "rank"}
    if any(
        p.inliers >= AMBIG_SCORE * best_pose.inliers
        and np.linalg.norm((p.easting_northing_height - best_pose.easting_northing_height)[:2]) > AMBIG_DISTANCE_M
        for p, _ in poses
    ):
        result["status"] = "ambiguous"
        return result
    result["status"] = "visual_fix"
    result["camera_pose"] = {
        "enu_m": best_pose.easting_northing_height.tolist(),
        "r_world_camera": best_pose.r_world_camera.tolist(),
        "inliers": best_pose.inliers,
        "hull_fraction": best_pose.hull_fraction,
        "median_px": best_pose.median_px,
    }
    return result


def run_aliked_cascade(row, gray, refs, matcher, surface, camera, bounds, *,
                       minimum_inliers, rotations, top_k_pairs, min_cos):
    t_all = perf_counter()
    cv2.setRNGSeed(SEED)
    t0 = perf_counter()
    queries = {turns: matcher.features(gray, QUERY_MODEL_PX, turns) for turns in rotations}
    extract_ms = (perf_counter() - t0) * 1000.0

    t1 = perf_counter()
    ranked = rank_pairs_mnn(queries, refs, rotations, min_cos=min_cos)
    rank_ms = (perf_counter() - t1) * 1000.0

    limit = len(ranked) if top_k_pairs <= 0 else min(len(ranked), int(top_k_pairs))
    match_ms = pnp_ms = 0.0
    max_pairs = max_inliers = 0
    poses = []
    for rank_idx in range(limit):
        score, turns, tile_idx = ranked[rank_idx]
        tm = perf_counter()
        src, dst = matcher.pairs(queries[turns], refs[tile_idx])
        match_ms += (perf_counter() - tm) * 1000.0
        max_pairs = max(max_pairs, len(src))
        tp = perf_counter()
        pose, inliers = solve_pose(src, dst, surface, camera, bounds, minimum_inliers)
        pnp_ms += (perf_counter() - tp) * 1000.0
        max_inliers = max(max_inliers, inliers)
        if pose is not None:
            poses.append((pose, {
                "rank": rank_idx + 1, "turns": turns, "tile_idx": tile_idx,
                "mnn_count": score[0], "mnn_sum_cos": round(score[1], 3),
                "mnn_top10_cos": round(score[2], 3),
            }))

    return _finalize_row(
        row, poses, max_pairs, max_inliers,
        extract_ms=extract_ms, rank_ms=rank_ms, match_ms=match_ms,
        pnp_ms=pnp_ms, latency_ms=(perf_counter() - t_all) * 1000.0,
        pairs_eval=limit,
    )


def _prep_xfeat_rgb(gray: np.ndarray, long_edge: int, turns: int = 0):
    rot = gray if turns == 0 else np.ascontiguousarray(np.rot90(gray, turns))
    h, w = rot.shape[:2]
    scale = min(1.0, long_edge / max(h, w)) if long_edge else 1.0
    gw = max(32, round(w * scale / 32) * 32)
    gh = max(32, round(h * scale / 32) * 32)
    img = cv2.resize(rot, (gw, gh), interpolation=cv2.INTER_AREA) if (gw, gh) != (w, h) else rot
    f = img.astype(np.float32) / 255.0
    rgb = np.broadcast_to(f[None, None], (1, 3, gh, gw)).copy()
    return rgb, (gw, gh), (h, w)


def _extract_xfeat_tiles(xfeat, torch, gray_ortho, affine, top_k: int, device: str):
    h, w = gray_ortho.shape[:2]
    side, stride = round(TILE_METERS / affine.a), round(STRIDE_METERS / affine.a)
    tiles = []
    with torch.inference_mode():
        for v in tile_starts(h, side, stride):
            for u in tile_starts(w, side, stride):
                crop = gray_ortho[v:v + side, u:u + side]
                rgb, (gw, gh), crop_hw = _prep_xfeat_rgb(crop, TILE_MODEL_PX, 0)
                t = torch.from_numpy(rgb).to(device)
                d = xfeat.detectAndCompute(t, top_k=top_k)[0]
                d["image_size"] = (gw, gh)
                tiles.append({"feat": d, "wh": (gw, gh), "crop_hw": crop_hw, "u": u, "v": v})
    return tiles


def _to_np(x) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=np.float32)


def run_xfeat_lighterglue(row, gray, tiles, xfeat, torch, affine, surface, camera, bounds, *,
                          minimum_inliers, rotations, top_k: int, min_conf: float, device: str):
    t_all = perf_counter()
    cv2.setRNGSeed(SEED)
    extract_ms = match_ms = pnp_ms = 0.0
    max_pairs = max_inliers = pairs_eval = 0
    poses = []
    with torch.inference_mode():
        for turns in rotations:
            t0 = perf_counter()
            rgb, (gw, gh), _ = _prep_xfeat_rgb(gray, QUERY_MODEL_PX, turns)
            t = torch.from_numpy(rgb).to(device)
            qd = xfeat.detectAndCompute(t, top_k=top_k)[0]
            qd["image_size"] = (gw, gh)
            extract_ms += (perf_counter() - t0) * 1000.0
            for tile_idx, ref in enumerate(tiles):
                tm = perf_counter()
                out = xfeat.match_lighterglue(qd, ref["feat"], min_conf=min_conf)
                mk0 = _to_np(out[0]).reshape(-1, 2)
                mk1 = _to_np(out[1]).reshape(-1, 2)
                match_ms += (perf_counter() - tm) * 1000.0
                pairs_eval += 1
                max_pairs = max(max_pairs, len(mk0))
                if len(mk0) < minimum_inliers:
                    continue
                src = source_pixels(mk0, gray.shape[:2], np.array([gw, gh], np.float32), turns)
                r_px = source_pixels(mk1, ref["crop_hw"], np.array(ref["wh"], np.float32), 0)
                ex, ny = affine * (r_px[:, 0] + ref["u"] + 0.5, r_px[:, 1] + ref["v"] + 0.5)
                dst = np.column_stack((ex, ny))
                tp = perf_counter()
                pose, inliers = solve_pose(src, dst, surface, camera, bounds, minimum_inliers)
                pnp_ms += (perf_counter() - tp) * 1000.0
                max_inliers = max(max_inliers, inliers)
                if pose is not None:
                    poses.append((pose, {"turns": turns, "tile_idx": tile_idx}))

    return _finalize_row(
        row, poses, max_pairs, max_inliers,
        extract_ms=extract_ms, rank_ms=0.0, match_ms=match_ms,
        pnp_ms=pnp_ms, latency_ms=(perf_counter() - t_all) * 1000.0,
        pairs_eval=pairs_eval,
    )


def main() -> None:
    p = ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("aliked-cascade", "xfeat-lighterglue"), required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--models", type=Path, help="Required for aliked-cascade")
    p.add_argument("--cache-dir", type=Path)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--device", default="cpu")
    p.add_argument("--rotations", type=int, nargs="+")
    p.add_argument("--top-k-pairs", type=int, default=6,
                   help="aliked-cascade: run LightGlue on top K ranked pairs (0 = all pairs to probe winner ranks)")
    p.add_argument("--min-cos", type=float, default=0.70, help="aliked-cascade MNN ranking min cosine")
    p.add_argument("--top-k", type=int, default=512, help="xfeat-lighterglue keypoint budget per image")
    p.add_argument("--min-conf", type=float, default=0.1, help="xfeat-lighterglue match confidence")
    p.add_argument("--min-inliers", type=int, default=MIN_INLIERS)
    p.add_argument("--baseline-visual", type=Path)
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
    camera = json.loads((args.data / "camera.json").read_bytes())
    chosen_rot = ROTATIONS if args.rotations is None else tuple(args.rotations)

    store = MapStore(
        args.data / "ortho.tif", args.data / "dsm.tif",
        expected_crs=MAP_CRS, expected_bounds=case.bounds,
        expected_ortho_sha256=map_info["ortho"]["sha256"],
        expected_dsm_sha256=map_info["dsm"]["sha256"],
        cache_dir=args.cache_dir,
    )
    gray_ortho, affine = store.load_ortho()
    surface = store.load_surface()

    if args.mode == "aliked-cascade":
        if args.models is None:
            raise ValueError("--models is required for --mode aliked-cascade")
        matcher = RaCoAlikedLightGlueMatcher(args.models, args.threads)
        refs, cache_hit = store.load_or_extract_tiles(
            gray_ortho, affine, matcher, TILE_METERS, STRIDE_METERS, TILE_MODEL_PX
        )
        matcher_id = f"{matcher.model_id}-cascade-k{args.top_k_pairs}"
        model_sha = matcher.model_sha256
        runtime = matcher.runtime
        print(f"Cascade mode={matcher_id} tiles={len(refs)} rot={chosen_rot} cache_hit={cache_hit}", flush=True)
        rows = []
        for row in frames:
            path = args.data / f"{row['frame']}.png"
            if fingerprint(path) != row["sha256"]:
                raise ValueError(f"Unexpected camera bytes: {path.name}")
            gray = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
            res = run_aliked_cascade(
                row, gray, refs, matcher, surface, camera, case.bounds,
                minimum_inliers=args.min_inliers, rotations=chosen_rot,
                top_k_pairs=args.top_k_pairs, min_cos=args.min_cos,
            )
            rows.append(res)
            rk = res.get("winner_mnn_rank", "-")
            print(
                f"{res['frame']}: {res['status']} rank={rk} pairs={res['max_pairs']} inl={res['max_pnp_inliers']} "
                f"ext={res['extract_ms']:.0f}ms rnk={res['rank_ms']:.0f}ms mat={res['match_ms']:.0f}ms "
                f"pnp={res['pnp_ms']:.0f}ms tot={res['latency_ms']:.0f}ms",
                flush=True,
            )
    else:
        import torch

        torch.set_num_threads(max(1, int(args.threads)))
        xfeat = torch.hub.load("verlab/accelerated_features", "XFeat", pretrained=True, trust_repo=True)
        xfeat = xfeat.to(args.device).eval()
        t_ref = perf_counter()
        tiles = _extract_xfeat_tiles(xfeat, torch, gray_ortho, affine, args.top_k, args.device)
        ref_ms = (perf_counter() - t_ref) * 1000.0
        cache_hit = False
        matcher_id = f"xfeat-lighterglue-k{args.top_k}"
        model_sha = {"xfeat-lighterglue-hub": f"verlab-accelerated_features-{args.device}"}
        runtime = f"torch-{torch.__version__}:{args.device}"
        print(f"XFeat+LighterGlue tiles={len(tiles)} ref_extract={ref_ms:.0f}ms rot={chosen_rot}", flush=True)
        rows = []
        for row in frames:
            path = args.data / f"{row['frame']}.png"
            if fingerprint(path) != row["sha256"]:
                raise ValueError(f"Unexpected camera bytes: {path.name}")
            gray = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
            res = run_xfeat_lighterglue(
                row, gray, tiles, xfeat, torch, affine, surface, camera, case.bounds,
                minimum_inliers=args.min_inliers, rotations=chosen_rot,
                top_k=args.top_k, min_conf=args.min_conf, device=args.device,
            )
            rows.append(res)
            print(
                f"{res['frame']}: {res['status']} pairs={res['max_pairs']} inl={res['max_pnp_inliers']} "
                f"ext={res['extract_ms']:.0f}ms mat={res['match_ms']:.0f}ms pnp={res['pnp_ms']:.0f}ms "
                f"tot={res['latency_ms']:.0f}ms",
                flush=True,
            )

    summary = summarize_timings(rows)
    payload = {
        "schema": "ltc-forest-visual-v1",
        "campaign": case.campaign,
        "horizontal_crs": MAP_CRS,
        "case": case.name,
        "inputs_sha256": fingerprint(args.data / "inputs.json"),
        "map_sha256": fingerprint(args.data / "map.json"),
        "code_sha256": fingerprint(Path(__file__)),
        "model_sha256": model_sha,
        "method": {
            "matcher_id": matcher_id,
            "reference_cache_hit": cache_hit,
            "reference_windows": len(refs) if args.mode == "aliked-cascade" else len(tiles),
            "tile_m": TILE_METERS,
            "max_stride_m": STRIDE_METERS,
            "query_long_edge_px": QUERY_MODEL_PX,
            "tile_edge_px": TILE_MODEL_PX,
            "quarter_turns_ccw": list(chosen_rot),
            "inliers_min": args.min_inliers,
            "inlier_ratio_min": MIN_INLIER_RATIO,
            "hull_min": MIN_HULL_COVERAGE,
            "ransac_reprojection_px": MAX_REPROJECT_PX,
            "median_reprojection_px": MAX_MEDIAN_PX,
            "ambiguous_distance_m": AMBIG_DISTANCE_M,
            "ambiguous_inliers_fraction": AMBIG_SCORE,
            "onnxruntime": runtime,
            "opencv": cv2.__version__,
        },
        "timing_summary": summary,
        "rows": rows,
    }
    if args.baseline_visual is not None:
        base = json.loads(args.baseline_visual.read_text(encoding="utf-8"))
        payload["baseline_comparison"] = compare_visuals(base, payload)
        print("Comparison:", json.dumps(payload["baseline_comparison"]), flush=True)
    print("Timing:", json.dumps(summary), flush=True)
    write_json(args.out, payload)


if __name__ == "__main__":
    main()
