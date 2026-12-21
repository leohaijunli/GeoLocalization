"""Apples-to-apples extractor vs matcher latency & accuracy benchmark on frozen LTC cases.

Runs `raco-aliked` (LightGlue), `raco-aliked-mnn` (reuses cached ALIKED tiles, drops LightGlue),
`xfeat-onnx`, `xfeat-torch`, or `sift`, emits `ltc-forest-visual-v1` JSON with exact per-stage
timing breakdown (`extract_ms`, `match_ms`, `pnp_ms`, `latency_ms` P50/P95), and optionally
compares against a baseline visual JSON.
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
    QUERY_MODEL_PX, RaCoAlikedLightGlueMatcher, SiftMatcherBackend, TILE_MODEL_PX, solve_pose,
)
from trailfix.core.types import Pose
from trailfix.core.xfeat import MutualNNAdapter, XFeatMatcher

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


def summarize_timings(rows: list[dict]) -> dict:
    keys = ("extract_ms", "match_ms", "pnp_ms", "latency_ms")
    out: dict[str, float | None] = {
        "total_s": round(sum(float(r.get("latency_ms") or 0.0) for r in rows) / 1000.0, 3)
    }
    for k in keys:
        vals = [float(r[k]) for r in rows if r.get(k) is not None]
        out[f"{k}_p50"] = _pct(vals, 0.50)
        out[f"{k}_p95"] = _pct(vals, 0.95)
    return out


def _rot_deg(r_a: list[list[float]], r_b: list[list[float]]) -> float:
    a = np.asarray(r_a, dtype=float)
    b = np.asarray(r_b, dtype=float)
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


def bench_row(row, gray, refs, matcher, surface, camera, bounds,
              minimum_inliers=MIN_INLIERS, rotations=ROTATIONS,
              query_long_edge=QUERY_MODEL_PX):
    t_total = perf_counter()
    extract_ms = match_ms = pnp_ms = 0.0
    poses = []
    max_pairs = max_inliers = 0
    cv2.setRNGSeed(SEED)
    for turns in rotations:
        t0 = perf_counter()
        query = matcher.features(gray, query_long_edge, turns)
        extract_ms += (perf_counter() - t0) * 1000.0
        for ref in refs:
            t1 = perf_counter()
            src, dst = matcher.pairs(query, ref)
            match_ms += (perf_counter() - t1) * 1000.0
            max_pairs = max(max_pairs, len(src))
            t2 = perf_counter()
            pose, inliers = solve_pose(src, dst, surface, camera, bounds, minimum_inliers)
            pnp_ms += (perf_counter() - t2) * 1000.0
            max_inliers = max(max_inliers, inliers)
            if pose is not None:
                poses.append(pose)

    latency_ms = (perf_counter() - t_total) * 1000.0
    result = {
        "frame": row["frame"],
        "timestamp_us": row["timestamp_us"],
        "cov_forest": row["forest_fraction"],
        "status": "no_match",
        "max_pairs": max_pairs,
        "max_pnp_inliers": max_inliers,
        "verified_windows_and_rotations": len(poses),
        "extract_ms": round(extract_ms, 3),
        "match_ms": round(match_ms, 3),
        "pnp_ms": round(pnp_ms, 3),
        "latency_ms": round(latency_ms, 3),
        "camera_pose": None,
    }
    if not poses:
        return result
    best = max(poses, key=Pose.key)
    if any(
        p.inliers >= AMBIG_SCORE * best.inliers
        and np.linalg.norm((p.easting_northing_height - best.easting_northing_height)[:2]) > AMBIG_DISTANCE_M
        for p in poses
    ):
        result["status"] = "ambiguous"
        return result
    result["status"] = "visual_fix"
    result["camera_pose"] = {
        "enu_m": best.easting_northing_height.tolist(),
        "r_world_camera": best.r_world_camera.tolist(),
        "inliers": best.inliers,
        "hull_fraction": best.hull_fraction,
        "median_px": best.median_px,
    }
    return result


def build_matcher(args):
    if args.matcher in ("raco-aliked", "raco-aliked-mnn") and args.models is None:
        raise ValueError(f"--models is required for --matcher {args.matcher}")
    if args.matcher == "raco-aliked":
        return RaCoAlikedLightGlueMatcher(args.models, args.threads)
    if args.matcher == "raco-aliked-mnn":
        base = RaCoAlikedLightGlueMatcher(args.models, args.threads)
        return MutualNNAdapter(base, min_cos=args.min_cos, max_ratio=args.max_ratio)
    if args.matcher == "xfeat-onnx":
        if args.xfeat_model is None:
            raise ValueError("--xfeat-model is required for --matcher xfeat-onnx")
        return XFeatMatcher(
            backend="onnx", model_path=args.xfeat_model, expected_sha256=args.xfeat_sha256,
            threads=args.threads, provider=args.provider, top_k=args.top_k,
            min_cos=args.min_cos, max_ratio=args.max_ratio,
        )
    if args.matcher == "xfeat-torch":
        return XFeatMatcher(
            backend="torch", threads=args.threads, device=args.device, top_k=args.top_k,
            min_cos=args.min_cos, max_ratio=args.max_ratio,
        )
    return SiftMatcherBackend()


def main() -> None:
    p = ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--matcher", choices=("raco-aliked", "raco-aliked-mnn", "xfeat-onnx", "xfeat-torch", "sift"),
                   default="raco-aliked-mnn")
    p.add_argument("--models", type=Path)
    p.add_argument("--xfeat-model", type=Path)
    p.add_argument("--xfeat-sha256")
    p.add_argument("--cache-dir", type=Path)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--provider", default="CPUExecutionProvider")
    p.add_argument("--device", default="cpu")
    p.add_argument("--top-k", type=int, default=2048)
    p.add_argument("--min-cos", type=float, default=0.80)
    p.add_argument("--max-ratio", type=float, default=0.92)
    p.add_argument("--query-px", type=int, default=QUERY_MODEL_PX)
    p.add_argument("--tile-px", type=int, default=TILE_MODEL_PX)
    p.add_argument("--min-inliers", type=int, default=MIN_INLIERS)
    p.add_argument("--rotations", type=int, nargs="+")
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

    matcher = build_matcher(args)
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
    refs, cache_hit = store.load_or_extract_tiles(
        gray_ortho, affine, matcher, TILE_METERS, STRIDE_METERS, args.tile_px
    )
    report_id = getattr(matcher, "report_id", matcher.model_id)
    print(f"Bench matcher={report_id} tiles={len(refs)} rot={chosen_rot} cache_hit={cache_hit}", flush=True)

    rows = []
    for row in frames:
        path = args.data / f"{row['frame']}.png"
        if fingerprint(path) != row["sha256"]:
            raise ValueError(f"Unexpected camera bytes: {path.name}")
        gray = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
        if gray is None or gray.shape != (camera["height"], camera["width"]):
            raise ValueError(f"Unexpected camera frame dimensions: {path.name}")
        res = bench_row(row, gray, refs, matcher, surface, camera, case.bounds,
                        args.min_inliers, chosen_rot, args.query_px)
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
        "model_sha256": matcher.model_sha256,
        "method": {
            "matcher_id": report_id,
            "reference_cache_hit": cache_hit,
            "reference_windows": len(refs),
            "tile_m": TILE_METERS,
            "max_stride_m": STRIDE_METERS,
            "query_long_edge_px": args.query_px,
            "tile_edge_px": args.tile_px,
            "quarter_turns_ccw": list(chosen_rot),
            "inliers_min": args.min_inliers,
            "inlier_ratio_min": MIN_INLIER_RATIO,
            "hull_min": MIN_HULL_COVERAGE,
            "ransac_reprojection_px": MAX_REPROJECT_PX,
            "median_reprojection_px": MAX_MEDIAN_PX,
            "ambiguous_distance_m": AMBIG_DISTANCE_M,
            "ambiguous_inliers_fraction": AMBIG_SCORE,
            "min_cos": args.min_cos,
            "max_ratio": args.max_ratio,
            "onnxruntime": matcher.runtime,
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
