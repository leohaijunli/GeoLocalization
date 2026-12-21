"""Recover camera poses in a fixed forest search region without navigation labels."""

from argparse import ArgumentParser
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from .ltc_forest_cases import MAP_CRS, ORIGINAL, case_for
from lab.uav_visloc_check import fingerprint, write_json
from trailfix.core.map_store import MapStore
from trailfix.core.matcher import (
    MAX_MEDIAN_PX, MAX_REPROJECT_PX, MIN_HULL_COVERAGE, MIN_INLIER_RATIO, MIN_INLIERS,
    QUERY_MODEL_PX, RACO_ALIKED_MODELS as MODELS, RaCoAlikedLightGlueMatcher as Matcher,
    Se2LoFtrMatcher, TILE_MODEL_PX, extract_reference_tiles, solve_pose as _solve_pose,
    source_pixels, tile_starts as starts,
)
from trailfix.core.types import Features, Pose, Surface


TILE_METERS = 550
STRIDE_METERS = 275
ROTATIONS = (0, 2, 1, 3)  # Explore all four angles; do not take heading from labels.
AMBIG_DISTANCE_M = 25.
AMBIG_SCORE = .72
SEED = 43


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


def visual_row(row, gray, refs, detector, surface, camera, bounds, minimum_inliers=MIN_INLIERS, rotations=ROTATIONS):
    t0 = perf_counter()
    poses = []
    max_pairs = max_inliers = 0
    cv2.setRNGSeed(SEED)
    for turns in rotations:
        if isinstance(detector, Se2LoFtrMatcher):
            for crop, crop_affine in refs:
                src, dst = detector.pairs_dense(gray, crop, crop_affine, QUERY_MODEL_PX, TILE_MODEL_PX, turns)
                max_pairs = max(max_pairs, len(src))
                pose, inliers = solve_pose(src, dst, surface, camera, bounds, minimum_inliers)
                max_inliers = max(max_inliers, inliers)
                if pose is not None:
                    poses.append(pose)
        else:
            query = detector.features(gray, QUERY_MODEL_PX, turns)
            for ref in refs:
                src, dst = detector.pairs(query, ref)
                max_pairs = max(max_pairs, len(src))
                pose, inliers = solve_pose(src, dst, surface, camera, bounds, minimum_inliers)
                max_inliers = max(max_inliers, inliers)
                if pose is not None:
                    poses.append(pose)
    result = {"frame": row["frame"], "timestamp_us": row["timestamp_us"], "cov_forest": row["forest_fraction"],
              "status": "no_match", "max_pairs": max_pairs, "max_pnp_inliers": max_inliers,
              "verified_windows_and_rotations": len(poses),
              "latency_ms": round((perf_counter() - t0) * 1000., 3), "camera_pose": None}
    if not poses:
        return result
    best = max(poses, key=Pose.key)
    if any(p.inliers >= AMBIG_SCORE * best.inliers and
           np.linalg.norm((p.easting_northing_height - best.easting_northing_height)[:2]) > AMBIG_DISTANCE_M
           for p in poses):
        result["status"] = "ambiguous"
        return result
    result["status"] = "visual_fix"
    result["camera_pose"] = {"enu_m": best.easting_northing_height.tolist(), "r_world_camera": best.r_world_camera.tolist(),
                             "inliers": best.inliers, "hull_fraction": best.hull_fraction, "median_px": best.median_px}
    return result


def estimate(data, models, out, threads, minimum_inliers=MIN_INLIERS, *,
             matcher_kind="raco-aliked", se2_model=None, se2_sha256=None, cache_dir=None, rotations=None):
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
    print(f"Matcher={matcher.model_id} windows={len(refs)} rot={chosen_rot} cache_hit={cache_hit}", flush=True)
    rows = []
    for row in frames:
        path = data / f"{row['frame']}.png"
        if fingerprint(path) != row["sha256"]:
            raise ValueError(f"Unexpected camera bytes: {path.name}")
        gray = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
        if gray is None or gray.shape != (camera["height"], camera["width"]):
            raise ValueError(f"Unexpected camera frame dimensions: {path.name}")
        result = visual_row(row, gray, refs, matcher, surface, camera, case.bounds, minimum_inliers, chosen_rot)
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
    args = p.parse_args()
    estimate(args.data, args.models, args.out, args.threads, args.min_inliers,
             matcher_kind=args.matcher, se2_model=args.se2_model, se2_sha256=args.se2_sha256,
             cache_dir=args.cache_dir, rotations=args.rotations)
