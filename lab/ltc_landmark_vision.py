"""Independent semantic/line landmark experiment for the LTC water segment.

Plan A uses the frozen matcher, tiles and PnP solver, but lets the landmark
gate vet candidates that lack full image coverage. The frozen baseline is
unchanged. No RTK, per-frame reference position or learned segmentation is
used to generate the separate experimental estimates.

The mask is a fixed heuristic: a 9-pixel local standard deviation
below six grey levels is water-like, components smaller than 200 map pixels are
dropped. A candidate passes the landmark gate when at least 80 % of the sampled
pixels agree with the map mask and the median projected query shoreline lies
within 15 m of a map shoreline.
"""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np
from rasterio import Affine

from lab import ltc_forest_vision as vision
from lab.ltc_forest_cases import MAP_CRS, WATER, case_for
from lab.ltc_forest_score import BRANCHES, compare, immutable_json, parse_reference, timeline
from lab.uav_visloc_check import fingerprint, write_json


TEXTURE_WINDOW = 9
WATER_TEXTURE_MAX = 6.0
MAP_MIN_COMPONENT_PX = 200
QUERY_MIN_COMPONENT_PX = 2000
MAP_DECIMATION = 2
GRID_STEP_PX = 12
SHORELINE_SAMPLES = 4000
AGREEMENT_MIN = .80
SHORE_MEDIAN_MAX_M = 15.0
MAP_SUPPORT_MIN = .80
MIN_INLIERS = vision.MIN_INLIERS
MIN_INLIER_RATIO = vision.MIN_INLIER_RATIO
MAX_MEDIAN_PX = vision.MAX_MEDIAN_PX
SEED = vision.SEED


def texture(gray, window=TEXTURE_WINDOW):
    gray = gray.astype(np.float32)
    mean = cv2.blur(gray, (window, window))
    mean_square = cv2.blur(gray * gray, (window, window))
    return np.sqrt(np.maximum(mean_square - mean * mean, 0))


def water_mask(gray, minimum_area, window=TEXTURE_WINDOW, threshold=WATER_TEXTURE_MAX):
    mask = (texture(gray, window) < threshold).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros(count, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= minimum_area
    return keep[labels].astype(np.uint8)


def map_features(ortho, affine, decimation=MAP_DECIMATION):
    """Water mask and distance to shoreline on a pixel-edge affine grid."""
    height, width = ortho.shape
    small = cv2.resize(ortho, (width // decimation, height // decimation), interpolation=cv2.INTER_AREA)
    mask = water_mask(small, MAP_MIN_COMPONENT_PX)
    eroded = cv2.erode(mask, np.ones((3, 3), np.uint8))
    shoreline = (mask - eroded).astype(np.uint8)
    distance = cv2.distanceTransform(1 - shoreline, cv2.DIST_L2, 5) if shoreline.any() else None
    grid = affine @ Affine.scale(width / small.shape[1], height / small.shape[0])
    return {"water": mask, "distance": distance, "affine": grid, "gsd_m": abs(grid.a)}


def sample(feature, x, y):
    col, row = (~feature["affine"]) @ (x, y)
    height, width = feature["water"].shape
    inside = (row >= 0) & (row < height) & (col >= 0) & (col < width)
    return inside, row[inside].astype(int), col[inside].astype(int)


def backproject(u, v, r_world_camera, centre, camera, surface, start_height):
    """Approximate ray/DSM intersections with five height updates."""
    k = np.asarray(camera["K"], dtype=float)
    dist = np.asarray(camera["dist"], dtype=float)
    points = np.stack([u, v], axis=-1).reshape(-1, 1, 2).astype(np.float64)
    normalized = cv2.undistortPoints(points, k, dist).reshape(-1, 2)
    directions = np.column_stack([normalized, np.ones(len(normalized))]) @ np.asarray(r_world_camera).T
    valid = (directions[:, 2] < -1e-8) & (start_height < centre[2])
    z = np.full(len(u), start_height, dtype=float)
    xyz = np.full((len(u), 3), np.nan)
    for _ in range(5):
        idx = np.flatnonzero(valid)
        if not len(idx):
            break
        scale = (z[idx] - centre[2]) / directions[idx, 2]
        points = centre + scale[:, None] * directions[idx]
        height, good = surface.heights(points[:, :2])
        valid[idx[~good]] = False
        valid[idx[good]] = np.isfinite(height) & (height < centre[2])
        z[idx[good]] = height
    scale = (z[valid] - centre[2]) / directions[valid, 2]
    xyz[valid] = centre + scale[:, None] * directions[valid]
    return xyz


def query_mask(gray):
    return water_mask(gray, QUERY_MIN_COMPONENT_PX)


def landmark_score(pose, qwater, features, camera, surface, start_height):
    height, width = qwater.shape
    r_world_camera = pose.r_world_camera
    centre = pose.easting_northing_height
    vs, us = np.mgrid[GRID_STEP_PX // 2:height:GRID_STEP_PX, GRID_STEP_PX // 2:width:GRID_STEP_PX]
    u, v = us.ravel().astype(float), vs.ravel().astype(float)
    xyz = backproject(u, v, r_world_camera, centre, camera, surface, start_height)
    inside, row, col = sample(features, xyz[:, 0], xyz[:, 1])
    map_water = features["water"][row, col].astype(bool)
    image_water = qwater[v[inside].astype(int), u[inside].astype(int)].astype(bool)
    agree = float((map_water == image_water).mean()) if len(map_water) else 0.0
    union = np.count_nonzero(map_water | image_water)
    iou = float(np.count_nonzero(map_water & image_water) / union) if union else 0.0

    land = (qwater == 0).astype(np.uint8)
    near_land = cv2.dilate(land, np.ones((3, 3), np.uint8))
    ys, xs = np.nonzero(qwater.astype(bool) & near_land.astype(bool))
    if len(ys) > SHORELINE_SAMPLES:
        take = np.linspace(0, len(ys) - 1, SHORELINE_SAMPLES).round().astype(int)
        ys, xs = ys[take], xs[take]
    shore_median, shore_within, shore_support = None, 0.0, 0.0
    if len(ys) and features["distance"] is not None:
        shore_xyz = backproject(xs, ys, r_world_camera, centre, camera, surface, start_height)
        shore_inside, shore_row, shore_col = sample(features, shore_xyz[:, 0], shore_xyz[:, 1])
        shore_support = float(shore_inside.mean())
        metres = features["distance"][shore_row, shore_col] * features["gsd_m"]
        if len(metres):
            shore_median = float(np.median(metres))
            shore_within = float((metres <= SHORE_MEDIAN_MAX_M).mean())
    return {"agreement": agree, "iou": iou, "shore_median_m": shore_median,
            "shore_within_15m": shore_within, "samples": int(len(map_water)),
            "map_support": float(inside.mean()), "shore_support": shore_support,
            "map_water_fraction": float(map_water.mean()) if len(map_water) else 0.0,
            "query_water_fraction": float(image_water.mean()) if len(image_water) else 0.0}


def landmark_ok(score):
    return (min(score["map_support"], score["shore_support"]) >= MAP_SUPPORT_MIN
            and score["agreement"] >= AGREEMENT_MIN and score["shore_median_m"] is not None
            and score["shore_median_m"] <= SHORE_MEDIAN_MAX_M)


def solve_candidate(source, xy, surface, camera, bounds, counts=None):
    """PnP with the frozen quality checks but without the hull/centre gate."""
    z, good = surface.heights(xy)
    image = np.ascontiguousarray(source[good], dtype=np.float64)
    n = len(image)
    if n < MIN_INLIERS:
        if counts is not None:
            counts["too_few_matched"] += 1
        return None
    origin = np.array([*bounds[:2], 0.])
    xyz = np.column_stack((xy[good], z)) - origin
    k, dist = np.asarray(camera["K"]), np.asarray(camera["dist"])
    ok, rv, tv, indices = cv2.solvePnPRansac(
        xyz, image, k, dist, iterationsCount=2500, reprojectionError=vision.MAX_REPROJECT_PX,
        confidence=.999, flags=cv2.SOLVEPNP_AP3P)
    if not ok or indices is None:
        if counts is not None:
            counts["ransac"] += 1
        return None
    if len(indices) < MIN_INLIERS or len(indices) / n < MIN_INLIER_RATIO:
        if counts is not None:
            counts["ransac_inlier_ratio"] += 1
        return None
    keep = indices.ravel()
    rv, tv = cv2.solvePnPRefineLM(xyz[keep], image[keep], k, dist, rv, tv)
    projection, _ = cv2.projectPoints(xyz, rv, tv, k, dist)
    residual = np.linalg.norm(projection.reshape((-1, 2)) - image, axis=1)
    keep = np.flatnonzero(residual <= vision.MAX_REPROJECT_PX)
    count = len(keep)
    if count < MIN_INLIERS or count / n < MIN_INLIER_RATIO:
        if counts is not None:
            counts["refined_inlier_ratio"] += 1
        return None
    if np.median(residual[keep]) > MAX_MEDIAN_PX:
        if counts is not None:
            counts["median_reprojection"] += 1
        return None
    size = np.array([camera["width"], camera["height"]])
    hull = cv2.convexHull(np.float32(image[keep]))
    fraction = float(cv2.contourArea(hull) / np.prod(size))
    cells = np.clip(np.floor(image[keep] * (3 / size)), 0, 2)
    centre = k[:2, 2].tolist()
    inside = bool(cv2.pointPolygonTest(hull, centre, False) >= 0)
    rcw = cv2.Rodrigues(rv)[0]
    r = rcw.T
    p = origin - r @ tv.ravel()
    depth = (xyz[keep] @ rcw[2]) + tv.ravel()[2]
    valid = (np.isfinite(p).all() and r[2, 2] <= -.60 and (depth > 0).all()
             and 65 < p[2] - np.median(z[keep]) < 850
             and bounds[0] <= p[0] <= bounds[2] and bounds[1] <= p[1] <= bounds[3])
    if not valid:
        if counts is not None:
            counts["pose_sanity"] += 1
        return None
    geometry_ok = fraction >= vision.MIN_HULL_COVERAGE and len(np.unique(cells, axis=0)) >= 4 and inside
    if not geometry_ok and counts is not None:
        counts["relaxed_geometry"] += 1
    return {"pose": vision.Pose(p, r, count, fraction, float(np.median(residual[keep]))),
            "inliers": count, "hull_fraction": fraction, "median_px": float(np.median(residual[keep])),
            "centre_inside": inside, "cells": int(len(np.unique(cells, axis=0))),
            "geometry_ok": bool(geometry_ok)}


def frame_candidates(gray, refs, matcher, surface, camera, bounds, features, start_height):
    cv2.setRNGSeed(SEED)
    qwater = query_mask(gray)
    seen = {}
    counts = Counter()
    for turns in vision.ROTATIONS:
        query = matcher.features(gray, vision.QUERY_MODEL_PX, turns)
        for index, ref in enumerate(refs):
            src, dst = matcher.pairs(query, ref)
            counts["pairs_considered"] += 1
            candidate = solve_candidate(src, dst, surface, camera, bounds, counts)
            if candidate is None:
                continue
            pose = candidate["pose"]
            key = (pose.inliers, round(pose.easting_northing_height[0], 3), round(pose.easting_northing_height[1], 3))
            if key in seen:
                continue
            candidate["landmark"] = landmark_score(pose, qwater, features, camera, surface, start_height)
            candidate.update(turns=turns, window=index, fusion_eligible=landmark_ok(candidate["landmark"]))
            seen[key] = candidate
    def rank(candidate):
        score = candidate["landmark"]
        shore = score["shore_median_m"]
        return (candidate["fusion_eligible"], candidate["geometry_ok"], score["agreement"],
                -shore if shore is not None else -np.inf, candidate["pose"].key())

    ranked = sorted(seen.values(), key=rank, reverse=True)
    return qwater, ranked, counts


def clean_pose(pose):
    return {"enu_m": pose.easting_northing_height.tolist(),
            "r_world_camera": pose.r_world_camera.tolist(),
            "inliers": pose.inliers, "hull_fraction": pose.hull_fraction, "median_px": pose.median_px}


def select(ranked):
    """Verification first, then a landmark-gated recovery of a rejected pose."""
    if ranked and ranked[0]["fusion_eligible"]:
        chosen = ranked[0]
        recovered = not chosen["geometry_ok"]
        return chosen, "landmark_recovery" if recovered else "visual_fix", recovered
    return None, "no_match", False


def estimate(data, models, visual, out, threads):
    if out.exists():
        raise FileExistsError(out)
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    obs = json.loads(visual.read_bytes())
    manifest = json.loads((data / "inputs.json").read_bytes())
    case = case_for(manifest)
    if case.terrain != WATER:
        raise ValueError("Plan A is for water segments only")
    if (obs["schema"], obs["horizontal_crs"]) != ("ltc-forest-visual-v1", MAP_CRS) or case_for(obs) != case:
        raise ValueError("Expected the frozen visual baseline for this case")
    if (fingerprint(data / "inputs.json"), fingerprint(data / "map.json")) != (obs["inputs_sha256"], obs["map_sha256"]):
        raise ValueError("Visual provenance differs from the local inputs")
    if obs["method"]["inliers_min"] != MIN_INLIERS:
        raise ValueError("Expected the 20-inlier baseline")
    map_info = json.loads((data / "map.json").read_bytes())
    if map_info["horizontal_crs"] != MAP_CRS or tuple(map_info["bounds_m"]) != case.bounds:
        raise ValueError("Map does not match the case registry")
    inputs = manifest["camera"]["frames"]
    case.validate_timeline(obs["rows"])
    if timeline(inputs) != timeline(obs["rows"]):
        raise ValueError("Camera timeline differs from the frozen visual baseline")
    camera_path = data / "camera.json"
    if fingerprint(camera_path) != manifest["calibrations"][camera_path.name]["sha256"]:
        raise ValueError("Mismatched camera calibration")
    camera = json.loads(camera_path.read_bytes())
    gray, affine, surface = vision.load_grid(data, map_info, case.bounds)
    features = map_features(gray, affine)
    start_height = float(np.median(surface.z[surface.valid]))
    matcher = vision.Matcher(models, threads)
    refs = vision.reference_grid(gray, affine, matcher)
    rows = []
    for row, metadata in zip(obs["rows"], inputs, strict=True):
        path = data / f"{row['frame']}.png"
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != metadata["sha256"]:
            raise ValueError(f"Mismatched camera bytes: {path.name}")
        image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
        if image is None or image.shape != (camera["height"], camera["width"]):
            raise ValueError(f"Unexpected camera frame: {path.name}")
        qwater, ranked, counts = frame_candidates(image, refs, matcher, surface, camera, case.bounds,
                                                  features, start_height)
        chosen, status, recovered = select(ranked)
        result = {"frame": row["frame"], "timestamp_us": row["timestamp_us"], "cov_forest": row["cov_forest"],
                  "status": status, "source_status": row["status"], "recovered": recovered,
                  "query_water_fraction": float(qwater.mean()),
                  "gate_counts": dict(sorted(counts.items())),
                  "candidates": [{**{key: c[key] for key in ("geometry_ok", "centre_inside", "cells", "window",
                                                           "turns", "fusion_eligible", "landmark")},
                                  "pose": clean_pose(c["pose"])} for c in ranked],
                  "camera_pose": None if chosen is None else clean_pose(chosen["pose"]),
                  "landmark": None if chosen is None else chosen["landmark"]}
        rows.append(result)
        print(f"{row['frame']}: {status} candidates={len(ranked)} "
              f"verified={len([c for c in ranked if c['geometry_ok']])} "
              f"landmark={None if chosen is None else round(chosen['landmark']['agreement'], 3)}", flush=True)
    write_json(out, {
        "schema": "ltc-landmark-visual-v1", "case": case.name, "campaign": case.campaign,
        "horizontal_crs": MAP_CRS, "source_visual": {"file": visual.name, "sha256": fingerprint(visual)},
        "inputs_sha256": fingerprint(data / "inputs.json"), "map_sha256": fingerprint(data / "map.json"),
        "code_sha256": fingerprint(Path(__file__)), "model_sha256": matcher.model_sha256,
        "method": {"texture_window": TEXTURE_WINDOW, "water_texture_max": WATER_TEXTURE_MAX,
                   "map_min_component_px": MAP_MIN_COMPONENT_PX,
                   "query_min_component_px": QUERY_MIN_COMPONENT_PX, "map_decimation": MAP_DECIMATION,
                   "grid_step_px": GRID_STEP_PX, "agreement_min": AGREEMENT_MIN,
                   "map_and_shore_support_min": MAP_SUPPORT_MIN, "shore_samples_max": SHORELINE_SAMPLES,
                   "shore_median_max_m": SHORE_MEDIAN_MAX_M, "inliers_min": MIN_INLIERS,
                   "inlier_ratio_min": MIN_INLIER_RATIO, "median_reprojection_px": MAX_MEDIAN_PX,
                   "onnx_threads": threads, "onnxruntime": matcher.runtime, "opencv": cv2.__version__,
                   "frozen_method": obs["method"]},
        "rows": rows,
    })
    print(f"Landmark visual: {out} sha256 {fingerprint(out)}", flush=True)


def score(visual, trajectories, expected_sha256, out, reference_cache, reference_sha256):
    if out.exists():
        raise FileExistsError(out)
    result = immutable_json(trajectories, expected_sha256)
    if (result["schema"], result["horizontal_crs"]) != ("ltc-robust-trajectories-v1", MAP_CRS):
        raise ValueError("Not a frozen robust trajectory file")
    obs = immutable_json(visual, result["frozen_visual"]["sha256"])
    case = case_for(result)
    if (obs["schema"] not in ("ltc-landmark-visual-v1", "ltc-forest-visual-v1")
            or obs["horizontal_crs"] != MAP_CRS or case_for(obs) != case):
        raise ValueError("Not the corresponding visual observations")
    case.validate_timeline(obs["rows"])
    if any(timeline(result[branch]) != timeline(obs["rows"]) for branch in BRANCHES):
        raise ValueError("Trajectory timeline differs from visual observations")
    stamps = np.array([r["timestamp_us"] for r in obs["rows"]], dtype=np.int64)
    reference = reference_cache.read_text(encoding="ascii")
    digest = sha256(reference.encode("ascii")).hexdigest()  # read_text normalized newlines
    if digest != reference_sha256.lower():
        raise ValueError("Reference does not match the frozen baseline slice")
    coordinates, quality = parse_reference(reference, stamps)
    reports = {branch: compare(result[branch], coordinates) for branch in BRANCHES}
    write_json(out, {
        "schema": "ltc-robust-scores-v1", "case": case.name, "campaign": case.campaign, "horizontal_crs": MAP_CRS,
        "horizontal_target": "body position, compared to the publisher's RTK-GNSS/INS reference",
        "frozen_visual": result["frozen_visual"],
        "frozen_trajectories_sha256": expected_sha256.lower(),
        "reference": {**quality, "normalized_slice_sha256": digest},
        "window_coverage_is_counted_for_all_frames": True,
        "map_match_status_counts": dict(Counter(row["status"] for row in obs["rows"])),
        **reports,
    })
    print(json.dumps(reports["natural"]["summary"], indent=2), flush=True)
    print(f"Robust scores: {out} sha256 {fingerprint(out)}", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Case directory with inputs, map and images")
    parser.add_argument("--models", type=Path, help="Directory with the two ONNX models")
    parser.add_argument("--visual", type=Path, required=True, help="Frozen visual file to re-score")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--trajectories", type=Path, help="Score these frozen robust trajectories")
    parser.add_argument("--expected-sha256", help="Frozen trajectory SHA-256")
    parser.add_argument("--reference-cache", type=Path, help="Offline INS slice, scoring only")
    parser.add_argument("--reference-sha256", help="Normalized INS slice SHA-256 from the frozen baseline scores")
    opts = parser.parse_args()
    if opts.trajectories is not None:
        if None in (opts.expected_sha256, opts.reference_cache, opts.reference_sha256):
            parser.error("Scoring needs --expected-sha256, --reference-cache and --reference-sha256")
        score(opts.visual, opts.trajectories, opts.expected_sha256, opts.out, opts.reference_cache, opts.reference_sha256)
    else:
        if None in (opts.data, opts.models):
            parser.error("Capture needs --data and --models")
        estimate(opts.data, opts.models, opts.visual, opts.out, opts.threads)
