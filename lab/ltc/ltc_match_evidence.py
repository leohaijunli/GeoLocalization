"""Capture ALIKED/LightGlue/PnP matches for the demo videos.

Display only: this re-runs the same frozen matcher, tiles and rotations to
recover the inlier pixel coordinates that the frozen visual row discarded.
It never writes estimates, trajectories or scores. Accepted frames are kept
only when the recovered pose reproduces the frozen row.
"""

from argparse import ArgumentParser
import json
from pathlib import Path

import cv2
import numpy as np

from . import RESULTS_DIR, ltc_forest_vision as vision
from .ltc_forest_cases import CASES, MAP_CRS
from .ltc_forest_summary import case_files
from lab.uav_visloc_check import fingerprint, write_json


DEMO = ("forest02", "suburb01", "urban01", "random-water01")


def solve_pose_evidence(source, xy, surface, camera, bounds, minimum_inliers):
    """Copy of vision.solve_pose that also returns the inlier pixel/map points."""
    z, good = surface.heights(xy)
    image = np.ascontiguousarray(source[good], dtype=np.float64)
    n = len(image)
    if n < minimum_inliers:
        return None, 0, None, None
    origin = np.array([*bounds[:2], 0.])
    xyz = np.column_stack((xy[good], z)) - origin
    k, dist = np.asarray(camera["K"]), np.asarray(camera["dist"])
    ok, rv, tv, ii = cv2.solvePnPRansac(xyz, image, k, dist, iterationsCount=2500,
                                       reprojectionError=vision.MAX_REPROJECT_PX, confidence=.999,
                                       flags=cv2.SOLVEPNP_AP3P)
    if not ok or ii is None:
        return None, 0, None, None
    if len(ii) < minimum_inliers or len(ii) / n < vision.MIN_INLIER_RATIO:
        return None, len(ii), None, None
    keep = ii.ravel()
    rv, tv = cv2.solvePnPRefineLM(xyz[keep], image[keep], k, dist, rv, tv)
    proj, _ = cv2.projectPoints(xyz, rv, tv, k, dist)
    residual = np.linalg.norm(proj.reshape((-1, 2)) - image, axis=1)
    keep = np.flatnonzero(residual <= vision.MAX_REPROJECT_PX)
    count = len(keep)
    points, places = image[keep].copy(), (xyz[keep] + origin).copy()
    if count < minimum_inliers or count / n < vision.MIN_INLIER_RATIO or np.median(residual[keep]) > vision.MAX_MEDIAN_PX:
        return None, count, points, places
    size = np.array([camera["width"], camera["height"]])
    hull = cv2.convexHull(np.float32(image[keep]))
    fraction = cv2.contourArea(hull) / np.prod(size)
    cells = np.clip(np.floor(image[keep] * (3 / size)), 0, 2)
    center = k[:2, 2].tolist()
    if (fraction < vision.MIN_HULL_COVERAGE or len(np.unique(cells, axis=0)) < 4
            or cv2.pointPolygonTest(hull, center, False) < 0):
        return None, count, points, places
    rcw = cv2.Rodrigues(rv)[0]
    r = rcw.T
    p = origin - r @ tv.ravel()
    depth = (xyz[keep] @ rcw[2]) + tv.ravel()[2]
    if (not np.isfinite(p).all() or r[2, 2] > -.60 or (depth <= 0).any()
            or not 65 < p[2] - np.median(z[keep]) < 850
            or not (bounds[0] <= p[0] <= bounds[2] and bounds[1] <= p[1] <= bounds[3])):
        return None, count, points, places
    return vision.Pose(p, r, count, float(fraction), float(np.median(residual[keep]))), count, points, places


def pick(candidates, frozen):
    """Find the accepted candidate that reproduces the frozen visual pose."""
    for candidate in candidates:
        pose = candidate["pose"]
        if (pose.inliers == frozen["inliers"]
                and abs(pose.hull_fraction - frozen["hull_fraction"]) < 1e-9
                and abs(pose.median_px - frozen["median_px"]) < 1e-9
                and np.allclose(pose.easting_northing_height, frozen["enu_m"], atol=1e-6, rtol=0)):
            return candidate, True
    same = [c for c in candidates if c["pose"].inliers == frozen["inliers"]]
    if same:
        return min(same, key=lambda c: float(np.linalg.norm(
            c["pose"].easting_northing_height - np.asarray(frozen["enu_m"])))), False
    return None, False


def selected(frozen_row, candidates, failed):
    """Return (candidate, exact) for an accepted row, else the best rejected one."""
    if frozen_row["camera_pose"] is not None and candidates:
        found, exact = pick(candidates, frozen_row["camera_pose"])
        if found is not None:
            return found, exact
        return max(candidates, key=lambda c: c["pose"].key()), exact
    best = max(candidates, key=lambda c: c["pose"].key()) if candidates else None
    if best is None or (failed is not None and failed["count"] > best["count"]):
        return failed, None
    return best, None


def thin(points, limit):
    points = np.asarray(points, dtype=float)
    if len(points) <= limit:
        return points
    return points[np.linspace(0, len(points) - 1, limit).round().astype(int)]


def frame_evidence(gray, refs, detector, surface, camera, bounds, frozen_row, minimum_inliers):
    cv2.setRNGSeed(vision.SEED)
    candidates, failed, query_xy = [], None, {}
    for turns in vision.ROTATIONS:
        query = detector.features(gray, vision.QUERY_MODEL_PX, turns)
        query_xy[turns] = query.xy
        for ref_index, ref in enumerate(refs):
            src, dst = detector.pairs(query, ref)
            pose, count, inliers, places = solve_pose_evidence(
                src, dst, surface, camera, bounds, minimum_inliers)
            candidate = {"turns": turns, "ref": ref_index, "pairs": len(src), "count": count,
                         "pose": pose, "src": src, "dst": dst, "inliers": inliers, "places": places}
            if pose is not None:
                candidates.append(candidate)
            elif failed is None or (count, len(src)) > (failed["count"], failed["pairs"]):
                failed = candidate
    chosen, exact = selected(frozen_row, candidates, failed)
    if chosen is None:
        return {"frame": frozen_row["frame"], "status": frozen_row["status"], "exact": None}
    pose = chosen["pose"]
    inliers = chosen["inliers"] if chosen["inliers"] is not None else np.empty((0, 2))
    places = chosen["places"] if chosen["places"] is not None else np.empty((0, 2))
    pairs = np.column_stack((chosen["src"], chosen["dst"])) if len(chosen["src"]) else np.empty((0, 4))
    return {"frame": frozen_row["frame"], "status": frozen_row["status"], "exact": exact,
            "turns": chosen["turns"], "ref": chosen["ref"], "pairs": chosen["pairs"], "count": chosen["count"],
            "pose": None if pose is None else {"enu_m": pose.easting_northing_height.tolist(),
                                                "inliers": pose.inliers, "hull_fraction": pose.hull_fraction,
                                                "median_px": pose.median_px},
            "query_keypoints": thin(query_xy[chosen["turns"]], 512).tolist(),
            "raw_pairs": thin(pairs, 160).tolist(),
            "inlier_pairs": thin(np.column_stack((inliers, places)), 240).tolist() if len(inliers) else []}


def main(folder, cache, models, out_prefix, names, threads, minimum_inliers=20):
    matcher = vision.Matcher(models, threads)
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    for name in names:
        case = CASES[name]
        visual_path, _, _ = case_files(folder, case)
        visual = json.loads(visual_path.read_bytes())
        data = cache / case.name
        inputs = json.loads((data / "inputs.json").read_bytes())
        map_info = json.loads((data / "map.json").read_bytes())
        if (visual["inputs_sha256"], visual["map_sha256"]) != (
                fingerprint(data / "inputs.json"), fingerprint(data / "map.json")):
            raise ValueError(f"Visual provenance differs from the local inputs: {name}")
        if visual["method"]["inliers_min"] != minimum_inliers:
            raise ValueError(f"Expected the {minimum_inliers}-inlier baseline: {name}")
        if map_info["horizontal_crs"] != MAP_CRS or tuple(map_info["bounds_m"]) != case.bounds:
            raise ValueError(f"Map does not match the registry: {name}")
        camera = json.loads((data / "camera.json").read_bytes())
        gray, affine, surface = vision.load_grid(data, map_info, case.bounds)
        refs = vision.reference_grid(gray, affine, matcher)
        frames = []
        for row in visual["rows"]:
            path = data / f"{row['frame']}.png"
            image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
            if image is None or image.shape != (camera["height"], camera["width"]):
                raise ValueError(f"Unexpected camera frame: {path.name}")
            item = frame_evidence(image, refs, matcher, surface, camera, case.bounds, row, minimum_inliers)
            frames.append(item)
            print(f"{name} {row['frame']}: {row['status']} "
                  f"exact={item.get('exact')} pairs={item.get('pairs')} count={item.get('count')}", flush=True)
        out = out_prefix.with_name(f"{out_prefix.name}-{case.name}.json")
        write_json(out, {"schema": "ltc-match-evidence-v1", "case": case.name, "campaign": case.campaign,
                         "horizontal_crs": MAP_CRS, "visual_file": visual_path.name,
                         "visual_sha256": fingerprint(visual_path), "method": visual["method"],
                         "code_sha256": fingerprint(Path(__file__)), "frames": frames})
        print(f"Wrote {out} sha256 {fingerprint(out)}", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=RESULTS_DIR)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--out-prefix", type=Path, default=RESULTS_DIR / "ltc-match-evidence")
    parser.add_argument("--case", nargs="+", choices=DEMO, default=list(DEMO))
    parser.add_argument("--threads", type=int, default=4,
                        help="Keep 4 to reproduce the frozen 20-inlier baseline descriptors")
    opts = parser.parse_args()
    main(opts.folder, opts.cache, opts.models, opts.out_prefix, opts.case, opts.threads)
