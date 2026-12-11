"""Recover camera poses in a fixed forest search region without navigation labels."""

from argparse import ArgumentParser
from dataclasses import dataclass
import json
import math
from pathlib import Path

import cv2
import numpy as np
import rasterio

from lab.ltc_forest_cases import MAP_CRS, ORIGINAL, case_for
from lab.uav_visloc_check import fingerprint, write_json
from trailfix.matching import MIN_HULL_COVERAGE, MIN_INLIERS, MIN_INLIER_RATIO


TILE_METERS = 550
STRIDE_METERS = 275
TILE_MODEL_PX = 640
QUERY_MODEL_PX = 448
ROTATIONS = (0, 2, 1, 3)  # Explore all four angles; do not take heading from labels.
MAX_REPROJECT_PX = 8.
MAX_MEDIAN_PX = 4.
AMBIG_DISTANCE_M = 25.
AMBIG_SCORE = .72
SEED = 43
MODELS = {
    "raco_aliked_extractor_k512.onnx": (
        "https://huggingface.co/kornia/raco-aliked/resolve/8f251612206a539335b62671c970bd80911495e3/",
        "83209276023a54ff4e820cb69900aed4ecc3cc39b072411ff20fe0062e4c2026"),
    "lightglue_matcher_k512.onnx": (
        "https://huggingface.co/kornia/lightglue/resolve/68c04837a6fe52a082beb1fecded7438a99c8496/",
        "4e5348ecffd09e428ae3368a44e5b6c8800a45ae2d2b3a72691a6504dc2138fe"),
}


@dataclass
class Features:
    xy: np.ndarray
    normalized: np.ndarray
    desc: np.ndarray


def source_pixels(xy, source_shape, model_wh, quarter_turns):
    """Undo model resize and np.rot90 in original pixel-center coordinates."""
    h, w = source_shape
    rw, rh = (h, w) if quarter_turns % 2 else (w, h)
    x, y = ((xy + .5) * (np.array([rw, rh]) / model_wh) - .5).T
    if quarter_turns == 1:
        x, y = w - 1 - y, x
    elif quarter_turns == 2:
        x, y = w - 1 - x, h - 1 - y
    elif quarter_turns == 3:
        x, y = y, h - 1 - x
    return np.column_stack((x, y))


class Matcher:
    def __init__(self, models, threads):
        import onnxruntime as ort

        self.runtime = ort.__version__
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.log_severity_level = 3
        self.model_sha256 = {}
        sessions = []
        for name, (_, digest) in MODELS.items():
            path = models / name
            self.model_sha256[name] = fingerprint(path)
            if self.model_sha256[name] != digest:
                raise ValueError(f"Unexpected ONNX model bytes: {name}")
            sessions.append(ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"]))
        self.extractor, self.matcher = sessions

    def features(self, gray, long_edge, turns=0):
        rotated = np.ascontiguousarray(np.rot90(gray, turns))
        h, w = rotated.shape
        gw, gh = (max(32, round(v * long_edge / max(w, h) / 32) * 32) for v in (w, h))
        image = cv2.resize(rotated, (gw, gh), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        rgb = np.broadcast_to(image, (1, 3, gh, gw)).copy()
        xy, norm, desc = self.extractor.run(["keypoints", "normalized_keypoints", "descriptors"], {"images": rgb})
        return Features(source_pixels(xy[0], gray.shape, [gw, gh], turns), norm, desc)

    def pairs(self, query, ref):
        data = {"normalized_keypoints": np.stack((query.normalized, ref.normalized)),
                "descriptors": np.stack((query.desc, ref.desc))}
        (indices,) = self.matcher.run(["matches0"], data)
        idx = indices[0]
        keep = (idx >= 0) & (idx < len(ref.xy))
        return query.xy[keep], ref.xy[idx[keep]]


def starts(length, window, stride):
    last = max(0, length - window)
    n = max(1, math.ceil(last / stride))
    return sorted(set(round(i * last / n) for i in range(n + 1)))


@dataclass
class Surface:
    z: np.ndarray
    valid: np.ndarray
    transform: object

    def heights(self, xy):
        u, v = (~self.transform) * (xy[:, 0], xy[:, 1])
        u, v = u - .5, v - .5  # Transforms use pixel edges; interpolate between cell centers.
        i, j = np.floor(u).astype(int), np.floor(v).astype(int)
        h, w = self.z.shape
        good = (i >= 0) & (i < w - 1) & (j >= 0) & (j < h - 1)
        safe = np.flatnonzero(good)
        good[safe] = (self.valid[j[safe], i[safe]] & self.valid[j[safe], i[safe]+1]
                      & self.valid[j[safe]+1, i[safe]] & self.valid[j[safe]+1, i[safe]+1])
        k = np.flatnonzero(good)
        ix, iy = i[k], j[k]
        dx, dy = u[k] - ix, v[k] - iy
        a = (1-dx) * self.z[iy, ix] + dx * self.z[iy, ix+1]
        b = (1-dx) * self.z[iy+1, ix] + dx * self.z[iy+1, ix+1]
        return (1-dy)*a + dy*b, good


@dataclass
class Pose:
    easting_northing_height: np.ndarray
    r_world_camera: np.ndarray
    inliers: int
    hull_fraction: float
    median_px: float

    def key(self):
        return self.inliers, self.hull_fraction, -self.median_px


def solve_pose(source, xy, surface, camera, bounds=ORIGINAL.bounds, minimum_inliers=MIN_INLIERS):
    z, good = surface.heights(xy)
    image = np.ascontiguousarray(source[good], dtype=np.float64)
    n = len(image)
    if n < minimum_inliers:
        return None, 0
    # Work with a local origin for conditioning, never a known aircraft pose.
    origin = np.array([*bounds[:2], 0.])
    xyz = np.column_stack((xy[good], z)) - origin
    k, dist = np.asarray(camera["K"]), np.asarray(camera["dist"])
    ok, rv, tv, ii = cv2.solvePnPRansac(xyz, image, k, dist, iterationsCount=2500,
                                       reprojectionError=MAX_REPROJECT_PX, confidence=.999,
                                       flags=cv2.SOLVEPNP_AP3P)
    if not ok or ii is None:
        return None, 0
    if len(ii) < minimum_inliers or len(ii) / n < MIN_INLIER_RATIO:
        return None, len(ii)
    keep = ii.ravel()
    rv, tv = cv2.solvePnPRefineLM(xyz[keep], image[keep], k, dist, rv, tv)
    proj, _ = cv2.projectPoints(xyz, rv, tv, k, dist)
    residual = np.linalg.norm(proj.reshape((-1, 2)) - image, axis=1)
    keep = np.flatnonzero(residual <= MAX_REPROJECT_PX)
    count = len(keep)
    if count < minimum_inliers or count / n < MIN_INLIER_RATIO or np.median(residual[keep]) > MAX_MEDIAN_PX:
        return None, count
    size = np.array([camera["width"], camera["height"]])
    hull = cv2.convexHull(np.float32(image[keep]))
    fraction = cv2.contourArea(hull) / np.prod(size)
    cells = np.clip(np.floor(image[keep] * (3 / size)), 0, 2)
    center = k[:2, 2].tolist()
    if (fraction < MIN_HULL_COVERAGE or len(np.unique(cells, axis=0)) < 4
            or cv2.pointPolygonTest(hull, center, False) < 0):
        return None, count
    rcw = cv2.Rodrigues(rv)[0]
    r = rcw.T
    p = origin - r @ tv.ravel()
    depth = (xyz[keep] @ rcw[2]) + tv.ravel()[2]
    if (not np.isfinite(p).all() or r[2, 2] > -.60 or (depth <= 0).any()
            or not 65 < p[2] - np.median(z[keep]) < 850
            or not (bounds[0] <= p[0] <= bounds[2] and bounds[1] <= p[1] <= bounds[3])):
        return None, count
    return Pose(p, r, count, float(fraction), float(np.median(residual[keep]))), count


def load_grid(root, info, bounds):
    arrays = []
    for key in ("ortho", "dsm"):
        path = root / f"{key}.tif"
        if fingerprint(path) != info[key]["sha256"]:
            raise ValueError(f"Mismatched LTC map file: {key}")
        with rasterio.open(path) as src:
            if str(src.crs) != MAP_CRS or not np.allclose(src.bounds, bounds, atol=.001, rtol=0):
                raise ValueError("Unexpected common map coverage or CRS")
            arrays.append((src.read(1), src.read_masks(1) != 0, src.transform))
    return arrays[0][0], arrays[0][2], Surface(*arrays[1])


def reference_grid(image, affine, detector):
    h, w = image.shape
    gsd = affine.a
    side, stride = round(TILE_METERS / gsd), round(STRIDE_METERS / gsd)
    tiles = []
    for v in starts(h, side, stride):
        for u in starts(w, side, stride):
            tile = detector.features(image[v:v+side, u:u+side], TILE_MODEL_PX)
            x, y = affine * (tile.xy[:, 0] + u + .5, tile.xy[:, 1] + v + .5)
            tile.xy = np.column_stack((x, y))
            tiles.append(tile)
    return tiles


def visual_row(row, gray, refs, detector, surface, camera, bounds, minimum_inliers=MIN_INLIERS):
    poses = []
    max_pairs = max_inliers = 0
    cv2.setRNGSeed(SEED)
    for turns in ROTATIONS:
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
              "verified_windows_and_rotations": len(poses), "camera_pose": None}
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


def estimate(data, models, out, threads, minimum_inliers=MIN_INLIERS):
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
    matcher = Matcher(models, threads)
    gray, affine, surface = load_grid(data, map_info, case.bounds)
    refs = reference_grid(gray, affine, matcher)
    print(f"Searching all {len(refs)} fixed windows in four rotations, no per-frame geographic hints.", flush=True)
    rows = []
    for row in frames:
        path = data / f"{row['frame']}.png"
        if fingerprint(path) != row["sha256"]:
            raise ValueError(f"Unexpected camera bytes: {path.name}")
        gray = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
        if gray is None or gray.shape != (camera["height"], camera["width"]):
            raise ValueError(f"Unexpected camera frame dimensions: {path.name}")
        result = visual_row(row, gray, refs, matcher, surface, camera, case.bounds, minimum_inliers)
        rows.append(result)
        print(f"{result['frame']}: {result['status']}; {result['max_pairs']} pairs, "
              f"{result['max_pnp_inliers']} max PnP inliers", flush=True)
    write_json(out, {
        "schema": "ltc-forest-visual-v1", "campaign": case.campaign, "horizontal_crs": MAP_CRS,
        **({} if case == ORIGINAL else {"case": case.name}),
        "inputs_sha256": fingerprint(data / "inputs.json"), "map_sha256": fingerprint(data / "map.json"),
        "code_sha256": fingerprint(Path(__file__)), "model_sha256": matcher.model_sha256,
        "method": {"reference_windows": len(refs), "tile_m": TILE_METERS, "max_stride_m": STRIDE_METERS,
                   "query_long_edge_px": QUERY_MODEL_PX, "tile_edge_px": TILE_MODEL_PX,
                   "quarter_turns_ccw": ROTATIONS, "inliers_min": minimum_inliers, "inlier_ratio_min": MIN_INLIER_RATIO,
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
    p.add_argument("--min-inliers", type=int, default=MIN_INLIERS,
                   help="PnP inlier acceptance count; the frozen baseline is 20")
    args = p.parse_args()
    estimate(args.data, args.models, args.out, args.threads, args.min_inliers)
