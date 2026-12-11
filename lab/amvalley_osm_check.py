"""Offline alignment of hand-traced AMvalley image curves to OSM, not a pose solver."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from xml.etree import ElementTree

import cv2
import numpy as np
from pyproj import Transformer
from scipy.optimize import minimize
from scipy.spatial import cKDTree


BOUNDS = (490450, 4421280, 491770, 4422230)  # EPSG:32638, public KML + margin
ORIGIN = np.array(BOUNDS[:2])
EXTENT = np.array(BOUNDS[2:]) - ORIGIN
GRID = 2.0
SIGMA = 12.0  # Shape scoring scale, not an OSM accuracy claim.
SEPARATION = 40.0  # Report alternatives whose image centres differ by this much.
CLASSES = ("road", "river")
PROFILES = (("road",), ("river",), CLASSES)
HEIGHT_RANGE = (60.0, 220.0)  # Ground-plane scale search, not measured aircraft height.
# UAVScenes calibration_results.py, revision 909250d14a4460b2a62ea25f08f12ce6367427ac.
K = np.array([[1453.88, 0, 1182.53], [0, 1452.85, 1045.82], [0, 0, 1.]])
D = np.array([-.052, .1168, .0015, .00013, -.068564])


def digest(data):
    return sha256(data).hexdigest()


def resample(xy, step):
    distance = np.r_[0.0, np.linalg.norm(np.diff(xy, axis=0), axis=1).cumsum()]
    t = np.linspace(0, distance[-1], max(2, int(np.ceil(distance[-1] / step)) + 1))
    return np.column_stack([np.interp(t, distance, a) for a in xy.T])


def map_lines(raw):
    root = ElementTree.fromstring(raw)
    if root.tag != "osm":
        raise ValueError("Expected a local OSM extract")
    nodes = {n.attrib["id"]: (float(n.attrib["lon"]), float(n.attrib["lat"])) for n in root.findall("node")}
    project = Transformer.from_crs(4326, 32638, always_xy=True)
    lines = {k: [] for k in CLASSES}
    for way in root.findall("way"):
        tags = {tag.attrib["k"]: tag.attrib["v"] for tag in way.findall("tag")}
        kind = ("road" if tags.get("highway") and tags.get("highway") not in {"construction", "proposed"}
                else "river" if tags.get("waterway") == "river" else None)
        if kind is None:
            continue
        lon_lat = np.asarray([nodes[n.attrib["ref"]] for n in way.findall("nd")])
        if len(lon_lat) >= 2:
            en = np.column_stack(project.transform(*lon_lat.T)) - ORIGIN
            lines[kind].append(en)
    if not all(lines.values()):
        raise ValueError("Expected both road and river geometry")
    return lines


def map_fields(lines):
    fields, trees = {}, {}
    w, h = np.rint(EXTENT / GRID).astype(int) + 1
    for kind, curves in lines.items():
        raster = np.full((h, w), 255, dtype=np.uint8)
        cv2.polylines(raster, [np.rint(p / GRID).astype(np.int32) for p in curves], False, 0, 1)
        if raster.min() == 255:
            raise ValueError(f"No {kind} in the search region")
        d = cv2.distanceTransform(raster, cv2.DIST_L2, cv2.DIST_MASK_PRECISE) * GRID
        fields[kind] = np.exp(-.5 * (d / SIGMA)**2)
        trees[kind] = cKDTree(np.vstack([resample(p, .5) for p in curves]))
    return fields, trees


def image_points(annotations):
    points = {}
    for kind in CLASSES:
        segments = []
        for xy in annotations[kind]:
            p = np.asarray(xy, dtype=float)
            if p.ndim != 2 or p.shape[1] != 2 or len(p) < 2 or not np.isfinite(p).all():
                raise ValueError(f"Expected a {kind} polyline in 1224 x 1024 image pixels")
            if (p < 0).any() or (p > [1223, 1023]).any():
                raise ValueError(f"{kind} trace runs outside the image")
            # Half-size annotation pixel centres to calibrated full-size pixels.
            normalized = cv2.undistortPoints(2 * p + .5, K, D).reshape(-1, 2) * [1, -1]
            segments.append(resample(normalized, .035))
        if not segments or sum(map(len, segments)) < 12:
            raise ValueError(f"Not enough {kind} geometry")
        points[kind] = np.vstack(segments)
    return points


def rotate(points, degrees):
    c, s = np.cos(np.deg2rad(degrees)), np.sin(np.deg2rad(degrees))
    return points @ np.array([[c, s], [-s, c]])


def coarse_candidates(fields, points, kinds):
    candidates = []
    for height in np.arange(*HEIGHT_RANGE, 20.0).tolist() + [HEIGHT_RANGE[1]]:
        for angle in range(-180, 180, 10):
            stamps = {k: np.rint(rotate(points[k], angle) * height / GRID).astype(int) for k in kinds}
            all_xy = np.vstack(list(stamps.values()))
            low, high = all_xy.min(axis=0), all_xy.max(axis=0)
            w, h = high - low + 1
            score = None
            for kind, xy in stamps.items():
                template = np.zeros((h, w), dtype=np.float32)
                x, y = (xy - low).T
                np.add.at(template, (y, x), 1.0 / len(xy))
                similarity = cv2.matchTemplate(fields[kind], template, cv2.TM_CCORR) / len(kinds)
                score = similarity if score is None else score + similarity
            for _ in range(5):
                _, merit, _, (x, y) = cv2.minMaxLoc(score)
                if merit <= 0:
                    break
                en = (np.array([x, y]) - low) * GRID
                if (en >= 0).all() and (en <= EXTENT).all():
                    candidates.append((merit, [*en, angle, height]))
                r = round(SEPARATION / GRID)
                cv2.circle(score, (x, y), r, 0, -1)
    return sorted(candidates, key=lambda x: x[0], reverse=True)


def solve(fields, trees, points, kinds):
    def distances(p):
        xy = {k: rotate(points[k], p[2]) * p[3] + p[:2] for k in kinds}
        if any(((v < 0) | (v > EXTENT)).any() for v in xy.values()):
            return None
        return {k: trees[k].query(v)[0] for k, v in xy.items()}

    def cost(p):
        d = distances(p)
        return 2.0 if d is None else 1 - np.mean([np.exp(-.5 * (v / SIGMA)**2).mean() for v in d.values()])

    seeds, options = [], []
    for _, seed in coarse_candidates(fields, points, kinds):
        x, y, angle, height = seed
        if any(np.linalg.norm(np.asarray(seed[:2]) - p[:2]) < SEPARATION / 2
               and abs((angle - p[2] + 180) % 360 - 180) < 25 for p in seeds):
            continue
        seeds.append(np.asarray(seed))
        limits = [(max(0, x - 18), min(EXTENT[0], x + 18)), (max(0, y - 18), min(EXTENT[1], y + 18)),
                  (angle - 12, angle + 12), (max(HEIGHT_RANGE[0], height - 20), min(HEIGHT_RANGE[1], height + 20))]
        fit = minimize(cost, seed, bounds=limits, method="Powell", options={"maxiter": 18, "xtol": .1, "ftol": 1e-4})
        p = fit.x if fit.fun < cost(seed) else np.asarray(seed)
        if (d := distances(p)) is not None:
            options.append({"similarity": float(1 - cost(p)), "centre_en_m": (p[:2] + ORIGIN).tolist(),
                            "rotation_deg": float((p[2] + 180) % 360 - 180), "plane_scale_m": float(p[3]),
                            "residual_rms_m": {k: float(np.sqrt(np.mean(v**2))) for k, v in d.items()},
                            "fraction_within_12m": {k: float(np.mean(v <= SIGMA)) for k, v in d.items()}})
        if len(seeds) == 24:
            break
    if not options:
        return {"status": "no_match", "best": None, "alternative": None}
    options.sort(key=lambda x: x["similarity"], reverse=True)
    best = options[0]
    other = next((q for q in options[1:] if np.linalg.norm(np.subtract(q["centre_en_m"], best["centre_en_m"]))
                  >= SEPARATION), None)
    plausible = min(best["fraction_within_12m"].values()) >= .70 and max(best["residual_rms_m"].values()) <= SIGMA
    ambiguous = other is not None and best["similarity"] - other["similarity"] < .12
    status = "weak" if not plausible else "ambiguous" if ambiguous else "single_region_candidate"
    return {"status": status, "best": best, "alternative": other}


def run(osm, annotations, camera, out):
    raw, labelled = osm.read_bytes(), annotations.read_bytes()
    if len(raw) > 2_000_000:
        raise ValueError("Use a local, bounded OSM extract")
    lines = map_lines(raw)
    fields, trees = map_fields(lines)
    rows = []
    for frame in json.loads(labelled)["frames"]:
        name = frame["image"]
        if Path(name).name != name or digest((camera / name).read_bytes()) != frame["sha256"]:
            raise ValueError(f"Annotation JPEG does not match its fingerprint: {name}")
        points = image_points(frame["lines"])
        variants = {"+".join(kinds): solve(fields, trees, points, kinds) for kinds in PROFILES}
        rows.append({"image": name, "variants": variants})
        for key, item in variants.items():
            print(name, key, item["status"], item["best"],
                  None if item["alternative"] is None else item["alternative"]["similarity"], flush=True)
    summary = {"scope": "Manual traces; known-area ground-plane registration, not UAV poses or map accuracy",
               "horizontal_crs": "EPSG:32638", "bounds_m": BOUNDS, "osm_sha256": digest(raw),
               "annotations_sha256": digest(labelled), "map_way_counts": {k: len(v) for k, v in lines.items()},
               "map_attribution": "© OpenStreetMap contributors, ODbL; https://www.openstreetmap.org/copyright",
               "candidate_separation_m": SEPARATION, "shape_scoring_scale_m": SIGMA, "frames": rows}
    with out.open("x", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for option in ("osm", "annotations", "camera", "out"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    run(args.osm, args.annotations, args.camera, args.out)
