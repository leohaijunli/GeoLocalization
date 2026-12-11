"""Estimate image-center positions in two UAV-VisLoc v3 flights without truth."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import dataclass
from functools import partial
from hashlib import file_digest
from io import StringIO
import json
from pathlib import Path
import re
import zipfile

import cv2
import numpy as np

from trailfix import matching


DATASET = "https://doi.org/10.5281/zenodo.24442075"
FLIGHTS = {
    "10": (144, 540, 138104294, "f0cba55339b4357d3c5ca3e6dfc7f7552c5afe61fab7b4acc6c1937004440ae5"),
    "18": (30, 48, 16074612, "b7ecd2eb7e515a9e743e81455ae8500ce84ff7d0ee3a9f7fe85a842133a4e913"),
}
SCHEMA = "trailfix-uav-visloc-estimates-v1"
WINDOW = 1600
STRIDE = 1000
QUERY_FACTORS = (1.0, .66, .42, .28, .19, .13, .09)
QUERY_FEATURES = 3000
MAP_FEATURES = 6000
CONTRAST = .021
LARGEST_RATIO = .77
AMBIGUITY_RATIO = .72
KD_TREES = 4
KD_CHECKS = 48
SEED = 43
BATCH = 12
STATUSES = ("candidate", "no_match", "ambiguous", "unsupported_center")


def fingerprint(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def verified_archive(data, flight):
    path = data / f"{flight}.zip"
    _, _, size, digest = FLIGHTS[flight]
    if path.stat().st_size != size or fingerprint(path) != digest:
        raise ValueError(f"Expected the unmodified UAV-VisLoc v3 archive: {path}")
    return path, {"file": path.name, "bytes": size, "sha256": digest}


def image_members(z, prefix, pattern):
    """Whitelist exact flat member paths without extracting any archive content."""
    members = {}
    for member in z.namelist():
        if not member.startswith(prefix) or member == prefix:
            continue
        name = member[len(prefix):]
        if not re.fullmatch(pattern, name) or name in members:
            raise ValueError(f"Unexpected or duplicate ZIP member: {member}")
        members[name] = member
    return members


def query_members(z, flight):
    count = FLIGHTS[flight][0]
    members = image_members(z, f"{flight}/UAV-image/", rf"{flight}_[0-9]{{4}}\.JPG")
    expected = {f"{flight}_{i:04d}.JPG" for i in range(1, count + 1)}
    if members.keys() != expected:
        raise ValueError(f"Unexpected UAV image list for flight {flight}")
    return dict(sorted(members.items()))


def decode(raw, name, signatures):
    if not raw.startswith(signatures):
        raise ValueError(f"Unexpected image encoding: {name}")
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None or image.dtype != np.uint8:
        raise ValueError(f"Could not decode {name}")
    return image


@dataclass
class Grid:
    edge_lonlat: tuple[float, float]
    degrees_per_px: tuple[float, float]
    max_csv_residual_deg: float

    def center_wgs84(self, u, v):
        lon, lat = self.edge_lonlat
        dx, dy = self.degrees_per_px
        return lon + (u + .5) * dx, lat + (v + .5) * dy


def map_grid(labels, offsets, tile_shape, flight):
    """Fit and verify the publisher's axis-aligned lon/lat pixel-edge convention."""
    coordinates = {}
    h, w = tile_shape
    reader = csv.DictReader(StringIO(labels))
    if reader.fieldnames != ["patchname", "latitude", "longitude"]:
        raise ValueError(f"Unexpected tile coordinate headers for flight {flight}")
    for row in reader:
        match = re.fullmatch(rf"(?:satellite{flight}_)?([0-9]+)_([0-9]+)\.jpg", row["patchname"])
        if match is None:
            raise ValueError("Invalid tile coordinate filename")
        y, x = map(int, match.groups())
        lon, lat = float(row["longitude"]), float(row["latitude"])
        if (y, x) in coordinates or not (-180 <= lon <= 180 and -90 <= lat <= 90):
            raise ValueError("Duplicate or invalid tile coordinate")
        coordinates[y, x] = lon, lat
    if coordinates.keys() != offsets.keys():
        raise ValueError(f"Tile images and map coordinates disagree for flight {flight}")
    keys = sorted(coordinates)
    xy = np.array([(x + w / 2, y + h / 2) for y, x in keys])
    lonlat = np.array([coordinates[k] for k in keys])
    x0, g0 = xy.mean(axis=0), lonlat.mean(axis=0)
    xy_centered = xy - x0
    variance = np.sum(xy_centered**2, axis=0)
    if np.any(variance == 0):
        raise ValueError("Tile centers do not span both map axes")
    slope = np.sum(xy_centered * (lonlat - g0), axis=0) / variance
    origin = g0 - x0 * slope
    residual = float(np.abs(origin + xy * slope - lonlat).max())
    if not (slope[0] > 0 and slope[1] < 0 and residual <= 1e-8):
        raise ValueError(f"Invalid affine grid for flight {flight}: residual {residual:.3g} degrees")
    return Grid(tuple(map(float, origin)), tuple(map(float, slope)), residual)


def assemble_tiles(z, offsets, tile_shape):
    """Stitch only released pixels and verify exact agreement where chips overlap."""
    h, w = tile_shape
    height, width = max(y for y, _ in offsets) + h, max(x for _, x in offsets) + w
    if height * width > 40_000_000:
        raise ValueError("Unexpectedly large map bounds")
    mosaic = np.zeros((height, width, 3), np.uint8)
    valid = np.zeros((height, width), bool)
    for (y, x), member in sorted(offsets.items()):
        tile = decode(z.read(member), member, (b"II*\x00", b"MM\x00*"))
        if tile.shape != (h, w, 3):
            raise ValueError(f"Unexpected tile dimensions: {member}")
        m, v = mosaic[y:y+h, x:x+w], valid[y:y+h, x:x+w]
        if np.any(m[v] != tile[v]):
            raise ValueError(f"Tile offsets disagree with overlap pixels: {member}")
        m[:] = tile
        v[:] = True
    return cv2.cvtColor(mosaic, cv2.COLOR_BGR2GRAY), valid


def load_map(z, flight):
    prefix = f"satellite{flight}_"
    members = image_members(z, f"{flight}/satellite-tile/", prefix + r"[0-9]+_[0-9]+\.jpg")
    offsets = {tuple(map(int, name[len(prefix):-4].split("_"))): member
               for name, member in members.items()}
    if len(members) != len(offsets) or len(offsets) != FLIGHTS[flight][1]:
        raise ValueError(f"Unexpected map tile list for flight {flight}")
    tile_shape = (470, 470) if flight == "10" else (270, 270)
    labels = z.read(f"{flight}/{flight}-satellite-tile-coordinates.csv").decode("utf-8-sig")
    grid = map_grid(labels, offsets, tile_shape, flight)
    mosaic, valid = assemble_tiles(z, offsets, tile_shape)
    info = {
        "tiles": len(offsets), "encoding": "TIFF (JPG suffix)",
        "tile_wh": list(tile_shape[::-1]), "mosaic_wh": list(mosaic.shape[::-1]),
        "valid_pixel_fraction": float(valid.mean()), "edge_lonlat": grid.edge_lonlat,
        "degrees_per_px_xy": grid.degrees_per_px, "max_csv_residual_deg": grid.max_csv_residual_deg,
    }
    return mosaic, valid, grid, info


def starts(length):
    last = max(0, length - WINDOW)
    return [*range(0, last, STRIDE), last]


def windows(shape):
    h, w = shape
    return [(x, y, min(w, x + WINDOW), min(h, y + WINDOW))
            for y in starts(h) for x in starts(w)]


@dataclass
class WindowIndex:
    index: cv2.flann_Index
    xy: np.ndarray
    pixels: np.ndarray


def index_window(gray, mask, bounds):
    x, y, x1, y1 = bounds
    sift = cv2.SIFT_create(nfeatures=MAP_FEATURES, contrastThreshold=CONTRAST)
    points, desc = sift.detectAndCompute(gray[y:y1, x:x1], mask[y:y1, x:x1])
    if desc is None or len(points) < matching.MIN_INLIERS:
        return None
    xy = np.float32([p.pt for p in points]) + np.float32([x, y])
    cv2.setRNGSeed(SEED)
    index = cv2.flann_Index(desc, dict(algorithm=1, trees=KD_TREES))  # KD tree, squared L2
    return WindowIndex(index, xy, np.rint(xy).astype(int))


@dataclass
class Query:
    name: str
    shape: tuple[int, int]
    xy: np.ndarray
    pixels: np.ndarray
    desc: np.ndarray
    scale_slices: list[slice]


def query_features(item):
    name, raw = item
    img = decode(raw, name, (b"\xff\xd8\xff",))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    sift = cv2.SIFT_create(nfeatures=QUERY_FEATURES, contrastThreshold=CONTRAST)
    coords, pixels, descriptions, slices = [], [], [], []
    n = 0
    for factor in QUERY_FACTORS:
        sw, sh = round(w * factor), round(h * factor)
        if min(sw, sh) < 120:
            continue
        scaled = gray if factor == 1 else cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA)
        points, desc = sift.detectAndCompute(scaled, None)
        if desc is None or len(points) < matching.MIN_INLIERS:
            continue
        xy = np.float32([p.pt for p in points])
        pixels.append(np.rint(xy).astype(int))
        coords.append((xy + .5) * np.float32([w / sw, h / sh]) - .5)
        descriptions.append(desc)
        slices.append(slice(n, n + len(desc)))
        n += len(desc)
    return Query(name, (h, w), np.vstack(coords) if coords else np.empty((0, 2), np.float32),
                 np.vstack(pixels) if pixels else np.empty((0, 2), int),
                 np.vstack(descriptions) if descriptions else np.empty((0, 128), np.float32), slices)


def ratio_pairs(query, ref, indices, distances, scale):
    """Use the desktop ratio and location deduplication with cached SIFT features."""
    first, second = distances[scale].T
    ok = np.flatnonzero((second > 0) & (first < LARGEST_RATIO**2 * second))
    if len(ok) < matching.MIN_INLIERS:
        return None
    ok = ok[np.argsort(first[ok] / second[ok], kind="stable")]
    frame, target, seen_frame, seen_map = [], [], set(), set()
    for k, j in zip(ok + scale.start, indices[scale][ok, 0]):
        a, b = tuple(query.pixels[k]), tuple(ref.pixels[j])
        if a not in seen_frame and b not in seen_map:
            frame.append(k)
            target.append(j)
            seen_frame.add(a)
            seen_map.add(b)
    return query.xy[frame], ref.xy[target]


def search_window(ref, queries, valid):
    if ref is None:
        return [[] for _ in queries]
    results = []
    for query in queries:
        candidates = []
        results.append(candidates)
        if not query.scale_slices:
            continue
        indices, distances = ref.index.knnSearch(query.desc, 2, params=dict(checks=KD_CHECKS))
        cv2.setRNGSeed(SEED)
        for scale in query.scale_slices:
            pairs = ratio_pairs(query, ref, indices, distances, scale)
            if pairs is None:
                continue
            source, dest = pairs
            fit, used = matching._fit(source, dest, query.shape, valid)
            if fit is not None:
                candidates.append(fit)
            if used is not None and (~used).sum() >= matching.MIN_INLIERS:
                alternative, _ = matching._fit(source[~used], dest[~used], query.shape, valid)
                if alternative is not None:
                    candidates.append(alternative)
    return results


def estimate_row(query, candidates, valid, grid):
    row = {"frame": query.name, "status": "no_match", "estimate_lonlat": None, "map_center_xy": None}
    if not candidates:
        return row
    best = max(candidates, key=lambda c: (c.count, c.hull_coverage, -c.rmse_px))
    row["best_fit"] = {"inliers": best.count, "inlier_ratio": best.inlier_ratio,
                       "hull_coverage": best.hull_coverage, "rmse_px": best.rmse_px}
    if any(c is not best and c.count >= AMBIGUITY_RATIO * best.count
           and matching._distinct(best, c, query.shape) for c in candidates):
        row["status"] = "ambiguous"
        return row
    h, w = query.shape
    center = (w - 1) / 2, (h - 1) / 2
    u, v = map(float, matching.project(best.homography, [center])[0])
    mh, mw = valid.shape
    if (cv2.pointPolygonTest(best.frame_hull, center, False) < 0
            or not (0 <= u <= mw - 1 and 0 <= v <= mh - 1 and valid[round(v), round(u)])):
        row["status"] = "unsupported_center"
        return row
    row.update(status="candidate", estimate_lonlat=grid.center_wgs84(u, v), map_center_xy=(u, v))
    return row


def estimate_flight(data, flight, pool):
    path, archive = verified_archive(data, flight)
    with zipfile.ZipFile(path) as z:
        files = query_members(z, flight)
        gray, valid, grid, info = load_map(z, flight)
        mask = cv2.erode(valid.astype(np.uint8), np.ones((9, 9), np.uint8),
                         borderType=cv2.BORDER_CONSTANT, borderValue=0)
        bounds = windows(gray.shape)
        indexes = list(pool.map(partial(index_window, gray, mask), bounds))
        info.update(windows=len(bounds), indexed_windows=sum(ref is not None for ref in indexes))
        print(f"Flight {flight}: map {info['mosaic_wh']}, {info['indexed_windows']}/{len(bounds)} indexed windows",
              flush=True)
        rows = []
        query_shapes = set()
        names = list(files)
        for i in range(0, len(names), BATCH):
            batch = [(name, z.read(files[name])) for name in names[i:i+BATCH]]
            queries = list(pool.map(query_features, batch))
            query_shapes.update(q.shape[::-1] for q in queries)
            candidates = [[] for _ in queries]
            # Each index runs at most once per batch: FLANN search does not share mutable state.
            for results in pool.map(partial(search_window, queries=queries, valid=valid), indexes):
                for frame, fits in zip(candidates, results):
                    frame.extend(fits)
            rows.extend(estimate_row(q, fits, valid, grid) for q, fits in zip(queries, candidates))
            print(f"Flight {flight}: searched {len(rows)}/{len(names)}", flush=True)
    return {"archive": archive, "reference": info, "query_wh": sorted(query_shapes), "rows": rows}


def write_json(out, payload):
    with out.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(payload, f, indent=2, allow_nan=False)
        f.write("\n")


def run(data, out, workers):
    if out.exists():
        raise FileExistsError(out)
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    sources = (Path(__file__), Path(matching.__file__))
    report = {
        "schema": SCHEMA, "dataset": DATASET,
        "scope": "Independent single frames; search all windows in the known flight map only",
        "method": {
            "window_px": WINDOW, "stride_px": STRIDE, "query_factors": QUERY_FACTORS,
            "sift_features_query_map": [QUERY_FEATURES, MAP_FEATURES], "sift_contrast": CONTRAST,
            "descriptor_ratio": LARGEST_RATIO, "flann_kd_trees": KD_TREES, "flann_checks": KD_CHECKS,
            "ambiguity_inlier_fraction": AMBIGUITY_RATIO, "seed": SEED,
            "min_inliers": matching.MIN_INLIERS, "min_inlier_ratio": matching.MIN_INLIER_RATIO,
            "min_frame_hull_coverage": matching.MIN_HULL_COVERAGE,
            "max_median_residual_px": matching.MAX_MEDIAN_RESIDUAL_PX,
            "output": "Image center, only inside the winning inlier hull and valid map pixels",
            "opencv": cv2.__version__, "numpy": np.__version__,
            "code_sha256": {p.name: fingerprint(p) for p in sources},
        },
    }
    with ThreadPoolExecutor(max_workers=workers) as pool:
        report["flights"] = {flight: estimate_flight(data, flight, pool) for flight in FLIGHTS}
    write_json(out, report)
    print(f"Frozen estimates: {out}; SHA-256 {fingerprint(out)}", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Directory with verified v3 ZIPs")
    parser.add_argument("--out", type=Path, required=True, help="New estimates JSON file")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.data, args.out, args.workers)
