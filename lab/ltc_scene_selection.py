"""Select fixed LTC terrain clips from coverage, camera and map catalog metadata only."""

from argparse import ArgumentParser
import csv
from itertools import product
from pathlib import Path
from random import Random
import re
from xml.etree import ElementTree

import numpy as np

from lab.ltc_forest_cases import CASES, FOREST, STEP, TERRAINS
from lab.uav_visloc_check import write_json


CAMPAIGNS = ("2022-02-23-11-45-35", "2022-02-23-15-53-20", "2022-06-10-10-42-22",
             "2022-06-14-10-16-48", "2022-10-19-14-14-59", "2024-01-29-12-31-01")
TABLES = ("camera.csv", "semantic_coverage.csv", "image_bounding_boxes.csv")
SHAPES = ((800, 1100), (1100, 800), (1100, 1100), (1300, 1400), (1400, 1300), (1600, 1600))
CORNERS = tuple(f"{corner}_utm_{axis}" for corner in ("ul", "ur", "lr", "ll") for axis in "xy")
PIXELS = 1600 * 1100
MARGIN_M = 70


def read_columns(path, fields, dtype):
    with path.open(encoding="utf-8-sig", newline="") as f:
        columns = next(csv.reader(f))
        return np.loadtxt(f, delimiter=",", usecols=[columns.index(field) for field in fields], dtype=dtype, ndmin=2)


def common_map_tiles(cache):
    def listed(name, pattern):
        found = set()
        for _, item in ElementTree.iterparse(cache / name, events=("end",)):
            if item.tag == "file" and (match := re.fullmatch(pattern, item.get("name", ""))):
                found.add(tuple(map(int, match.groups())))
            item.clear()
        return found

    rgb = listed("hist_2023.xml", r"dop10rgbi_32_(\d+)_(\d+)_1_nw_2023\.jp2")
    height = listed("nrw_dsm.xml", r"bdom50_32(\d+)_(\d+)_1_nw_2025\.laz")
    return rgb & height


def fixed_box(envelope, available, shapes=SHAPES):
    west, south, east, north = envelope
    for w, h in shapes:
        x = round(((west + east - w) / 2) / 50) * 50
        y = round(((south + north - h) / 2) / 50) * 50
        if min(west - x, south - y, x + w - east, y + h - north) < MARGIN_M:
            continue
        tiles = tuple(product(range(x//1000, (x+w-1)//1000 + 1), range(y//1000, (y+h-1)//1000 + 1)))
        if set(tiles) <= available:
            return (x, y, x+w, y+h), tiles
    return None


def load_campaign(path, terrains):
    camera = read_columns(path / TABLES[0], ("index", "timestamp"), np.int64)
    codes = tuple(dict.fromkeys(("111", "112", "511", "512", *(c for t in terrains for c in t.codes))))
    coverage = read_columns(path / TABLES[1], ("image_index", *codes), np.int64)
    footprint = read_columns(path / TABLES[2], ("image_index", *CORNERS), np.float64)
    ids = camera[:, 0]
    if (np.diff(ids) <= 0).any() or len(ids) < 651:
        raise ValueError("Unexpected camera frame index sequence")
    counts = np.zeros((len(ids), len(codes)), dtype=np.int32)
    pos = np.searchsorted(ids, coverage[:, 0]).clip(0, len(ids)-1)
    same = ids[pos] == coverage[:, 0]
    counts[pos[same]] = coverage[same, 1:]
    extent = np.full((len(ids), 4), np.nan)
    pos = np.searchsorted(ids, footprint[:, 0]).clip(0, len(ids)-1)
    same = ids[pos] == footprint[:, 0]
    points = footprint[same, 1:]
    x, y = points[:, ::2], points[:, 1::2]
    extent[pos[same]] = np.column_stack((x.min(axis=1), y.min(axis=1), x.max(axis=1), y.max(axis=1)))
    return camera, {code: counts[:, i] for i, code in enumerate(codes)}, extent


def candidates(campaign, camera, counts, footprint, terrain, available, seconds, shapes=SHAPES, excluded=()):
    ids, time = camera.T
    span = round(seconds*STEP)
    primary = sum(counts[k] for k in terrain.codes) / PIXELS
    keep = (primary >= terrain.minimum) & np.isfinite(footprint).all(axis=1)
    if terrain.continuous_urban_limit is not None:
        keep &= counts["111"] <= terrain.continuous_urban_limit*PIXELS
    allowed_steps = (np.diff(ids) == 1) & (np.diff(time) >= 19_000) & (np.diff(time) <= 21_000)
    for start in np.flatnonzero(keep & (ids % STEP == 0)):
        stop = start+span
        if stop >= len(ids) or start//10000 != stop//10000 or not keep[start:stop+1].all():
            continue
        if not allowed_steps[start:stop].all() or np.max(np.abs(np.diff(time[start:stop+1:STEP])-1_000_000)) > 1000:
            continue
        first, last = int(ids[start]), int(ids[stop])
        if any(c.campaign == campaign and first <= c.last and c.first <= last for c in excluded):
            continue
        fp = footprint[start:stop+1]
        west, south = fp[:, :2].min(axis=0)
        east, north = fp[:, 2:].max(axis=0)
        mapped = fixed_box((west, south, east, north), available, shapes)
        if mapped is None:
            continue
        bounds, tiles = mapped
        part = primary[start:stop+1]
        yield {"terrain": terrain.name, "campaign": campaign, "first": first, "last": last,
               "chunk": int(start//10000), "bounds": bounds, "tiles": tiles, "seconds": seconds,
               "minimum_share": round(float(part.min()), 6), "median_share": round(float(np.median(part)), 6),
               "maximum_share": round(float(part.max()), 6), "all_primary_samples": int((part[::STEP] == 1).sum()),
               "start_timestamp_us": int(time[start])}


def draw_each(results, seed):
    """Draw uniformly from eligible start times within each terrain, not by purity."""
    rng = Random(seed)
    selected = {}
    for name in sorted(results):
        items = sorted(results[name], key=lambda r: (r["campaign"], r["first"]))
        if not items:
            raise ValueError(f"No eligible random-draw candidates for {name}")
        selected[name] = {"eligible_starts": len(items), "selected": rng.choice(items)}
    return selected


def scan(cache, seconds, names, campaigns, seed=None, output=None):
    if output is not None and output.exists():
        raise FileExistsError(output)
    maps = common_map_tiles(cache)
    if not maps:
        raise ValueError("No map tiles in the intersection of the NRW catalogs")
    scenes = [TERRAINS[name] for name in names]
    results = {name: [] for name in names}
    # Build the smallest supported map for each clip, but do not exclude a
    # terrain class just because its camera footprints need a larger map.
    shapes = SHAPES
    # Do not re-draw the original targeted clips. Random cases remain in the same
    # draw population when the committed experiment is later reproduced.
    excluded = [c for c in CASES.values() if c.terrain == FOREST or (seed is not None and not c.name.startswith("random-"))]
    for campaign in campaigns:
        path = cache if campaign == CAMPAIGNS[0] else cache / campaign
        camera, cover, footprint = load_campaign(path, scenes)
        for scene in scenes:
            items = list(candidates(campaign, camera, cover, footprint, scene, maps, seconds, shapes, excluded))
            results[scene.name].extend(items)
            print(campaign, scene.name, len(items), flush=True)
    if seed is not None:
        picked = draw_each(results, seed)
        for name, item in picked.items():
            print(name, item, flush=True)
        if output is not None:
            write_json(output, {"schema": "ltc-terrain-random-selection-v1", "seed": seed, "seconds": seconds,
                                "campaigns": list(campaigns), "search_shapes_m": shapes, "map_margin_m": MARGIN_M,
                                "rule": "uniform among eligible 1 Hz start indices in each terrain, no purity ranking",
                                "excluded_clips": [c.name for c in excluded],
                                "minimum_class_share": {s.name: s.minimum for s in scenes},
                                "draws": picked})
        return
    for name, items in results.items():
        def order(item):
            x0, y0, x1, y1 = item["bounds"]
            area = (x1-x0)*(y1-y0)
            return area, len(item["tiles"]), -item["minimum_share"], item["campaign"], item["first"]

        selected = []
        for row in sorted(items, key=order):
            # Keep suggestions geographically distinct, not overlapping seconds of the same scene.
            x0, y0, x1, y1 = row["bounds"]
            if any(a < x1 and b < y1 and x0 < c and y0 < d for a, b, c, d in selected):
                continue
            selected.append(row["bounds"])
            print(name, row, flush=True)
            if len(selected) == 8:
                break


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--seconds", type=int, choices=(8, 10, 13), default=13)
    parser.add_argument("--terrain", nargs="+", choices=TERRAINS, default=["suburb", "urban", "water"])
    parser.add_argument("--campaign", nargs="+", choices=CAMPAIGNS, default=CAMPAIGNS)
    parser.add_argument("--seed", type=int, help="Randomly draw one eligible clip per terrain class")
    parser.add_argument("--out", type=Path, help="Store the random draw and candidate counts")
    a = parser.parse_args()
    if a.out is not None and a.seed is None:
        parser.error("--out requires --seed")
    scan(a.cache, a.seconds, a.terrain, a.campaign, a.seed, a.out)
