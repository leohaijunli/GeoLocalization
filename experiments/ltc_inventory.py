"""Download only LTC selection metadata and screen non-overlapping 1 Hz windows."""
import argparse
import csv
from pathlib import Path
import numpy as np
from lab.ltc.ltc_forest_inputs import fetch_file
from lab.ltc.ltc_scene_selection import load_campaign, PIXELS, STEP, TERRAINS
from lab.ltc.ltc_forest_cases import CASES

INDEX = Path(__file__).resolve().parents[1] / "configs/ltc/campaigns.csv"


def windows(campaign, camera, cover, extent, seconds):
    n = STEP * seconds
    keys = list(TERRAINS)
    frac = np.column_stack([sum(cover[k] for k in TERRAINS[name].codes) / PIXELS for name in keys])
    for start in range(0, len(camera)-n, n+STEP):
        block = slice(start, start+n+1)
        ids, stamps = camera[block].T
        if (np.any(np.diff(ids) != 1) or np.any(abs(np.diff(stamps)-20000) > 1000)
                or np.any(abs(np.diff(stamps[::STEP])-1000000) > 1000)):
            continue
        footprint = extent[block]
        if not np.isfinite(footprint).all():
            continue
        x, y = np.floor(footprint[:, :2].min(axis=0)-70).astype(int)
        u, v = np.ceil(footprint[:, 2:].max(axis=0)+70).astype(int)
        if any(x < c.bounds[2] and y < c.bounds[3] and u > c.bounds[0] and v > c.bounds[1]
               for c in CASES.values()):
            continue
        means = frac[block].mean(axis=0)
        best = int(means.argmax())
        terrain = keys[best] if means[best] >= TERRAINS[keys[best]].minimum else "mixed_other"
        yield [campaign, ids[0], ids[-1], seconds+1, terrain, x, y, u, v, *means.round(4)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--campaign", action="append")
    p.add_argument("--seconds", type=int, default=60)
    p.add_argument("--fetch", action="store_true")
    args = p.parse_args()
    if args.seconds < 1 or args.out.exists():
        p.error("Use a positive duration and a fresh output path")
    with INDEX.open() as f:
        entries = list(csv.DictReader(f))
    if set(args.campaign or []) - {r["campaign"] for r in entries}:
        p.error("Unknown LTC campaign")
    rows = []
    for entry in entries:
        campaign = entry["campaign"]
        if args.campaign and campaign not in args.campaign:
            continue
        folder = args.cache / campaign
        if args.fetch:
            folder.mkdir(parents=True, exist_ok=True)
            for key in ("camera","coverage","footprints"):
                url = entry[key]
                fetch_file(url, folder / url.split("/")[-1], 200_000_000)
        camera, cover, extent = load_campaign(folder, list(TERRAINS.values()))
        rows.extend(windows(campaign, camera, cover, extent, args.seconds))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["campaign","first","last","queries","terrain","west","south","east","north",
                         *[k+"_mean" for k in TERRAINS]])
        writer.writerows(rows)
    print(len(rows), "candidate windows before map and split validation")


if __name__ == "__main__":
    main()
