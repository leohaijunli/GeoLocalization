"""Freeze independent LTC groups from staged manifests, then compare matched runs."""
import argparse
from collections import defaultdict
from datetime import date
import itertools
import json
from pathlib import Path
import numpy as np

from lab.ltc.io_utils import fingerprint, write_json

ROOT = Path(__file__).resolve().parents[1]
DEV = set(json.loads((ROOT / "configs/development.json").read_bytes())) | {
    "forest01", "forest02", "forest03", "urban01", "suburb01", "water01",
    "random-water01", "random-urban01", "random-suburb01", "suburb_autumn_11s", "forest_winter_11s"}


def read_clip(path):
    data = json.loads(path.read_bytes())
    frames = data["camera"]["frames"]
    b = data["map_bounds"]
    if (not frames or data.get("map_crs", "EPSG:25832") != "EPSG:25832"
            or not (b[0] < b[2] and b[1] < b[3])):
        raise ValueError(f"Invalid manifest {path}")
    return dict(name=path.parent.name, day=date.fromisoformat(data["campaign"][:10]).isoformat(),
                bounds=b, frames=len(frames), terrain=data.get("primary_terrain", "forest"),
                digest=fingerprint(path), hashes={f["sha256"] for f in frames})


def linked(x, y, spatial=False):
    a, b = x["bounds"], y["bounds"]
    overlaps = all(max(a[i], b[i]) < min(a[i+2], b[i+2]) for i in (0, 1))
    return (not spatial and x["day"] == y["day"]) or overlaps or bool(x["hashes"] & y["hashes"])


def groups(clips, spatial=False):
    pending = {c["name"]: c for c in clips}
    result = {}
    while pending:
        seed = min(pending)
        stack = [pending.pop(seed)]
        while stack:
            c = stack.pop()
            result[c["name"]] = seed
            for name, other in list(pending.items()):
                if linked(c, other, spatial):
                    stack.append(pending.pop(name))
    return result


def freeze(cache, splits, out, spatial=False):
    assignments = {}
    for split in ("development", "calibration", "test"):
        names = json.loads((splits / (split + ".json")).read_bytes())
        if not isinstance(names, list) or not names:
            raise ValueError(f"Empty or invalid {split}")
        for name in names:
            if not name or name == ".." or Path(name).name != name or name in assignments:
                raise ValueError(f"Invalid or repeated clip {name}")
            if name in DEV and split != "development":
                raise ValueError(f"Previously examined clip {name}")
            assignments[name] = split
    missing = set(json.loads((ROOT / "configs/development.json").read_bytes())) - assignments.keys()
    if missing:
        raise ValueError(f"Missing development controls {missing}")
    for name in DEV:
        if (cache / name / "inputs.json").is_file():
            assignments.setdefault(name, "development")
    clips = [read_clip(cache / name / "inputs.json") for name in assignments]
    for a, b in itertools.combinations(clips, 2):
        if assignments[a["name"]] != assignments[b["name"]] and linked(a, b, spatial):
            raise ValueError(f"Shared day, map area or image: {a['name']} and {b['name']}")
    ids = groups(clips, spatial)
    reused = sorted({a["day"] for a, b in itertools.combinations(clips, 2)
                     if a["day"] == b["day"] and assignments[a["name"]] != assignments[b["name"]]})
    for clip in clips:
        clip.pop("hashes")
        clip.update(group=ids[clip["name"]], split=assignments[clip["name"]])
    write_json(out, dict(clips=clips, shared_days=reused, spatial_only=spatial, config=fingerprint(ROOT / "configs/geofusion.json")))


def paired_ci(pairs, seed=2026):
    by_group = defaultdict(list)
    for group, difference in pairs:
        by_group[group].append(difference)
    means = np.array([np.mean(v) for v in by_group.values()])
    if not len(means):
        raise ValueError("No pairs")
    result = dict(groups=len(means), delta_success10_pp=float(100 * means.mean()), ci95_pp=None)
    if len(means) >= 2:
        draws = np.random.default_rng(seed).choice(means, (5000, len(means))).mean(axis=1)
        result["ci95_pp"] = np.percentile(100 * draws, [2.5, 97.5]).tolist()
    return result


def compare(plan, left, right):
    data = json.loads(plan.read_bytes())
    reference = None
    pairs, details = [], []
    for c in data["clips"]:
        if c["split"] != "test":
            continue
        rows = [json.loads((root / (c["name"] + ".json")).read_bytes()) for root in (left, right)]
        a, b = rows
        for r in rows:
            if (r["case"] != c["name"] or r["inputs"]["inputs.json"] != c["digest"]
                    or len(r["jobs"]) != c["frames"] or r["protocol_hash"] != fingerprint(plan)):
                raise ValueError(f"Unmatched test clip {c['name']}")
        for key in ("inputs", "models", "code", "reference_hash", "provider", "runtime", "delay_s"):
            if a[key] != b[key]:
                raise ValueError(f"Unmatched {key}")
        signature = [r["config"] for r in rows] + [a[k] for k in ("models","code","provider","runtime","delay_s")]
        if reference is not None and signature != reference:
            raise ValueError("Mixed experiment conditions")
        reference = signature
        delta = a["success10"] - b["success10"]
        pairs.append((c["group"], delta))
        details.append(dict(case=c["name"], group=c["group"], terrain=c["terrain"],
                            day=c["day"], delta_success10_pp=100*delta))
    return dict(left=str(left), right=str(right), cases=details, **paired_ci(pairs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action, fields in (("freeze", ("cache","splits","out")), ("compare", ("plan","left","right","out"))):
        cli = sub.add_parser(action)
        if action == "freeze":
            cli.add_argument("--spatial", action="store_true", help="Allow shared dates, report them explicitly")
        for field in fields:
            cli.add_argument("--" + field, type=Path, required=True)
    args = parser.parse_args()
    if args.action == "freeze":
        freeze(args.cache, args.splits, args.out, args.spatial)
    else:
        write_json(args.out, compare(args.plan, args.left, args.right))
