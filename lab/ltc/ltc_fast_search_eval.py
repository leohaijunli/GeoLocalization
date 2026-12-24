"""Evaluate the opt-in fast-search shortcuts against frozen Stage13 visuals.

Runs ``ltc_forest_vision.estimate(..., fast_search=True)`` on the long and
cross-season LTC clips, then compares each frame against the frozen Stage 13
visual JSON (status, camera pose, inliers, searched rotations, pairs, latency).

The fast-search switches are default-off in the core module; this runner only
exercises them for the ablation.  Frozen files are never overwritten: fast
outputs go under ``--out``.
"""

from __future__ import annotations

from argparse import ArgumentParser
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lab.ltc import ltc_forest_vision as fv
from lab.ltc.ltc_forest_cases import (
    CASES, FOREST_LONG, FOREST_LONG_TERRAIN, SUBURB, SUBURB_LONG,
)
from lab.ltc.ltc_forest_cases import ForestCase

TEMP_DEFAULT = Path(os.environ.get("LOCALAPPDATA", "")) / "Temp" / "opencode" / "trailfix-ltc"

# Same cross-season cases as run_stage13_cross_season.py.
INJECTED = {
    "forest_summer_11s": ForestCase(
        "forest_summer_11s", "2022-06-10-10-42-22", 167600, 168150, 5,
        FOREST_LONG.bounds, FOREST_LONG.tiles, FOREST_LONG_TERRAIN),
    "suburb_summer_11s": ForestCase(
        "suburb_summer_11s", "2022-06-14-10-16-48", 215700, 216250, 12,
        SUBURB_LONG.bounds, SUBURB_LONG.tiles, SUBURB),
    "suburb_winter_11s": ForestCase(
        "suburb_winter_11s", "2024-01-29-12-31-01", 163900, 164450, 13,
        SUBURB_LONG.bounds, SUBURB_LONG.tiles, SUBURB),
}
for _name, _case in INJECTED.items():
    CASES[_name] = _case

CASE_CACHE = {
    "forest_long_31s": "ref-cache-forest_long_31s",
    "water_long_31s": "ref-cache-water_long_31s",
    "suburb_long_31s": "ref-cache-suburb_long_31s",
    "forest_summer_11s": "ref-cache-forest_long_31s",
    "suburb_summer_11s": "ref-cache-suburb_long_31s",
    "suburb_winter_11s": "ref-cache-suburb_long_31s",
}
ALL_CASES = tuple(CASE_CACHE)


def compare(frozen_path: Path, fast_path: Path) -> dict:
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    fast = json.loads(fast_path.read_text(encoding="utf-8"))
    fr = {r["frame"]: r for r in frozen["rows"]}
    fa = {r["frame"]: r for r in fast["rows"]}
    frames = [r["frame"] for r in frozen["rows"]]
    rows = []
    for f in frames:
        a, b = fr[f], fa[f]
        pa = (a.get("camera_pose") or {}).get("enu_m")
        pb = (b.get("camera_pose") or {}).get("enu_m")
        dpos = None
        if pa and pb:
            dpos = float(((pa[0] - pb[0]) ** 2 + (pa[1] - pb[1]) ** 2) ** 0.5)
        rows.append({
            "frame": f,
            "status_frozen": a["status"], "status_fast": b["status"],
            "status_same": a["status"] == b["status"],
            "dpos_m": dpos,
            "inliers_frozen": a.get("max_pnp_inliers", 0),
            "inliers_fast": b.get("max_pnp_inliers", 0),
            "rotations_frozen": len(a.get("searched_rotations") or []),
            "rotations_fast": len(b.get("searched_rotations") or []),
            "pairs_frozen": a.get("pairs_evaluated", 0),
            "pairs_fast": b.get("pairs_evaluated", 0),
            "latency_frozen_s": round(float(a.get("latency_ms") or 0) / 1000, 2),
            "latency_fast_s": round(float(b.get("latency_ms") or 0) / 1000, 2),
        })
    tot_f = sum(r["latency_frozen_s"] for r in rows)
    tot_n = sum(r["latency_fast_s"] for r in rows)
    dpos = [r["dpos_m"] for r in rows if r["dpos_m"] is not None]
    return {
        "frames": len(rows),
        "same_status": sum(r["status_same"] for r in rows),
        "pose_comparable": len(dpos),
        "max_dpos_m": round(max(dpos), 3) if dpos else None,
        "median_dpos_m": round(sorted(dpos)[len(dpos) // 2], 3) if dpos else None,
        "latency_frozen_s": round(tot_f, 2),
        "latency_fast_s": round(tot_n, 2),
        "speedup": round(tot_f / tot_n, 3) if tot_n else None,
        "rows": rows,
    }


def main() -> None:
    p = ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=TEMP_DEFAULT)
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cases", nargs="+", default=list(ALL_CASES), choices=ALL_CASES)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--dsm-sigma-m", type=float, default=1.5)
    p.add_argument("--early-exit", action="store_true", default=True)
    p.add_argument("--no-early-exit", dest="early_exit", action="store_false")
    p.add_argument("--prior-heading-fallback-only", action="store_true", default=True)
    p.add_argument("--no-prior-heading-fallback-only", dest="prior_heading_fallback_only",
                   action="store_false")
    p.add_argument("--prune-global-pairs", action="store_true", default=False)
    p.add_argument("--prune-top-k", type=int, default=None)
    p.add_argument("--suffix", default="_fast", help="Output filename suffix (default _fast)")
    p.add_argument("--force", action="store_true", help="Re-run even if fast output exists")
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    cfg = fv.AdaptiveAcceptance(enabled=True, require_centre_in=False)
    summary = []
    for case in args.cases:
        data = args.cache / case
        out = args.out / f"{case}{args.suffix}.json"
        prior = args.cache / "long_assets" / f"{case}_causal_prior.json"
        prior_arg = prior if prior.exists() else None
        cache_dir = args.cache / CASE_CACHE[case]
        if out.exists() and not args.force:
            print(f"[fast] {case}: exists, skip ({out})", flush=True)
        else:
            t0 = time.perf_counter()
            fv.estimate(
                data, args.models, out, args.threads,
                cache_dir=cache_dir if cache_dir.is_dir() else None,
                prior_trajectories=prior_arg,
                adaptive=cfg, merge_tile_correspondences=True,
                dsm_sigma_m=args.dsm_sigma_m,
                early_exit_on_strict=args.early_exit,
                prior_heading_fallback_only=args.prior_heading_fallback_only,
                prune_global_pairs=args.prune_global_pairs,
                prune_top_k=args.prune_top_k,
            )
            print(f"[fast] {case}: done in {time.perf_counter()-t0:.1f}s -> {out}", flush=True)
        frozen = args.cache / "long_assets" / f"{case}_stage13_visual.json"
        if frozen.exists():
            report = compare(frozen, out)
            report["case"] = case
            summary.append(report)
            print(f"[cmp] {case}: frames={report['frames']} same_status={report['same_status']} "
                  f"max_dpos_m={report['max_dpos_m']} median_dpos_m={report['median_dpos_m']} "
                  f"latency {report['latency_frozen_s']}s -> {report['latency_fast_s']}s "
                  f"speedup={report['speedup']}x", flush=True)
    out_json = args.out / f"fast_search_summary{args.suffix}.json"
    out_json.write_text(json.dumps({"cases": summary}, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8")
    print(f"Summary: {out_json}", flush=True)


if __name__ == "__main__":
    main()