"""Stage13 cross-season evaluation runner (forest summer/winter + suburb 3 seasons).

Defaults point at the prepared temp workspace:
  <LOCALAPPDATA>/Temp/opencode/trailfix-ltc
"""
from __future__ import annotations

from argparse import ArgumentParser
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lab.ltc import ltc_stage11_eval as ev
from lab.ltc import ltc_forest_vision as fv
from lab.ltc.ltc_forest_cases import (
    CASES, FOREST_LONG, FOREST_LONG_TERRAIN, MAP_CRS, ORIGINAL, SUBURB, SUBURB_LONG,
)
from lab.ltc.ltc_forest_cases import ForestCase
from lab.ltc.ltc_forest_score import error_stats

TEMP_DEFAULT = Path(os.environ.get("LOCALAPPDATA", "")) / "Temp" / "opencode" / "trailfix-ltc"

CROSS_CASES = {
    "forest_long_31s": {"base": "forest_long_31s", "trim12": True},
    "forest_summer_11s": {"base": "forest_summer_11s", "trim12": False},
    "suburb_long_31s": {"base": "suburb_long_31s", "trim12": True},
    "suburb_summer_11s": {"base": "suburb_summer_11s", "trim12": False},
    "suburb_winter_11s": {"base": "suburb_winter_11s", "trim12": False},
}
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


def visual_filename(case: str) -> str:
    return f"{case}_stage13_visual.json"


def row_visual_status(path: Path) -> dict:
    rows = json.loads(path.read_text(encoding="utf-8"))["rows"]
    status = {}
    modes = {}
    for r in rows:
        status[r["status"]] = status.get(r["status"], 0) + 1
        for c in r.get("candidates") or []:
            m = c.get("acceptance_mode")
            modes[m] = modes.get(m, 0) + 1
    return {"rows": len(rows), "status": status, "modes": modes,
            "latency_s": round(sum(float(r.get("latency_ms") or 0) for r in rows) / 1000.0, 1)}


def run_stage13_visual(case: str, args, se2_model: Path | None) -> Path:
    out = args.assets / visual_filename(case)
    data = args.cache / case
    if out.exists() and not args.force_visual:
        print(f"[visual] {case}: exists, skip ({out})", flush=True)
        return out
    prior = args.assets / f"{case}_causal_prior.json"
    prior_arg = prior if prior.exists() else None
    base_key = CROSS_CASES[case]["base"]
    cache_dir = args.cache / ("ref-cache-forest_long_31s" if case == "forest_summer_11s"
                              else "ref-cache-suburb_long_31s" if case in ("suburb_summer_11s", "suburb_winter_11s")
                              else f"ref-cache-{base_key}")
    if not cache_dir.is_dir():
        cache_dir = None
    cfg = fv.AdaptiveAcceptance(enabled=True, require_centre_in=False)
    cascade = bool(se2_model is not None and se2_model.exists())
    if not cascade:
        print("[visual] SE2-LoFTR ONNX not found; running without cascade", flush=True)
    print(f"[visual] {case}: data={data} prior={prior_arg} cache_dir={cache_dir} cascade={cascade}", flush=True)
    t0 = time.perf_counter()
    fv.estimate(
        data, args.models, out, args.threads,
        cache_dir=cache_dir, prior_trajectories=prior_arg,
        adaptive=cfg, merge_tile_correspondences=True,
        dsm_sigma_m=args.dsm_sigma_m,
        cascade_se2_loftr=cascade, se2_model=se2_model if cascade else None,
        cascade_on_low_hull=0.12,
    )
    print(f"[visual] {case}: done in {time.perf_counter()-t0:.1f}s -> {out}", flush=True)
    return out


def metrics_from_errors(errors, trim12: bool):
    vals = [e for e in errors[:12] if e is not None] if trim12 else [e for e in errors if e is not None]
    if not vals:
        return {"outputs": 0}
    s = error_stats(vals)
    return {"outputs": len(vals), "rmse_m": round(s["rmse_m"], 2),
            "median_m": round(s["median_m"], 2), "p95_m": round(s["p95_m"], 2),
            "max_m": round(s["max_m"], 2),
            "within_m": {str(m): sum(e <= m for e in vals) for m in (5, 10, 25)}}


def run_eval(case: str, visual_label: str, visual: str, config: str,
             use_info: bool, use_mh: bool, args, trim12: bool):
    spec = ev.EvalCase(f"{case}__{visual_label}", case, case, visual, None,
                       f"ins-slice-{case}.csv")
    result = ev.run_case(spec, args.cache, args.assets, args.assets,
                         use_info_matrix=use_info, use_multi_hypothesis=use_mh)
    errors = result["errors_m"]
    metrics = result["metrics"] if not trim12 else metrics_from_errors(errors, True)
    out = {
        "case": case, "visual_label": visual_label, "visual_file": visual,
        "config": config, "trim12": trim12, "metrics": metrics,
        "errors_m": errors[:12] if trim12 else errors,
        "stage13": result.get("stage13"),
    }
    out_path = args.out / f"{case}__{visual_label}__{config}.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    m = metrics
    print(f"[eval] {case:18s} {visual_label:8s} {config:7s} out={m.get('outputs')} "
          f"rmse={m.get('rmse_m')} med={m.get('median_m')} p95={m.get('p95_m')} "
          f"max={m.get('max_m')} within={m.get('within_m')}", flush=True)
    return metrics


def main() -> None:
    p = ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=TEMP_DEFAULT)
    p.add_argument("--models", type=Path, default=None)
    p.add_argument("--assets", type=Path, default=None)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--dsm-sigma-m", type=float, default=1.5)
    p.add_argument("--se2-model", type=Path, default=None)
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--force-visual", action="store_true")
    args = p.parse_args()
    args.models = args.models or args.cache
    args.assets = args.assets or (args.cache / "long_assets")
    args.out = args.out or (args.cache / "stage13_cross_season_eval")
    args.out.mkdir(parents=True, exist_ok=True)
    se2_model = args.se2_model if args.se2_model is not None else args.models / "se2_loftr.onnx"

    summary = {}
    for case, meta in CROSS_CASES.items():
        if not args.eval_only:
            run_stage13_visual(case, args, se2_model)
        stage13_vis = visual_filename(case)
        if not (args.assets / stage13_vis).exists():
            raise SystemExit(f"missing stage13 visual: {args.assets / stage13_vis}")
        baseline_vis = f"{case}-visual.json"
        visual_options = [("stage13", stage13_vis)]
        if (args.assets / baseline_vis).exists():
            visual_options.insert(0, ("baseline", baseline_vis))
        for label, vis in visual_options:
            vpath = args.assets / vis
            status = row_visual_status(vpath)
            for config, use_info, use_mh in (
                ("base", False, False), ("info", True, False), ("info_mh", True, True),
            ):
                key = f"{case}__{label}__{config}"
                metrics = run_eval(case, label, vis, config, use_info, use_mh, args, meta["trim12"])
                summary[key] = {"metrics": metrics, "visual_status": status}

    (args.out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[done] wrote {args.out / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
