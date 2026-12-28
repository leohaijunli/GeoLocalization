"""Stage13 long-scene visual + fusion ablation runner.

Usage examples:
  python run_stage13_long_ablation.py --cache <cache> --models <models> \
      --assets <long_assets> --out <out> --case water_long_31s --include-baseline-visual
  python run_stage13_long_ablation.py ... --eval-only --include-baseline-visual
"""
from __future__ import annotations

from argparse import ArgumentParser
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lab.ltc import ltc_stage11_eval as ev
from lab.ltc.ltc_forest_cases import CASES

LONG_CASES = ("forest_long_31s", "water_long_31s", "suburb_long_31s")
EVAL_CONFIGS = (
    ("base", False, False),
    ("info", True, False),
    ("info_mh", True, True),
)


def visual_filename(case: str) -> str:
    return f"{case}_stage13_visual.json"


def run_visual(case: str, args, se2_model: Path | None) -> Path:
    data = args.cache / case
    out = args.assets / visual_filename(case)
    if out.exists() and not args.force_visual:
        print(f"[visual] {case}: exists, skip ({out})", flush=True)
        return out
    cmd = [
        sys.executable, "-m", "lab.ltc.ltc_forest_vision",
        "--data", str(data), "--models", str(args.models), "--out", str(out),
        "--threads", str(args.threads),
        "--adaptive-acceptance", "--adaptive-no-centre-in",
        "--merge-tile-correspondences", "--dsm-sigma-m", str(args.dsm_sigma_m),
    ]
    prior = args.assets / f"{case}_causal_prior.json"
    if prior.exists():
        cmd += ["--prior-trajectories", str(prior)]
    tile_cache = args.tile_cache
    if tile_cache is None:
        candidate = args.cache / f"ref-cache-{case}"
        if candidate.is_dir():
            tile_cache = candidate
    if tile_cache is not None:
        cmd += ["--cache-dir", str(tile_cache)]
    if se2_model is not None and se2_model.exists():
        cmd += ["--cascade-se2-loftr", "--se2-model", str(se2_model), "--cascade-low-hull", "0.12"]
    else:
        print("[visual] SE2-LoFTR ONNX not found; running without cascade", flush=True)
    print("[visual] " + " ".join(cmd), flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(ROOT))
    if proc.returncode != 0:
        raise SystemExit(f"visual replay failed for {case} (exit {proc.returncode})")
    print(f"[visual] {case}: done in {time.perf_counter()-t0:.1f}s -> {out}", flush=True)
    return out


def make_spec(case: str, visual: str) -> ev.EvalCase:
    return ev.EvalCase(f"{case}__{visual}", case, case, visual, None, f"ins-slice-{case}.csv")


def run_eval_case(case: str, visual_label: str, visual: str, config: str,
                  use_info: bool, use_mh: bool, args) -> dict:
    spec = make_spec(case, visual)
    t0 = time.perf_counter()
    result = ev.run_case(
        spec, args.cache, args.assets, args.assets,
        use_info_matrix=use_info, use_multi_hypothesis=use_mh,
    )
    result["stage13_run"] = {
        "visual_label": visual_label, "visual_file": visual,
        "config": config, "use_info_matrix": use_info,
        "use_multi_hypothesis": use_mh,
    }
    out_path = args.out / f"{case}__{visual_label}__{config}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    m = result["metrics"]
    print(f"[eval] {case:16s} {visual_label:14s} {config:7s} "
          f"out={m.get('outputs')} rmse={m.get('rmse_m')} med={m.get('median_m')} "
          f"p95={m.get('p95_m')} max={m.get('max_m')} within={m.get('within_m')} "
          f"t={time.perf_counter()-t0:.1f}s", flush=True)
    return result


def main() -> None:
    p = ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--case", action="append", choices=LONG_CASES)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--dsm-sigma-m", type=float, default=1.5)
    p.add_argument("--tile-cache", type=Path, default=None)
    p.add_argument("--se2-model", type=Path, default=None)
    p.add_argument("--include-baseline-visual", action="store_true")
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--force-visual", action="store_true")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cases = tuple(args.case) if args.case else LONG_CASES
    se2_model = args.se2_model if args.se2_model is not None else args.models / "se2_loftr.onnx"

    summary = {}
    for case in cases:
        if case not in CASES:
            raise SystemExit(f"unknown case {case}")
        if not args.eval_only:
            run_visual(case, args, se2_model)
        stage13_visual = visual_filename(case)
        if not (args.assets / stage13_visual).exists():
            raise SystemExit(f"missing Stage13 visual: {args.assets / stage13_visual}")
        visuals = [("stage13", stage13_visual)]
        baseline_visual = f"{case}-visual.json"
        if args.include_baseline_visual:
            if (args.assets / baseline_visual).exists():
                visuals.insert(0, ("baseline", baseline_visual))
            else:
                print(f"[eval] baseline visual missing for {case}: {baseline_visual}", flush=True)
        for visual_label, visual in visuals:
            for config, use_info, use_mh in EVAL_CONFIGS:
                key = f"{case}__{visual_label}__{config}"
                summary[key] = run_eval_case(
                    case, visual_label, visual, config, use_info, use_mh, args,
                )["metrics"]

    (args.out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[done] wrote {args.out / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
