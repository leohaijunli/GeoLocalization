"""Stage 13.3 verification runner.

Two checks for the Stage 13.3 patch:

1) ``--verify-speed-gate`` (no ONNX models required)
   Re-evaluates all existing prepared clips (Stage 11 short/long cases plus
   cross-season clips) with ``max_refit_speed_mps`` = 60 vs 70, using the
   frozen visual JSONs.  Reports base and +info ESKF results and flags any
   regression when moving the refit speed gate from 60 to 70 m/s.

2) ``--verify-merge`` (requires --models)
   Regenerates Stage 13.3 conditional-merge visuals for
   ``suburb_winter_11s`` and ``water_long_31s`` (override with --case) using
   ``merge_skip_min_inliers`` (default: 3 * MIN_INLIERS = 60).  Joint PnP is
   skipped only when a strict single-tile pose reaches that inlier count.

Example (PowerShell):
    python run_stage13_3_verify.py `
      --cache <prepared_ltc_cache> `
      --assets <long_and_season_assets_dir> `
      --s11-assets lab/ltc/stage11_assets `
      --out <s13_3_verify_out> `
      --verify-speed-gate

    python run_stage13_3_verify.py `
      --cache <prepared_ltc_cache> `
      --models <raco_aliked_models_dir> `
      --assets <long_and_season_assets_dir> `
      --out <s13_3_verify_out> `
      --verify-merge
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np

from lab.ltc import ltc_forest_vision as fv
from lab.ltc.io_utils import fingerprint, write_json
from lab.ltc.ltc_forest_cases import MAP_CRS
from lab.ltc.ltc_stage11_eval import CASES_STAGE11, _select_visual_branch
from trailfix.core.map_store import MapStore
from trailfix.core.matcher import MIN_INLIERS, RaCoAlikedLightGlueMatcher, tile_bounds

from run_stage13_2_verify import _eval_visual_json, _fmt, _raw_audit

DEFAULT_MERGE_CASES = ("suburb_winter_11s", "water_long_31s")
LONG_AND_SEASON_SPEED_CASES = (
    "forest_long_31s",
    "water_long_31s",
    "suburb_long_31s",
    "suburb_winter_11s",
    "suburb_summer_11s",
    "forest_summer_11s",
)
STAGE11_SPEED_CASES = tuple(c.name for c in CASES_STAGE11)  # short frozen clips
ALL_MERGE_CASES = (
    "suburb_winter_11s",
    "water_long_31s",
    "forest_long_31s",
    "suburb_long_31s",
    "suburb_summer_11s",
    "forest_summer_11s",
)
CASE_TILE_CACHE = {
    "suburb_winter_11s": "ref-cache-suburb_long_31s",
    "suburb_long_31s": "ref-cache-suburb_long_31s",
    "suburb_summer_11s": "ref-cache-suburb_long_31s",
    "water_long_31s": "ref-cache-water_long_31s",
    "forest_long_31s": "ref-cache-forest_long_31s",
    "forest_summer_11s": "ref-cache-forest_long_31s",
}


def _case_tile_cache(case_name: str, args: argparse.Namespace) -> Path | None:
    if args.tile_cache is not None:
        return args.tile_cache
    name = CASE_TILE_CACHE.get(case_name)
    if name:
        candidate = args.cache / name
        if candidate.is_dir():
            return candidate
    return None


def _run_merge_vision(
    case_name: str,
    data_dir: Path,
    prior_path: Path | None,
    out_json: Path,
    meta_json: Path,
    args: argparse.Namespace,
    *,
    merge_only_on_weak: bool,
    merge_skip_min_inliers: int | None,
    dsm_sigma_m: float,
) -> float | None:
    if out_json.exists():
        elapsed_s = None
        if meta_json.exists():
            try:
                elapsed_s = json.loads(meta_json.read_text(encoding="utf-8")).get("elapsed_s")
            except Exception:
                elapsed_s = None
        print(f"[skip vision] {out_json.name} exists (elapsed={elapsed_s}s)", flush=True)
        return elapsed_s
    if args.models is None:
        raise ValueError("--models is required to run missing Stage 13.3 vision outputs")

    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    manifest = json.loads((data_dir / "inputs.json").read_bytes())
    map_info = json.loads((data_dir / "map.json").read_bytes())
    bounds = tuple(int(x) for x in map_info["bounds_m"])
    if tuple(int(x) for x in manifest["map_bounds"]) != bounds:
        raise ValueError(f"{case_name}: inputs.json and map.json bounds disagree")
    camera = json.loads((data_dir / "camera.json").read_bytes())
    frames = manifest["camera"]["frames"]

    matcher = RaCoAlikedLightGlueMatcher(args.models, args.threads)
    tile_cache = _case_tile_cache(case_name, args)
    store = MapStore(
        data_dir / "ortho.tif",
        data_dir / "dsm.tif",
        expected_crs=MAP_CRS,
        expected_bounds=bounds,
        expected_ortho_sha256=map_info["ortho"]["sha256"],
        expected_dsm_sha256=map_info["dsm"]["sha256"],
        cache_dir=tile_cache,
    )
    gray_map, affine = store.load_ortho()
    surface = store.load_surface()
    refs, cache_hit = store.load_or_extract_tiles(
        gray_map, affine, matcher, fv.TILE_METERS, fv.STRIDE_METERS, fv.TILE_MODEL_PX
    )
    boxes = tile_bounds(gray_map.shape, affine, fv.TILE_METERS, fv.STRIDE_METERS)

    priors = {}
    if prior_path is not None and prior_path.exists():
        ext = json.loads((data_dir / "extrinsics.json").read_bytes())
        priors = fv._load_causal_priors(
            str(prior_path), np.asarray(ext["T_bc"], float), np.array([*bounds[:2], 0.0])
        )

    adaptive = fv.AdaptiveAcceptance(enabled=True, require_centre_in=False)
    skip_eff = (3 * int(MIN_INLIERS) if merge_skip_min_inliers is None
                else int(merge_skip_min_inliers))
    print(
        f"[run vision] {case_name}/s13_3: frames={len(frames)} cache_hit={cache_hit} "
        f"priors={len(priors)} merge_only_on_weak={merge_only_on_weak} "
        f"merge_skip_min_inliers={skip_eff} dsm_sigma_m={dsm_sigma_m}",
        flush=True,
    )
    t0 = time.perf_counter()
    rows: list[dict[str, Any]] = []
    for row in frames:
        img_path = data_dir / f"{row['frame']}.png"
        if fingerprint(img_path) != row["sha256"]:
            raise ValueError(f"{case_name}: unexpected camera bytes for {img_path.name}")
        gray = cv2.imdecode(np.frombuffer(img_path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
        if gray is None or gray.shape != (camera["height"], camera["width"]):
            raise ValueError(f"{case_name}: unexpected dimensions for {img_path.name}")
        res = fv.visual_row(
            row, gray, refs, matcher, surface, camera, bounds,
            minimum_inliers=MIN_INLIERS, rotations=fv.ROTATIONS,
            prior=priors.get(row["frame"]), tile_boxes=boxes if priors else None,
            allow_fallback=True,
            allow_partial_geometry=args.allow_partial_geometry,
            min_pos_rank=2,
            use_pregate=False,
            adaptive=adaptive,
            merge_tile_correspondences=True,
            merge_only_on_weak=merge_only_on_weak,
            merge_skip_min_inliers=merge_skip_min_inliers,
            dsm_sigma_m=dsm_sigma_m,
        )
        rows.append(res)
        print(
            f"  {case_name}/s13_3 {res['frame']}: {res['status']} | "
            f"mode={res['search_mode']} | inl={res['max_pnp_inliers']}",
            flush=True,
        )

    elapsed_s = round(time.perf_counter() - t0, 2)
    write_json(out_json, {
        "schema": "ltc-stage13-3-visual-v1",
        "case": case_name,
        "label": "s13_3_cond_merge",
        "campaign": manifest.get("campaign"),
        "horizontal_crs": MAP_CRS,
        "bounds_m": list(bounds),
        "elapsed_s": elapsed_s,
        "method": {
            "merge_tile_correspondences": True,
            "merge_only_on_weak": merge_only_on_weak,
            "merge_skip_min_inliers": skip_eff,
            "dsm_sigma_m": dsm_sigma_m,
            "require_centre_in": False,
        },
        "status_counts": _status_counts(rows),
        "rows": rows,
    })
    meta_json.write_text(json.dumps({
        "case": case_name,
        "label": "s13_3_cond_merge",
        "elapsed_s": elapsed_s,
        "merge_only_on_weak": merge_only_on_weak,
        "merge_skip_min_inliers": skip_eff,
        "dsm_sigma_m": dsm_sigma_m,
    }, indent=2), encoding="utf-8")
    print(f"[done vision] {case_name}/s13_3: {elapsed_s:.2f}s | {_status_counts(rows)}", flush=True)
    return elapsed_s


def _status_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        status = str(row.get("status", "unknown"))
        counts[status] = counts.get(status, 0) + 1
    return counts


def _speed_cases(args: argparse.Namespace) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    # Stage 11 short frozen clips (forest01, suburb01, urban01, forest02, water_base, water_landmark).
    for spec in CASES_STAGE11:
        if spec.name in LONG_AND_SEASON_SPEED_CASES:
            continue
        data_dir = args.cache / spec.data_subdir
        assets_dir = args.s11_assets if (args.s11_assets / spec.visual).exists() else args.assets
        ins_path = assets_dir / spec.ins
        if not ins_path.exists():
            ins_path = args.assets / spec.ins
        if not data_dir.exists() or not ins_path.exists():
            print(f"[skip speed] {spec.name}: missing data ({data_dir}) or INS ({ins_path})")
            continue
        visual, branch, water_med = _select_visual_branch(data_dir, assets_dir, spec)
        if not visual.exists():
            print(f"[skip speed] {spec.name}: missing visual {visual}")
            continue
        cases.append({
            "name": spec.name,
            "data_dir": data_dir,
            "visual": visual,
            "ins": ins_path,
            "branch": branch,
            "water_med": round(float(water_med), 3),
        })
    # Long / cross-season clips: prefer the current Stage 13 visual when prepared,
    # otherwise fall back to the baseline visual.
    for name in LONG_AND_SEASON_SPEED_CASES:
        data_dir = args.cache / name
        stage13 = args.assets / f"{name}_stage13_visual.json"
        baseline = args.assets / f"{name}-visual.json"
        if stage13.exists():
            visual, branch = stage13, "stage13"
        elif baseline.exists():
            visual, branch = baseline, "baseline"
        else:
            print(f"[skip speed] {name}: missing visual JSON")
            continue
        ins_path = args.assets / f"ins-slice-{name}.csv"
        if not data_dir.exists() or not ins_path.exists():
            print(f"[skip speed] {name}: missing data ({data_dir}) or INS ({ins_path})")
            continue
        cases.append({
            "name": name,
            "data_dir": data_dir,
            "visual": visual,
            "ins": ins_path,
            "branch": branch,
            "water_med": None,
        })
    if args.case:
        wanted = set(args.case)
        cases = [c for c in cases if c["name"] in wanted]
    return cases


def verify_speed_gate(args: argparse.Namespace) -> dict[str, Any]:
    cases = _speed_cases(args)
    print("\n### Stage 13.3 Speed-Gate Regression (max_refit_speed 60 vs 70 m/s)")
    print("| Case | Branch | Fusion | RMSE 60→70 (Δ) | Med 60→70 | Max 60→70 | ≤10m 60/70 | spd_rej 60/70 | refit 60/70 |")
    print("|---|---|---|---:|---|---|---|---:|---|")
    rows: list[dict[str, Any]] = []
    for item in cases:
        case_name = item["name"]
        for fusion, use_info in (("base", False), ("info", True)):
            evals: dict[str, dict[str, Any]] = {}
            for speed in (60.0, 70.0):
                evals[str(int(speed))] = _eval_visual_json(
                    case_name, item["data_dir"], item["visual"], item["ins"],
                    use_info_matrix=use_info,
                    max_refit_speed_mps=speed,
                    init_speed_corroborate_recovery=True,
                )
            r60, r70 = evals["60"], evals["70"]
            delta = None if r60["rmse_m"] is None or r70["rmse_m"] is None else round(r70["rmse_m"] - r60["rmse_m"], 2)
            record = {
                "case": case_name,
                "branch": item["branch"],
                "visual": str(item["visual"]),
                "water_med": item["water_med"],
                "fusion": fusion,
                "max_refit_speed_mps": [60.0, 70.0],
                "rmse_delta_m": delta,
                "evals": evals,
            }
            rows.append(record)
            w60, w70 = r60["within"].split("/"), r70["within"].split("/")
            delta_str = "—" if delta is None else f"{delta:+.2f}"
            print(
                f"| {case_name} | {item['branch']} | {fusion} | "
                f"{_fmt(r60['rmse_m'])}→{_fmt(r70['rmse_m'])} ({delta_str}) | "
                f"{_fmt(r60['median_m'])}→{_fmt(r70['median_m'])} | "
                f"{_fmt(r60['max_m'])}→{_fmt(r70['max_m'])} | "
                f"{w60[1]}/{w70[1]} | {r60['gate_rejected_speed']}/{r70['gate_rejected_speed']} | "
                f"{r60['refit_count']}/{r70['refit_count']} |"
            )
    regressions = [
        r for r in rows
        if r["rmse_delta_m"] is not None and r["rmse_delta_m"] > 0.05
    ]
    print(f"\nSpeed-gate cases evaluated: {len(cases)}; RMSE regressions (>0.05 m) at 70 vs 60: {len(regressions)}")
    for r in regressions:
        print(f"  - {r['case']} [{r['fusion']}]: ΔRMSE = {r['rmse_delta_m']:+.2f} m")
    return {"schema": "stage13_3-speed-gate-v1", "cases": rows, "regressions": len(regressions)}


def verify_merge(args: argparse.Namespace) -> list[dict[str, Any]]:
    cases = list(args.case) if args.case else list(DEFAULT_MERGE_CASES)
    visuals_dir = args.out / "visuals"
    eval_dir = args.out / "eval"
    visuals_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)
    skip_eff = (3 * int(MIN_INLIERS) if args.merge_skip_min_inliers is None
                else int(args.merge_skip_min_inliers))

    print("\n### Stage 13.3 Conditional Merge Verification "
          f"(merge_skip_min_inliers={skip_eff})")
    print("| Case | Label | Time(s) | Raw Out | Cands | Raw Med/RMSE/Max | >25m FA | "
          "base RMSE/Med | +info RMSE/Med | +info+MH RMSE/Med | MH splits |")
    print("|---|---|---:|---:|---:|---|---:|---|---|---|---:|")
    results: list[dict[str, Any]] = []
    for case_name in cases:
        data_dir = args.cache / case_name
        ins_path = args.assets / f"ins-slice-{case_name}.csv"
        prior_path = args.assets / f"{case_name}_causal_prior.json"
        if not data_dir.exists() or not ins_path.exists():
            print(f"[skip merge] {case_name}: missing data ({data_dir}) or INS ({ins_path})")
            continue
        out_json = visuals_dir / f"{case_name}_s13_3_cond_merge.json"
        meta_json = visuals_dir / f"{case_name}_s13_3_cond_merge.meta.json"
        elapsed_s = _run_merge_vision(
            case_name, data_dir, prior_path if prior_path.exists() else None,
            out_json, meta_json, args,
            merge_only_on_weak=True,
            merge_skip_min_inliers=args.merge_skip_min_inliers,
            dsm_sigma_m=float(args.dsm_sigma_m),
        )
        audit = _raw_audit(case_name, out_json, data_dir, ins_path)
        base_r = _eval_visual_json(case_name, data_dir, out_json, ins_path, use_info_matrix=False)
        info_r = _eval_visual_json(case_name, data_dir, out_json, ins_path, use_info_matrix=True)
        mh_r = _eval_visual_json(
            case_name, data_dir, out_json, ins_path,
            use_info_matrix=True, use_multi_hypothesis=True,
        )
        splits = (mh_r.get("mh_stats") or {}).get("splits", 0)
        rec = {
            "case": case_name,
            "label": "s13_3_cond_merge",
            "merge_skip_min_inliers": skip_eff,
            "dsm_sigma_m": float(args.dsm_sigma_m),
            "elapsed_s": elapsed_s,
            "audit": audit,
            "eskf_base": base_r,
            "eskf_info": info_r,
            "eskf_info_mh": mh_r,
        }
        results.append(rec)
        t_str = "—" if elapsed_s is None else f"{elapsed_s:.1f}"
        print(
            f"| {case_name} | s13_3_cond_merge | {t_str} | {audit['outputs']}/{audit['frames']} | "
            f"{audit['candidates']} | {_fmt(audit['median_m'])}/{_fmt(audit['rmse_m'])}/{_fmt(audit['max_m'])} | "
            f"{audit['gt25_count']} | {_fmt(base_r['rmse_m'])}/{_fmt(base_r['median_m'])} | "
            f"{_fmt(info_r['rmse_m'])}/{_fmt(info_r['median_m'])} | "
            f"{_fmt(mh_r['rmse_m'])}/{_fmt(mh_r['median_m'])} | {splits} |"
        )
    return results


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--s11-assets", type=Path, default=Path("lab/ltc/stage11_assets"))
    p.add_argument("--models", type=Path, default=None)
    p.add_argument("--tile-cache", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--dsm-sigma-m", type=float, default=1.5)
    p.add_argument("--merge-skip-min-inliers", type=int, default=None,
                   help="Stage13.3: skip joint PnP when a strict single-tile pose reaches "
                        "this inlier count (default: 3 * MIN_INLIERS = 60)")
    p.add_argument("--allow-partial-geometry", action="store_true")
    p.add_argument("--verify-speed-gate", action="store_true")
    p.add_argument("--verify-merge", action="store_true")
    p.add_argument("--case", action="append", choices=list(ALL_MERGE_CASES),
                   help="Limit cases for either verification mode (default: all prepared for speed gate; "
                        "suburb_winter_11s + water_long_31s for merge)")
    args = p.parse_args()

    run_both = not args.verify_speed_gate and not args.verify_merge
    do_speed = args.verify_speed_gate or run_both
    do_merge = args.verify_merge or run_both
    args.out.mkdir(parents=True, exist_ok=True)

    summary_path = args.out / "stage13_3_verify_summary.json"
    summary: dict[str, Any] = {}
    if summary_path.exists():
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            summary = {}
    summary.setdefault("schema", "stage13_3-verify-v1")
    if do_speed:
        summary["speed_gate"] = verify_speed_gate(args)
    if do_merge:
        summary["vision"] = verify_merge(args)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved summary: {summary_path}")


if __name__ == "__main__":
    main()
