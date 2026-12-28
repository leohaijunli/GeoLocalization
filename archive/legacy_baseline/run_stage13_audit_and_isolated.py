"""Stage 13.1 raw visual-pose sanity audit and isolated component ablation runner.

Self-contained (does not depend on run_stage13_long_ablation.py) and cross-platform.
Matches the repo's exact evaluation convention:
  - INS ground truth: lab.ltc.ltc_forest_score.parse_reference (EPSG:4258 -> EPSG:25832)
  - Body horizontal error: same body_fix + origin transform as ltc_stage11_eval.py
    (requires NO geoid grid file)
  - ESKF evaluation: lab.ltc.ltc_stage11_eval.run_case with landmark_visual=None
    so water_long_31s auto-routing never masks the tested visual JSON.

Two modes:
  1) Audit only (default, seconds, no ONNX/OpenCV matching required):
     Audits baseline (<case>-visual.json) and Stage 13 (<case>_stage13_visual.json),
     plus any --visual <path> overrides. Breaks down raw camera-to-body errors by
     acceptance_mode, flags >25 m false accepts (with frame IDs), and isolates newly
     recovered frames vs baseline (key proof for water_long_31s shoreline recovery).

  2) Isolated component ablations (--run-isolated):
     Runs up to 5 isolated vision variants into <out>/visuals/ (resumable, keeps
     --assets untouched), records wall-clock elapsed_s, audits raw visual errors,
     and evaluates ESKF base and +info (plus optional +info+MH via --include-mh).
       - phase4_only:     merge=False, require_centre_in=True,  dsm_sigma_m=0.0
       - merge_only:      merge=True,  require_centre_in=True,  dsm_sigma_m=0.0
       - no_centre_only:  merge=False, require_centre_in=False, dsm_sigma_m=0.0
       - stage13_no_dsm:  merge=True,  require_centre_in=False, dsm_sigma_m=0.0
       - stage13_full:    merge=True,  require_centre_in=False, dsm_sigma_m=<--dsm-sigma-m>

Example (Windows PowerShell):
    # 1. Fast raw visual audit only (seconds)
    python run_stage13_audit_and_isolated.py `
      --cache <prepared_ltc_cache> `
      --assets <long_assets_dir> `
      --out <audit_out_dir>

    # 2. Isolated component ablation on water_long_31s
    python run_stage13_audit_and_isolated.py `
      --cache <prepared_ltc_cache> `
      --models <raco_aliked_models_dir> `
      --assets <long_assets_dir> `
      --out <audit_out_dir> `
      --case water_long_31s `
      --run-isolated
"""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from lab.ltc.ltc_forest_cases import (
    CASES, FOREST_LONG, FOREST_LONG_TERRAIN, SUBURB, SUBURB_LONG, ForestCase,
)
from lab.ltc.ltc_forest_score import error_stats, parse_reference


DEFAULT_CASES = ("water_long_31s", "forest_long_31s", "suburb_long_31s")
# Cross-season clips are injected here (not part of the frozen baseline CASES)
# so the audit/isolated runner can address them without changing repo cases.
CROSS_SEASON_CASES = {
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
for _name, _case in CROSS_SEASON_CASES.items():
    CASES.setdefault(_name, _case)
SUPPORTED_CASES = tuple(CASES)
MODE_ORDER = (
    "strict",
    "relaxed_prior",
    "relaxed_prior_consensus",
    "relaxed_consensus",
    "other",
)

# (name, merge_tile_correspondences, require_centre_in, use_cli_dsm_sigma)
ISOLATED_VARIANTS: tuple[tuple[str, bool, bool, bool], ...] = (
    ("phase4_only", False, True, False),
    ("merge_only", True, True, False),
    ("no_centre_only", False, False, False),
    ("stage13_no_dsm", True, False, False),
    ("stage13_full", True, False, True),
)
VARIANT_NAMES = tuple(v[0] for v in ISOLATED_VARIANTS)


def _sha256_file(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _body_en(pose: dict[str, Any], t_bc: np.ndarray, origin: np.ndarray) -> np.ndarray:
    """Exact horizontal body E/N equivalent to ltc_forest_fusion.body_fix + output_position."""
    r_wc = np.asarray(pose["r_world_camera"], dtype=float)
    r_wb = r_wc @ t_bc[:3, :3].T
    cam_local = np.asarray(pose["enu_m"], dtype=float) - origin
    body_local = cam_local - r_wb @ t_bc[:3, 3]
    return body_local[:2] + origin[:2]


def _normalize_mode(pose: dict[str, Any]) -> str:
    raw = str(pose.get("acceptance_mode") or "strict")
    if raw in MODE_ORDER[:-1]:
        return raw
    return "other"


def _fmt_num(val: float | None, digits: int = 2) -> str:
    if val is None:
        return "—"
    return f"{val:.{digits}f}"


def _within_str(errors: list[float]) -> str:
    if not errors:
        return "0/0/0"
    return "/".join(str(sum(e <= lim for e in errors)) for lim in (5.0, 10.0, 25.0))


def _stats_block(errors: list[float]) -> dict[str, Any]:
    if not errors:
        return {
            "count": 0,
            "median_m": None,
            "rmse_m": None,
            "p95_m": None,
            "max_m": None,
            "within_5": 0,
            "within_10": 0,
            "within_25": 0,
            "gt_25": 0,
        }
    s = error_stats(errors)
    return {
        "count": len(errors),
        "median_m": round(s["median_m"], 2),
        "rmse_m": round(s["rmse_m"], 2),
        "p95_m": round(s["p95_m"], 2),
        "max_m": round(s["max_m"], 2),
        "within_5": sum(e <= 5.0 for e in errors),
        "within_10": sum(e <= 10.0 for e in errors),
        "within_25": sum(e <= 25.0 for e in errors),
        "gt_25": sum(e > 25.0 for e in errors),
    }


def _find_ins_path(ins_dir: Path, case_name: str) -> Path | None:
    cand = ins_dir / f"ins-slice-{case_name}.csv"
    return cand if cand.exists() else None


def _find_prior_path(assets_dir: Path, case_name: str) -> Path | None:
    cand = assets_dir / f"{case_name}_causal_prior.json"
    return cand if cand.exists() else None


def _check_prior_causality(prior_path: Path | None) -> dict[str, Any]:
    if prior_path is None or not prior_path.exists():
        return {"exists": False, "path": None, "sha256": None, "note": "no causal prior file found"}
    digest = _sha256_file(prior_path)
    info: dict[str, Any] = {
        "exists": True,
        "path": str(prior_path),
        "sha256": digest,
        "schema": None,
        "note": "verify prior file SHA-256 and confirm rows use only frames < t",
    }
    try:
        payload = json.loads(prior_path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            info["schema"] = payload.get("schema")
            rows = payload.get("rows") or payload.get("natural") or []
            if isinstance(rows, list):
                info["entries"] = len(rows)
            method = payload.get("method")
            if isinstance(method, dict):
                info["causal_flag"] = method.get("causal")
    except Exception as exc:
        info["parse_error"] = str(exc)
    return info


def audit_visual_json(
    case_name: str,
    label: str,
    visual_path: Path,
    cache_dir: Path,
    ins_dir: Path,
    *,
    baseline_visual_path: Path | None = None,
    elapsed_s: float | None = None,
) -> dict[str, Any]:
    """Audit raw camera-to-body horizontal errors before ESKF smoothing."""
    data_dir = cache_dir / case_name
    if case_name not in CASES:
        raise ValueError(f"Unknown case {case_name!r}; expected one of {sorted(CASES)}")
    case = CASES[case_name]
    ins_path = _find_ins_path(ins_dir, case_name)
    if ins_path is None:
        raise FileNotFoundError(f"Missing INS slice: {ins_dir / f'ins-slice-{case_name}.csv'}")

    visual = json.loads(visual_path.read_text(encoding="utf-8"))
    rows = visual.get("rows", [])
    if not rows:
        raise ValueError(f"No rows in {visual_path}")

    t_bc = np.asarray(json.loads((data_dir / "extrinsics.json").read_bytes())["T_bc"], dtype=float)
    origin = np.array([*case.bounds[:2], 0.0], dtype=float)
    stamps = np.array([int(r["timestamp_us"]) for r in rows], dtype=np.int64)
    coords, _ = parse_reference(ins_path.read_text(encoding="utf-8"), stamps)

    # Map baseline poses by frame ID to isolate newly recovered frames.
    baseline_has_pose: dict[str, bool] = {}
    if baseline_visual_path is not None and baseline_visual_path.exists():
        base_rows = json.loads(baseline_visual_path.read_text(encoding="utf-8")).get("rows", [])
        for br in base_rows:
            baseline_has_pose[str(br["frame"])] = br.get("camera_pose") is not None

    status_counts: Counter[str] = Counter()
    search_mode_counts: Counter[str] = Counter()
    mode_errors: dict[str, list[float]] = {m: [] for m in MODE_ORDER}
    all_errors: list[float] = []
    gt25_frames: list[dict[str, Any]] = []
    recovered_errors: list[float] = []
    recovered_mode_errors: dict[str, list[float]] = {m: [] for m in MODE_ORDER}
    recovered_gt25: list[dict[str, Any]] = []
    ambiguous_top_cand_errors: list[float] = []
    ambiguous_with_camera_pose: list[str] = []
    latencies_ms: list[float] = []

    for row, truth in zip(rows, coords):
        frame = str(row["frame"])
        status = str(row.get("status", "unknown"))
        status_counts[status] += 1
        search_mode_counts[str(row.get("search_mode", "unknown"))] += 1
        if isinstance(row.get("latency_ms"), (int, float)):
            latencies_ms.append(float(row["latency_ms"]))

        pose = row.get("camera_pose")
        if pose is not None:
            if status == "ambiguous":
                ambiguous_with_camera_pose.append(frame)
            en = _body_en(pose, t_bc, origin)
            err = float(np.linalg.norm(en - truth[:2]))
            mode = _normalize_mode(pose)
            all_errors.append(err)
            mode_errors[mode].append(err)

            if err > 25.0:
                gt25_frames.append({
                    "frame": frame,
                    "err_m": round(err, 2),
                    "mode": mode,
                    "status": status,
                    "search_mode": row.get("search_mode"),
                    "inliers": pose.get("inliers"),
                    "hull": round(float(pose["hull_fraction"]), 3) if pose.get("hull_fraction") is not None else None,
                    "median_px": round(float(pose["median_px"]), 2) if pose.get("median_px") is not None else None,
                    "geometry_ok": pose.get("geometry_ok"),
                })

            if baseline_has_pose and not baseline_has_pose.get(frame, False):
                recovered_errors.append(err)
                recovered_mode_errors[mode].append(err)
                if err > 25.0:
                    recovered_gt25.append({
                        "frame": frame,
                        "err_m": round(err, 2),
                        "mode": mode,
                        "inliers": pose.get("inliers"),
                    })
        elif status == "ambiguous":
            cands = row.get("candidates") or []
            if cands and isinstance(cands[0], dict) and "enu_m" in cands[0] and "r_world_camera" in cands[0]:
                en = _body_en(cands[0], t_bc, origin)
                ambiguous_top_cand_errors.append(float(np.linalg.norm(en - truth[:2])))

    latency_sum_s = round(sum(latencies_ms) / 1000.0, 2) if latencies_ms else None
    method = visual.get("method") if isinstance(visual.get("method"), dict) else {}
    return {
        "case": case_name,
        "label": label,
        "visual_file": str(visual_path),
        "visual_sha256": _sha256_file(visual_path),
        "frames": len(rows),
        "status_counts": dict(status_counts),
        "search_mode_counts": dict(search_mode_counts),
        "overall": _stats_block(all_errors),
        "by_mode": {m: _stats_block(errs) for m, errs in mode_errors.items() if errs},
        "gt25_frames": gt25_frames,
        "newly_recovered_vs_baseline": (
            {
                "baseline_file": str(baseline_visual_path),
                "overall": _stats_block(recovered_errors),
                "by_mode": {m: _stats_block(errs) for m, errs in recovered_mode_errors.items() if errs},
                "gt25_frames": recovered_gt25,
            }
            if baseline_has_pose
            else None
        ),
        "ambiguous_top_candidate_diag": _stats_block(ambiguous_top_cand_errors),
        "ambiguous_with_camera_pose": ambiguous_with_camera_pose,
        "elapsed_s": round(elapsed_s, 2) if elapsed_s is not None else None,
        "sum_row_latency_s": latency_sum_s,
        "median_row_latency_ms": round(float(np.median(latencies_ms)), 1) if latencies_ms else None,
        "adaptive_enabled": bool((method.get("adaptive_acceptance") or {}).get("enabled", False)),
        "prior_in_method": bool(method.get("prior_trajectories")),
    }


def _run_isolated_variant(
    case_name: str,
    variant_name: str,
    merge_tiles: bool,
    require_centre_in: bool,
    dsm_sigma_m: float,
    args: argparse.Namespace,
    visuals_out_dir: Path,
) -> tuple[Path, float | None]:
    """Run (or resume) a single isolated vision variant into <out>/visuals/."""
    from lab.ltc.ltc_forest_vision import AdaptiveAcceptance, estimate

    out_json = visuals_out_dir / f"{case_name}_{variant_name}.json"
    meta_json = visuals_out_dir / f"{case_name}_{variant_name}.meta.json"
    if out_json.exists():
        elapsed_s = None
        if meta_json.exists():
            try:
                elapsed_s = json.loads(meta_json.read_text(encoding="utf-8")).get("elapsed_s")
            except Exception:
                elapsed_s = None
        print(f"[skip vision] {out_json.name} exists (elapsed={elapsed_s}s)", flush=True)
        return out_json, elapsed_s

    if args.models is None:
        raise ValueError("--models is required when running missing isolated variants")

    prior_path = _find_prior_path(args.assets, case_name)
    prior_info = _check_prior_causality(prior_path)
    cfg = AdaptiveAcceptance(
        enabled=True,
        require_centre_in=require_centre_in,
    )
    print(
        f"[run vision] {case_name} / {variant_name} "
        f"(merge={merge_tiles}, centre_in={require_centre_in}, dsm_sigma={dsm_sigma_m}, "
        f"prior={'yes' if prior_path else 'no'})",
        flush=True,
    )
    t0 = time.perf_counter()
    estimate(
        args.cache / case_name,
        args.models,
        out_json,
        args.threads,
        cache_dir=args.tile_cache,
        prior_trajectories=prior_path,
        allow_partial_geometry=args.allow_partial_geometry,
        adaptive=cfg,
        merge_tile_correspondences=merge_tiles,
        dsm_sigma_m=dsm_sigma_m,
    )
    elapsed_s = round(time.perf_counter() - t0, 2)
    meta = {
        "case": case_name,
        "variant": variant_name,
        "merge_tile_correspondences": merge_tiles,
        "require_centre_in": require_centre_in,
        "dsm_sigma_m": dsm_sigma_m,
        "elapsed_s": elapsed_s,
        "prior": prior_info,
    }
    meta_json.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[done vision] {case_name} / {variant_name}: {elapsed_s:.2f}s", flush=True)
    return out_json, elapsed_s


def _eval_eskf(
    case_name: str,
    label: str,
    visual_path: Path,
    args: argparse.Namespace,
    eval_out_dir: Path,
) -> dict[str, dict[str, Any]]:
    """Evaluate ESKF base and +info (and optional +info+MH) with landmark_visual=None."""
    from lab.ltc.ltc_stage11_eval import EvalCase, run_case

    spec = EvalCase(
        name=f"{case_name}_{label}",
        case=case_name,
        data_subdir=case_name,
        visual=visual_path.name,
        landmark_visual=None,
        ins=f"ins-slice-{case_name}.csv",
    )
    configs: list[tuple[str, bool, bool]] = [
        ("base", False, False),
        ("info", True, False),
    ]
    if args.include_mh:
        configs.append(("info_mh", True, True))

    out: dict[str, dict[str, Any]] = {}
    for tag, use_info, use_mh in configs:
        res = run_case(
            spec,
            args.cache,
            visual_path.parent,
            args.ins or args.assets,
            use_info_matrix=use_info,
            use_multi_hypothesis=use_mh,
        )
        m = res["metrics"]
        w = m.get("within_m", {})
        s13 = res.get("stage13", {})
        out[tag] = {
            "outputs": m.get("outputs", 0),
            "rmse_m": m.get("rmse_m"),
            "median_m": m.get("median_m"),
            "p95_m": m.get("p95_m"),
            "max_m": m.get("max_m"),
            "within": f"{w.get('5', 0)}/{w.get('10', 0)}/{w.get('25', 0)}",
            "info_updates": s13.get("info_updates", 0),
        }
        (eval_out_dir / f"{case_name}_{label}_{tag}.json").write_text(
            json.dumps(res, indent=2), encoding="utf-8"
        )
    return out


def _print_audit_tables(audits: list[dict[str, Any]]) -> None:
    print("\n### 1. Raw Visual Pose Audit (before ESKF)")
    print("| Case | Label | Out/Total | Median (m) | RMSE (m) | P95 (m) | Max (m) | <=5/<=10/<=25m | >25m FA | Time (s) | Row Sum (s) |")
    print("|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|")
    for a in audits:
        ov = a["overall"]
        w = f"{ov['within_5']}/{ov['within_10']}/{ov['within_25']}"
        t_wall = "—" if a["elapsed_s"] is None else f"{a['elapsed_s']:.1f}"
        t_sum = "—" if a["sum_row_latency_s"] is None else f"{a['sum_row_latency_s']:.1f}"
        print(
            f"| {a['case']} | {a['label']} | {ov['count']}/{a['frames']} | "
            f"{_fmt_num(ov['median_m'])} | {_fmt_num(ov['rmse_m'])} | "
            f"{_fmt_num(ov['p95_m'])} | {_fmt_num(ov['max_m'])} | {w} | "
            f"{ov['gt_25']} | {t_wall} | {t_sum} |"
        )

    print("\n### 2. Raw Visual Error by acceptance_mode")
    print("| Case | Label | Mode | Count | Median (m) | RMSE (m) | P95 (m) | Max (m) | <=5/<=10/<=25m | >25m FA |")
    print("|---|---|---|---:|---:|---:|---:|---:|---|---:|")
    for a in audits:
        for mode in MODE_ORDER:
            if mode not in a["by_mode"]:
                continue
            b = a["by_mode"][mode]
            w = f"{b['within_5']}/{b['within_10']}/{b['within_25']}"
            print(
                f"| {a['case']} | {a['label']} | {mode} | {b['count']} | "
                f"{_fmt_num(b['median_m'])} | {_fmt_num(b['rmse_m'])} | "
                f"{_fmt_num(b['p95_m'])} | {_fmt_num(b['max_m'])} | {w} | {b['gt_25']} |"
            )

    rec_rows = [a for a in audits if a.get("newly_recovered_vs_baseline") and a["label"] != "baseline"]
    if rec_rows:
        print("\n### 3. Newly Recovered Frames vs Baseline")
        print("| Case | Label | Recovered | Median (m) | RMSE (m) | P95 (m) | Max (m) | <=5/<=10/<=25m | >25m FA | Modes |")
        print("|---|---|---:|---:|---:|---:|---:|---|---:|---|")
        for a in rec_rows:
            rec = a["newly_recovered_vs_baseline"]
            ov = rec["overall"]
            w = f"{ov['within_5']}/{ov['within_10']}/{ov['within_25']}"
            mode_str = ", ".join(f"{m}:{b['count']}" for m, b in rec["by_mode"].items()) or "—"
            print(
                f"| {a['case']} | {a['label']} | {ov['count']} | "
                f"{_fmt_num(ov['median_m'])} | {_fmt_num(ov['rmse_m'])} | "
                f"{_fmt_num(ov['p95_m'])} | {_fmt_num(ov['max_m'])} | {w} | {ov['gt_25']} | {mode_str} |"
            )

    fa_rows = [a for a in audits if a["gt25_frames"] or a["ambiguous_with_camera_pose"]]
    if fa_rows:
        print("\n### 4. False Accept Details (>25 m)")
        for a in fa_rows:
            if a["gt25_frames"]:
                items = ", ".join(
                    f"{x['frame']}({x['err_m']}m,{x['mode']},inl={x['inliers']})"
                    for x in a["gt25_frames"]
                )
                print(f"- `{a['case']} / {a['label']}`: {items}")
            if a["ambiguous_with_camera_pose"]:
                print(f"- WARN `{a['case']} / {a['label']}` ambiguous with camera_pose: {a['ambiguous_with_camera_pose']}")


def _print_isolated_table(isolated_rows: list[dict[str, Any]], include_mh: bool) -> None:
    if not isolated_rows:
        return
    mh_hdr = " | +info+MH RMSE/Med" if include_mh else ""
    mh_sep = "|---" if include_mh else ""
    print("\n### 5. Isolated Component Ablation")
    print(
        "| Case | Variant | merge / centre_in / dsm | Time (s) | Raw Out | Raw Med / P95 / Max | >25m FA | "
        f"ESKF base RMSE/Med | ESKF +info RMSE/Med | +info <=5/<=10/<=25m{mh_hdr} |"
    )
    print(f"|---|---|---|---:|---:|---|---:|---|---|---{mh_sep}|")
    for r in isolated_rows:
        ov = r["audit"]["overall"]
        t_wall = "—" if r["elapsed_s"] is None else f"{r['elapsed_s']:.1f}"
        base = r["eskf"]["base"]
        info = r["eskf"]["info"]
        mh_col = ""
        if include_mh and "info_mh" in r["eskf"]:
            mh = r["eskf"]["info_mh"]
            mh_col = f" | {_fmt_num(mh['rmse_m'])}/{_fmt_num(mh['median_m'])}"
        cfg_str = f"{int(r['merge'])} / {int(r['require_centre_in'])} / {r['dsm_sigma_m']}"
        print(
            f"| {r['case']} | {r['variant']} | {cfg_str} | {t_wall} | {ov['count']} | "
            f"{_fmt_num(ov['median_m'])} / {_fmt_num(ov['p95_m'])} / {_fmt_num(ov['max_m'])} | {ov['gt_25']} | "
            f"{_fmt_num(base['rmse_m'])}/{_fmt_num(base['median_m'])} | "
            f"{_fmt_num(info['rmse_m'])}/{_fmt_num(info['median_m'])} | "
            f"{info['within']}{mh_col} |"
        )


def _parse_visual_override(spec: str) -> tuple[str | None, Path]:
    if ":" in spec:
        left, right = spec.split(":", 1)
        if left in CASES:
            return left, Path(right)
    return None, Path(spec)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache", type=Path, required=True, help="Prepared LTC cache directory")
    p.add_argument("--assets", type=Path, required=True, help="Directory holding INS slices, priors, and visual JSONs")
    p.add_argument("--ins", type=Path, default=None, help="Override INS slice directory (default: --assets)")
    p.add_argument("--out", type=Path, required=True, help="Output directory for audit summary and isolated runs")
    p.add_argument("--case", action="append", choices=list(SUPPORTED_CASES),
                   help="Limit to specific case(s); default: all three long clips")
    p.add_argument("--audit-only", action="store_true",
                   help="Only audit visual JSONs; skip any isolated vision runs")
    p.add_argument("--visual", action="append", default=[],
                   help="Extra visual JSON to audit (path or <case>:<path>)")
    p.add_argument("--run-isolated", action="store_true",
                   help="Run 5-way isolated component ablations and evaluate ESKF base / +info")
    p.add_argument("--eval-only", action="store_true",
                   help="With --run-isolated, skip vision matching and only audit/evaluate existing variant JSONs")
    p.add_argument("--variant", action="append", choices=list(VARIANT_NAMES),
                   help="Limit isolated ablations to selected variant(s); default: all 5")
    p.add_argument("--models", type=Path, default=None, help="RaCo-ALIKED + LightGlue ONNX directory")
    p.add_argument("--tile-cache", type=Path, default=None, help="Optional MapStore tile feature cache dir")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--dsm-sigma-m", type=float, default=1.5)
    p.add_argument("--allow-partial-geometry", action="store_true")
    p.add_argument("--include-mh", action="store_true", help="Also run +info+MH in isolated ablation ESKF eval")
    args = p.parse_args()
    if args.audit_only:
        args.run_isolated = False

    ins_dir = args.ins or args.assets
    cases = args.case or list(DEFAULT_CASES)
    args.out.mkdir(parents=True, exist_ok=True)

    audits: list[dict[str, Any]] = []
    priors: dict[str, dict[str, Any]] = {}
    for case_name in cases:
        priors[case_name] = _check_prior_causality(_find_prior_path(args.assets, case_name))
        if _find_ins_path(ins_dir, case_name) is None:
            print(f"[skip] missing INS slice for {case_name} in {ins_dir}")
            continue
        base_vis = args.assets / f"{case_name}-visual.json"
        if base_vis.exists():
            audits.append(
                audit_visual_json(case_name, "baseline", base_vis, args.cache, ins_dir)
            )
        s13_vis = args.assets / f"{case_name}_stage13_visual.json"
        if s13_vis.exists():
            audits.append(
                audit_visual_json(
                    case_name,
                    "stage13",
                    s13_vis,
                    args.cache,
                    ins_dir,
                    baseline_visual_path=base_vis if base_vis.exists() else None,
                )
            )

    for raw_spec in args.visual:
        case_hint, vpath = _parse_visual_override(raw_spec)
        if not vpath.exists():
            print(f"[skip] missing --visual file: {vpath}")
            continue
        if case_hint is None:
            payload = json.loads(vpath.read_text(encoding="utf-8"))
            case_hint = payload.get("case")
        if case_hint not in CASES:
            print(f"[skip] cannot infer valid case for {vpath}; pass <case>:<path>")
            continue
        base_vis = args.assets / f"{case_hint}-visual.json"
        audits.append(
            audit_visual_json(
                case_hint,
                vpath.stem,
                vpath,
                args.cache,
                ins_dir,
                baseline_visual_path=base_vis if base_vis.exists() else None,
            )
        )

    isolated_rows: list[dict[str, Any]] = []
    if args.run_isolated:
        visuals_out_dir = args.out / "visuals"
        eval_out_dir = args.out / "eskf"
        visuals_out_dir.mkdir(parents=True, exist_ok=True)
        eval_out_dir.mkdir(parents=True, exist_ok=True)
        selected_variants = [v for v in ISOLATED_VARIANTS if not args.variant or v[0] in args.variant]

        for case_name in cases:
            if _find_ins_path(ins_dir, case_name) is None:
                print(f"[skip isolated] missing INS slice for {case_name}")
                continue
            base_vis = args.assets / f"{case_name}-visual.json"
            for vname, merge_tiles, require_centre_in, use_dsm in selected_variants:
                dsm_val = float(args.dsm_sigma_m) if use_dsm else 0.0
                vpath = visuals_out_dir / f"{case_name}_{vname}.json"
                meta_path = visuals_out_dir / f"{case_name}_{vname}.meta.json"
                elapsed_s: float | None = None
                if args.eval_only:
                    if not vpath.exists():
                        print(f"[skip eval-only] missing {vpath}")
                        continue
                    if meta_path.exists():
                        try:
                            elapsed_s = json.loads(meta_path.read_text(encoding="utf-8")).get("elapsed_s")
                        except Exception:
                            elapsed_s = None
                else:
                    vpath, elapsed_s = _run_isolated_variant(
                        case_name,
                        vname,
                        merge_tiles,
                        require_centre_in,
                        dsm_val,
                        args,
                        visuals_out_dir,
                    )

                audit = audit_visual_json(
                    case_name,
                    vname,
                    vpath,
                    args.cache,
                    ins_dir,
                    baseline_visual_path=base_vis if base_vis.exists() else None,
                    elapsed_s=elapsed_s,
                )
                audits.append(audit)
                eskf = _eval_eskf(case_name, vname, vpath, args, eval_out_dir)
                isolated_rows.append({
                    "case": case_name,
                    "variant": vname,
                    "merge": merge_tiles,
                    "require_centre_in": require_centre_in,
                    "dsm_sigma_m": dsm_val,
                    "elapsed_s": elapsed_s,
                    "audit": audit,
                    "eskf": eskf,
                })

    print("### Prior Causality Check")
    for case_name, info in priors.items():
        if info["exists"]:
            print(f"- `{case_name}`: `{Path(info['path']).name}` sha256=`{info['sha256']}` ({info['note']})")
        else:
            print(f"- `{case_name}`: no `*_causal_prior.json` found in `--assets`")

    _print_audit_tables(audits)
    _print_isolated_table(isolated_rows, args.include_mh)

    summary = {
        "schema": "stage13-audit-and-isolated-v1",
        "cases": cases,
        "priors": priors,
        "audits": audits,
        "isolated": isolated_rows,
    }
    summary_path = args.out / "stage13_audit_and_isolated_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved summary: {summary_path}")


if __name__ == "__main__":
    main()
