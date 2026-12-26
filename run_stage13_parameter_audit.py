"""Stage 13 parameter-selection audit and continuous sensitivity curves.

This script consolidates the evidence behind the default thresholds and the
covariance acceptance scales reported in the manuscript.  It is deliberately
split into four evidence tiers so that partial/offline evidence is not confused
with a full end-to-end sweep:

1. ``replay_gate_sweep.csv``
   Exact soft-acceptance gate sweeps on the saved raw PnP replay records for
   ``forest_long_31s`` (17 frames, 63 candidate records, no ONNX re-matching).
   The replay records predate the ``info_6x6`` payload, so this sweep uses the
   ``require_centre_in=True`` Phase-4 acceptance path (identical to the
   original Phase-4 tuning script).  ``no_centre_in`` is evaluated separately
   through the cached visual/ESKF ablation.
2. ``accepted_candidate_retention.csv``
   One-sided retention curves over the 85 already-accepted Phase-4 candidates
   in ``consensus_geometry_dataset.json`` (forest/water/suburb long clips).
   This dataset contains only accepted candidates, so it measures how many
   accepted candidates survive a stricter threshold; it cannot discover
   candidates rejected by the default gates.  These curves are explicitly
   labeled as retention, not recovery.
3. ``speed_gate_sweep.csv`` and ``covariance_scale_sweep.csv``
   ESKF evaluation over cached visual JSONs at explicit ``max_refit_speed_mps``
   values and acceptance-mode covariance scales.  Both ``filter`` and
   ``online`` bindings of ``ACCEPTANCE_COV_SCALES`` are patched for the
   covariance sweep so scalar and information-form updates see the same scales.
   All evaluations explicitly use the cached visual files and are reported
   with their exact speed setting.
4. ``calibration_comparison.csv`` / ``calibration_summary.json``
   Residual-calibration diagnostic on accepted raw candidates that carry a PnP
   ``info_6x6`` matrix.  It compares the unscaled PnP covariance, uniform and
   hand-set acceptance scales, and leave-one-clip-out residual-fitted models
   (scalar multiplier, isotropic 2x2, full 2x2).  This is an offline diagnostic;
   no fitted model is adopted as a default, and it is distinct from the 13
   residual-fitted covariance models of Yin et al. (2023).

Example (PowerShell):
    python run_stage13_parameter_audit.py `
      --cache C:\\Users\\leeli\\AppData\\Local\\Temp\\opencode\\trailfix-ltc `
      --out C:\\Users\\leeli\\AppData\\Local\\Temp\\opencode\\trailfix-ltc\\stage13_parameter_audit

Use ``--skip-eskf`` to regenerate only the fast replay/retention/calibration
artifacts without re-running the cached ESKF sweeps.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from lab.ltc.ltc_forest_cases import CASES
from lab.ltc.ltc_forest_score import error_stats, parse_reference
from lab.ltc.ltc_forest_vision import (
    AdaptiveAcceptance, _accept_soft_records, _load_causal_priors, _prior_consistent,
)
from trailfix.core import filter as filter_mod
from trailfix.core import online as online_mod
from trailfix.core.filter import transform_camera_info_to_body
from trailfix.core.matcher import PnpAttempt
from trailfix.core.types import Pose


CHI2_DF2 = {50: 1.3862943611198906, 90: 4.605170185988092, 95: 5.991464547107979}
HAND_SCALES = {
    "strict": 1.0,
    "relaxed_prior": 1.6,
    "relaxed_consensus": 1.4,
    "relaxed_prior_consensus": 1.2,
}


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _error_summary(errors: list[float]) -> dict[str, Any]:
    if not errors:
        return {
            "count": 0, "median_m": None, "rmse_m": None, "p95_m": None,
            "max_m": None, "within": "0/0/0", "gt25": 0,
        }
    stats = error_stats(errors)
    return {
        "count": len(errors),
        "median_m": round(float(stats["median_m"]), 2),
        "rmse_m": round(float(stats["rmse_m"]), 2),
        "p95_m": round(float(stats["p95_m"]), 2),
        "max_m": round(float(stats["max_m"]), 2),
        "within": "/".join(str(sum(e <= lim for e in errors)) for lim in (5.0, 10.0, 25.0)),
        "gt25": sum(e > 25.0 for e in errors),
    }


def _body_en(pose: dict[str, Any], t_bc: np.ndarray, origin: np.ndarray) -> np.ndarray:
    r_wc = np.asarray(pose["r_world_camera"], dtype=float)
    r_wb = r_wc @ t_bc[:3, :3].T
    cam_local = np.asarray(pose["enu_m"], dtype=float) - origin
    body_local = cam_local - r_wb @ t_bc[:3, 3]
    return body_local[:2] + origin[:2]


def _load_replay(cache: Path) -> tuple[dict, dict[int, list[dict[str, Any]]], dict, np.ndarray, np.ndarray]:
    assets = cache / "long_assets"
    data = json.loads((assets / "pairs_forest_long_replay.json").read_text(encoding="utf-8"))
    t_bc = np.asarray(json.loads((cache / "forest_long_31s" / "extrinsics.json").read_bytes())["T_bc"], float)
    origin = np.array([*CASES["forest_long_31s"].bounds[:2], 0.0])
    priors = _load_causal_priors(assets / "forest_long_31s_causal_prior.json", t_bc, origin)
    records_by_frame: dict[int, list[dict[str, Any]]] = {}
    for frame in sorted(int(k) for k in data):
        entry = data[str(frame)]
        recs = []
        for rec in entry["records"]:
            pose = Pose(
                np.asarray(rec["enu"], float), np.asarray(rec["r_world_camera"], float),
                int(rec["count"]), float(rec["hull"]), float(rec["median_px"]),
                geometry_ok=bool(rec["geometry_ok"]), observability_rank=rec["rank"],
                acceptance_mode="soft",
            )
            attempt = PnpAttempt(
                pose if rec["reason"] == "ok" else None, int(rec["count"]),
                int(rec["pairs"]), int(rec["count"]), float(rec["median_px"]),
                float(rec["hull"]), int(rec["cells"]), bool(rec["centre_in"]),
                bool(rec["physical_ok"]), rec["reason"],
            )
            recs.append({
                "pose": pose, "turns": rec["turns"], "tile": rec["tile"],
                "attempt": attempt, "strict": rec["strict"], "err": rec["err"],
                "stored_prior_ok": rec.get("prior_ok"),
                "d_prior": rec.get("d_prior"),
                "heading_diff_deg": rec.get("heading_diff_deg"),
            })
        records_by_frame[frame] = recs
    return data, records_by_frame, priors, t_bc, origin


def _eval_replay_gate(
    data: dict, records_by_frame: dict[int, list[dict[str, Any]]],
    priors: dict, cfg: AdaptiveAcceptance,
) -> dict[str, Any]:
    strict_frames = 0
    recovered: list[float] = []
    all_accepted_errs: list[float] = []
    rejected_frames = 0
    multi_candidate = 0
    for frame in sorted(int(k) for k in data):
        entry = data[str(frame)]
        truth = np.asarray(entry["truth"], float)
        recs = records_by_frame[frame]
        if any(x["strict"] for x in recs):
            strict_frames += 1
            continue
        soft = [x for x in recs if x["attempt"].reason == "ok" and not x["strict"]]
        accepted, _summary = _accept_soft_records(soft, priors.get(frame), cfg)
        if not accepted:
            rejected_frames += 1
            continue
        errs = [float(np.linalg.norm(p.easting_northing_height[:2] - truth)) for p in accepted]
        all_accepted_errs.extend(errs)
        multi_candidate += int(len(accepted) > 1)
        best = max(accepted, key=lambda p: p.key())
        best_err = float(np.linalg.norm(best.easting_northing_height[:2] - truth))
        ambiguous = any(
            p.acceptance_mode == best.acceptance_mode and p.inliers >= 0.72 * best.inliers
            and np.linalg.norm((p.easting_northing_height - best.easting_northing_height)[:2]) > 25.0
            for p in accepted if p is not best
        )
        recovered.append(min(errs) if ambiguous else best_err)
    summary = _error_summary(recovered)
    summary.update({
        "strict_frames": strict_frames,
        "rejected_frames": rejected_frames,
        "accepted_candidates": len(all_accepted_errs),
        "multi_candidate_frames": multi_candidate,
        "candidate_gt25": sum(e > 25.0 for e in all_accepted_errs),
    })
    return summary


def run_replay_sweeps(cache: Path, out_dir: Path) -> dict[str, Any]:
    data, records_by_frame, priors, _t_bc, _origin = _load_replay(cache)
    base = AdaptiveAcceptance(enabled=True)  # Phase-4 replay path: require_centre_in=True

    # Verify the stored prior_ok flag against the exact default gate.
    mismatches = []
    for frame in sorted(int(k) for k in data):
        prior = priors.get(frame)
        for rec in records_by_frame[frame]:
            stored = rec["stored_prior_ok"]
            if rec["d_prior"] is None or stored is None:
                continue
            computed = bool(prior is not None and _prior_consistent(rec["pose"], prior, base))
            if computed != bool(stored):
                mismatches.append({
                    "frame": frame, "tile": rec["tile"], "d_prior": rec["d_prior"],
                    "heading_diff_deg": rec["heading_diff_deg"],
                    "stored_prior_ok": bool(stored), "computed_prior_ok": computed,
                })

    sweeps: list[tuple[str, list[Any]]] = [
        ("prior_min_heading_deg", [4.0, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0]),
        ("prior_max_radius_m", [50.0, 60.0, 70.0, 80.0, 90.0, 100.0, 120.0]),
        ("consensus_radius_m", [10.0, 15.0, 20.0, 25.0, 30.0, 40.0]),
        ("min_consensus_tiles", [2, 3]),
        ("min_inlier_ratio", [0.15, 0.20, 0.25, 0.30]),
        ("max_median_px", [5.0, 6.0, 7.0, 8.0]),
        ("min_hull", [0.04, 0.06, 0.08, 0.10]),
        ("min_cells", [2, 3, 4]),
        ("prior_k_sigma", [1.0, 2.0, 3.0, 4.0]),
        ("prior_min_sigma_m", [10.0, 20.0, 40.0, 60.0]),
        ("prior_min_radius_m", [0.0, 25.0, 50.0, 75.0]),
    ]
    rows: list[dict[str, Any]] = []
    default_row = _eval_replay_gate(data, records_by_frame, priors, base)
    rows.append({
        "sweep": "default", "value": "default", "is_default": True,
        "effective_prior_radius_m": "min(100,max(50,3*max(sigma,40)))",
        **default_row,
    })
    for field, values in sweeps:
        for value in values:
            cfg = replace(base, **{field: value})
            res = _eval_replay_gate(data, records_by_frame, priors, cfg)
            rows.append({
                "sweep": field, "value": value, "is_default": bool(value == getattr(base, field)),
                "effective_prior_radius_m": "min(%g,max(%g,%g*max(sigma,%g)))" % (
                    cfg.prior_max_radius_m, cfg.prior_min_radius_m,
                    cfg.prior_k_sigma, cfg.prior_min_sigma_m,
                ),
                **res,
            })
    for field in ("use_prior", "use_consensus"):
        cfg = replace(base, **{field: False})
        rows.append({
            "sweep": field, "value": False, "is_default": False,
            "effective_prior_radius_m": "n/a", **_eval_replay_gate(data, records_by_frame, priors, cfg),
        })
    _write_csv(out_dir / "replay_gate_sweep.csv", rows)
    return {
        "evidence_tier": "exact raw replay, forest_long_31s, require_centre_in=True (no info_6x6 in replay)",
        "default": default_row,
        "prior_ok_mismatches": mismatches,
        "rows": rows,
    }


def run_retention_sweeps(cache: Path, out_dir: Path) -> dict[str, Any]:
    dataset = json.loads((cache / "long_assets" / "consensus_geometry_dataset.json").read_text(encoding="utf-8"))
    candidates = dataset["candidates"]
    rows: list[dict[str, Any]] = []

    def summarize(sweep: str, value: Any, selected: list[dict[str, Any]]) -> dict[str, Any]:
        errs = [float(c["err"]) for c in selected]
        frames = {(c["case"], int(c["frame"])) for c in selected}
        stats = _error_summary(errs)
        return {
            "sweep": sweep, "value": value,
            "candidates_retained": len(selected),
            "frames_retained": len(frames),
            "median_m": stats["median_m"], "rmse_m": stats["rmse_m"],
            "p95_m": stats["p95_m"], "max_m": stats["max_m"],
            "within": stats["within"], "gt25": stats["gt25"],
        }

    rows.append(summarize("all_accepted_candidates", "all", candidates))
    with_prior = [c for c in candidates if c.get("prior_d") is not None]
    rows.append(summarize("all_accepted_with_prior", "all", with_prior))
    for threshold in (20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0, 110.0):
        rows.append(summarize(
            "prior_d_max_m", threshold,
            [c for c in with_prior if float(c["prior_d"]) <= threshold],
        ))
    for threshold in (2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 15.0):
        rows.append(summarize(
            "prior_yaw_max_deg", threshold,
            [c for c in with_prior if float(c["prior_yaw"]) <= threshold],
        ))
    for threshold in (2.0, 4.0, 6.0, 8.0, 10.0, 15.0, 20.0, 30.0):
        rows.append(summarize(
            "spread_max_m", threshold,
            [c for c in candidates if c.get("spread_max") is not None and float(c["spread_max"]) <= threshold],
        ))
    _write_csv(out_dir / "accepted_candidate_retention.csv", rows)
    return {
        "evidence_tier": "one-sided retention over 85 already-accepted Phase-4 candidates; cannot recover candidates rejected by default gates",
        "rows": rows,
    }


def _calibration_metrics(errors: list[np.ndarray], covs: list[np.ndarray]) -> dict[str, Any]:
    n = len(errors)
    if n == 0:
        return {"n": 0}
    nll = 0.0
    cov = {q: 0 for q in CHI2_DF2}
    m2_vals: list[float] = []
    err_norms = [float(np.linalg.norm(e)) for e in errors]
    for e, c in zip(errors, covs):
        c = 0.5 * (c + c.T)
        sign, logdet = np.linalg.slogdet(c)
        if sign <= 0 or not np.isfinite(logdet):
            return {"n": n, "error": "non-positive-definite covariance"}
        v = float(e @ np.linalg.inv(c) @ e)
        m2_vals.append(v)
        nll += 0.5 * (v + logdet + 2.0 * math.log(2.0 * math.pi))
        for q, thr in CHI2_DF2.items():
            cov[q] += int(v <= thr)
    stats = _error_summary(err_norms)
    return {
        "n": n,
        "nll": round(nll / n, 4),
        "cov50": round(cov[50] / n, 4),
        "cov90": round(cov[90] / n, 4),
        "cov95": round(cov[95] / n, 4),
        "m2_median": round(float(np.median(m2_vals)), 3),
        "rmse_m": stats["rmse_m"], "median_m": stats["median_m"],
        "p95_m": stats["p95_m"], "max_m": stats["max_m"], "within": stats["within"],
    }


def _fit_models(train: list[dict[str, Any]], kind: str) -> Any:
    errors = [r["e"] for r in train]
    covs = [r["C"] for r in train]
    if kind == "scale_raw":
        vals = [float(e @ np.linalg.inv(c) @ e) for e, c in zip(errors, covs)]
        lam = float(np.mean(vals)) / 2.0
        return lambda r, lam=lam: lam * r["C"]
    if kind == "iso":
        sig2 = float(np.mean([float(e @ e) for e in errors])) / 2.0
        return lambda r, sig2=sig2: sig2 * np.eye(2)
    if kind == "diag":
        sx2 = float(np.mean([float(e[0] ** 2) for e in errors]))
        sy2 = float(np.mean([float(e[1] ** 2) for e in errors]))
        m = np.diag([max(sx2, 1e-9), max(sy2, 1e-9)])
        return lambda r, m=m: m
    if kind == "full2x2":
        m = np.mean([np.outer(e, e) for e in errors], axis=0)
        m = 0.5 * (m + m.T) + 1e-6 * np.eye(2)
        return lambda r, m=m: m
    raise ValueError(kind)


def run_calibration(cache: Path, out_dir: Path) -> dict[str, Any]:
    specs = [
        ("forest_long_31s", "long_assets/forest_long_31s_stage13_visual.json",
         "long_assets/ins-slice-forest_long_31s.csv"),
        ("water_long_31s", "stage13_3_verify/visuals/water_long_31s_s13_3_cond_merge.json",
         "long_assets/ins-slice-water_long_31s.csv"),
        ("suburb_long_31s", "long_assets/suburb_long_31s_stage13_visual.json",
         "long_assets/ins-slice-suburb_long_31s.csv"),
        ("suburb_winter_11s", "stage13_3_verify/visuals/suburb_winter_11s_s13_3_cond_merge.json",
         "long_assets/ins-slice-suburb_winter_11s.csv"),
        ("suburb_summer_11s", "long_assets/suburb_summer_11s_stage13_visual.json",
         "long_assets/ins-slice-suburb_summer_11s.csv"),
        ("forest02", "stage13_vis_assets/forest02-visual.json",
         "stage13_assets/ins-slice-forest02.csv"),
        ("suburb01", "stage13_heldout/suburb01-stage13-visual.json",
         "stage13_assets/ins-slice-suburb01.csv"),
        ("urban01", "stage13_heldout/urban01-stage13-visual.json",
         "stage13_assets/ins-slice-urban01.csv"),
    ]
    rows: list[dict[str, Any]] = []
    skipped: list[str] = []
    for case, vis_rel, ins_rel in specs:
        data_dir = cache / case
        vis_path = cache / vis_rel
        ins_path = cache / ins_rel
        if not (vis_path.exists() and ins_path.exists() and (data_dir / "extrinsics.json").exists()):
            skipped.append(case)
            continue
        t_bc = np.asarray(json.loads((data_dir / "extrinsics.json").read_bytes())["T_bc"], float)
        origin = np.array([*json.loads((data_dir / "map.json").read_bytes())["bounds_m"][:2], 0.0], float)
        visual = json.loads(vis_path.read_text(encoding="utf-8"))
        visual_rows = visual.get("rows", [])
        stamps = np.array([int(r["timestamp_us"]) for r in visual_rows], dtype=np.int64)
        coords, _ = parse_reference(ins_path.read_text(encoding="utf-8"), stamps)
        for row, truth in zip(visual_rows, coords):
            for cand in row.get("candidates") or []:
                if cand.get("info_6x6") is None:
                    continue
                r_wc = np.asarray(cand["r_world_camera"], float)
                r_wb = r_wc @ t_bc[:3, :3].T
                info_b = transform_camera_info_to_body(cand["info_6x6"], r_wb, t_bc)
                cov6 = np.linalg.inv(0.5 * (info_b + info_b.T))
                cov2 = 0.5 * (cov6[:2, :2] + cov6[:2, :2].T)
                eigs = np.linalg.eigvalsh(cov2)
                if not np.isfinite(cov2).all() or eigs[0] <= 1e-9:
                    continue
                err = _body_en(cand, t_bc, origin) - truth[:2]
                mode = str(cand.get("acceptance_mode") or "strict")
                rows.append({
                    "case": case, "frame": row.get("frame"), "mode": mode,
                    "e": err, "C": cov2,
                })
    if not rows:
        raise RuntimeError("No calibration candidates with info_6x6 were found")

    def evaluate(method: str, scope: str, errors: list[np.ndarray], covs: list[np.ndarray],
                 case_name: str = "pooled") -> dict[str, Any]:
        m = _calibration_metrics(errors, covs)
        return {"method": method, "scope": scope, "case": case_name, **m}

    out_rows: list[dict[str, Any]] = []
    errors_all = [r["e"] for r in rows]
    covs_all = [r["C"] for r in rows]

    # Unscaled and uniform-scale baselines.
    for label, scale in [("raw_pnp_1.0", 1.0), ("uniform_1.2", 1.2), ("uniform_1.4", 1.4),
                         ("uniform_1.6", 1.6), ("uniform_2.0", 2.0)]:
        out_rows.append(evaluate(label, "in_sample", errors_all, [scale * scale * c for c in covs_all]))
    out_rows.append(evaluate(
        "hand_mode_scales", "in_sample", errors_all,
        [(HAND_SCALES.get(r["mode"], 1.0) ** 2) * r["C"] for r in rows],
    ))

    # Per-clip baselines for the hand-set and raw covariance.
    for case in sorted({r["case"] for r in rows}):
        sub = [r for r in rows if r["case"] == case]
        out_rows.append(evaluate(
            "raw_pnp_1.0", "in_sample", [r["e"] for r in sub], [r["C"] for r in sub], case,
        ))
        out_rows.append(evaluate(
            "hand_mode_scales", "in_sample", [r["e"] for r in sub],
            [(HAND_SCALES.get(r["mode"], 1.0) ** 2) * r["C"] for r in sub], case,
        ))

    # Leave-one-clip-out residual-fitted models.
    cases = sorted({r["case"] for r in rows})
    for kind in ("scale_raw", "iso", "diag", "full2x2"):
        all_e: list[np.ndarray] = []
        all_c: list[np.ndarray] = []
        for case in cases:
            train = [r for r in rows if r["case"] != case]
            test = [r for r in rows if r["case"] == case]
            if not train or not test:
                continue
            model = _fit_models(train, kind)
            pred_c = [model(r) for r in test]
            all_e.extend(r["e"] for r in test)
            all_c.extend(pred_c)
            out_rows.append(evaluate(
                f"loco_{kind}", "leave_one_clip_out", [r["e"] for r in test], pred_c, case,
            ))
        out_rows.append(evaluate(f"loco_{kind}", "leave_one_clip_out", all_e, all_c))

    _write_csv(out_dir / "calibration_comparison.csv", out_rows)
    summary = {
        "schema": "stage13-calibration-comparison-v1",
        "evidence_tier": "offline residual diagnostic on accepted raw candidates with info_6x6; not adopted as default",
        "cases": sorted({r["case"] for r in rows}),
        "skipped_cases": skipped,
        "candidate_count": len(rows),
        "mode_counts": {m: sum(r["mode"] == m for r in rows) for m in sorted({r["mode"] for r in rows})},
        "rows": out_rows,
    }
    (out_dir / "calibration_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8",
    )
    return summary


def _eskf_case_specs(cache: Path) -> dict[str, tuple[Path, Path, Path]]:
    return {
        "forest_long_31s": (cache / "forest_long_31s", cache / "long_assets/forest_long_31s_stage13_visual.json",
                             cache / "long_assets/ins-slice-forest_long_31s.csv"),
        "water_long_31s": (cache / "water_long_31s",
                           cache / "stage13_3_verify/visuals/water_long_31s_s13_3_cond_merge.json",
                           cache / "long_assets/ins-slice-water_long_31s.csv"),
        "suburb_long_31s": (cache / "suburb_long_31s", cache / "long_assets/suburb_long_31s_stage13_visual.json",
                            cache / "long_assets/ins-slice-suburb_long_31s.csv"),
        "suburb_winter_11s": (cache / "suburb_winter_11s",
                              cache / "stage13_3_verify/visuals/suburb_winter_11s_s13_3_cond_merge.json",
                              cache / "long_assets/ins-slice-suburb_winter_11s.csv"),
        "suburb_summer_11s": (cache / "suburb_summer_11s",
                              cache / "long_assets/suburb_summer_11s_stage13_visual.json",
                              cache / "long_assets/ins-slice-suburb_summer_11s.csv"),
        "forest02": (cache / "forest02", cache / "stage13_vis_assets/forest02-visual.json",
                     cache / "stage13_assets/ins-slice-forest02.csv"),
        "suburb01": (cache / "suburb01", cache / "stage13_heldout/suburb01-stage13-visual.json",
                     cache / "stage13_assets/ins-slice-suburb01.csv"),
        "urban01": (cache / "urban01", cache / "stage13_heldout/urban01-stage13-visual.json",
                    cache / "stage13_assets/ins-slice-urban01.csv"),
    }


def _eval_case(spec: tuple[Path, Path, Path], case: str, **kwargs: Any) -> dict[str, Any]:
    from run_stage13_2_verify import _eval_visual_json
    data_dir, visual, ins_path = spec
    return _eval_visual_json(case, data_dir, visual, ins_path, **kwargs)


def run_eskf_sweeps(cache: Path, out_dir: Path, *, cases: list[str] | None = None) -> dict[str, Any]:
    specs = _eskf_case_specs(cache)
    if cases:
        specs = {k: v for k, v in specs.items() if k in cases}

    speed_rows: list[dict[str, Any]] = []
    for case, spec in specs.items():
        for speed in (55.0, 60.0, 65.0, 70.0, 75.0, 80.0):
            res = _eval_case(spec, case, use_info_matrix=True, max_refit_speed_mps=speed)
            speed_rows.append({
                "case": case, "max_refit_speed_mps": speed,
                "outputs": res["outputs"], "frames": res["frames"],
                "rmse_m": res["rmse_m"], "median_m": res["median_m"],
                "p95_m": res["p95_m"], "max_m": res["max_m"],
                "within": res["within"], "gate_rejected_speed": res["gate_rejected_speed"],
                "refit_count": res["refit_count"],
            })
    _write_csv(out_dir / "speed_gate_sweep.csv", speed_rows)

    scale_configs: list[tuple[str, dict[str, float]]] = [
        ("raw_all_1.0", {"strict": 1.0, "relaxed_prior": 1.0, "relaxed_consensus": 1.0,
                         "relaxed_prior_consensus": 1.0}),
        ("hand_default", dict(HAND_SCALES)),
    ]
    for mode in ("relaxed_prior", "relaxed_consensus", "relaxed_prior_consensus"):
        for value in (1.0, 1.2, 1.4, 1.6, 2.0):
            cfg = dict(HAND_SCALES)
            cfg[mode] = value
            scale_configs.append((f"{mode}_{value:g}", cfg))
    # Deduplicate configurations that equal hand_default or raw.
    seen: set[tuple[tuple[str, float], ...]] = set()
    unique_configs: list[tuple[str, dict[str, float]]] = []
    for label, cfg in scale_configs:
        key = tuple(sorted(cfg.items()))
        if key in seen:
            continue
        seen.add(key)
        unique_configs.append((label, cfg))

    cov_cases = {
        "forest_long_31s", "water_long_31s", "suburb_winter_11s",
        "suburb_summer_11s", "suburb01", "urban01",
    }
    cov_specs = {k: v for k, v in specs.items() if k in cov_cases}
    cov_rows: list[dict[str, Any]] = []
    old_filter = filter_mod.ACCEPTANCE_COV_SCALES
    old_online = online_mod.ACCEPTANCE_COV_SCALES
    try:
        for label, cfg in unique_configs:
            filter_mod.ACCEPTANCE_COV_SCALES = dict(cfg)
            online_mod.ACCEPTANCE_COV_SCALES = dict(cfg)
            for case, spec in cov_specs.items():
                res = _eval_case(
                    spec, case, use_info_matrix=True, max_refit_speed_mps=70.0,
                )
                cov_rows.append({
                    "config": label, "case": case, "max_refit_speed_mps": 70.0,
                    "outputs": res["outputs"], "frames": res["frames"],
                    "rmse_m": res["rmse_m"], "median_m": res["median_m"],
                    "p95_m": res["p95_m"], "max_m": res["max_m"],
                    "within": res["within"], "info_updates": res["info_updates"],
                })
    finally:
        filter_mod.ACCEPTANCE_COV_SCALES = old_filter
        online_mod.ACCEPTANCE_COV_SCALES = old_online
    _write_csv(out_dir / "covariance_scale_sweep.csv", cov_rows)
    return {
        "evidence_tier": "ESKF evaluation over cached visual JSONs at explicit speed / patched covariance scales",
        "speed_rows": speed_rows,
        "covariance_rows": cov_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--skip-eskf", action="store_true")
    parser.add_argument("--cases", nargs="*", default=None)
    args = parser.parse_args()
    cache = args.cache
    out_dir = args.out or (cache / "stage13_parameter_audit")
    out_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {
        "schema": "stage13-parameter-audit-v1",
        "cache": str(cache),
        "evidence_tiers": {
            "replay_gate_sweep": "exact raw replay, forest_long_31s, require_centre_in=True",
            "accepted_candidate_retention": "one-sided retention on accepted candidates only",
            "speed_gate_sweep": "cached visual JSONs, explicit max_refit_speed_mps",
            "covariance_scale_sweep": "cached visual JSONs, both filter/online ACCEPTANCE_COV_SCALES patched",
            "calibration_comparison": "offline diagnostic; not adopted as default",
        },
        "partial_or_unmeasured": [
            "merge_skip_min_inliers: continuous sweep not available offline (only cached skip=60 vs always-merge endpoint ablations)",
            "dsm_sigma_m: continuous sweep not available offline (only cached 0.0 vs 1.5 endpoint ablations)",
            "prior_k_sigma/prior_min_radius_m/prior_min_sigma_m: inert at defaults because 3*max(sigma,40) >= 120 > cap 100",
            "accepted-candidate retention curves cannot recover candidates rejected by default gates",
            "replay gate sweep uses require_centre_in=True because replay records lack info_6x6",
        ],
    }
    summary["replay_gate_sweep"] = run_replay_sweeps(cache, out_dir)
    summary["accepted_candidate_retention"] = run_retention_sweeps(cache, out_dir)
    summary["calibration_comparison"] = run_calibration(cache, out_dir)
    if not args.skip_eskf:
        summary["eskf_sweeps"] = run_eskf_sweeps(cache, out_dir, cases=args.cases)
    (out_dir / "parameter_audit_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8",
    )
    print(f"Wrote audit artifacts to {out_dir}")


if __name__ == "__main__":
    main()
