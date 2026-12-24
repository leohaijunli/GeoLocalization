"""Stage 11 LTC geolocalization simulation / evaluation.

Runs the Stage 11 online localizer stack on the frozen LTC visual replays and
INS reference slices:

- Async ESKF + IMU-preintegrated velocity refit (`VelocityRefitOnlineLocalizer`)
- DSM-raycast KLT visual odometry (`DsmVoBridge`, win 31 / 4 pyramid levels)
- Quality-scaled visual covariance (`pose_quality` -> observation_cov)
- Speed / heading / NIS joint fix gating
- Low-texture water pre-gate and automatic `water_landmark` visual routing
- Skip DSM-VO on frames that already have a visual map fix

Prepared per-case data directories are expected to come from
`ltc_forest_inputs` + `ltc_forest_map`; frozen visual JSON / INS slices are
supplied through `--assets`.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import time
from pathlib import Path

import cv2
import numpy as np

from trailfix.core.dsm_vo import DsmVoBridge
from trailfix.core.filter import REACQ_AGE_S, REACQ_MIN_HULL, REACQ_MIN_INLIERS
from trailfix.core.map_store import MapStore
from trailfix.core.multi_hypothesis import MultiHypothesisESKF
from trailfix.core.online import body_info_from_quality
from trailfix.core.online_refit import RefitOnlineConfig, VelocityRefitOnlineLocalizer
from trailfix.core.scene_gate import low_texture_fraction

from .io_utils import write_json
from .ltc_forest_cases import CASES, MAP_CRS
from .ltc_forest_fusion import body_fix, imu_noise, load_imu
from .ltc_forest_score import error_stats, parse_reference


@dataclass(frozen=True)
class EvalCase:
    name: str
    case: str
    data_subdir: str
    visual: str
    landmark_visual: str | None
    ins: str


CASES_STAGE11 = (
    EvalCase("forest01", "forest01", "forest-repeat", "base_visual_cached.json", None, "ins-slice.csv"),
    EvalCase("suburb01", "suburb01", "suburb01", "suburb01-visual.json", None, "ins-slice-suburb01.csv"),
    EvalCase("urban01", "urban01", "urban01", "urban01-visual.json", None, "ins-slice-urban01.csv"),
    EvalCase("forest02", "forest02", "forest02", "forest02-visual.json", None, "ins-slice-forest02.csv"),
    EvalCase(
        "water_base", "random-water01", "random-water01", "water_base_visual.json",
        "water_landmark_visual.json", "ins-slice-random-water01.csv",
    ),
    EvalCase(
        "water_landmark", "random-water01", "random-water01", "water_landmark_visual.json",
        None, "ins-slice-random-water01.csv",
    ),
    EvalCase(
        "forest_long_31s", "forest_long_31s", "forest_long_31s", "forest_long_31s-visual.json",
        None, "ins-slice-forest_long_31s.csv",
    ),
    EvalCase(
        "water_long_31s", "water_long_31s", "water_long_31s", "water_long_31s-visual.json",
        "water_long_31s-landmark-visual.json", "ins-slice-water_long_31s.csv",
    ),
)


def _pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    return round(float(np.percentile(values, q)), 2)


def _stage12_multi_fixes(
    row: dict, t: float, t_bc: np.ndarray, origin: np.ndarray
) -> tuple[list, list]:
    """Build Stage12 pose candidates, ignoring foreign candidate schemas.

    Older landmark replay JSONs also carry a ``candidates`` list, but with
    nested ``pose`` entries instead of ``enu_m``/``r_world_camera``.  Only
    Stage12 pose candidates are eligible for multi-fix fusion; malformed or
    non-finite candidates are skipped instead of poisoning a whole frame.
    """
    fixes: list = []
    qualities: list = []
    for candidate in row.get("candidates") or []:
        if not isinstance(candidate, dict):
            continue
        if "enu_m" not in candidate or "r_world_camera" not in candidate:
            continue
        try:
            enu = np.asarray(candidate["enu_m"], dtype=float)
            rot = np.asarray(candidate["r_world_camera"], dtype=float)
        except (TypeError, ValueError):
            continue
        if enu.shape != (3,) or rot.shape != (3, 3):
            continue
        if not (np.isfinite(enu).all() and np.isfinite(rot).all()):
            continue
        try:
            fix = body_fix(candidate, t, t_bc, origin)
        except (KeyError, TypeError, ValueError):
            continue
        if not (np.isfinite(fix.p).all() and np.isfinite(fix.r).all()):
            continue
        fixes.append(fix)
        qualities.append(dict(candidate))
    if len(fixes) > 1 or (row.get("status") == "ambiguous" and fixes):
        return fixes, qualities
    return [], []


def _select_visual_branch(data: Path, assets: Path, spec: EvalCase) -> tuple[Path, str, float]:
    base = assets / spec.visual
    rows = json.loads(base.read_text("utf-8"))["rows"]
    fractions = []
    for row in rows:
        gray = cv2.imdecode(np.frombuffer((data / f"{row['frame']}.png").read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
        fractions.append(low_texture_fraction(gray))
    water_med = float(np.median(fractions)) if fractions else 0.0
    if spec.landmark_visual is not None and water_med >= 0.35:
        return assets / spec.landmark_visual, "water_landmark", water_med
    return base, "default", water_med


def run_case(
    spec: EvalCase,
    cache: Path,
    assets: Path,
    ins_dir: Path,
    *,
    use_info_matrix: bool = False,
    use_multi_hypothesis: bool = False,
) -> dict:
    data = cache / spec.data_subdir
    case = CASES[spec.case]
    vis_path, branch, water_med = _select_visual_branch(data, assets, spec)
    visual = json.loads(vis_path.read_text("utf-8"))
    rows = visual["rows"]
    map_info = json.loads((data / "map.json").read_bytes())
    t_bc = np.asarray(json.loads((data / "extrinsics.json").read_bytes())["T_bc"], float)
    camera = json.loads((data / "camera.json").read_bytes())
    imu = load_imu(data / "imu.csv", rows[0]["timestamp_us"])
    noise = imu_noise(json.loads((data / "imu_noise.json").read_bytes()))
    origin = np.array([*case.bounds[:2], 0.0])
    store = MapStore(
        data / "ortho.tif", data / "dsm.tif",
        expected_crs=MAP_CRS, expected_bounds=case.bounds,
        expected_ortho_sha256=map_info["ortho"]["sha256"],
        expected_dsm_sha256=map_info["dsm"]["sha256"],
    )
    surface = store.load_surface()
    dsm_vo = DsmVoBridge(surface, camera["K"], camera["dist"])
    loc = VelocityRefitOnlineLocalizer(RefitOnlineConfig(use_info_matrix=use_info_matrix))
    mh = MultiHypothesisESKF() if use_multi_hypothesis else None

    t0 = rows[0]["timestamp_us"]
    positions: list[list[float] | None] = []
    vo_valid_flags: list[bool] = []
    vo_ms: list[float] = []
    step_ms: list[float] = []
    fix_ms: list[float] = []
    init_ms: list[float] = []
    skipped_by_fix = 0
    prev_gray = prev_t = prev_p_cam = prev_r_wc = None

    for row in rows:
        stamp = row["timestamp_us"]
        t = (stamp - t0) * 1e-6
        pose = row.get("camera_pose")
        fixes = [(body_fix(pose, t, t_bc, origin), pose)] if pose is not None else []
        multi_fixes, multi_qualities = _stage12_multi_fixes(row, t, t_bc, origin)
        has_visual = bool(fixes) or bool(multi_fixes)
        gray = cv2.imdecode(np.frombuffer((data / f"{row['frame']}.png").read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
        est = None
        if loc.state is not None and prev_gray is not None and prev_p_cam is not None:
            if has_visual:
                skipped_by_fix += 1
            else:
                pred = loc.state.clone()
                pred.predict(imu, t, noise)
                r_cur_wc = pred.r @ t_bc[:3, :3]
                tic = time.perf_counter()
                est = dsm_vo.estimate(prev_gray, gray, prev_p_cam, prev_r_wc, r_cur_wc, t - prev_t)
                vo_ms.append((time.perf_counter() - tic) * 1000.0)
                vo_valid_flags.append(bool(est.valid))
        else:
            vo_valid_flags.append(False)

        pos = None
        if loc.state is None:
            if fixes:
                fix, _ = fixes[0]
                tic = time.perf_counter()
                loc.initialize(fix)
                if mh is not None:
                    mh.seed_from_state(loc.state)
                init_ms.append((time.perf_counter() - tic) * 1000.0)
                pos = (loc.state.p[:2] + origin[:2]).tolist()
            elif multi_fixes:
                tic = time.perf_counter()
                loc.initialize(multi_fixes[0])
                if mh is not None:
                    mh.seed_from_state(loc.state)
                init_ms.append((time.perf_counter() - tic) * 1000.0)
                pos = (loc.state.p[:2] + origin[:2]).tolist()
        else:
            use_vo = (
                est is not None and est.valid
                and est.velocity_world is not None and est.cov_vel is not None
                and not has_visual
            )
            tic = time.perf_counter()
            loc.step_fast(
                row["frame"], stamp, t, imu, noise,
                vo_vel=est.velocity_world if use_vo else None,
                vo_cov=est.cov_vel if use_vo else None,
            )
            if mh is not None and mh.is_multimodal:
                mh.predict_all(
                    imu, t, noise,
                    vo_vel=est.velocity_world if use_vo else None,
                    vo_cov=est.cov_vel if use_vo else None,
                )
            step_ms.append((time.perf_counter() - tic) * 1000.0)
            if has_visual:
                ref_pose = pose if pose is not None else (multi_qualities[0] if multi_qualities else {})
                coast_s = t - loc.state.last
                strict_mode = str(ref_pose.get("acceptance_mode") or "strict") == "strict"
                strong = (
                    strict_mode
                    and coast_s >= REACQ_AGE_S
                    and (ref_pose.get("inliers") or 0) >= REACQ_MIN_INLIERS
                    and (ref_pose.get("hull_fraction") or 0.0) >= REACQ_MIN_HULL
                )
                tic = time.perf_counter()
                if multi_fixes:
                    info_bodies = [
                        body_info_from_quality(q, f.r, t_bc) if use_info_matrix else None
                        for f, q in zip(multi_fixes, multi_qualities)
                    ]
                    # Stage13.1 fix: only delegate to MultiHypothesisESKF when the
                    # filter has already exited the velocity-refit init window AND
                    # either already holds live branches or sees >=2 separated modes.
                    # Unimodal/init frames stay on loc.apply_multi_fix so velocity refit,
                    # joint fix gating, and heading-bias updates are never bypassed.
                    can_branch = (
                        mh is not None
                        and not strong
                        and loc.refit_count >= 2
                        and (mh.is_multimodal or mh.count_modes(multi_fixes, multi_qualities) >= 2)
                    )
                    if can_branch:
                        if not mh.is_multimodal:
                            mh.seed_from_state(loc.state)
                        mh.observe_candidates(
                            multi_fixes, multi_qualities, info_bodies=info_bodies
                        )
                        if mh.active_state is not None:
                            loc.state = mh.active_state.clone()
                            loc.buffer.record(loc.state)
                    else:
                        loc.apply_multi_fix(
                            multi_fixes, multi_qualities, imu, noise, current_t=t,
                            strong_reacq=strong, single_candidate=True,
                            info_bodies=info_bodies,
                        )
                        if mh is not None and loc.state is not None:
                            mh.seed_from_state(loc.state)
                else:
                    fix, pose_dict = fixes[0]
                    info_b = body_info_from_quality(pose_dict, fix.r, t_bc) if use_info_matrix else None
                    if mh is not None and mh.is_multimodal and not strong:
                        mh.observe_candidates([fix], [pose_dict], info_bodies=[info_b])
                        if mh.active_state is not None:
                            loc.state = mh.active_state.clone()
                            loc.buffer.record(loc.state)
                    else:
                        loc.apply_delayed_fix(
                            fix, imu, noise, current_t=t, pose_quality=pose_dict,
                            info_body=info_b, strong_reacq=strong, single_candidate=True,
                        )
                        if mh is not None and loc.state is not None:
                            mh.seed_from_state(loc.state)
                fix_ms.append((time.perf_counter() - tic) * 1000.0)
            active_state = mh.active_state if (mh is not None and mh.is_multimodal) else loc.state
            pos = (active_state.p[:2] + origin[:2]).tolist()
        positions.append(pos)

        prev_gray = gray
        prev_t = t
        if loc.state is not None:
            prev_p_cam = loc.state.p + loc.state.r @ t_bc[:3, 3] + origin
            prev_r_wc = loc.state.r @ t_bc[:3, :3]
        else:
            prev_p_cam = prev_r_wc = None

    stamps = np.array([r["timestamp_us"] for r in rows], dtype=np.int64)
    coords, _ = parse_reference((ins_dir / spec.ins).read_text(encoding="ascii"), stamps)
    errors = [
        None if p is None else float(np.linalg.norm(np.asarray(p[:2]) - truth[:2]))
        for p, truth in zip(positions, coords)
    ]
    valid = [e for e in errors if e is not None]
    if valid:
        s = error_stats(valid)
        metrics = {
            "outputs": len(valid),
            "median_m": round(s["median_m"], 2),
            "rmse_m": round(s["rmse_m"], 2),
            "p95_m": round(s["p95_m"], 2),
            "max_m": round(s["max_m"], 2),
            "within_m": {str(m): sum(e <= m for e in valid) for m in (5, 10, 25)},
        }
    else:
        metrics = {"outputs": 0}

    return {
        "schema": "ltc-stage11-eval-v1",
        "case": spec.name,
        "ltc_case": spec.case,
        "visual_file": vis_path.name,
        "visual_branch": branch,
        "water_fraction_median": round(water_med, 4),
        "metrics": metrics,
        "timing_ms": {
            "dsm_vo": {
                "calls": len(vo_ms), "valid": sum(vo_valid_flags),
                "skipped_by_fix": skipped_by_fix,
                "p50": _pct(vo_ms, 50), "p95": _pct(vo_ms, 95),
            },
            "step_fast": {"calls": len(step_ms), "p50": _pct(step_ms, 50), "p95": _pct(step_ms, 95)},
            "apply_delayed_fix": {"calls": len(fix_ms), "p50": _pct(fix_ms, 50), "p95": _pct(fix_ms, 95)},
            "initialize": {"calls": len(init_ms), "p50": _pct(init_ms, 50)},
        },
        "dsm_vo_gate": {
            "attempts": dsm_vo.attempts,
            "valid": dsm_vo.valid_estimates,
            "skipped": dsm_vo.skipped_attempts,
            "skipped_low_texture": dsm_vo.skipped_low_texture,
        },
        "stats": dict(loc.stats.__dict__),
        "stage13": {
            "use_info_matrix": use_info_matrix,
            "use_multi_hypothesis": use_multi_hypothesis,
            "info_updates": loc.stats.info_updates + (0 if mh is None else mh.stats.info_updates),
            "info_updates_eskf": loc.stats.info_updates,
            "info_updates_mh": 0 if mh is None else mh.stats.info_updates,
            "multi_hypothesis": None if mh is None else dict(mh.stats.__dict__),
        },
        "refit_count": loc.refit_count,
        "refit_rejected_count": loc.refit_rejected_count,
        "errors_m": [None if e is None else round(e, 2) for e in errors],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True, help="Directory with prepared LTC case folders")
    parser.add_argument("--assets", type=Path, required=True, help="Directory with frozen visual JSON and INS slices")
    parser.add_argument("--ins", type=Path, default=None, help="Directory with INS reference slices (default: --assets)")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for JSON results")
    parser.add_argument("--case", action="append", choices=[c.name for c in CASES_STAGE11],
                        help="Run only selected case(s); default: all six")
    parser.add_argument("--use-info-matrix", action="store_true",
                        help="Stage13: fuse anisotropic 6x6 PnP Fisher information matrices")
    parser.add_argument("--use-multi-hypothesis", action="store_true",
                        help="Stage13: enable conditional 2-4 mode cross-frame ESKF disambiguation")
    args = parser.parse_args()

    selected = [c for c in CASES_STAGE11 if not args.case or c.name in args.case]
    args.out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for spec in selected:
        result = run_case(
            spec, args.cache, args.assets, args.ins or args.assets,
            use_info_matrix=args.use_info_matrix,
            use_multi_hypothesis=args.use_multi_hypothesis,
        )
        write_json(args.out / f"{spec.name}.json", result)
        summary[spec.name] = result
        m = result["metrics"]
        print(
            "%s[%s]: outputs=%d median=%.2f rmse=%.2f p95=%.2f max=%.2f within=%s"
            % (spec.name, result["visual_branch"], m["outputs"], m["median_m"], m["rmse_m"],
               m["p95_m"], m["max_m"], m["within_m"])
        )
    write_json(args.out / "summary.json", {
        "schema": "ltc-stage11-summary-v1",
        "method": "Stage 11: async ESKF + velocity refit + quality-covariance gating + DSM-VO "
                  "with tuned KLT/low-texture pre-gate + landmark routing",
        "cases": summary,
    })


if __name__ == "__main__":
    main()
