"""Stage 13.2 verification script (self-contained, cross-platform).

Verifies all three Stage 13.2 changes and produces paste-ready paper tables:
  1. Conditional merge (`merge_only_on_weak=True`):
     - `suburb_winter_11s`: checks raw median recovers toward 1.74 m (vs 4.21 m under merge_always)
     - `water_long_31s`: checks 21/32 recall & ~1400 s latency are preserved
     - Optional `--include-no-dsm`: runs `dsm_sigma_m=0.0` on `water_long_31s` to isolate
       `merge` vs `dsm_sigma_m=1.5` cleanly for the paper.
  2. `prior_trajectories` `str | Path` compatibility:
     - Exercises `_load_causal_priors(str(prior_path), ...)` directly.
  3. Startup speed-gate corroboration (`online_refit.py`) on `suburb_summer_11s` (fast, no re-matching!):
     - `s13_1_no_recovery`:  max_refit_speed_mps=60.0, init_speed_corroborate_recovery=False
     - `s13_2_corroborated`: max_refit_speed_mps=60.0, init_speed_corroborate_recovery=True
     - `speed_70`:           max_refit_speed_mps=70.0, init_speed_corroborate_recovery=True
     Prints per-frame errors for frames 0..3 (so frame 215750 and t>=2.0 recovery are explicit).

Handles clips both inside and outside `lab.ltc.ltc_forest_cases.CASES`
(`suburb_winter_11s`, `suburb_summer_11s`, `water_long_31s`, `forest_long_31s`, `suburb_long_31s`)
by reading `bounds_m` / `campaign` directly from each prepared directory's `inputs.json` / `map.json`.

Example (Windows PowerShell):
    # 1. Fast unit tests + suburb_summer_11s refit ablation (seconds, no ONNX matching)
    python -m unittest discover -s tests -q
    python run_stage13_2_verify.py `
      --cache <prepared_ltc_cache> `
      --assets <assets_dir> `
      --out <verify_out_dir> `
      --summer-visual <path_to_suburb_summer_11s_stage13_visual.json> `
      --verify-summer-refit

    # 2. Verify Stage 13.2 conditional merge on suburb_winter_11s + water_long_31s
    python run_stage13_2_verify.py `
      --cache <prepared_ltc_cache> `
      --models <raco_aliked_models_dir> `
      --assets <assets_dir> `
      --out <verify_out_dir> `
      --verify-vision `
      --include-no-dsm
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
from lab.ltc.ltc_forest_fusion import body_fix, imu_noise, load_imu
from lab.ltc.ltc_forest_score import error_stats, parse_reference
from lab.ltc.ltc_stage11_eval import _stage12_multi_fixes
from trailfix.core.dsm_vo import DsmVoBridge
from trailfix.core.filter import REACQ_AGE_S, REACQ_MIN_HULL, REACQ_MIN_INLIERS
from trailfix.core.map_store import MapStore
from trailfix.core.matcher import MIN_INLIERS, RaCoAlikedLightGlueMatcher, tile_bounds
from trailfix.core.multi_hypothesis import MultiHypothesisESKF
from trailfix.core.online import body_info_from_quality
from trailfix.core.online_refit import RefitOnlineConfig, VelocityRefitOnlineLocalizer


DEFAULT_VISION_CASES = ("suburb_winter_11s", "water_long_31s")
ALL_SUPPORTED_CASES = (
    "suburb_winter_11s",
    "water_long_31s",
    "forest_long_31s",
    "suburb_long_31s",
    "suburb_summer_11s",
)


def _fmt(val: float | None, digits: int = 2) -> str:
    return "—" if val is None else f"{val:.{digits}f}"


def _body_en(pose: dict[str, Any], t_bc: np.ndarray, origin: np.ndarray) -> np.ndarray:
    r_wc = np.asarray(pose["r_world_camera"], dtype=float)
    r_wb = r_wc @ t_bc[:3, :3].T
    cam_local = np.asarray(pose["enu_m"], dtype=float) - origin
    body_local = cam_local - r_wb @ t_bc[:3, 3]
    return body_local[:2] + origin[:2]


def _status_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for r in rows:
        st = str(r.get("status", "unknown"))
        counts[st] = counts.get(st, 0) + 1
    return counts


def _raw_audit(
    case_name: str,
    visual_json: Path,
    data_dir: Path,
    ins_path: Path,
) -> dict[str, Any]:
    visual = json.loads(visual_json.read_text(encoding="utf-8"))
    rows = visual["rows"]
    map_info = json.loads((data_dir / "map.json").read_bytes())
    bounds = tuple(int(x) for x in map_info["bounds_m"])
    origin = np.array([*bounds[:2], 0.0], dtype=float)
    t_bc = np.asarray(json.loads((data_dir / "extrinsics.json").read_bytes())["T_bc"], dtype=float)
    stamps = np.array([int(r["timestamp_us"]) for r in rows], dtype=np.int64)
    coords, _ = parse_reference(ins_path.read_text(encoding="utf-8"), stamps)

    errors: list[float] = []
    candidates_total = 0
    search_modes: dict[str, int] = {}
    gt25: list[str] = []
    for row, truth in zip(rows, coords):
        sm = str(row.get("search_mode", "unknown"))
        search_modes[sm] = search_modes.get(sm, 0) + 1
        candidates_total += len(row.get("candidates") or [])
        pose = row.get("camera_pose")
        if pose is None:
            continue
        err = float(np.linalg.norm(_body_en(pose, t_bc, origin) - truth[:2]))
        errors.append(err)
        if err > 25.0:
            gt25.append(f"{row['frame']}({err:.2f}m)")

    stats = error_stats(errors) if errors else None
    return {
        "case": case_name,
        "frames": len(rows),
        "outputs": len(errors),
        "status_counts": _status_counts(rows),
        "search_modes": search_modes,
        "candidates": candidates_total,
        "median_m": round(stats["median_m"], 2) if stats else None,
        "rmse_m": round(stats["rmse_m"], 2) if stats else None,
        "p95_m": round(stats["p95_m"], 2) if stats else None,
        "max_m": round(stats["max_m"], 2) if stats else None,
        "within": (
            f"{sum(e <= 5 for e in errors)}/{sum(e <= 10 for e in errors)}/{sum(e <= 25 for e in errors)}"
            if errors else "0/0/0"
        ),
        "gt25_count": len(gt25),
        "gt25_frames": gt25,
    }


def _run_vision_s13_2(
    case_name: str,
    label: str,
    data_dir: Path,
    prior_path: Path | None,
    out_json: Path,
    meta_json: Path,
    args: argparse.Namespace,
    *,
    merge_only_on_weak: bool,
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
        raise ValueError("--models is required when running --verify-vision for missing JSONs")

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
    store = MapStore(
        data_dir / "ortho.tif",
        data_dir / "dsm.tif",
        expected_crs=MAP_CRS,
        expected_bounds=bounds,
        expected_ortho_sha256=map_info["ortho"]["sha256"],
        expected_dsm_sha256=map_info["dsm"]["sha256"],
        cache_dir=args.tile_cache,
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
        # Intentionally pass str(prior_path) to verify Stage 13.2 Fix 2 live.
        priors = fv._load_causal_priors(
            str(prior_path), np.asarray(ext["T_bc"], float), np.array([*bounds[:2], 0.0])
        )

    adaptive = fv.AdaptiveAcceptance(
        enabled=True,
        require_centre_in=False,
    )
    print(
        f"[run vision] {case_name}/{label}: frames={len(frames)} cache_hit={cache_hit} "
        f"priors={len(priors)} merge_only_on_weak={merge_only_on_weak} dsm_sigma_m={dsm_sigma_m}",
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
            dsm_sigma_m=dsm_sigma_m,
        )
        rows.append(res)
        print(
            f"  {case_name}/{label} {res['frame']}: {res['status']} | "
            f"mode={res['search_mode']} | inl={res['max_pnp_inliers']}",
            flush=True,
        )

    elapsed_s = round(time.perf_counter() - t0, 2)
    write_json(out_json, {
        "schema": "ltc-stage13-2-visual-v1",
        "case": case_name,
        "label": label,
        "campaign": manifest.get("campaign"),
        "horizontal_crs": MAP_CRS,
        "bounds_m": list(bounds),
        "elapsed_s": elapsed_s,
        "method": {
            "merge_tile_correspondences": True,
            "merge_only_on_weak": merge_only_on_weak,
            "dsm_sigma_m": dsm_sigma_m,
            "require_centre_in": False,
        },
        "status_counts": _status_counts(rows),
        "rows": rows,
    })
    meta_json.write_text(json.dumps({
        "case": case_name,
        "label": label,
        "elapsed_s": elapsed_s,
        "merge_only_on_weak": merge_only_on_weak,
        "dsm_sigma_m": dsm_sigma_m,
    }, indent=2), encoding="utf-8")
    print(f"[done vision] {case_name}/{label}: {elapsed_s:.2f}s | {_status_counts(rows)}", flush=True)
    return elapsed_s


def _eval_visual_json(
    case_name: str,
    data_dir: Path,
    visual_json: Path,
    ins_path: Path,
    *,
    use_info_matrix: bool,
    use_multi_hypothesis: bool = False,
    max_refit_speed_mps: float = 60.0,
    init_speed_corroborate_recovery: bool = True,
) -> dict[str, Any]:
    visual = json.loads(visual_json.read_text(encoding="utf-8"))
    rows = visual["rows"]
    map_info = json.loads((data_dir / "map.json").read_bytes())
    bounds = tuple(int(x) for x in map_info["bounds_m"])
    t_bc = np.asarray(json.loads((data_dir / "extrinsics.json").read_bytes())["T_bc"], dtype=float)
    camera = json.loads((data_dir / "camera.json").read_bytes())
    imu = load_imu(data_dir / "imu.csv", rows[0]["timestamp_us"])
    noise = imu_noise(json.loads((data_dir / "imu_noise.json").read_bytes()))
    origin = np.array([*bounds[:2], 0.0], dtype=float)

    store = MapStore(
        data_dir / "ortho.tif",
        data_dir / "dsm.tif",
        expected_crs=MAP_CRS,
        expected_bounds=bounds,
        expected_ortho_sha256=map_info["ortho"]["sha256"],
        expected_dsm_sha256=map_info["dsm"]["sha256"],
    )
    dsm_vo = DsmVoBridge(store.load_surface(), camera["K"], camera["dist"])
    cfg = RefitOnlineConfig(
        use_info_matrix=use_info_matrix,
        max_refit_speed_mps=max_refit_speed_mps,
        init_speed_corroborate_recovery=init_speed_corroborate_recovery,
    )
    loc = VelocityRefitOnlineLocalizer(cfg)
    mh = MultiHypothesisESKF() if use_multi_hypothesis else None

    t0 = rows[0]["timestamp_us"]
    positions: list[list[float] | None] = []
    frame_ids: list[str] = []
    prev_gray = prev_t = prev_p_cam = prev_r_wc = None

    for row in rows:
        frame_ids.append(str(row["frame"]))
        stamp = row["timestamp_us"]
        t = (stamp - t0) * 1e-6
        pose = row.get("camera_pose")
        fixes = [(body_fix(pose, t, t_bc, origin), pose)] if pose is not None else []
        multi_fixes, multi_qualities = _stage12_multi_fixes(row, t, t_bc, origin)
        has_visual = bool(fixes) or bool(multi_fixes)
        gray = cv2.imdecode(
            np.frombuffer((data_dir / f"{row['frame']}.png").read_bytes(), np.uint8),
            cv2.IMREAD_GRAYSCALE,
        )

        est = None
        if loc.state is not None and prev_gray is not None and prev_p_cam is not None and not has_visual:
            pred = loc.state.clone()
            pred.predict(imu, t, noise)
            est = dsm_vo.estimate(prev_gray, gray, prev_p_cam, prev_r_wc, pred.r @ t_bc[:3, :3], t - prev_t)

        pos = None
        if loc.state is None:
            init_fix = fixes[0][0] if fixes else (multi_fixes[0] if multi_fixes else None)
            if init_fix is not None:
                loc.initialize(init_fix)
                if mh is not None:
                    mh.seed_from_state(loc.state)
                pos = (loc.state.p[:2] + origin[:2]).tolist()
        else:
            use_vo = (
                est is not None and est.valid
                and est.velocity_world is not None and est.cov_vel is not None
                and not has_visual
            )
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
                if multi_fixes:
                    info_bodies = [
                        body_info_from_quality(q, f.r, t_bc) if use_info_matrix else None
                        for f, q in zip(multi_fixes, multi_qualities)
                    ]
                    can_branch = (
                        mh is not None
                        and not strong
                        and loc.refit_count >= 2
                        and (mh.is_multimodal or mh.count_modes(multi_fixes, multi_qualities) >= 2)
                    )
                    if can_branch:
                        if not mh.is_multimodal:
                            mh.seed_from_state(loc.state)
                        mh.observe_candidates(multi_fixes, multi_qualities, info_bodies=info_bodies)
                        if mh.active_state is not None:
                            loc.state = mh.active_state.clone()
                            loc.buffer.record(loc.state)
                    else:
                        loc.apply_multi_fix(
                            multi_fixes, multi_qualities, imu, noise, current_t=t,
                            strong_reacq=strong, single_candidate=True, info_bodies=info_bodies,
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

    stamps = np.array([int(r["timestamp_us"]) for r in rows], dtype=np.int64)
    coords, _ = parse_reference(ins_path.read_text(encoding="utf-8"), stamps)
    per_frame_err = [
        None if p is None else round(float(np.linalg.norm(np.asarray(p[:2]) - truth[:2])), 2)
        for p, truth in zip(positions, coords)
    ]
    valid = [e for e in per_frame_err if e is not None]
    stats = error_stats(valid) if valid else None
    mh_stats = mh.stats.__dict__ if mh is not None else None
    info_eskf = int(loc.stats.info_updates)
    info_mh = int(mh.stats.info_updates) if mh is not None else 0
    return {
        "case": case_name,
        "outputs": len(valid),
        "frames": len(rows),
        "rmse_m": round(stats["rmse_m"], 2) if stats else None,
        "median_m": round(stats["median_m"], 2) if stats else None,
        "p95_m": round(stats["p95_m"], 2) if stats else None,
        "max_m": round(stats["max_m"], 2) if stats else None,
        "within": (
            f"{sum(e <= 5 for e in valid)}/{sum(e <= 10 for e in valid)}/{sum(e <= 25 for e in valid)}"
            if valid else "0/0/0"
        ),
        "info_updates": info_eskf + info_mh,
        "info_updates_eskf": info_eskf,
        "info_updates_mh": info_mh,
        "gate_rejected_speed": int(loc.stats.gate_rejected_speed),
        "refit_count": int(loc.refit_count),
        "refit_rejected_count": int(loc.refit_rejected_count),
        "velocity_refit_method": loc.velocity_refit_method,
        "mh_stats": mh_stats,
        "first_frames": [
            {"frame": f, "err_m": e}
            for f, e in zip(frame_ids[:4], per_frame_err[:4])
        ],
    }


def _find_visual(search_dirs: list[Path], candidates: list[str]) -> Path | None:
    for d in search_dirs:
        if d is None or not d.exists():
            continue
        for name in candidates:
            p = d / name
            if p.exists():
                return p
    return None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache", type=Path, required=True, help="Prepared LTC cache directory")
    p.add_argument("--assets", type=Path, required=True, help="Assets directory (INS slices, priors, visual JSONs)")
    p.add_argument("--ins", type=Path, default=None, help="Override INS slice directory (default: --assets)")
    p.add_argument("--s13-1-dir", type=Path, default=None, help="Optional dir holding Stage 13.1 visual JSONs")
    p.add_argument("--out", type=Path, required=True, help="Output directory")
    p.add_argument("--models", type=Path, default=None, help="RaCo-ALIKED + LightGlue ONNX directory")
    p.add_argument("--tile-cache", type=Path, default=None, help="Optional MapStore tile feature cache dir")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--dsm-sigma-m", type=float, default=1.5)
    p.add_argument("--allow-partial-geometry", action="store_true")
    p.add_argument("--verify-vision", action="store_true",
                   help="Run Stage 13.2 conditional-merge vision + ESKF evaluation")
    p.add_argument("--case", action="append", choices=list(ALL_SUPPORTED_CASES),
                   help="Cases for --verify-vision (default: suburb_winter_11s, water_long_31s)")
    p.add_argument("--include-no-dsm", action="store_true",
                   help="Also run dsm_sigma_m=0.0 on water_long_31s to separate merge vs DSM sigma")
    p.add_argument("--verify-summer-refit", action="store_true",
                   help="Run fast suburb_summer_11s startup speed-gate ablation (no vision re-matching)")
    p.add_argument("--summer-visual", type=Path, default=None,
                   help="Path to suburb_summer_11s Stage 13 visual JSON")
    args = p.parse_args()

    ins_dir = args.ins or args.assets
    search_dirs = [d for d in (args.assets, args.s13_1_dir) if d is not None]
    args.out.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"schema": "stage13-2-verify-v1", "vision": [], "summer_refit": []}

    run_both = not args.verify_vision and not args.verify_summer_refit
    do_summer = args.verify_summer_refit or run_both
    do_vision = args.verify_vision or run_both

    # 1. Fast startup speed-gate verification on suburb_summer_11s
    if do_summer:
        summer_vis = args.summer_visual or _find_visual(
            search_dirs,
            [
                "suburb_summer_11s_stage13_visual.json",
                "suburb_summer_11s_s13_visual.json",
                "suburb_summer_11s-stage13-visual.json",
            ],
        )
        summer_ins = ins_dir / "ins-slice-suburb_summer_11s.csv"
        summer_data = args.cache / "suburb_summer_11s"
        if summer_vis is None or not summer_vis.exists():
            print("[skip summer-refit] pass --summer-visual <path_to_suburb_summer_11s_stage13_visual.json>")
        elif not summer_ins.exists() or not summer_data.exists():
            print(f"[skip summer-refit] missing INS ({summer_ins}) or data dir ({summer_data})")
        else:
            refit_configs = (
                ("s13_1_no_recovery", 60.0, False),
                ("s13_2_corroborated", 60.0, True),
                ("speed_70", 70.0, True),
            )
            print("\n### 1. suburb_summer_11s Startup Speed-Gate Ablation")
            print("| Variant | Fusion | RMSE | Median | P95 | Max | <=5/<=10/<=25m | spd_rej | refit | method | info | Frames 0..3 (m) |")
            print("|---|---|---:|---:|---:|---:|---|---:|---:|---|---:|---|")
            for vname, max_spd, corr in refit_configs:
                for tag, use_info in (("base", False), ("+info", True)):
                    res = _eval_visual_json(
                        "suburb_summer_11s", summer_data, summer_vis, summer_ins,
                        use_info_matrix=use_info,
                        max_refit_speed_mps=max_spd,
                        init_speed_corroborate_recovery=corr,
                    )
                    res["variant"] = vname
                    res["fusion"] = tag
                    res["max_refit_speed_mps"] = max_spd
                    res["corroborate"] = corr
                    summary["summer_refit"].append(res)
                    ff = ", ".join(f"{x['frame']}:{x['err_m']}" for x in res["first_frames"])
                    print(
                        f"| {vname} | {tag} | {_fmt(res['rmse_m'])} | {_fmt(res['median_m'])} | "
                        f"{_fmt(res['p95_m'])} | {_fmt(res['max_m'])} | {res['within']} | "
                        f"{res['gate_rejected_speed']} | {res['refit_count']} | "
                        f"{res['velocity_refit_method'] or '—'} | {res['info_updates']} | {ff} |"
                    )

    # 2. Stage 13.2 conditional merge verification
    if do_vision:
        visuals_dir = args.out / "visuals"
        visuals_dir.mkdir(parents=True, exist_ok=True)
        cases = args.case or list(DEFAULT_VISION_CASES)
        print("\n### 2. Stage 13.2 Conditional Merge Verification")
        print("| Case | Label | Time(s) | Raw Out | Cands | Raw Med/RMSE/Max | >25m FA | base RMSE/Med | +info RMSE/Med | +info+MH RMSE/Med | MH splits |")
        print("|---|---|---:|---:|---:|---|---:|---|---|---|---:|")
        for case_name in cases:
            data_dir = args.cache / case_name
            ins_path = ins_dir / f"ins-slice-{case_name}.csv"
            prior_path = _find_visual(search_dirs, [f"{case_name}_causal_prior.json"])
            if not data_dir.exists() or not ins_path.exists():
                print(f"[skip vision] missing data ({data_dir}) or INS ({ins_path})")
                continue

            runs: list[tuple[str, bool, float]] = [
                ("s13_2_cond_merge", True, float(args.dsm_sigma_m)),
            ]
            if args.include_no_dsm and case_name == "water_long_31s":
                runs.append(("s13_2_cond_no_dsm", True, 0.0))

            for label, merge_weak, dsm_val in runs:
                out_json = visuals_dir / f"{case_name}_{label}.json"
                meta_json = visuals_dir / f"{case_name}_{label}.meta.json"
                elapsed_s = _run_vision_s13_2(
                    case_name, label, data_dir, prior_path, out_json, meta_json, args,
                    merge_only_on_weak=merge_weak, dsm_sigma_m=dsm_val,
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
                    "label": label,
                    "merge_only_on_weak": merge_weak,
                    "dsm_sigma_m": dsm_val,
                    "elapsed_s": elapsed_s,
                    "audit": audit,
                    "eskf_base": base_r,
                    "eskf_info": info_r,
                    "eskf_info_mh": mh_r,
                }
                summary["vision"].append(rec)
                t_str = "—" if elapsed_s is None else f"{elapsed_s:.1f}"
                print(
                    f"| {case_name} | {label} | {t_str} | {audit['outputs']}/{audit['frames']} | {audit['candidates']} | "
                    f"{_fmt(audit['median_m'])}/{_fmt(audit['rmse_m'])}/{_fmt(audit['max_m'])} | {audit['gt25_count']} | "
                    f"{_fmt(base_r['rmse_m'])}/{_fmt(base_r['median_m'])} | "
                    f"{_fmt(info_r['rmse_m'])}/{_fmt(info_r['median_m'])} | "
                    f"{_fmt(mh_r['rmse_m'])}/{_fmt(mh_r['median_m'])} | {splits} |"
                )

    out_summary = args.out / "stage13_2_verify_summary.json"
    out_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved summary: {out_summary}")


if __name__ == "__main__":
    main()
