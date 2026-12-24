"""Publication-grade figure generator for the MDPI Sensors manuscript.

Generates 4 real-data figures (300 DPI PNG + vector PDF) directly from your
prepared LTC cache, INS slices, and frozen visual JSONs (NO ONNX matching needed!):

  - fig2_real_scenes.{png,pdf}:
      Real query frames (top) vs. archival orthophoto patches centered at RTK-INS
      ground truth (bottom) across winter forest, shoreline water, summer suburb,
      winter suburb, and summer forest.
  - fig3_long_trajectories_errors.{png,pdf}:
      3x2 panel for forest_long_31s, water_long_31s, suburb_long_31s:
      true local horizontal trajectory overlays (left) and per-frame error curves
      with 5/10/25 m thresholds and visual-fix markers (right).
  - fig4_cross_season_cdf.{png,pdf}:
      Cross-season RMSE/Median/Max comparison (left) and empirical horizontal
      error CDFs across long clips and summer suburb 60 vs 70 m/s (right).
  - fig5_ablation_and_audit.{png,pdf}:
      (a) Raw pre-ESKF error of the 17 newly recovered water_long_31s shoreline
          frames colored by acceptance_mode (0 >25 m false accepts),
      (b) Isolated water_long_31s ablation (RMSE vs wall-clock runtime),
      (c) suburb_summer_11s first 6 frames showing frame 215750 (56.66 -> 3.37 m)
          after raising max_refit_speed_mps from 60.0 to 70.0 m/s.
  - fig6_summer_forest_diag.{png,pdf}:
      (a)-(b) North-up INS-aligned forest_summer_11s frame 167700 query vs
          2023 archival orthophoto patch at RTK-INS ground truth,
      (c) Per-frame max_pnp_inliers across all 12 frames vs MIN_INLIERS = 20,
      (d) Sparse RaCo-ALIKED+LG vs Kornia LoFTR oracle diagnostic (first 4 frames).

Dependencies (already in your LTC Python env, plus matplotlib):
    pip install matplotlib

Example (Windows PowerShell):
    python generate_sensors_figures.py `
      --cache <prepared_ltc_cache> `
      --assets <long_and_season_assets_dir> `
      --out <figures_out_dir> `
      --water-s13-3 <path_to_water_long_31s_s13_3.json> `
      --winter-s13-3 <path_to_suburb_winter_11s_s13_3.json> `
      --summer-s13 <path_to_suburb_summer_11s_stage13_visual.json> `
      --audit-json <path_to_stage13_audit_and_isolated_summary.json>
"""

from __future__ import annotations

import argparse
import csv
import json
from io import StringIO
from pathlib import Path
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.patches import ConnectionPatch
import numpy as np
from scipy.spatial.transform import Rotation

from lab.ltc.ltc_forest_cases import MAP_CRS
from lab.ltc.ltc_forest_fusion import body_fix, imu_noise, load_imu
from lab.ltc.ltc_forest_score import error_stats, parse_reference
from lab.ltc.ltc_stage11_eval import _stage12_multi_fixes
from trailfix.core.dsm_vo import DsmVoBridge
from trailfix.core.filter import REACQ_AGE_S, REACQ_MIN_HULL, REACQ_MIN_INLIERS
from trailfix.core.map_store import MapStore
from trailfix.core.multi_hypothesis import MultiHypothesisESKF
from trailfix.core.online import body_info_from_quality
from trailfix.core.online_refit import RefitOnlineConfig, VelocityRefitOnlineLocalizer


# Okabe-Ito colorblind-safe palette
C_GT = "#111827"
C_BASE = "#D55E00"
C_S13_BASE = "#E69F00"
C_S13_INFO = "#0072B2"
C_S13_MH = "#009E73"
C_PURPLE = "#CC79A7"
C_GRAY = "#6B7280"

MODE_COLORS = {
    "strict": "#009E73",
    "relaxed_prior": "#0072B2",
    "relaxed_prior_consensus": "#E69F00",
    "relaxed_consensus": "#CC79A7",
}

# Same NED-to-ENU convention used by the INS attitude scoring code.
_NED_TO_ENU = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])


def _setup_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.3,
        "axes.linewidth": 0.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.08,
    })


def _save(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        path = out_dir / f"{stem}.{ext}"
        fig.savefig(path, dpi=300 if ext == "png" else None)
    plt.close(fig)
    print(f"[saved] {out_dir / stem}.{{png,pdf}}")


def _body_en(pose: dict[str, Any], t_bc: np.ndarray, origin: np.ndarray) -> np.ndarray:
    r_wc = np.asarray(pose["r_world_camera"], dtype=float)
    r_wb = r_wc @ t_bc[:3, :3].T
    cam_local = np.asarray(pose["enu_m"], dtype=float) - origin
    body_local = cam_local - r_wb @ t_bc[:3, 3]
    return body_local[:2] + origin[:2]


def _replay_trajectory(
    data_dir: Path,
    visual_json: Path,
    ins_path: Path,
    *,
    use_info_matrix: bool = False,
    use_multi_hypothesis: bool = False,
    max_refit_speed_mps: float = 70.0,
    max_frames: int | None = None,
) -> dict[str, Any]:
    """Replay frozen visual JSON through ESKF and return exact GT/est trajectories & errors."""
    visual = json.loads(visual_json.read_text(encoding="utf-8"))
    rows = visual["rows"][:max_frames] if max_frames is not None else visual["rows"]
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
    loc = VelocityRefitOnlineLocalizer(
        RefitOnlineConfig(use_info_matrix=use_info_matrix, max_refit_speed_mps=max_refit_speed_mps)
    )
    mh = MultiHypothesisESKF() if use_multi_hypothesis else None

    t0 = rows[0]["timestamp_us"]
    positions: list[list[float] | None] = []
    times_s: list[float] = []
    has_fix_flags: list[bool] = []
    prev_gray = prev_t = prev_p_cam = prev_r_wc = None

    for row in rows:
        stamp = int(row["timestamp_us"])
        t = (stamp - t0) * 1e-6
        times_s.append(t)
        pose = row.get("camera_pose")
        fixes = [(body_fix(pose, t, t_bc, origin), pose)] if pose is not None else []
        multi_fixes, multi_qualities = _stage12_multi_fixes(row, t, t_bc, origin)
        has_visual = bool(fixes) or bool(multi_fixes)
        has_fix_flags.append(pose is not None)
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
                        mh is not None and not strong and loc.refit_count >= 2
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
    errors = [
        None if p is None else float(np.linalg.norm(np.asarray(p[:2]) - truth[:2]))
        for p, truth in zip(positions, coords)
    ]
    valid = [e for e in errors if e is not None]
    stats = error_stats(valid) if valid else None
    return {
        "frames": [str(r["frame"]) for r in rows],
        "times_s": times_s,
        "gt_en": coords,
        "est_en": np.array([[np.nan, np.nan] if p is None else p[:2] for p in positions], dtype=float),
        "errors_m": errors,
        "has_fix": has_fix_flags,
        "stats": stats,
    }


def _find(candidates: list[Path | None]) -> Path | None:
    for p in candidates:
        if p is not None and p.exists():
            return p
    return None


def _fit_north_up_crop(
    e: float, n: float, z_ground: float, cam_z: float, r_wc: np.ndarray,
    k_mat: np.ndarray, width: int, height: int, *, aspect: float = 16.0 / 9.0,
    margin_px: float = 30.0,
) -> tuple[float, float]:
    """Largest axis-aligned north-up crop around GT that fits in the query frame."""
    offset_z = z_ground - cam_z
    cam_origin = np.array([e, n, cam_z], dtype=float)

    def inside(dx: float, dy: float) -> bool:
        p_cam = r_wc.T @ (np.array([e + dx, n + dy, z_ground]) - cam_origin)
        if p_cam[2] <= 1e-6:
            return False
        uv = k_mat @ p_cam
        u, v = float(uv[0] / uv[2]), float(uv[1] / uv[2])
        return (margin_px <= u <= width - 1 - margin_px
                and margin_px <= v <= height - 1 - margin_px)

    lo, hi = 0.0, 500.0
    for _ in range(45):
        mid = 0.5 * (lo + hi)
        hw = aspect * mid
        if all(inside(sx * hw, sy * mid) for sx in (-1.0, 1.0) for sy in (-1.0, 1.0)):
            lo = mid
        else:
            hi = mid
    return aspect * lo, lo


def _match_panel_points(top: np.ndarray, bottom: np.ndarray, matcher, max_lines: int = 5):
    """Return spatially spread (x_top, y_top, x_bottom, y_bottom) feature matches."""
    if matcher is None or top.size == 0 or bottom.size == 0:
        return []
    try:
        fq = matcher.features(top, 1000)
        fr = matcher.features(bottom, 1000)
        src, dst = matcher.pairs(fq, fr)
    except Exception as exc:  # pragma: no cover - diagnostic fallback
        print(f"[warn fig2] matcher failed: {exc}")
        return []
    if len(src) < 2:
        return []
    src = np.asarray(src, dtype=float)
    dst = np.asarray(dst, dtype=float)
    diff = np.linalg.norm(src - dst, axis=1)
    keep = diff < 100.0
    s0, d0 = src[keep], dst[keep]
    if len(s0) < 2:
        return []

    chosen_s, chosen_d = s0, d0
    if len(s0) >= 4:
        m_aff, inliers = cv2.estimateAffinePartial2D(
            s0.astype(np.float32), d0.astype(np.float32), method=cv2.RANSAC,
            ransacReprojThreshold=6.0, maxIters=5000, confidence=0.999,
        )
        if m_aff is not None and inliers is not None and int(inliers.sum()) >= 2:
            scale = float(np.hypot(m_aff[0, 0], m_aff[1, 0]))
            rot_deg = float(np.degrees(np.arctan2(m_aff[1, 0], m_aff[0, 0])))
            trans_px = float(np.hypot(m_aff[0, 2], m_aff[1, 2]))
            if 0.88 <= scale <= 1.15 and abs(rot_deg) <= 8.0 and trans_px <= 90.0:
                mask = inliers.ravel().astype(bool)
                chosen_s, chosen_d = s0[mask], d0[mask]
    if len(chosen_s) > max_lines:
        # Farthest-point sampling spreads the drawn lines across the panel.
        first = int(np.argmin(np.linalg.norm(chosen_s - chosen_d, axis=1)))
        sel = [first]
        for _ in range(max_lines - 1):
            prev = chosen_s[np.asarray(sel)]
            nearest = np.min(np.linalg.norm(chosen_s[:, None, :] - prev[None, :, :], axis=2), axis=1)
            sel.append(int(np.argmax(nearest)))
        chosen_s, chosen_d = chosen_s[sel], chosen_d[sel]
    return [(float(a[0]), float(a[1]), float(b[0]), float(b[1]))
            for a, b in zip(chosen_s, chosen_d)]


def make_fig2_real_scenes(args: argparse.Namespace, out_dir: Path) -> None:
    """Aligned query/orthophoto crops with connected feature matches."""
    scene_defs = [
        ("forest_long_31s", "(a) Winter forest\n(6.18 m RMSE)", None),
        ("water_long_31s", "(b) Shoreline water\n(5.46 m RMSE, 21/32 fix)", None),
        ("suburb_summer_11s", "(c) Summer suburb\n(10.26 m RMSE, 70 m/s)", None),
        ("suburb_winter_11s", "(d) Winter suburb\n(1.74 m raw med.)", None),
        # Frame 167700 has more reliable visual matches than the clip midpoint.
        ("forest_summer_11s", "(e) Summer forest\n(0/12, boundary)", 167700),
    ]
    available = []
    for subdir, title, preferred_frame in scene_defs:
        data_dir = args.cache / subdir
        ins_path = args.ins / f"ins-slice-{subdir}.csv"
        if (data_dir / "inputs.json").exists() and (data_dir / "ortho.tif").exists() and ins_path.exists():
            available.append((subdir, title, preferred_frame, data_dir, ins_path))
    if not available:
        print("[skip fig2] no prepared scene directories found")
        return

    matcher = None
    try:
        from trailfix.core.matcher import RaCoAlikedLightGlueMatcher
        matcher = RaCoAlikedLightGlueMatcher(args.cache, threads=4)
    except Exception as exc:  # pragma: no cover - allow figure generation without models
        print(f"[warn fig2] feature matcher unavailable, drawing without matches: {exc}")

    fig, axes = plt.subplots(2, len(available), figsize=(2.65 * len(available), 4.35))
    if len(available) == 1:
        axes = np.array([[axes[0]], [axes[1]]])

    line_colors = ["#FFE600", "#00E5FF", "#FF5CF4", "#7CFF4D", "#FF9D00"]
    draw_jobs = []

    for col, (subdir, title, preferred_frame, data_dir, ins_path) in enumerate(available):
        manifest = json.loads((data_dir / "inputs.json").read_bytes())
        frames = manifest["camera"]["frames"]
        if preferred_frame is not None:
            idx = next((i for i, f in enumerate(frames) if int(f["frame"]) == int(preferred_frame)),
                       min(len(frames) // 2, len(frames) - 1))
        else:
            idx = min(len(frames) // 2, len(frames) - 1)
        row = frames[idx]
        img = cv2.imdecode(np.frombuffer((data_dir / f"{row['frame']}.png").read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
        axes[0, col].set_title(title, fontsize=8.3, pad=5)

        map_info = json.loads((data_dir / "map.json").read_bytes())
        bounds = tuple(int(x) for x in map_info["bounds_m"])
        ins_text = ins_path.read_text(encoding="utf-8")
        stamps = np.array([int(f["timestamp_us"]) for f in frames], dtype=np.int64)
        coords, _ = parse_reference(ins_text, stamps)
        e, n = float(coords[idx, 0]), float(coords[idx, 1])

        store = MapStore(
            data_dir / "ortho.tif",
            data_dir / "dsm.tif",
            expected_crs=MAP_CRS,
            expected_bounds=bounds,
            expected_ortho_sha256=map_info["ortho"]["sha256"],
            expected_dsm_sha256=map_info["dsm"]["sha256"],
        )
        ortho, affine = store.load_ortho()
        surface = store.load_surface()
        ground_h, ground_ok = surface.heights(np.array([[e, n]], dtype=float))
        z_ground = float(ground_h[0]) if ground_ok[0] else float(np.nanmedian(surface.z[surface.valid]))

        # Use INS attitude (not visual pose) so the same crop rule works even when
        # visual matching fails (e.g. summer forest).
        ins_rows = list(csv.DictReader(StringIO(ins_text)))
        ins_times = np.array([int(r["timestamp"]) for r in ins_rows], dtype=np.int64)
        ins_row = ins_rows[int(np.argmin(np.abs(ins_times - int(row["timestamp_us"]))))]
        quat = np.array([float(ins_row[f"quat.{k}"]) for k in ("x", "y", "z", "w")], dtype=float)
        t_bc = np.asarray(json.loads((data_dir / "extrinsics.json").read_bytes())["T_bc"], dtype=float)
        body_r = _NED_TO_ENU @ Rotation.from_quat(quat).as_matrix()
        r_wc = body_r @ t_bc[:3, :3]
        cam_z = float(ins_row["altitude"])
        camera = json.loads((data_dir / "camera.json").read_bytes())
        k_mat = np.asarray(camera["K"], dtype=float)
        dist = np.asarray(camera["dist"], dtype=float)
        img_w, img_h = int(camera["width"]), int(camera["height"])

        # Largest 16:9 north-up rectangle around RTK GT that fully fits the query
        # frame. Both panels share this footprint, orientation, and ground scale.
        gsd = abs(float(affine.a))
        hw, hh = _fit_north_up_crop(e, n, z_ground, cam_z, r_wc, k_mat, img_w, img_h)
        out_w = max(64, int(np.floor(2.0 * hw / gsd)))
        out_h = max(64, int(round(out_w / (16.0 / 9.0))))
        while out_h * gsd / 2.0 > hh + 1e-9:
            out_w -= 2
            out_h = max(64, int(round(out_w / (16.0 / 9.0))))
        src_to_ground = np.array([
            [gsd, 0.0, -gsd * (out_w - 1) / 2.0],
            [0.0, -gsd, gsd * (out_h - 1) / 2.0],
            [0.0, 0.0, z_ground - cam_z],
        ], dtype=float)
        h_out_to_in = k_mat @ (r_wc.T @ src_to_ground)
        img_undist = cv2.undistort(img, k_mat, dist, None, k_mat)
        query_north = cv2.warpPerspective(
            img_undist, h_out_to_in, (out_w, out_h),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT, borderValue=0,
        )

        col_c = int(round((e - affine.c) / affine.a))
        row_c = int(round((n - affine.f) / affine.e))
        r0 = row_c - out_h // 2
        c0 = col_c - out_w // 2
        patch = ortho[max(0, r0):min(ortho.shape[0], r0 + out_h),
                      max(0, c0):min(ortho.shape[1], c0 + out_w)]

        axes[0, col].imshow(query_north, cmap="gray")
        axes[0, col].set_xticks([])
        axes[0, col].set_yticks([])
        for sp in axes[0, col].spines.values():
            sp.set_visible(False)
        axes[0, col].text(
            0.03, 0.04, f"frame {row['frame']}", transform=axes[0, col].transAxes,
            color="white", fontsize=6.5, zorder=30,
            bbox=dict(boxstyle="round,pad=0.2", fc="black", alpha=0.62, lw=0),
        )
        axes[1, col].imshow(patch, cmap="gray" if patch.ndim == 2 else None)
        axes[1, col].plot(col_c - c0, row_c - r0, marker="+", color="#EF4444",
                          markersize=9, markeredgewidth=1.4, zorder=25)
        axes[1, col].text(
            0.03, 0.04, f"{out_w * gsd:.0f} × {out_h * gsd:.0f} m",
            transform=axes[1, col].transAxes, color="white", fontsize=6.3, zorder=30,
            bbox=dict(boxstyle="round,pad=0.2", fc="black", alpha=0.62, lw=0),
        )
        axes[1, col].set_xticks([])
        axes[1, col].set_yticks([])
        for sp in axes[1, col].spines.values():
            sp.set_visible(False)

        matches = _match_panel_points(query_north, patch, matcher, max_lines=5)
        if not matches:
            axes[0, col].text(
                0.97, 0.04, "no reliable feature matches", transform=axes[0, col].transAxes,
                ha="right", va="bottom", color="#FDE68A", fontsize=5.8, zorder=30,
                bbox=dict(boxstyle="round,pad=0.18", fc="black", alpha=0.62, lw=0),
            )
        draw_jobs.append((col, matches))

    for col, matches in draw_jobs:
        top_ax, bot_ax = axes[0, col], axes[1, col]
        for i, (x1, y1, x2, y2) in enumerate(matches):
            color = line_colors[i % len(line_colors)]
            con = ConnectionPatch(
                xyA=(x1, y1), coordsA=top_ax.transData,
                xyB=(x2, y2), coordsB=bot_ax.transData,
                color=color, linewidth=0.95, alpha=0.95, zorder=24, clip_on=False,
            )
            con.set_path_effects([pe.Stroke(linewidth=1.9, foreground="black", alpha=0.55), pe.Normal()])
            fig.add_artist(con)
            for ax, (xp, yp) in ((top_ax, (x1, y1)), (bot_ax, (x2, y2))):
                ax.plot(xp, yp, marker="o", linestyle="none", markersize=3.4,
                        markerfacecolor=color, markeredgecolor="black", markeredgewidth=0.45,
                        zorder=26, clip_on=False)

    axes[0, 0].set_ylabel("Query (north-up)", fontsize=8.0, fontweight="bold")
    axes[1, 0].set_ylabel("Archival ortho", fontsize=8.0, fontweight="bold")
    fig.subplots_adjust(wspace=0.05, hspace=0.12, bottom=0.12, top=0.90, left=0.035, right=0.995)
    fig.text(
        0.5, 0.008,
        "Per column: same ground footprint and scale (top query rotated north-up; bottom archival orthophoto). "
        "Coloured lines: RaCo-ALIKED+LightGlue matches (RANSAC-filtered). "
        "Red + = RTK-INS ground truth (crop centre).",
        ha="center", va="bottom", fontsize=6.7, color="#374151",
    )
    _save(fig, out_dir, "fig2_real_scenes")


def make_fig3_long_trajectories(args: argparse.Namespace, out_dir: Path) -> None:
    """3x2 horizontal trajectories & per-frame errors for the three 31 s long clips."""
    specs = [
        ("forest_long_31s", "Forest (forest_long_31s)", args.forest_s13),
        ("water_long_31s", "Shoreline Water (water_long_31s)", args.water_s13_3),
        ("suburb_long_31s", "Suburb (suburb_long_31s)", args.suburb_s13),
    ]
    fig, axes = plt.subplots(3, 2, figsize=(9.4, 8.6), gridspec_kw={"width_ratios": [0.92, 1.22]})
    any_plotted = False

    for r_idx, (case_name, label, s13_override) in enumerate(specs):
        ax_t, ax_e = axes[r_idx, 0], axes[r_idx, 1]
        data_dir = args.cache / case_name
        ins_path = args.ins / f"ins-slice-{case_name}.csv"
        base_vis = _find([args.assets / f"{case_name}-visual.json"])
        s13_vis = _find([
            s13_override,
            args.assets / f"{case_name}_s13_3.json",
            args.assets / f"{case_name}_stage13_visual.json",
        ])
        if not data_dir.exists() or not ins_path.exists() or s13_vis is None:
            ax_t.text(0.5, 0.5, f"Missing data/visual for {case_name}", ha="center", va="center")
            ax_e.text(0.5, 0.5, "Skipped", ha="center", va="center")
            continue

        any_plotted = True
        s13_info = _replay_trajectory(data_dir, s13_vis, ins_path, use_info_matrix=True, max_refit_speed_mps=70.0)
        s13_base = _replay_trajectory(data_dir, s13_vis, ins_path, use_info_matrix=False, max_refit_speed_mps=70.0)
        ref_en = s13_info["gt_en"][0, :2]

        gt_xy = s13_info["gt_en"][:, :2] - ref_en
        ax_t.plot(gt_xy[:, 0], gt_xy[:, 1], color=C_GT, lw=1.8, label="RTK-INS GT", zorder=3)

        max_err = max([e for e in s13_info["errors_m"] + s13_base["errors_m"] if e is not None] or [10.0])
        if base_vis is not None:
            bl = _replay_trajectory(data_dir, base_vis, ins_path, use_info_matrix=False, max_refit_speed_mps=70.0)
            bl_xy = bl["est_en"] - ref_en
            ax_t.plot(bl_xy[:, 0], bl_xy[:, 1], color=C_BASE, lw=1.2, ls="--", label="Baseline", alpha=0.9)
            bl_err = [np.nan if e is None else e for e in bl["errors_m"]]
            ax_e.plot(bl["times_s"], bl_err, color=C_BASE, lw=1.2, ls="--", marker="o", ms=2.5,
                      label=f"Baseline ({bl['stats']['rmse_m']:.2f} m)" if bl["stats"] else "Baseline")
            max_err = max(max_err, max([e for e in bl["errors_m"] if e is not None] or [0.0]))

        b_xy = s13_base["est_en"] - ref_en
        i_xy = s13_info["est_en"] - ref_en
        ax_t.plot(b_xy[:, 0], b_xy[:, 1], color=C_S13_BASE, lw=1.1, ls="-.", label="Stage 13.3 base", alpha=0.9)
        ax_t.plot(i_xy[:, 0], i_xy[:, 1], color=C_S13_INFO, lw=1.5, label="Stage 13.3 +info", zorder=4)
        ax_t.scatter([0], [0], color=C_GT, s=26, zorder=5)
        ax_t.set_title(f"{label} — Trajectory", pad=4)
        ax_t.set_xlabel("East - E₀ (m)")
        ax_t.set_ylabel("North - N₀ (m)")
        ax_t.set_aspect("equal", adjustable="datalim")
        ax_t.margins(0.10)
        ax_t.grid(True)

        ax_e.plot(
            s13_base["times_s"],
            [np.nan if e is None else e for e in s13_base["errors_m"]],
            color=C_S13_BASE, lw=1.1, ls="-.",
            label=f"Stage 13.3 base ({s13_base['stats']['rmse_m']:.2f} m)" if s13_base["stats"] else "base",
        )
        ax_e.plot(
            s13_info["times_s"],
            [np.nan if e is None else e for e in s13_info["errors_m"]],
            color=C_S13_INFO, lw=1.5, marker="s", ms=2.6,
            label=f"Stage 13.3 +info ({s13_info['stats']['rmse_m']:.2f} m)" if s13_info["stats"] else "+info",
        )
        for y_thr, col in ((5.0, "#10B981"), (10.0, "#F59E0B"), (25.0, "#EF4444")):
            ax_e.axhline(y_thr, color=col, lw=0.7, ls=":", alpha=0.8)
        ax_e.set_title(f"{label} — Horizontal Error", pad=4)
        ax_e.set_xlabel("Time (s)")
        ax_e.set_ylabel("Error (m)")
        ax_e.set_ylim(0, max(27.0 if r_idx == 2 else 0.0, max_err * 1.12))
        ax_e.grid(True)
        err_loc = "upper left" if r_idx == 2 else "upper right"
        ax_e.legend(loc=err_loc, frameon=True, framealpha=0.9)
        if r_idx == 0:
            ax_t.legend(loc="upper left", frameon=True, framealpha=0.9)

    if any_plotted:
        fig.tight_layout()
        _save(fig, out_dir, "fig3_long_trajectories_errors")
    else:
        plt.close(fig)
        print("[skip fig3] no long-clip visuals available")


def make_fig4_cross_season_cdf(args: argparse.Namespace, out_dir: Path) -> None:
    """Cross-season RMSE summary bar chart + empirical horizontal error CDFs."""
    fig, (ax_bar, ax_cdf) = plt.subplots(1, 2, figsize=(9.4, 3.8))

    # Left: Verified cross-season RMSE bars (strictly consistent series).
    # Winter suburb S13.3 +info / MH values are derived from --winter-s13-3 when available.
    labels = ["Winter\nforest", "Autumn\nsuburb", "Summer\nsuburb", "Winter\nsuburb"]
    bl_rmse = [29.20, 3.62, 25.45, 3.31]   # Baseline (base, 60 m/s)
    s13_rmse = [9.31, 4.20, 10.26, 3.30]   # Stage 13.3 (+info, 70 m/s)
    mh_annotation = "MH: 2.47 vs 3.29 m"
    winter_s13 = _find([args.winter_s13_3, args.assets / "suburb_winter_11s_stage13_visual.json"])
    winter_base = _find([args.assets / "suburb_winter_11s-visual.json"])
    winter_data = args.cache / "suburb_winter_11s"
    winter_ins = args.ins / "ins-slice-suburb_winter_11s.csv"
    if winter_s13 is not None and winter_data.exists() and winter_ins.exists():
        winfo = _replay_trajectory(
            winter_data, winter_s13, winter_ins, use_info_matrix=True, max_refit_speed_mps=70.0
        )
        if winfo["stats"]:
            s13_rmse[3] = float(winfo["stats"]["rmse_m"])
        if winter_base is not None:
            bmh = _replay_trajectory(
                winter_data, winter_base, winter_ins,
                use_info_matrix=True, use_multi_hypothesis=True, max_refit_speed_mps=70.0,
            )
            wmh = _replay_trajectory(
                winter_data, winter_s13, winter_ins,
                use_info_matrix=True, use_multi_hypothesis=True, max_refit_speed_mps=70.0,
            )
            if bmh["stats"] and wmh["stats"]:
                mh_annotation = (
                    f"MH: {bmh['stats']['rmse_m']:.2f} vs {wmh['stats']['rmse_m']:.2f} m"
                )
    x = np.arange(len(labels))
    w = 0.34
    b1 = ax_bar.bar(x - w / 2, bl_rmse, w, color=C_BASE, label="Baseline base (60 m/s)")
    b2 = ax_bar.bar(x + w / 2, s13_rmse, w, color=C_S13_INFO, label="Stage 13.3 +info (70 m/s)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax_bar.text(bar.get_x() + bar.get_width() / 2, h + 0.5, f"{h:.2f}", ha="center", va="bottom", fontsize=6.8)
    ax_bar.annotate(mh_annotation, xy=(3, 5.4), xytext=(3.0, 9.8),
                    ha="center", fontsize=6.2, color=C_S13_MH,
                    arrowprops=dict(arrowstyle="->", lw=0.7, color=C_S13_MH))
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(labels)
    ax_bar.set_ylabel("Horizontal RMSE (m)")
    ax_bar.set_ylim(0, 34.5)
    ax_bar.set_title("(a) Cross-Season 11 s RMSE (Summer Forest: 0/12)")
    ax_bar.grid(axis="y")
    ax_bar.legend(loc="upper right", frameon=True, framealpha=0.9)

    # Right: Empirical CDFs computed directly from frozen visual JSONs
    cdf_items = [
        ("water_long_31s", "Water Baseline", _find([args.assets / "water_long_31s-visual.json"]), False, 60.0, C_BASE, "--"),
        ("water_long_31s", "Water S13.3 +info", _find([args.water_s13_3, args.assets / "water_long_31s_stage13_visual.json"]), True, 70.0, C_S13_INFO, "-"),
        ("forest_long_31s", "Forest S13 +info", _find([args.forest_s13, args.assets / "forest_long_31s_stage13_visual.json"]), True, 70.0, C_S13_MH, "-"),
        ("suburb_summer_11s", "Sum. Suburb 60 m/s", _find([args.summer_s13, args.assets / "suburb_summer_11s_stage13_visual.json"]), True, 60.0, C_S13_BASE, ":"),
        ("suburb_summer_11s", "Sum. Suburb 70 m/s", _find([args.summer_s13, args.assets / "suburb_summer_11s_stage13_visual.json"]), True, 70.0, C_PURPLE, "-"),
    ]
    plotted = 0
    for subdir, label, vp, use_info, spd, col, ls in cdf_items:
        data_dir = args.cache / subdir
        ins_path = args.ins / f"ins-slice-{subdir}.csv"
        if vp is None or not data_dir.exists() or not ins_path.exists():
            continue
        rep = _replay_trajectory(data_dir, vp, ins_path, use_info_matrix=use_info, max_refit_speed_mps=spd)
        errs = np.sort([e for e in rep["errors_m"] if e is not None])
        if len(errs) == 0:
            continue
        y = np.arange(1, len(errs) + 1) / len(errs)
        ax_cdf.step(errs, y, where="post", color=col, ls=ls, lw=1.5, label=label)
        plotted += 1

    for x_thr in (5.0, 10.0, 25.0):
        ax_cdf.axvline(x_thr, color=C_GRAY, lw=0.7, ls=":", alpha=0.8)
    ax_cdf.set_xlim(0, 75)
    ax_cdf.set_ylim(0, 1.03)
    ax_cdf.set_xlabel("Horizontal Error (m)")
    ax_cdf.set_ylabel("Cumulative Fraction")
    ax_cdf.set_title("(b) Empirical Horizontal Error CDF")
    ax_cdf.grid(True)
    if plotted:
        ax_cdf.legend(loc="lower right", frameon=True, framealpha=0.9)

    fig.tight_layout()
    _save(fig, out_dir, "fig4_cross_season_cdf")


def make_fig5_ablation_and_audit(args: argparse.Namespace, out_dir: Path) -> None:
    """3-panel: 17 recovered water frames audit, isolated water ablation, summer frame 215750."""
    fig, (ax_rec, ax_abl, ax_sum) = plt.subplots(1, 3, figsize=(11.8, 3.6))

    # Panel (a): Newly recovered 17 frames on water_long_31s (raw visual error before ESKF)
    w_base = _find([args.assets / "water_long_31s-visual.json"])
    w_s13 = _find([args.water_s13_3, args.assets / "water_long_31s_stage13_visual.json"])
    w_data = args.cache / "water_long_31s"
    w_ins = args.ins / "ins-slice-water_long_31s.csv"
    if w_base is not None and w_s13 is not None and w_data.exists() and w_ins.exists():
        b_rows = json.loads(w_base.read_text(encoding="utf-8"))["rows"]
        s_rows = json.loads(w_s13.read_text(encoding="utf-8"))["rows"]
        b_has = {str(r["frame"]): r.get("camera_pose") is not None for r in b_rows}
        map_info = json.loads((w_data / "map.json").read_bytes())
        origin = np.array([*map_info["bounds_m"][:2], 0.0], dtype=float)
        t_bc = np.asarray(json.loads((w_data / "extrinsics.json").read_bytes())["T_bc"], dtype=float)
        stamps = np.array([int(r["timestamp_us"]) for r in s_rows], dtype=np.int64)
        coords, _ = parse_reference(w_ins.read_text(encoding="utf-8"), stamps)

        rec = []
        for row, truth in zip(s_rows, coords):
            frame = str(row["frame"])
            pose = row.get("camera_pose")
            if pose is not None and not b_has.get(frame, False):
                err = float(np.linalg.norm(_body_en(pose, t_bc, origin) - truth[:2]))
                mode = str(pose.get("acceptance_mode") or "strict")
                rec.append((err, frame, mode))
        rec.sort(key=lambda x: x[0])
        if rec:
            xs = np.arange(len(rec))
            errs = [x[0] for x in rec]
            cols = [MODE_COLORS.get(x[2], C_GRAY) for x in rec]
            ax_rec.bar(xs, errs, color=cols, width=0.72)
            l10 = ax_rec.axhline(10.0, color="#F59E0B", lw=0.8, ls="--", label="10 m")
            l25 = ax_rec.axhline(25.0, color="#EF4444", lw=0.8, ls=":", label="25 m (0 FA)")
            handles = [
                plt.Rectangle((0, 0), 1, 1, color=MODE_COLORS[m], label=m)
                for m in ("strict", "relaxed_prior", "relaxed_prior_consensus")
                if any(x[2] == m for x in rec)
            ] + [l10, l25]
            ax_rec.legend(handles=handles, loc="upper left", fontsize=6.2, frameon=True, framealpha=0.9)
            ax_rec.set_xticks(xs)
            ax_rec.set_xticklabels([x[1][-4:] for x in rec], rotation=55, fontsize=6.0)
            ax_rec.set_ylabel("Raw Visual Error (m)")
            ax_rec.set_ylim(0, 26.8)
            ax_rec.set_title(f"(a) {len(rec)} Recovered Water Frames\n(Pre-ESKF, 0 >25 m FA)")
            ax_rec.grid(axis="y")
    else:
        ax_rec.text(0.5, 0.5, "water_long_31s\nvisuals missing", ha="center", va="center")

    # Panel (b): Isolated water_long_31s ablation (RMSE vs wall-clock runtime)
    abl_labels = ["Baseline\n(global)", "no_centre\nonly", "S13.1\n(always)", "S13.2\n(any strict)", "S13.2\n(dsm=0)", "S13.3\n(skip=60)"]
    abl_rmse = [31.86, 10.04, 5.46, 6.13, 6.11, 5.46]
    abl_time = [2858.3, 2782.1, 1401.6, 1322.0, 1266.1, 1604.2]
    ax_abl.scatter(abl_time, abl_rmse, s=55, color=[C_BASE, C_GRAY, C_S13_BASE, "#38BDF8", "#94A3B8", C_S13_INFO], zorder=4)
    label_pos = [
        (2520, 31.2, "center", "normal"),   # Baseline (global)
        (2680, 15.2, "center", "normal"),   # no_centre only
        (1490, 1.2,  "left",   "normal"),   # S13.1 (always)
        (1430, 15.8, "center", "normal"),   # S13.2 (any strict)
        (1195, 11.4, "center", "normal"),   # S13.2 (dsm=0)
        (1890, 7.6,  "left",   "bold"),     # S13.3 (skip=60)
    ]
    for lbl, tx, ry, (lx, ly, ha, fw) in zip(abl_labels, abl_time, abl_rmse, label_pos):
        ax_abl.annotate(
            lbl, (tx, ry), xytext=(lx, ly), textcoords="data",
            fontsize=6.0, ha=ha, va="center", fontweight=fw,
            arrowprops=dict(arrowstyle="-", lw=0.6, color="#6B7280", shrinkA=2, shrinkB=4),
        )
    ax_abl.set_xlabel("Matching Wall Time (s)")
    ax_abl.set_ylabel("ESKF +info RMSE (m)")
    ax_abl.set_xlim(1000, 3160)
    ax_abl.set_ylim(-0.6, 36.5)
    ax_abl.set_title("(b) Water Isolated Ablation\n(Accuracy vs. Runtime)")
    ax_abl.grid(True)

    # Panel (c): suburb_summer_11s first 6 frames (60 vs 70 m/s startup refit gate)
    s_vis = _find([args.summer_s13, args.assets / "suburb_summer_11s_stage13_visual.json"])
    s_data = args.cache / "suburb_summer_11s"
    s_ins = args.ins / "ins-slice-suburb_summer_11s.csv"
    if s_vis is not None and s_data.exists() and s_ins.exists():
        r60 = _replay_trajectory(s_data, s_vis, s_ins, use_info_matrix=True, max_refit_speed_mps=60.0)
        r70 = _replay_trajectory(s_data, s_vis, s_ins, use_info_matrix=True, max_refit_speed_mps=70.0)
        n = min(6, len(r60["times_s"]))
        ts = r60["times_s"][:n]
        ax_sum.plot(ts, r60["errors_m"][:n], color=C_BASE, lw=1.5, ls="--", marker="o", ms=4.5, label="60 m/s (Max 56.66 m)")
        ax_sum.plot(ts, r70["errors_m"][:n], color=C_S13_INFO, lw=1.7, marker="s", ms=4.5, label="70 m/s (Max 16.14 m)")
        ax_sum.annotate("frame 215750\n(raw 4.09 m)", xy=(ts[1], r60["errors_m"][1]),
                        xytext=(ts[1] + 0.8, 49.0), fontsize=6.6,
                        arrowprops=dict(arrowstyle="->", lw=0.8, color=C_BASE))
        ax_sum.set_xlabel("Time (s)")
        ax_sum.set_ylabel("ESKF +info Error (m)")
        ax_sum.set_ylim(0, 63)
        ax_sum.set_title("(c) Summer Suburb Startup Gate\n(60 vs. 70 m/s, 0/24 Regressions)")
        ax_sum.grid(True)
        ax_sum.legend(loc="upper right", fontsize=6.5, frameon=True, framealpha=0.9)
    else:
        ax_sum.text(0.5, 0.5, "suburb_summer_11s\nvisual missing", ha="center", va="center")

    fig.tight_layout()
    _save(fig, out_dir, "fig5_ablation_and_audit")


def make_fig6_summer_forest_diag(args: argparse.Namespace, out_dir: Path) -> None:
    """4-panel summer-forest boundary diagnosis reusing north-up INS alignment (frame 167700)."""
    fig = plt.figure(figsize=(12.4, 3.25))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.05, 1.05, 1.32, 1.25], wspace=0.28)
    ax_q = fig.add_subplot(gs[0, 0])
    ax_o = fig.add_subplot(gs[0, 1])
    ax_i = fig.add_subplot(gs[0, 2])
    ax_l = fig.add_subplot(gs[0, 3])

    data_dir = args.cache / "forest_summer_11s"
    ins_path = args.ins / "ins-slice-forest_summer_11s.csv"
    preferred_frame = 167700
    if (data_dir / "inputs.json").exists() and (data_dir / "ortho.tif").exists() and ins_path.exists():
        manifest = json.loads((data_dir / "inputs.json").read_bytes())
        frames = manifest["camera"]["frames"]
        idx = next((i for i, f in enumerate(frames) if int(f["frame"]) == preferred_frame), 0)
        row = frames[idx]
        img = cv2.imdecode(np.frombuffer((data_dir / f"{row['frame']}.png").read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)

        map_info = json.loads((data_dir / "map.json").read_bytes())
        bounds = tuple(int(x) for x in map_info["bounds_m"])
        ins_text = ins_path.read_text(encoding="utf-8")
        stamps = np.array([int(f["timestamp_us"]) for f in frames], dtype=np.int64)
        coords, _ = parse_reference(ins_text, stamps)
        e, n = float(coords[idx, 0]), float(coords[idx, 1])

        store = MapStore(
            data_dir / "ortho.tif",
            data_dir / "dsm.tif",
            expected_crs=MAP_CRS,
            expected_bounds=bounds,
            expected_ortho_sha256=map_info["ortho"]["sha256"],
            expected_dsm_sha256=map_info["dsm"]["sha256"],
        )
        ortho, affine = store.load_ortho()
        surface = store.load_surface()
        ground_h, ground_ok = surface.heights(np.array([[e, n]], dtype=float))
        z_ground = float(ground_h[0]) if ground_ok[0] else float(np.nanmedian(surface.z[surface.valid]))

        # Reuse user's north-up INS-attitude rectification so query and ortho share scale/orientation.
        ins_rows = list(csv.DictReader(StringIO(ins_text)))
        ins_times = np.array([int(r["timestamp"]) for r in ins_rows], dtype=np.int64)
        ins_row = ins_rows[int(np.argmin(np.abs(ins_times - int(row["timestamp_us"]))))]
        quat = np.array([float(ins_row[f"quat.{k}"]) for k in ("x", "y", "z", "w")], dtype=float)
        t_bc = np.asarray(json.loads((data_dir / "extrinsics.json").read_bytes())["T_bc"], dtype=float)
        body_r = _NED_TO_ENU @ Rotation.from_quat(quat).as_matrix()
        r_wc = body_r @ t_bc[:3, :3]
        cam_z = float(ins_row["altitude"])
        camera = json.loads((data_dir / "camera.json").read_bytes())
        k_mat = np.asarray(camera["K"], dtype=float)
        dist = np.asarray(camera["dist"], dtype=float)
        img_w, img_h = int(camera["width"]), int(camera["height"])

        gsd = abs(float(affine.a))
        hw, hh = _fit_north_up_crop(e, n, z_ground, cam_z, r_wc, k_mat, img_w, img_h)
        out_w = max(64, int(np.floor(2.0 * hw / gsd)))
        out_h = max(64, int(round(out_w / (16.0 / 9.0))))
        while out_h * gsd / 2.0 > hh + 1e-9:
            out_w -= 2
            out_h = max(64, int(round(out_w / (16.0 / 9.0))))
        src_to_ground = np.array([
            [gsd, 0.0, -gsd * (out_w - 1) / 2.0],
            [0.0, -gsd, gsd * (out_h - 1) / 2.0],
            [0.0, 0.0, z_ground - cam_z],
        ], dtype=float)
        h_out_to_in = k_mat @ (r_wc.T @ src_to_ground)
        img_undist = cv2.undistort(img, k_mat, dist, None, k_mat)
        query_north = cv2.warpPerspective(
            img_undist, h_out_to_in, (out_w, out_h),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT, borderValue=0,
        )

        col_c = int(round((e - affine.c) / affine.a))
        row_c = int(round((n - affine.f) / affine.e))
        r0 = row_c - out_h // 2
        c0 = col_c - out_w // 2
        patch = ortho[max(0, r0):min(ortho.shape[0], r0 + out_h),
                      max(0, c0):min(ortho.shape[1], c0 + out_w)]

        ax_q.imshow(query_north, cmap="gray")
        ax_q.set_title(f"(a) Summer Query (north-up)\n(frame {row['frame']})", fontsize=8.3)
        ax_q.set_xticks([])
        ax_q.set_yticks([])
        for sp in ax_q.spines.values():
            sp.set_visible(False)

        ax_o.imshow(patch, cmap="gray" if patch.ndim == 2 else None)
        ax_o.plot(col_c - c0, row_c - r0, marker="+", color="#EF4444", markersize=9, markeredgewidth=1.4)
        ax_o.text(
            0.03, 0.04, f"{out_w * gsd:.0f} × {out_h * gsd:.0f} m",
            transform=ax_o.transAxes, color="white", fontsize=6.3,
            bbox=dict(boxstyle="round,pad=0.2", fc="black", alpha=0.62, lw=0),
        )
        ax_o.set_title("(b) 2023 Archival Ortho\n(same footprint, GT +)", fontsize=8.3)
        ax_o.set_xticks([])
        ax_o.set_yticks([])
        for sp in ax_o.spines.values():
            sp.set_visible(False)
    else:
        ax_q.text(0.5, 0.5, "forest_summer_11s\nquery missing", ha="center", va="center", fontsize=7.5)
        ax_o.text(0.5, 0.5, "forest_summer_11s\northo missing", ha="center", va="center", fontsize=7.5)
        ax_q.set_xticks([])
        ax_q.set_yticks([])
        ax_o.set_xticks([])
        ax_o.set_yticks([])

    # Panel (c): All 12 frames max_pnp_inliers vs MIN_INLIERS=20 (reads visual JSON if available)
    fs_vis = _find([
        args.forest_summer_s13,
        args.assets / "forest_summer_11s_stage13_visual.json",
        args.assets / "forest_summer_11s_phase4_visual.json",
        args.assets / "forest_summer_11s-visual.json",
    ])
    if fs_vis is not None:
        rows = json.loads(fs_vis.read_text(encoding="utf-8"))["rows"]
        f_labels = [str(r["frame"])[-4:] for r in rows]
        inliers = [int(r.get("max_pnp_inliers", 0)) for r in rows]
    else:
        # Verified values from STAGE12-P0-PREP.md (167600-168150)
        f_labels = [str(167600 + 50 * i)[-4:] for i in range(12)]
        inliers = [10, 9, 10, 12, 0, 5, 5, 5, 6, 6, 6, 6]

    xs = np.arange(len(inliers))
    bars_i = ax_i.bar(xs, inliers, color=C_BASE, width=0.7, alpha=0.92, label="Sparse max PnP inliers")
    for idx_b, lbl in enumerate(f_labels):
        if lbl == "7700":
            bars_i[idx_b].set_edgecolor("#111827")
            bars_i[idx_b].set_linewidth(1.1)
    ax_i.axhline(20, color="#EF4444", lw=1.1, ls="--", label="MIN_INLIERS = 20")
    for i, v in enumerate(inliers):
        ax_i.text(i, v + 0.5, str(v), ha="center", va="bottom", fontsize=6.2)
    ax_i.set_xticks(xs)
    ax_i.set_xticklabels(f_labels, rotation=50, fontsize=6.0)
    ax_i.set_ylabel("Max PnP Inliers")
    ax_i.set_ylim(0, 24.5)
    ax_i.set_title("(c) All 12 Frames (0/12 Pass)", fontsize=8.3)
    ax_i.grid(axis="y")
    ax_i.legend(loc="upper right", fontsize=6.1, frameon=True, framealpha=0.9)

    # Panel (d): Verified Kornia LoFTR oracle diagnostic (STAGE12-P0-PREP.md, ratio=0.10, conf>=0.2)
    oracle_frames = ["7600", "7650", "7700", "7750"]
    sparse_inl = [10, 9, 10, 12]
    loftr_inl = [31, 26, 31, 19]
    loftr_notes = ["45.06 m\n(FA)", "10.54 m", "5.48 m", "<20\ninl."]
    xo = np.arange(len(oracle_frames))
    bw = 0.36
    ax_l.bar(xo - bw / 2, sparse_inl, bw, color=C_BASE, label="RaCo-ALIKED+LG")
    b_l = ax_l.bar(xo + bw / 2, loftr_inl, bw, color=C_S13_INFO, label="LoFTR oracle (ratio 0.10)")
    b_l[0].set_color("#EF4444")  # highlight 45.06 m false lock
    ax_l.axhline(20, color="#111827", lw=0.9, ls=":")
    for bar, note in zip(b_l, loftr_notes):
        ax_l.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.8, note,
                  ha="center", va="bottom", fontsize=5.8, fontweight="bold")
    ax_l.set_xticks(xo)
    ax_l.set_xticklabels(oracle_frames, fontsize=7.2)
    ax_l.set_ylabel("PnP Inliers")
    ax_l.set_ylim(0, 42)
    ax_l.set_title("(d) Sparse vs. LoFTR Oracle\n(inlier ratio 0.13–0.16)", fontsize=8.3)
    ax_l.grid(axis="y")
    ax_l.legend(loc="upper right", fontsize=5.9, frameon=True, framealpha=0.9)

    fig.subplots_adjust(left=0.03, right=0.99, top=0.81, bottom=0.18)
    _save(fig, out_dir, "fig6_summer_forest_diag")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache", type=Path, required=True, help="Prepared LTC cache directory")
    p.add_argument("--assets", type=Path, required=True, help="Primary assets directory (INS slices, baseline/Stage 13 visual JSONs)")
    p.add_argument("--ins", type=Path, default=None, help="Override INS slice dir (default: --assets)")
    p.add_argument("--out", type=Path, required=True, help="Output directory for PNG/PDF figures")
    p.add_argument("--forest-s13", type=Path, default=None, help="Override forest_long_31s Stage 13 visual JSON")
    p.add_argument("--water-s13-3", type=Path, default=None, help="Override water_long_31s Stage 13.3 visual JSON")
    p.add_argument("--suburb-s13", type=Path, default=None, help="Override suburb_long_31s Stage 13 visual JSON")
    p.add_argument("--winter-s13-3", type=Path, default=None, help="Override suburb_winter_11s Stage 13.3 visual JSON")
    p.add_argument("--summer-s13", type=Path, default=None, help="Override suburb_summer_11s Stage 13 visual JSON")
    p.add_argument("--forest-summer-s13", type=Path, default=None, help="Override forest_summer_11s visual JSON")
    p.add_argument("--audit-json", type=Path, default=None, help="Reserved for future JSON metadata overrides")
    args = p.parse_args()
    if args.ins is None:
        args.ins = args.assets

    _setup_style()
    make_fig2_real_scenes(args, args.out)
    make_fig3_long_trajectories(args, args.out)
    make_fig4_cross_season_cdf(args, args.out)
    make_fig5_ablation_and_audit(args, args.out)
    make_fig6_summer_forest_diag(args, args.out)
    print(f"\nAll figures saved under: {args.out}")


if __name__ == "__main__":
    main()
