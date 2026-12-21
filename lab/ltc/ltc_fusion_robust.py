"""Independent robust fusion experiment for the LTC vision + IMU replay.

This module does **not** replace the frozen fusion in ``lab.ltc.ltc_forest_fusion``.
It takes a frozen visual observation file (or a new landmark-scored one) and
adds three things that the frozen baseline lacks:

1. an observation covariance that grows when a fix has few inliers, a small
   hull or a large reprojection residual;
2. a Huber M-estimator update instead of a hard NIS rejection, so a fix that is
   better than the inertial prediction is down-weighted rather than discarded;
3. a velocity initialisation and re-fit that uses IMU preintegration and every
   fix inside a short window, instead of a two-frame position difference.

When a visual row carries several verified candidate poses, a small hypothesis
bank can keep competing initializations and associations alive until later fixes.
"""

from argparse import ArgumentParser
from dataclasses import dataclass, field
import json
import math
from pathlib import Path

import numpy as np
from .ltc_forest_cases import MAP_CRS, ORIGINAL, case_for
from .ltc_forest_fusion import (
    ANGLE_STD, GRAVITY, INIT_DISTANCE_S, MAX_COAST_S, ORIGIN, POSITION_STD, Filter,
    body_fix, exp, imu_noise, load_imu, output_position, skew,
)
from .ltc_forest_score import immutable_json, timeline
from lab.uav_visloc_check import fingerprint, write_json
from trailfix.core.filter import (
    BASE_R_POSE, HARD_NIS, HUBER_NIS, HULL_CAP, HULL_REF, H_POSE, INIT_WINDOW_S,
    INLIER_CAP, INLIER_REF, LOGDET_NOMINAL, RESIDUAL_CAP, RESIDUAL_REF_PX,
    REACQ_AGE_S, REACQ_MIN_HULL, REACQ_MIN_INLIERS, HeadingBiasEstimator,
    Hypothesis, RobustFilter, information_marginal_logdet, initial_velocity,
    navigation_health, observation_cov, preintegrate, quality_scale, to_guide_output,
    transform_camera_info_to_body,
)

MAX_HYPOTHESES, MERGE_DISTANCE_M, HYPOTHESIS_DROPOUT = 3, 15.0, 25.0


def row_poses(row):
    """Primary fix, then admissible alternatives; diagnostics are not fixes."""
    poses = [] if row.get("camera_pose") is None else [row["camera_pose"]]
    for candidate in row.get("candidates", []):
        pose = candidate.get("pose")
        if candidate.get("fusion_eligible") is True and pose is not None and pose not in poses:
            poses.append(pose)
    return poses[:MAX_HYPOTHESES]


def _body_fixes(row, t, t_bc, origin):
    return [(body_fix(pose, t, t_bc, origin), pose) for pose in row_poses(row)]


def _initial_hypotheses(seeds, fixes, imu):
    """Keep one branch per new fix first, then alternate start velocities."""
    ordered = [sorted(seeds, key=lambda seed: np.linalg.norm(seed.p[:2] - fix.p[:2])) for fix, _ in fixes]
    pairs = [(ordered[k][rank], fix) for rank in range(len(seeds)) for k, (fix, _) in enumerate(fixes)]
    hypotheses = []
    for seed, fix in pairs[:MAX_HYPOTHESES]:
        velocity, method = initial_velocity([seed, fix], imu)
        hypotheses.append(Hypothesis(RobustFilter(fix, velocity), history=[seed, fix], velocity_init=method))
    return hypotheses


def _advance(hypothesis, fixes, imu, t, noise, *, t_bc=None, vo=None):
    hypothesis.state.predict(imu, t, noise)
    update = []
    p_pp = H_POSE @ hypothesis.state.cov @ H_POSE.T
    for fix, pose in fixes:
        state = hypothesis.state.clone()
        coast_s = t - hypothesis.state.last
        strong_reacq = (coast_s >= REACQ_AGE_S and pose.get("geometry_ok", True)
                        and (pose.get("inliers") or 0) >= REACQ_MIN_INLIERS
                        and (pose.get("hull_fraction") or 0.) >= REACQ_MIN_HULL)
        if strong_reacq:
            state.inflate_for_reacquisition(coast_s)
        if pose.get("info_6x6") is not None and t_bc is not None:
            info_body = transform_camera_info_to_body(pose["info_6x6"], fix.r, t_bc)
            ok, nis, weight, _ = state.correct_information(fix, info_body)
            if not ok:
                continue
            volume = information_marginal_logdet(p_pp, info_body)
        else:
            r_pose = observation_cov(pose)
            ok, nis, weight = state.robust_correct(fix, r_pose)
            if not ok:
                continue
            _, volume = np.linalg.slogdet(p_pp + r_pose)
        # Huber loss on the whitened residual. Include the uncertainty volume
        # so a low-inlier candidate cannot win just by having a larger R.
        loss = .5 * nis if nis <= HUBER_NIS else math.sqrt(HUBER_NIS * nis) - .5 * HUBER_NIS
        history = [f for f in hypothesis.history if t - f.t <= INIT_WINDOW_S] + [fix]
        branch = Hypothesis(state, hypothesis.log_weight - loss - .5 * (volume - LOGDET_NOMINAL),
                            history=history, velocity_init=hypothesis.velocity_init, nis=nis, weight=weight)
        if 3 <= len(history) <= 4:
            state.v, method = initial_velocity(history, imu)
            branch.velocity_init = method + "_refit"
            branch.velocity_refit = True
        update.append(branch)
    if update:
        return update
    # Missing image: no relative evidence. A branch that cannot explain
    # any available fix pays the capped Huber cost instead of a small reward.
    if not fixes and vo is not None and vo.valid and vo.velocity_world is not None and vo.cov_v_3x3 is not None:
        hypothesis.state.correct_velocity(vo.velocity_world, vo.cov_v_3x3, t)
    penalty = math.sqrt(HUBER_NIS * HARD_NIS) - .5 * HUBER_NIS if fixes else 0.
    return [Hypothesis(hypothesis.state, hypothesis.log_weight - penalty,
                       history=hypothesis.history, velocity_init=hypothesis.velocity_init)]


def _prune(hypotheses):
    ordered = sorted(hypotheses, key=lambda h: h.log_weight, reverse=True)
    kept = []
    for h in ordered:
        if h.log_weight < ordered[0].log_weight - HYPOTHESIS_DROPOUT:
            break
        if all(np.linalg.norm(h.state.p[:2] - k.state.p[:2]) > MERGE_DISTANCE_M for k in kept):
            kept.append(h)
        if len(kept) == MAX_HYPOTHESES:
            break
    return kept


def replay(visual, imu, noise, t_bc, blackout=None, origin=None, *, camera_rotations=None,
           continuous_imu=False, vo_measurements=None, vo_bridge=None, frame_loader=None,
           surface=None, default_agl_m=150.0):
    origin = ORIGIN if origin is None else origin
    t0 = visual[0]["timestamp_us"]
    if vo_bridge is not None:
        vo_bridge.reset()
    seeds = []
    hypotheses = []
    rows = []
    heading_bias = HeadingBiasEstimator()
    for row in visual:
        frame, stamp = row["frame"], row["timestamp_us"]
        t = (stamp - t0) * 1e-6
        hidden = blackout is not None and blackout[0] <= frame <= blackout[1]
        fixes = [] if hidden else _body_fixes(row, t, t_bc, origin)

        if not continuous_imu:
            hypotheses = [h for h in hypotheses if t - h.state.last <= MAX_COAST_S]
        status, p, age, nis, weight = "no_position", None, None, None, None
        init_method, refit = None, False
        primary = row.get("camera_pose")
        vo = None if vo_measurements is None else vo_measurements.get(frame)
        if vo is None and vo_bridge is not None and frame_loader is not None:
            r_wc_pred = agl_pred = None
            if hypotheses:
                pred = hypotheses[0].state.clone()
                pred.predict(imu, t, noise)
                r_wc_pred = pred.r @ t_bc[:3, :3]
                p_cw = pred.p + pred.r @ t_bc[:3, 3] + origin
                agl_pred = float(default_agl_m)
                if surface is not None:
                    hz, good = surface.heights(p_cw[:2][None])
                    if bool(good[0]) and np.isfinite(hz[0]) and p_cw[2] > hz[0]:
                        agl_pred = float(p_cw[2] - hz[0])
            elif seeds:
                r_wc_pred = seeds[0].r @ t_bc[:3, :3]
                agl_pred = float(default_agl_m)
            gray = frame_loader(frame)
            if gray is not None:
                vo = vo_bridge.track(t, gray, r_world_camera=r_wc_pred, agl_m=agl_pred)
        if hypotheses:
            hypotheses = _prune([branch for h in hypotheses for branch in _advance(h, fixes, imu, t, noise, t_bc=t_bc, vo=vo)])
            best = hypotheses[0]
            nis, weight = best.nis, best.weight
            if weight is not None and len(fixes) == 1:
                heading_bias.observe(best.state.r, fixes[0][0].r)
            status = "vision_imu" if weight is not None else "imu_only"
            init_method, refit = best.velocity_init, best.velocity_refit
            p, age = best.state.p, t - best.state.last
        elif fixes:
            if seeds and t - seeds[0].t <= INIT_DISTANCE_S:
                hypotheses = _initial_hypotheses(seeds, fixes, imu)
                init_method = hypotheses[0].velocity_init
                status, p, age = "initialized", hypotheses[0].state.p, 0.
                seeds = []
            else:
                seeds = [fix for fix, _ in fixes]
                if primary is not None:
                    status, p, age = "visual_seed", seeds[0].p, 0.

        rows.append({
            "frame": frame, "timestamp_us": stamp, "t_s": t,
            "cov_forest": row.get("cov_forest"), "map_match_status": row["status"],
            "visual_withheld": hidden,
            "visual_en_m": output_position(fixes[0][0].p if fixes and primary is not None else None, origin),
            "vision_imu_en_m": output_position(p, origin), "fusion_status": status, "imu_age_s": age,
            "constant_velocity_en_m": None, "constant_velocity_age_s": None,
            "visual_innovation_nis": nis, "observation_weight": weight,
            "selected_branch_rejected_candidates": bool(fixes and status == "imu_only"),
            "hypotheses": len(hypotheses), "velocity_init": init_method, "velocity_refit": refit,
        })
        if len(fixes) > 1:
            rows[-1]["visual_candidates"] = len(fixes)
        if heading_bias.updates:
            rows[-1]["heading_bias_deg"] = round(heading_bias.bias_deg, 2)
        if vo is not None:
            rows[-1]["vo_valid"] = bool(vo.valid)
            rows[-1]["vo_inliers"] = int(vo.inliers)
            rows[-1]["vo_reason"] = vo.reason
        if continuous_imu:
            state = hypotheses[0].state if hypotheses else None
            vo_age = None if (state is None or state.last_vo is None) else t - state.last_vo
            rows[-1]["navigation_health"] = navigation_health(status, age, state)
            rows[-1]["guide_output"] = to_guide_output(
                frame, stamp, status, age, state, vo_age_s=vo_age,
                source="vo_imu" if (status == "imu_only" and vo_age == 0.) else "vision_imu").to_dict()
        if camera_rotations is not None:
            # The display uses the attitude of the same branch that emitted the position.
            attitude = None if p is None else (hypotheses[0].state.r if hypotheses else seeds[0].r)
            camera_rotations.append(None if attitude is None else attitude @ t_bc[:3, :3])
    return rows


def _load_vo_context(data, manifest, case):
    import cv2
    from trailfix.core.map_store import MapStore
    from trailfix.core.vo_bridge import KltVoBridge
    cam_path = data / "camera.json"
    if fingerprint(cam_path) != manifest["calibrations"][cam_path.name]["sha256"]:
        raise ValueError("Mismatched camera calibration")
    camera = json.loads(cam_path.read_bytes())
    frame_meta = {r["frame"]: r for r in manifest["camera"]["frames"]}
    def _load_frame(fid):
        meta = frame_meta[fid]
        p = data / f"{fid}.png"
        if fingerprint(p) != meta["sha256"]:
            raise ValueError(f"Unexpected camera bytes: {p.name}")
        return cv2.imdecode(np.frombuffer(p.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
    surface = None
    dsm_path, map_json = data / "dsm.tif", data / "map.json"
    if dsm_path.is_file() and map_json.is_file():
        mi = json.loads(map_json.read_bytes())
        surface = MapStore(data / "ortho.tif", dsm_path, expected_crs=MAP_CRS,
                           expected_bounds=case.bounds,
                           expected_dsm_sha256=mi["dsm"]["sha256"]).load_surface()
    return KltVoBridge(camera), _load_frame, surface


def fuse(data, visual, expected_sha256, out, *, primary_only=False, continuous_imu=False, with_vo=False):
    if out.exists():
        raise FileExistsError(out)
    obs = immutable_json(visual, expected_sha256)
    in_path = data / "inputs.json"
    if (obs.get("schema") not in ("ltc-forest-visual-v1", "ltc-landmark-visual-v1")
            or obs.get("horizontal_crs") != MAP_CRS):
        raise ValueError("Wrong visual observation schema or CRS")
    manifest = immutable_json(in_path, obs["inputs_sha256"])
    case = case_for(manifest)
    if case_for(obs) != case:
        raise ValueError("Vision and IMU refer to different LTC cases")
    case.validate_timeline(obs["rows"])
    ids = timeline(manifest["camera"]["frames"])
    if timeline(obs["rows"]) != ids:
        raise ValueError("Visual timeline differs from the frozen camera inputs")

    def checked(name, digest):
        path = data / name
        if fingerprint(path) != digest:
            raise ValueError(f"Unexpected {name} contents")
        return path

    imu_path = checked("imu.csv", manifest["imu"]["sha256"])
    specs = {k: json.loads(checked(k, manifest["calibrations"][k]["sha256"]).read_bytes())
             for k in ("extrinsics.json", "imu_noise.json")}
    t_bc = np.asarray(specs["extrinsics.json"]["T_bc"])
    imu = load_imu(imu_path, ids[0][1])
    origin = np.array([*case.bounds[:2], 0.])
    noise = imu_noise(specs["imu_noise.json"])
    rows = obs["rows"]
    if primary_only:
        rows = [{k: v for k, v in row.items() if k != "candidates"} for row in rows]
    vo_kwargs = {}
    if with_vo:
        vo_bridge, frame_loader, surface = _load_vo_context(data, manifest, case)
        vo_kwargs = {"vo_bridge": vo_bridge, "frame_loader": frame_loader, "surface": surface}
    main = replay(rows, imu, noise, t_bc, origin=origin, continuous_imu=continuous_imu, **vo_kwargs)
    gap = replay(rows, imu, noise, t_bc, case.blackout, origin=origin, continuous_imu=continuous_imu, **vo_kwargs)
    report = {
        "schema": "ltc-robust-trajectories-v1", "campaign": case.campaign, "horizontal_crs": MAP_CRS,
        **({} if case == ORIGINAL else {"case": case.name}),
        "frozen_visual": {"file": visual.name, "sha256": expected_sha256.lower()},
        "code_sha256": fingerprint(Path(__file__)), "imu_sha256": fingerprint(imu_path),
        "parameters": {"initial_pose_and_velocity": "IMU-preintegrated pair, then robust multi-fix fit",
                        "max_seed_sep_s": INIT_DISTANCE_S, "max_coast_s": None if continuous_imu else MAX_COAST_S,
                        **({"unreliable_after_visual_s": MAX_COAST_S} if continuous_imu else {}),
                        **({"primary_candidate_only": True} if primary_only else {}),
                       "refit_window_s": INIT_WINDOW_S, "refit_fix_counts": [3, 4],
                       "position_std_m": POSITION_STD.tolist(), "attitude_std_deg": math.degrees(ANGLE_STD),
                       "inlier_reference": INLIER_REF, "hull_reference": HULL_REF,
                       "residual_reference_px": RESIDUAL_REF_PX,
                       "variance_factor_caps": [INLIER_CAP, HULL_CAP, RESIDUAL_CAP**2],
                       "huber_nis": HUBER_NIS, "hard_nis": HARD_NIS,
                       "max_hypotheses": MAX_HYPOTHESES, "merge_distance_m": MERGE_DISTANCE_M,
                       "hypothesis_log_weight_cutoff": HYPOTHESIS_DROPOUT,
                       "reference_ins_or_gnss_input": False, "imu_resampling": "causal zero-order hold",
                       "gravity_grid_enu_mps2": GRAVITY.tolist(), "blackout_frames_inclusive": case.blackout},
        "natural": main, "controlled_blackout": gap,
    }
    write_json(out, report)
    for key in ("natural", "controlled_blackout"):
        status = [r["fusion_status"] for r in report[key]]
        print(key, {s: status.count(s) for s in sorted(set(status))}, flush=True)
    print(f"Robust trajectories: {out} sha256 {fingerprint(out)}", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--visual", type=Path, required=True)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--primary-only", action="store_true", help="Use only each frame's selected visual candidate")
    parser.add_argument("--continuous-imu", action="store_true",
                        help="Keep initialized IMU estimates after visual loss and record separate navigation health")
    parser.add_argument("--with-vo", action="store_true",
                        help="Run causal KLT/AGL VO bridging on frames without a global visual fix")
    args = parser.parse_args()
    fuse(args.data, args.visual, args.expected_sha256, args.out,
         primary_only=args.primary_only, continuous_imu=args.continuous_imu, with_vo=args.with_vo)
