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
from scipy.stats import chi2
from scipy.spatial.transform import Rotation

from .ltc_forest_cases import MAP_CRS, ORIGINAL, case_for
from .ltc_forest_fusion import (
    ANGLE_STD, GRAVITY, INIT_DISTANCE_S, MAX_COAST_S, ORIGIN, POSITION_STD, Filter,
    body_fix, exp, imu_noise, load_imu, output_position, skew,
)
from .ltc_forest_score import immutable_json, timeline
from lab.uav_visloc_check import fingerprint, write_json


INIT_WINDOW_S = 4.0          # Maximum age of a fix used in the velocity refit.
INLIER_REF = 40.0            # No inflation from count at or above 40 inliers.
HULL_REF = .40               # No inflation from coverage at or above 40 %.
RESIDUAL_REF_PX = 4.0
INLIER_CAP = 3.0
HULL_CAP = 3.0
RESIDUAL_CAP = 2.0
HUBER_NIS = chi2.ppf(.999, 6)          # 22.458, the frozen gate's scale.
HARD_NIS = 1e4                        # Only an absurd residual is dropped outright.
MAX_HYPOTHESES = 3
MERGE_DISTANCE_M = 15.0
HYPOTHESIS_DROPOUT = 25.0
BASE_R_POSE = np.diag(np.r_[POSITION_STD, [ANGLE_STD]*3]**2)
LOGDET_NOMINAL = np.linalg.slogdet(BASE_R_POSE)[1]
H_POSE = np.zeros((6, 15))
H_POSE[:3, :3] = H_POSE[3:, 6:9] = np.eye(3)


def quality_scale(pose):
    """Inflate the nominal pose covariance for a weak visual fix."""
    inliers = max(float(pose.get("inliers") or 0), 1.0)
    hull = max(float(pose.get("hull_fraction") or 0), 1e-3)
    residual = max(float(pose.get("median_px") or 0), .1)
    by_inliers = np.clip(INLIER_REF / inliers, 1.0, INLIER_CAP)
    by_hull = np.clip(HULL_REF / hull, 1.0, HULL_CAP)
    by_residual = np.clip(residual / RESIDUAL_REF_PX, 1.0, RESIDUAL_CAP)
    return float(math.sqrt(by_inliers * by_hull) * by_residual)


def observation_cov(pose):
    return BASE_R_POSE * quality_scale(pose)**2


def preintegrate(imu, attitude, t0, t1):
    """Double-integrate specific force from t0 to t1 with a causal attitude."""
    dp, dv, r = np.zeros(3), np.zeros(3), np.asarray(attitude, dtype=float).copy()
    for dt, gyro, accel in imu.intervals(t0, t1):
        middle = r @ exp(gyro * (dt * .5))
        a = middle @ accel + GRAVITY
        dp += dv * dt + a * (.5 * dt**2)
        dv += a * dt
        r = r @ exp(gyro * dt)
    return dp, dv, r


def _huber_fit(times, positions, displacements, iterations=8):
    """Robust p(t) = p0 + v0 t + d(t); returns v0 and the final weights."""
    times = np.asarray(times, dtype=float)
    positions = np.asarray(positions, dtype=float)[:, :2]
    displacements = np.asarray(displacements, dtype=float)[:, :2]
    a = np.zeros((2 * len(times), 4))
    b = np.zeros(2 * len(times))
    for k, (t, p, d) in enumerate(zip(times, positions, displacements)):
        a[2*k] = (1., 0., t, 0.)
        a[2*k+1] = (0., 1., 0., t)
        b[2*k:2*k+2] = p - d
    weights = np.ones(len(times))
    solution = np.linalg.lstsq(a, b, rcond=None)[0]
    for _ in range(iterations):
        residual = (a @ solution - b).reshape((-1, 2))
        norm = np.linalg.norm(residual, axis=1)
        scale = max(float(np.median(norm)), 1e-3)
        weights = np.where(norm <= 2.5 * scale, 1.0, 2.5 * scale / np.maximum(norm, 1e-9))
        w = np.sqrt(np.repeat(weights, 2))
        solution = np.linalg.lstsq(a * w[:, None], b * w, rcond=None)[0]
    return solution[2:4], weights


def initial_velocity(fixes, imu):
    """Velocity at the latest fix from IMU preintegration and a robust fit.

    ``fixes`` must be ordered in time and end with the fix whose velocity is
    wanted. With two fixes this is the IMU-preintegrated two-point difference;
    with three or more it is a Huber-weighted fit over the whole window.
    """
    if len(fixes) < 2 or any(b.t <= a.t for a, b in zip(fixes, fixes[1:])):
        raise ValueError("Velocity initialization needs at least two strictly ordered fixes")
    t0 = fixes[0].t
    transitions = [(0.0, np.zeros(3), np.zeros(3))]
    for fix in fixes[1:]:
        dp, dv, _ = preintegrate(imu, fixes[0].r, t0, fix.t)
        transitions.append((fix.t - t0, dp, dv))
    if len(fixes) >= 3:
        velocity, _ = _huber_fit([x[0] for x in transitions],
                                 [fix.p for fix in fixes],
                                 [x[1] for x in transitions])
        (dt, dp, dv) = transitions[-1]
        vertical = (fixes[-1].p[2] - fixes[0].p[2] - dp[2]) / dt + dv[2]
        return np.r_[velocity + transitions[-1][2][:2], vertical], "robust_multi_fix"
    (dt, dp, dv) = transitions[-1]
    return (fixes[-1].p - fixes[0].p - dp) / dt + dv, "imu_preintegrated_two_fix"


class RobustFilter(Filter):
    """Reuse frozen IMU propagation and change only the visual pose update."""

    def clone(self):
        copy = RobustFilter.__new__(RobustFilter)
        copy.t, copy.last = self.t, self.last
        copy.p, copy.v, copy.r = self.p.copy(), self.v.copy(), self.r.copy()
        copy.ba, copy.bg = self.ba.copy(), self.bg.copy()
        copy.cov = self.cov.copy()
        return copy

    def robust_correct(self, fix, r_pose, huber_nis=HUBER_NIS, hard_nis=HARD_NIS):
        residual = np.r_[fix.p - self.p, Rotation.from_matrix(self.r.T @ fix.r).as_rotvec()]
        innovation_cov = H_POSE @ self.cov @ H_POSE.T + r_pose
        weighted = np.linalg.solve(innovation_cov, residual)
        nis = float(residual @ weighted)
        if not np.isfinite(nis) or nis > hard_nis:
            return False, nis, 0.0
        weight = 1.0 if nis <= huber_nis else math.sqrt(huber_nis / nis)
        r_effective = r_pose / weight
        innovation_cov = H_POSE @ self.cov @ H_POSE.T + r_effective
        gain = np.linalg.solve(innovation_cov, H_POSE @ self.cov).T
        dx = gain @ residual
        self.p += dx[:3]
        self.v += dx[3:6]
        self.r = self.r @ exp(dx[6:9])
        self.ba += dx[9:12]
        self.bg += dx[12:15]
        j = np.eye(15) - gain @ H_POSE
        reset = np.eye(15)
        reset[6:9, 6:9] -= .5 * skew(dx[6:9])
        self.cov = reset @ (j @ self.cov @ j.T + gain @ r_effective @ gain.T) @ reset.T
        self.cov = .5 * (self.cov + self.cov.T)
        self.last = fix.t
        return True, nis, weight


@dataclass
class Hypothesis:
    state: RobustFilter
    log_weight: float = 0.0
    history: list = field(default_factory=list)
    velocity_init: str = "imu_preintegrated_two_fix"
    velocity_refit: bool = False
    nis: float | None = None
    weight: float | None = None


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


def _advance(hypothesis, fixes, imu, t, noise):
    hypothesis.state.predict(imu, t, noise)
    update = []
    for fix, pose in fixes:
        state = hypothesis.state.clone()
        r_pose = observation_cov(pose)
        ok, nis, weight = state.robust_correct(fix, r_pose)
        if not ok:
            continue
        # Huber loss on the whitened residual. Include the uncertainty volume
        # so a low-inlier candidate cannot win just by having a larger R.
        loss = .5 * nis if nis <= HUBER_NIS else math.sqrt(HUBER_NIS * nis) - .5 * HUBER_NIS
        _, volume = np.linalg.slogdet(H_POSE @ hypothesis.state.cov @ H_POSE.T + r_pose)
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


def navigation_health(fusion_status, age_s, state):
    """Separate output availability from confidence; no RTK is used here."""
    variance = None if state is None else float(np.trace(state.cov[:2, :2]))
    sigma = math.sqrt(variance) if variance is not None and math.isfinite(variance) and variance >= 0 else None
    if fusion_status == "no_position":
        status = "unavailable"
    elif fusion_status == "visual_seed":
        status = "initializing"
    elif sigma is None or (fusion_status == "imu_only" and age_s > MAX_COAST_S):
        status = "unreliable"
    elif fusion_status == "imu_only":
        status = "degraded"
    else:
        status = "visual_aided"
    return {"status": status, "visual_age_s": age_s, "horizontal_sigma_m": sigma}


def replay(visual, imu, noise, t_bc, blackout=None, origin=None, *, camera_rotations=None, continuous_imu=False):
    origin = ORIGIN if origin is None else origin
    t0 = visual[0]["timestamp_us"]
    seeds = []
    hypotheses = []
    rows = []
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
        if hypotheses:
            hypotheses = _prune([branch for h in hypotheses for branch in _advance(h, fixes, imu, t, noise)])
            best = hypotheses[0]
            nis, weight = best.nis, best.weight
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
        if continuous_imu:
            state = hypotheses[0].state if hypotheses else None
            rows[-1]["navigation_health"] = navigation_health(status, age, state)
        if camera_rotations is not None:
            # The display uses the attitude of the same branch that emitted the position.
            attitude = None if p is None else (hypotheses[0].state.r if hypotheses else seeds[0].r)
            camera_rotations.append(None if attitude is None else attitude @ t_bc[:3, :3])
    return rows


def fuse(data, visual, expected_sha256, out, *, primary_only=False, continuous_imu=False):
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
    main = replay(rows, imu, noise, t_bc, origin=origin, continuous_imu=continuous_imu)
    gap = replay(rows, imu, noise, t_bc, case.blackout, origin=origin, continuous_imu=continuous_imu)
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
    args = parser.parse_args()
    fuse(args.data, args.visual, args.expected_sha256, args.out,
         primary_only=args.primary_only, continuous_imu=args.continuous_imu)
