"""Self-contained ESKF + RobustFilter + GuideOutput (zero lab/ or SciPy deps)."""

from __future__ import annotations
from dataclasses import dataclass, field
import math
import numpy as np
from .types import GuideOutput, HealthCode

GRAVITY = np.array([0., 0., -9.81])
POSITION_STD = np.array([3., 3., 6.])
ANGLE_STD = math.radians(2)
INIT_DISTANCE_S = 3.1
MAX_COAST_S = 5.01
MAX_NIS = 22.45774448482532  # chi2.ppf(0.999, 6)
H_POSE = np.zeros((6, 15))
H_POSE[:3, :3] = H_POSE[3:, 6:9] = np.eye(3)
H_VEL = np.zeros((3, 15))
H_VEL[:, 3:6] = np.eye(3)
VEL_HUBER_NIS = 7.814727903251179  # chi2.ppf(0.95, 3)
VEL_HARD_NIS = 100.0
REACQ_AGE_S = 2.5
REACQ_MIN_INLIERS = 25
REACQ_MIN_HULL = 0.12
R_POSE = np.diag(np.r_[POSITION_STD, [ANGLE_STD] * 3] ** 2)
INIT_WINDOW_S, INLIER_REF, HULL_REF, RESIDUAL_REF_PX = 4.0, 40.0, .40, 4.0
INLIER_CAP, HULL_CAP, RESIDUAL_CAP = 3.0, 3.0, 2.0
HUBER_NIS, HARD_NIS = MAX_NIS, 1e4
BASE_R_POSE = R_POSE
LOGDET_NOMINAL = float(np.linalg.slogdet(BASE_R_POSE)[1])
_HEALTH_MAP = {"visual_aided": HealthCode.OK, "degraded": HealthCode.DEGRADED,
               "initializing": HealthCode.INITIALIZING, "unreliable": HealthCode.UNRELIABLE,
               "unavailable": HealthCode.UNAVAILABLE}


def skew(v):
    x, y, z = v
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def exp(v):
    v = np.asarray(v, dtype=float)
    theta = float(np.linalg.norm(v))
    if theta < 1e-12:
        return np.eye(3) + skew(v)
    k = skew(v / theta)
    return np.eye(3) + math.sin(theta) * k + (1. - math.cos(theta)) * (k @ k)


def log_so3(r):
    r = np.asarray(r, dtype=float)
    theta = math.acos(float(np.clip((np.trace(r) - 1.) * .5, -1., 1.)))
    if theta < 1e-8:
        return .5 * np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    if math.pi - theta < 1e-5:
        vals, vecs = np.linalg.eigh(.5 * (r + r.T))
        return vecs[:, int(np.argmax(vals))] * theta
    return (theta / (2. * math.sin(theta))) * np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])


@dataclass
class Fix:
    t: float
    p: np.ndarray
    r: np.ndarray


@dataclass
class IMU:
    t: np.ndarray
    axes: np.ndarray

    def intervals(self, start, stop):
        if not self.t[0] <= start < stop <= self.t[-1]:
            raise ValueError("IMU does not bracket visual timestamps")
        left, right = self.t.searchsorted(start, side="right"), self.t.searchsorted(stop)
        t = np.r_[start, self.t[left:right], stop]
        for step, value in zip(np.diff(t), self.axes[left - 1:right]):
            yield step, value[:3], value[3:]


# Stage12 Phase4: relaxed-acceptance fixes are never allowed to look as
# trustworthy as strict Geometry+median fixes.  Multipliers scale the
# observation covariance standard deviation (quality_scale is squared in
# observation_cov); prior+consensus agreement is stronger than either alone.
ACCEPTANCE_COV_SCALES = {
    "strict": 1.0,
    "relaxed_prior": 1.6,
    "relaxed_consensus": 1.4,
    "relaxed_prior_consensus": 1.2,
}


def quality_scale(pose):
    inliers = max(float(pose.get("inliers") or 0), 1.0)
    hull = max(float(pose.get("hull_fraction") or 0), 1e-3)
    residual = max(float(pose.get("median_px") or 0), .1)
    acceptance = str(pose.get("acceptance_mode") or "strict")
    mode_scale = ACCEPTANCE_COV_SCALES.get(acceptance, ACCEPTANCE_COV_SCALES["strict"])
    return float(math.sqrt(np.clip(INLIER_REF / inliers, 1., INLIER_CAP)
                           * np.clip(HULL_REF / hull, 1., HULL_CAP))
                 * np.clip(residual / RESIDUAL_REF_PX, 1., RESIDUAL_CAP)
                 * mode_scale)


def observation_cov(pose):
    return BASE_R_POSE * quality_scale(pose) ** 2


def transform_camera_info_to_body(info_cam_6x6, r_world_body, t_bc):
    """Congruent map of camera [dp_cw, dtheta_c] info to body [dp_wb, dtheta_b]."""
    info_cam = np.asarray(info_cam_6x6, dtype=float)
    r_wb = np.asarray(r_world_body, dtype=float)
    t_bc = np.asarray(t_bc, dtype=float)
    r_bc, p_bc = t_bc[:3, :3], t_bc[:3, 3]
    g = np.zeros((6, 6), dtype=float)
    g[:3, :3] = np.eye(3)
    g[:3, 3:] = -r_wb @ skew(p_bc)
    g[3:, 3:] = r_bc.T
    out = g.T @ info_cam @ g
    return .5 * (out + out.T)


def information_marginal_logdet(p_pp, info_mat, *, pos_floor_m=100.0, ang_floor_rad=math.radians(30)):
    """Finite marginal residual logdet for ranking possibly rank-deficient info updates."""
    info = np.asarray(info_mat, dtype=float)
    floor = np.diag([pos_floor_m ** -2] * 3 + [ang_floor_rad ** -2] * 3)
    r_cmp = np.linalg.inv(.5 * (info + info.T) + floor)
    _, volume = np.linalg.slogdet(p_pp + r_cmp)
    return float(volume)


def preintegrate(imu, attitude, t0, t1):
    dp, dv, r = np.zeros(3), np.zeros(3), np.asarray(attitude, float).copy()
    for dt, gyro, accel in imu.intervals(t0, t1):
        a = (r @ exp(gyro * (dt * .5))) @ accel + GRAVITY
        dp += dv * dt + a * (.5 * dt ** 2)
        dv += a * dt
        r = r @ exp(gyro * dt)
    return dp, dv, r


def _huber_fit(times, positions, displacements, iterations=8):
    a = np.zeros((2 * len(times), 4))
    b = np.zeros(2 * len(times))
    for k, (t, p, d) in enumerate(zip(times, np.asarray(positions, float)[:, :2],
                                      np.asarray(displacements, float)[:, :2])):
        a[2 * k], a[2 * k + 1] = (1., 0., t, 0.), (0., 1., 0., t)
        b[2 * k:2 * k + 2] = p - d
    weights = np.ones(len(times))
    sol = np.linalg.lstsq(a, b, rcond=None)[0]
    for _ in range(iterations):
        norm = np.linalg.norm((a @ sol - b).reshape((-1, 2)), axis=1)
        scale = max(float(np.median(norm)), 1e-3)
        weights = np.where(norm <= 2.5 * scale, 1., 2.5 * scale / np.maximum(norm, 1e-9))
        w = np.sqrt(np.repeat(weights, 2))
        sol = np.linalg.lstsq(a * w[:, None], b * w, rcond=None)[0]
    return sol[2:4], weights


def initial_velocity(fixes, imu):
    if len(fixes) < 2 or any(b.t <= a.t for a, b in zip(fixes, fixes[1:])):
        raise ValueError("Velocity initialization needs at least two strictly ordered fixes")
    t0 = fixes[0].t
    trans = [(0., np.zeros(3), np.zeros(3))]
    for fix in fixes[1:]:
        dp, dv, _ = preintegrate(imu, fixes[0].r, t0, fix.t)
        trans.append((fix.t - t0, dp, dv))
    dt, dp, dv = trans[-1]
    if len(fixes) >= 3:
        vel, _ = _huber_fit([x[0] for x in trans], [f.p for f in fixes], [x[1] for x in trans])
        return np.r_[vel + dv[:2], (fixes[-1].p[2] - fixes[0].p[2] - dp[2]) / dt + dv[2]], "robust_multi_fix"
    return (fixes[-1].p - fixes[0].p - dp) / dt + dv, "imu_preintegrated_two_fix"


class Filter:
    def __init__(self, fix, velocity):
        self.t, self.last, self.last_vo = fix.t, fix.t, None
        self.p, self.v, self.r = fix.p.copy(), velocity.copy(), fix.r.copy()
        self.ba, self.bg = np.zeros(3), np.zeros(3)
        self.cov = np.diag(np.r_[POSITION_STD, [5.] * 3, [ANGLE_STD] * 3, [.15] * 3, [.005] * 3] ** 2)

    def predict(self, imu, stop, noise):
        eye = np.eye(15)
        for dt, gyro, accel in imu.intervals(self.t, stop):
            w, f = gyro - self.bg, accel - self.ba
            mid = self.r @ exp(w * (dt * .5))
            a = mid @ f + GRAVITY
            self.p += self.v * dt + a * (.5 * dt ** 2)
            self.v += a * dt
            self.r = self.r @ exp(w * dt)
            jac = np.zeros((15, 15))
            jac[:3, 3:6] = np.eye(3)
            jac[3:6, 6:9], jac[3:6, 9:12] = -mid @ skew(f), -mid
            jac[6:9, 6:9], jac[6:9, 12:15] = -skew(w), -np.eye(3)
            small = jac * dt
            ad = eye + small + .5 * (small @ small)
            self.cov = ad @ self.cov @ ad.T + noise * dt
        self.t = stop

    def _apply(self, dx, gain, r_mat, t, *, h_mat=H_POSE, update_visual_time=True):
        self.p += dx[:3]; self.v += dx[3:6]; self.r = self.r @ exp(dx[6:9])
        self.ba += dx[9:12]; self.bg += dx[12:15]
        j, reset = np.eye(15) - gain @ h_mat, np.eye(15)
        reset[6:9, 6:9] -= .5 * skew(dx[6:9])
        self.cov = reset @ (j @ self.cov @ j.T + gain @ r_mat @ gain.T) @ reset.T
        self.cov = .5 * (self.cov + self.cov.T)
        if update_visual_time:
            self.last = t

    def correct(self, fix):
        res = np.r_[fix.p - self.p, log_so3(self.r.T @ fix.r)]
        s = H_POSE @ self.cov @ H_POSE.T + R_POSE
        nis = float(res @ np.linalg.solve(s, res))
        if nis > MAX_NIS:
            return False, nis
        gain = np.linalg.solve(s, H_POSE @ self.cov).T
        self._apply(gain @ res, gain, R_POSE, fix.t)
        return True, nis

    def correct_velocity(self, v_meas, r_vel, t, *, huber_nis=VEL_HUBER_NIS, hard_nis=VEL_HARD_NIS):
        """Huber-gated world-velocity update from KLT/VO bridging.

        Preserves absolute position covariance (velocity alone cannot reduce global
        position uncertainty) and adds honest VO drift variance so returning global
        visual fixes are never locked out by overconfident coasting priors.
        """
        v_meas = np.asarray(v_meas, dtype=float)
        r_vel = np.asarray(r_vel, dtype=float)
        res = v_meas - self.v
        p_vv = H_VEL @ self.cov @ H_VEL.T
        s = p_vv + r_vel
        nis = float(res @ np.linalg.solve(s, res))
        if not np.isfinite(nis) or nis > hard_nis:
            return False, nis, 0.
        weight = 1. if nis <= huber_nis else math.sqrt(huber_nis / nis)
        r_eff = r_vel / weight
        pre_pos_diag = np.diag(self.cov[:2, :2]).copy()
        gain = np.linalg.solve(p_vv + r_eff, H_VEL @ self.cov).T
        self._apply(gain @ res, gain, r_eff, t, h_mat=H_VEL, update_visual_time=False)
        dt_vo = max(t - (self.last_vo if self.last_vo is not None else self.last), 0.1)
        drift_var = (max(1.5, 0.15 * float(np.linalg.norm(v_meas[:2]))) ** 2) * min(dt_vo, 5.0)
        for ax in (0, 1):
            self.cov[ax, ax] = max(float(self.cov[ax, ax]), float(pre_pos_diag[ax])) + drift_var
        self.cov = .5 * (self.cov + self.cov.T)
        self.last_vo = t
        return True, nis, weight

    def inflate_for_reacquisition(self, coast_s: float, *, min_pos_std: float = 12.0,
                                  drift_rate_mps: float = 4.0, min_vel_std: float = 5.0) -> None:
        """Widen position/velocity variance before fusing a strong post-outage map fix."""
        pos_var = max(min_pos_std, drift_rate_mps * math.sqrt(max(coast_s, 1.0))) ** 2
        for ax in (0, 1):
            self.cov[ax, ax] = max(float(self.cov[ax, ax]), pos_var)
        self.cov[2, 2] = max(float(self.cov[2, 2]), pos_var * 0.5)
        for ax in (3, 4):
            self.cov[ax, ax] = max(float(self.cov[ax, ax]), min_vel_std ** 2)
        self.cov = .5 * (self.cov + self.cov.T)

    @property
    def pose_cov_6x6(self):
        return (H_POSE @ self.cov @ H_POSE.T).copy()


class RobustFilter(Filter):
    def clone(self):
        c = RobustFilter.__new__(RobustFilter)
        c.t, c.last, c.last_vo = self.t, self.last, self.last_vo
        c.p, c.v, c.r = self.p.copy(), self.v.copy(), self.r.copy()
        c.ba, c.bg, c.cov = self.ba.copy(), self.bg.copy(), self.cov.copy()
        return c

    def robust_correct(self, fix, r_pose, huber_nis=HUBER_NIS, hard_nis=HARD_NIS):
        res = np.r_[fix.p - self.p, log_so3(self.r.T @ fix.r)]
        s = H_POSE @ self.cov @ H_POSE.T + r_pose
        nis = float(res @ np.linalg.solve(s, res))
        if not np.isfinite(nis) or nis > hard_nis:
            return False, nis, 0.
        weight = 1. if nis <= huber_nis else math.sqrt(huber_nis / nis)
        r_eff = r_pose / weight
        gain = np.linalg.solve(H_POSE @ self.cov @ H_POSE.T + r_eff, H_POSE @ self.cov).T
        self._apply(gain @ res, gain, r_eff, fix.t)
        return True, nis, weight


    def correct_information(self, fix, info_body_6x6, *, huber_nis=HUBER_NIS,
                            hard_nis=HARD_NIS, min_dof=1.0):
        """Woodbury-Cholesky information-matrix update safe for rank-deficient poses.

        Computes A = (I + Lambda P_pp)^-1 Lambda via L L^T = P_pp and S = I + L^T Lambda L,
        so unobserved directions (e.g. along a single-sided shoreline) keep the IMU prior
        without inverting Lambda or introducing singular covariance updates.
        Returns (accepted, nis, weight, dof_eff).
        """
        info = np.asarray(info_body_6x6, dtype=float)
        if info.shape != (6, 6) or not np.isfinite(info).all():
            return False, float("inf"), 0., 0.
        info = .5 * (info + info.T)
        p_pp = .5 * (H_POSE @ self.cov @ H_POSE.T + (H_POSE @ self.cov @ H_POSE.T).T)
        chol = np.linalg.cholesky(p_pp)
        a_core = .5 * (chol.T @ info @ chol + (chol.T @ info @ chol).T)
        s = np.eye(6) + a_core
        dof_eff = float(np.trace(np.linalg.solve(s, a_core)))
        u = np.linalg.solve(s, chol.T @ info)
        a_mat = .5 * (np.linalg.solve(chol.T, u) + np.linalg.solve(chol.T, u).T)
        res = np.r_[fix.p - self.p, log_so3(self.r.T @ fix.r)]
        nis = float(res @ (a_mat @ res))
        if not np.isfinite(nis) or nis < 0 or nis > hard_nis or dof_eff < min_dof:
            return False, nis, 0., dof_eff
        weight = 1. if nis <= huber_nis else math.sqrt(huber_nis / nis)
        if weight < 1.:
            info_eff = weight * info
            a_core_w = weight * a_core
            s_w = np.eye(6) + a_core_w
            u_w = np.linalg.solve(s_w, chol.T @ info_eff)
            a_mat = .5 * (np.linalg.solve(chol.T, u_w) + np.linalg.solve(chol.T, u_w).T)
        p_ht = self.cov @ H_POSE.T
        dx = p_ht @ (a_mat @ res)
        self.p += dx[:3]; self.v += dx[3:6]; self.r = self.r @ exp(dx[6:9])
        self.ba += dx[9:12]; self.bg += dx[12:15]
        cov_post = self.cov - p_ht @ a_mat @ p_ht.T
        reset = np.eye(15)
        reset[6:9, 6:9] -= .5 * skew(dx[6:9])
        cov_post = reset @ cov_post @ reset.T
        self.cov = .5 * (cov_post + cov_post.T)
        self.last = fix.t
        return True, nis, weight, dof_eff


@dataclass
class Hypothesis:
    state: RobustFilter
    log_weight: float = 0.0
    history: list = field(default_factory=list)
    velocity_init: str = "imu_preintegrated_two_fix"
    velocity_refit: bool = False
    nis: float | None = None
    weight: float | None = None


def navigation_health(fusion_status, age_s, state):
    var = None if state is None else float(np.trace(state.cov[:2, :2]))
    sigma = math.sqrt(var) if var is not None and math.isfinite(var) and var >= 0 else None
    if fusion_status == "no_position":
        status = "unavailable"
    elif fusion_status == "visual_seed":
        status = "initializing"
    elif sigma is None or (fusion_status == "imu_only" and (age_s is None or age_s > MAX_COAST_S)):
        status = "unreliable"
    elif fusion_status == "imu_only":
        status = "degraded"
    else:
        status = "visual_aided"
    return {"status": status, "visual_age_s": age_s, "horizontal_sigma_m": sigma}


def to_guide_output(frame_id, timestamp_us, fusion_status, age_s, state, *, latency_ms=None, source="vision_imu", vo_age_s=None):
    info = navigation_health(fusion_status, age_s, state)
    cov6 = state.pose_cov_6x6 if state is not None else None
    return GuideOutput(
        frame_id=frame_id, timestamp_us=timestamp_us, health=_HEALTH_MAP[info["status"]],
        position_m=None if state is None else state.p.copy(),
        rotation_world_body=None if state is None else state.r.copy(),
        cov_3x3=None if cov6 is None else cov6[:3, :3].copy(), cov_6x6=cov6,
        visual_age_s=age_s, vo_age_s=vo_age_s, latency_ms=latency_ms, source=source)


class DelayedStateBuffer:
    """Ring buffer of timestamped ESKF snapshots for asynchronous delayed map fixes.

    Lets high-rate IMU + KLT/VO run unblocked while slow map matching returns fixes
    for historical frame time t_k; updates at t_k and re-propagates forward to now.
    """

    def __init__(self, max_horizon_s: float = 10.0, max_snapshots: int = 200):
        self.max_horizon_s = float(max_horizon_s)
        self.max_snapshots = int(max_snapshots)
        self._items: list[tuple[float, RobustFilter]] = []

    def __len__(self) -> int:
        return len(self._items)

    def record(self, state: RobustFilter) -> None:
        t = float(state.t)
        self._items.append((t, state.clone()))
        cutoff = t - self.max_horizon_s
        self._items = [(ts, s) for ts, s in self._items if ts >= cutoff]
        if len(self._items) > self.max_snapshots:
            # Preserve full horizon coverage under high-rate updates by decimating
            # snapshots uniformly (always keeping the newest) instead of truncating
            # the oldest end of the requested latency window.
            keep = np.linspace(0, len(self._items) - 1, self.max_snapshots).round().astype(int)
            self._items = [self._items[i] for i in sorted(set(keep.tolist()))]

    def apply_delayed_velocity(self, t, velocity, covariance, imu, noise, current_t):
        """Apply a serial worker's velocity at acquisition, then replay IMU."""
        if current_t < t or current_t-t > self.max_horizon_s:
            return None
        snap = next((s for ts,s in reversed(self._items) if ts <= t),None)
        if snap is None:
            return None
        state = snap.clone()
        if t > state.t:
            state.predict(imu,t,noise)
        if not state.correct_velocity(velocity,covariance,t)[0]:
            return None
        if current_t > t:
            state.predict(imu,current_t,noise)
        return state

    def apply_delayed_fix(self, fix: Fix, imu: IMU, noise: np.ndarray, *,
                          r_pose=None, info_body=None, current_t: float | None = None):
        """Insert a historical map fix at fix.t and re-propagate to current_t.

        Returns (accepted, updated_state, nis, weight).
        """
        candidates = [(ts, s) for ts, s in self._items if ts <= fix.t]
        if not candidates:
            return False, None, float("inf"), 0.0
        _, snap = candidates[-1]
        state = snap.clone()
        if fix.t > state.t:
            state.predict(imu, fix.t, noise)
        if info_body is not None:
            ok, nis, weight, _ = state.correct_information(fix, info_body)
        else:
            r_mat = BASE_R_POSE if r_pose is None else r_pose
            ok, nis, weight = state.robust_correct(fix, r_mat)
        if not ok:
            return False, None, nis, 0.0
        target_t = self._items[-1][0] if current_t is None else float(current_t)
        if target_t > state.t:
            state.predict(imu, target_t, noise)
        return True, state, nis, weight


class HeadingBiasEstimator:
    """Online circular EMA estimator for GNSS-free heading/magnetometer yaw bias."""

    def __init__(self, alpha: float = 0.2, max_step_deg: float = 25.0):
        self.alpha = float(alpha)
        self.max_step_rad = math.radians(max_step_deg)
        self.bias_rad = 0.0
        self.updates = 0

    def observe(self, r_pred: np.ndarray, r_fix: np.ndarray) -> bool:
        delta = log_so3(np.asarray(r_pred, float).T @ np.asarray(r_fix, float))
        yaw = float(delta[2])
        if not math.isfinite(yaw) or abs(yaw) > self.max_step_rad:
            return False
        if self.updates == 0:
            self.bias_rad = yaw
        else:
            s = (1.0 - self.alpha) * math.sin(self.bias_rad) + self.alpha * math.sin(yaw)
            c = (1.0 - self.alpha) * math.cos(self.bias_rad) + self.alpha * math.cos(yaw)
            self.bias_rad = math.atan2(s, c)
        self.updates += 1
        return True

    @property
    def bias_deg(self) -> float:
        return math.degrees(self.bias_rad)
