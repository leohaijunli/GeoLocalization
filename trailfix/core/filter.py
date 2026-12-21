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


def quality_scale(pose):
    inliers = max(float(pose.get("inliers") or 0), 1.0)
    hull = max(float(pose.get("hull_fraction") or 0), 1e-3)
    residual = max(float(pose.get("median_px") or 0), .1)
    return float(math.sqrt(np.clip(INLIER_REF / inliers, 1., INLIER_CAP)
                           * np.clip(HULL_REF / hull, 1., HULL_CAP))
                 * np.clip(residual / RESIDUAL_REF_PX, 1., RESIDUAL_CAP))


def observation_cov(pose):
    return BASE_R_POSE * quality_scale(pose) ** 2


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
        self.t, self.last = fix.t, fix.t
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

    def _apply(self, dx, gain, r_mat, t):
        self.p += dx[:3]; self.v += dx[3:6]; self.r = self.r @ exp(dx[6:9])
        self.ba += dx[9:12]; self.bg += dx[12:15]
        j, reset = np.eye(15) - gain @ H_POSE, np.eye(15)
        reset[6:9, 6:9] -= .5 * skew(dx[6:9])
        self.cov = reset @ (j @ self.cov @ j.T + gain @ r_mat @ gain.T) @ reset.T
        self.cov = .5 * (self.cov + self.cov.T)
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

    @property
    def pose_cov_6x6(self):
        return (H_POSE @ self.cov @ H_POSE.T).copy()


class RobustFilter(Filter):
    def clone(self):
        c = RobustFilter.__new__(RobustFilter)
        c.t, c.last, c.p, c.v, c.r = self.t, self.last, self.p.copy(), self.v.copy(), self.r.copy()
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


def to_guide_output(frame_id, timestamp_us, fusion_status, age_s, state, *, latency_ms=None, source="vision_imu"):
    info = navigation_health(fusion_status, age_s, state)
    cov6 = state.pose_cov_6x6 if state is not None else None
    return GuideOutput(
        frame_id=frame_id, timestamp_us=timestamp_us, health=_HEALTH_MAP[info["status"]],
        position_m=None if state is None else state.p.copy(),
        rotation_world_body=None if state is None else state.r.copy(),
        cov_3x3=None if cov6 is None else cov6[:3, :3].copy(), cov_6x6=cov6,
        visual_age_s=age_s, latency_ms=latency_ms, source=source)
