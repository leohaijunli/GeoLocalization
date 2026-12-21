"""Asynchronous online localization coordinator (real-time IMU+VO + delayed map fixes).

Incorporates the empirical Stage 2-6 findings:
- Blind global Top-K MNN pruning is UNSAFE on forest ambiguity (`forest02`: `amb->fix = 2`).
- Therefore global search runs FULL pair evaluation (`global_full`) whenever uninitialized,
  coasting too long, or uncertain (`sigma_xy > max_prior_sigma_m`).
- Once tracked, the kinematic prior safely narrows matching to a single heading and local
  tiles (`local_prior`, ~4 pairs instead of 24-100 pairs).
- High-rate IMU + KLT/VO runs unblocked on the fast path; slow background map fixes are
  fused at their historical timestamp via `DelayedStateBuffer` and re-propagated to `now`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import numpy as np

from .filter import (
    BASE_R_POSE, H_POSE, REACQ_AGE_S, DelayedStateBuffer, Fix, HeadingBiasEstimator, IMU,
    RobustFilter, log_so3, observation_cov, to_guide_output,
)
from .types import GuideOutput

SearchMode = Literal["local_prior", "global_full"]


@dataclass(frozen=True)
class OnlineConfig:
    # Background global map matching can take 6-27 s; a 15 s buffer silently
    # dropped valid late fixes. 40 s covers the observed tail plus margin, and
    # DelayedStateBuffer decimates snapshots to keep the whole horizon at high rate.
    max_horizon_s: float = 40.0
    max_snapshots: int = 300
    max_prior_age_s: float = 8.0
    max_prior_sigma_m: float = 45.0
    min_keyframe_interval_s: float = 1.0
    reacq_age_s: float = REACQ_AGE_S
    # Joint visual-fix gate (applied before ESKF/refit fusion).
    fix_gate_max_speed_mps: float = 95.0
    fix_gate_max_heading_deg: float = 25.0
    fix_gate_reacq_max_heading_deg: float = 60.0
    fix_gate_hard_nis: float = 100.0
    fix_gate_min_dt_s: float = 0.2


@dataclass(frozen=True)
class OnlinePrior:
    """Snapshot of kinematic state used to narrow local map-tile search."""

    t_s: float
    position_m: np.ndarray
    rotation_world_body: np.ndarray
    cov_xy_m2: np.ndarray
    sigma_xy_m: float


@dataclass(frozen=True)
class MapFixJob:
    """Work item dispatched to a background map-matching worker."""

    frame_id: int | str
    timestamp_us: int
    t_s: float
    mode: SearchMode
    prior: OnlinePrior | None


@dataclass
class OnlineStats:
    fast_steps: int = 0
    vo_updates: int = 0
    local_prior_jobs: int = 0
    global_full_jobs: int = 0
    delayed_fixes_accepted: int = 0
    delayed_fixes_rejected: int = 0
    fixes_out_of_window: int = 0
    fixes_gate_rejected: int = 0
    gate_rejected_speed: int = 0
    gate_rejected_nis: int = 0
    gate_rejected_heading: int = 0
    max_fix_lag_s: float = 0.0


def horizontal_sigma_m(state: RobustFilter | None) -> float:
    if state is None:
        return float("inf")
    tr = float(state.cov[0, 0] + state.cov[1, 1])
    return math.sqrt(tr) if math.isfinite(tr) and tr >= 0.0 else float("inf")


def choose_search_mode(
    state: RobustFilter | None,
    t_s: float,
    cfg: OnlineConfig = OnlineConfig(),
) -> SearchMode:
    """Choose kinematically safe search mode: `local_prior` when tracked, else `global_full`.

    Never uses blind MNN Top-K truncation during global search so ambiguous forest tiles
    cannot silently flip into false `visual_fix` outputs.
    """
    if state is None:
        return "global_full"
    age_s = float(t_s) - float(state.last)
    if age_s > cfg.max_prior_age_s:
        return "global_full"
    if horizontal_sigma_m(state) > cfg.max_prior_sigma_m:
        return "global_full"
    return "local_prior"


class AsyncOnlineLocalizer:
    """Coordinates non-blocking IMU+VO propagation with delayed background map fixes."""

    def __init__(self, cfg: OnlineConfig = OnlineConfig()):
        self.cfg = cfg
        self.buffer = DelayedStateBuffer(
            max_horizon_s=cfg.max_horizon_s,
            max_snapshots=cfg.max_snapshots,
        )
        self.heading_bias = HeadingBiasEstimator()
        self.state: RobustFilter | None = None
        self.stats = OnlineStats()
        self._last_dispatch_t: float | None = None
        self._last_accepted_fix: tuple[float, np.ndarray] | None = None
        self._out_of_window_reacq = False

    def initialize(self, fix: Fix, init_velocity: np.ndarray | None = None) -> None:
        vel = np.zeros(3, dtype=float) if init_velocity is None else np.asarray(init_velocity, dtype=float)
        self.state = RobustFilter(fix, vel)
        self.buffer.record(self.state)
        self._last_dispatch_t = float(fix.t)
        self._remember_accepted_fix(fix)

    def _remember_accepted_fix(self, fix: Fix) -> None:
        self._last_accepted_fix = (float(fix.t), np.asarray(fix.p, dtype=float)[:2].copy())

    def _joint_fix_gate(
        self,
        fix: Fix,
        imu: IMU,
        noise: np.ndarray,
        *,
        r_pose: np.ndarray | None = None,
        info_body: np.ndarray | None = None,
        strong_reacq: bool = False,
    ) -> tuple[bool, float, str | None]:
        """Gate a visual fix on speed, heading and Mahalanobis NIS before fusion.

        Returns `(ok, nis, reason)`. `nis` is computed with the combined prior +
        quality-scaled measurement covariance (not the loose hard gate inside
        `robust_correct`).
        """
        cands = [(ts, s) for ts, s in self.buffer._items if ts <= float(fix.t)]
        if not cands:
            return True, 0.0, None
        pred = cands[-1][1].clone()
        if float(fix.t) > pred.t:
            pred.predict(imu, float(fix.t), noise)

        yaw_deg = abs(math.degrees(float(log_so3(pred.r.T @ fix.r)[2])))
        max_heading = (
            self.cfg.fix_gate_reacq_max_heading_deg
            if strong_reacq
            else self.cfg.fix_gate_max_heading_deg
        )
        if not math.isfinite(yaw_deg) or yaw_deg > max_heading:
            return False, 0.0, "heading"

        if self._last_accepted_fix is not None:
            last_t, last_xy = self._last_accepted_fix
            dt = float(fix.t) - float(last_t)
            if dt >= float(self.cfg.fix_gate_min_dt_s):
                speed = float(np.linalg.norm(np.asarray(fix.p, dtype=float)[:2] - last_xy)) / dt
                if not math.isfinite(speed) or speed > float(self.cfg.fix_gate_max_speed_mps):
                    return False, 0.0, "speed"

        if strong_reacq or info_body is not None:
            # Strong reacquisition is handled after covariance inflation; full
            # information-matrix fixes are already regularised in robust_correct.
            return True, 0.0, None

        r_mat = BASE_R_POSE if r_pose is None else np.asarray(r_pose, dtype=float)
        res = np.r_[np.asarray(fix.p, dtype=float) - pred.p, log_so3(pred.r.T @ fix.r)]
        cov = H_POSE @ pred.cov @ H_POSE.T + r_mat
        try:
            nis = float(res @ np.linalg.solve(cov, res))
        except np.linalg.LinAlgError:
            nis = float("inf")
        if not math.isfinite(nis) or nis > float(self.cfg.fix_gate_hard_nis):
            return False, nis, "nis"
        return True, nis, None

    def _record_gate_rejection(self, reason: str | None, nis: float) -> tuple[bool, float, float]:
        self.stats.delayed_fixes_rejected += 1
        self.stats.fixes_gate_rejected += 1
        if reason == "speed":
            self.stats.gate_rejected_speed += 1
        elif reason == "nis":
            self.stats.gate_rejected_nis += 1
        elif reason == "heading":
            self.stats.gate_rejected_heading += 1
        return False, nis if reason == "nis" else float("inf"), 0.0

    def step_fast(
        self,
        frame_id: int | str,
        timestamp_us: int,
        t_s: float,
        imu: IMU,
        noise: np.ndarray,
        *,
        vo_vel: np.ndarray | None = None,
        vo_cov: np.ndarray | None = None,
    ) -> GuideOutput:
        """Advance live state with IMU + optional VO velocity; never blocks on map matching."""
        self.stats.fast_steps += 1
        if self.state is None:
            return to_guide_output(frame_id, timestamp_us, "initializing", None, None, source="online")

        t_f = float(t_s)
        if t_f > self.state.t:
            self.state.predict(imu, t_f, noise)
        if vo_vel is not None and vo_cov is not None:
            ok, _, _ = self.state.correct_velocity(vo_vel, vo_cov, t_f)
            if ok:
                self.stats.vo_updates += 1
        self.buffer.record(self.state)

        age_s = t_f - float(self.state.last)
        vo_age_s = None if self.state.last_vo is None else t_f - float(self.state.last_vo)
        fusion_status = "vision_imu" if age_s <= self.cfg.max_prior_age_s else "imu_only"
        return to_guide_output(
            frame_id, timestamp_us, fusion_status, age_s, self.state,
            vo_age_s=vo_age_s, source="online_fast",
        )

    def maybe_dispatch_job(
        self,
        frame_id: int | str,
        timestamp_us: int,
        t_s: float,
        *,
        force: bool = False,
    ) -> MapFixJob | None:
        """Rate-limited job builder for the background visual-localization worker."""
        t_f = float(t_s)
        force_reacq = bool(self._out_of_window_reacq)
        if (
            not force_reacq
            and not force
            and self._last_dispatch_t is not None
            and (t_f - self._last_dispatch_t) < self.cfg.min_keyframe_interval_s
        ):
            return None

        if force_reacq:
            self._out_of_window_reacq = False
            mode = "global_full"
            prior = None
            self.stats.global_full_jobs += 1
            self._last_dispatch_t = t_f
            return MapFixJob(
                frame_id=frame_id,
                timestamp_us=int(timestamp_us),
                t_s=t_f,
                mode=mode,
                prior=prior,
            )

        mode = choose_search_mode(self.state, t_f, self.cfg)
        prior = None
        if mode == "local_prior" and self.state is not None:
            sigma = horizontal_sigma_m(self.state)
            prior = OnlinePrior(
                t_s=t_f,
                position_m=self.state.p.copy(),
                rotation_world_body=self.state.r.copy(),
                cov_xy_m2=self.state.cov[:2, :2].copy(),
                sigma_xy_m=sigma,
            )
            self.stats.local_prior_jobs += 1
        else:
            self.stats.global_full_jobs += 1
        self._last_dispatch_t = t_f
        return MapFixJob(
            frame_id=frame_id,
            timestamp_us=int(timestamp_us),
            t_s=t_f,
            mode=mode,
            prior=prior,
        )

    def apply_delayed_fix(
        self,
        fix: Fix,
        imu: IMU,
        noise: np.ndarray,
        *,
        current_t: float | None = None,
        r_pose: np.ndarray | None = None,
        pose_quality: dict | None = None,
        info_body: np.ndarray | None = None,
        strong_reacq: bool = False,
        single_candidate: bool = True,
    ) -> tuple[bool, float, float]:
        """Fuse a historical background fix at `fix.t` and re-propagate state to `current_t`.

        `pose_quality` may be the raw pose dictionary (inliers/hull/median_px);
        its quality-scaled covariance is used for both gating and fusion when
        `r_pose` is not supplied explicitly.

        Returns `(accepted, nis, weight)`.
        """
        if r_pose is None and pose_quality is not None:
            r_pose = observation_cov(pose_quality)
        if self.state is None:
            self.initialize(fix)
            self.stats.delayed_fixes_accepted += 1
            return True, 0.0, 1.0

        target_t = float(self.state.t if current_t is None else current_t)
        lag_s = max(0.0, target_t - float(fix.t))
        self.stats.max_fix_lag_s = max(self.stats.max_fix_lag_s, lag_s)

        if self.buffer._items and float(fix.t) < self.buffer._items[0][0] - 1e-6:
            # Background worker returned a fix older than the retained history.
            # Never silently drop it: count it and request one global reacq job.
            self.stats.delayed_fixes_rejected += 1
            self.stats.fixes_out_of_window += 1
            self._out_of_window_reacq = True
            return False, float("inf"), 0.0

        gate_ok, gate_nis, gate_reason = self._joint_fix_gate(
            fix, imu, noise, r_pose=r_pose, info_body=info_body, strong_reacq=strong_reacq
        )
        if not gate_ok:
            return self._record_gate_rejection(gate_reason, gate_nis)

        if strong_reacq:
            # Find snapshot at/before fix.t and widen variance before updating if coasted.
            cands = [(ts, s) for ts, s in self.buffer._items if ts <= float(fix.t)]
            if cands:
                _, snap = cands[-1]
                coast_s = float(fix.t) - float(snap.last)
                if coast_s >= self.cfg.reacq_age_s:
                    widened = snap.clone()
                    widened.inflate_for_reacquisition(coast_s)
                    if float(fix.t) > widened.t:
                        widened.predict(imu, float(fix.t), noise)
                    pred_r_at_fix = widened.r.copy()
                    if info_body is not None:
                        ok, nis, weight, _ = widened.correct_information(fix, info_body)
                    else:
                        ok, nis, weight = widened.robust_correct(
                            fix, BASE_R_POSE if r_pose is None else r_pose
                        )
                    if not ok:
                        self.stats.delayed_fixes_rejected += 1
                        return False, nis, 0.0
                    if target_t > widened.t:
                        widened.predict(imu, target_t, noise)
                    self.state = widened
                    self.buffer.record(self.state)
                    if single_candidate:
                        self.heading_bias.observe(pred_r_at_fix, fix.r)
                    self._remember_accepted_fix(fix)
                    self.stats.delayed_fixes_accepted += 1
                    return True, nis, weight

        cands = [(ts, s) for ts, s in self.buffer._items if ts <= float(fix.t)]
        pred_r_at_fix = None
        if single_candidate and cands:
            snap_pred = cands[-1][1].clone()
            if float(fix.t) > snap_pred.t:
                snap_pred.predict(imu, float(fix.t), noise)
            pred_r_at_fix = snap_pred.r.copy()

        ok, updated, nis, weight = self.buffer.apply_delayed_fix(
            fix, imu, noise, r_pose=r_pose, info_body=info_body, current_t=target_t
        )
        if not ok or updated is None:
            self.stats.delayed_fixes_rejected += 1
            return False, nis, 0.0

        if single_candidate and pred_r_at_fix is not None:
            self.heading_bias.observe(pred_r_at_fix, fix.r)
        self.state = updated
        self.buffer.record(self.state)
        self._remember_accepted_fix(fix)
        self.stats.delayed_fixes_accepted += 1
        return True, nis, weight
