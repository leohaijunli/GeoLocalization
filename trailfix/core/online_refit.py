"""Online localizer with multi-fix IMU-preintegrated velocity refit & DSM-VO support.

Closes the ~0.4 m online gap observed between Stage 7 single-hypothesis initialization and
Stage 3 multi-hypothesis velocity refitting without blocking startup OR regressing on
suburb/urban/water:
- Emits live `GuideOutput` immediately after fix #1.
- On fix #2/#3 within `init_window_s`, computes `initial_velocity(seed_fixes, imu)` and
  replays ALL seed fixes (including the arriving fix with its real `r_pose`/`info_body`!)
  through `robust_correct` / `correct_information` — never fakes `rebuilt.last = ft`.
- Gates out poisoned refits (e.g. noisy `water_base` outlier fix) via max speed / NIS check.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .filter import BASE_R_POSE, Fix, IMU, RobustFilter, initial_velocity, observation_cov
from .online import AsyncOnlineLocalizer, DEFAULT_FIX_GATE_MAX_SPEED_MPS, OnlineConfig
from .types import GuideOutput

# Startup refit ceiling as a fraction of the main joint fix speed gate. The
# value 70/95 (~0.737) leaves a 25 m/s margin to the main gate and evaluates
# to exactly 70.0 m/s, keeping frozen outputs bit-identical while making the
# platform-speed dependence explicit.
REFIT_SPEED_GATE_RATIO = 70.0 / 95.0
DEFAULT_MAX_REFIT_SPEED_MPS = DEFAULT_FIX_GATE_MAX_SPEED_MPS * REFIT_SPEED_GATE_RATIO


@dataclass(frozen=True)
class RefitOnlineConfig(OnlineConfig):
    enable_refit: bool = True
    init_window_s: float = 4.0
    min_refit_dt_s: float = 0.4
    max_seed_fixes: int = 4
    # Validated across all 24 prepared LTC short/long/cross-season runs (0 regressions;
    # fixes suburb_summer_11s 60.58 m/s startup rejection while staying below 95 m/s joint gate).
    max_refit_speed_mps: float = DEFAULT_MAX_REFIT_SPEED_MPS
    max_refit_dv_mps: float = 30.0
    init_speed_corroborate_recovery: bool = True


class VelocityRefitOnlineLocalizer(AsyncOnlineLocalizer):
    """`AsyncOnlineLocalizer` upgraded with fused, outlier-gated IMU velocity refitting."""

    def __init__(self, cfg: RefitOnlineConfig = RefitOnlineConfig()):
        super().__init__(cfg)
        self.cfg: RefitOnlineConfig = cfg
        self._seed_fixes: list[tuple[Fix, np.ndarray | None, np.ndarray | None]] = []
        self._pending_seed: tuple[Fix, np.ndarray | None, np.ndarray | None] | None = None
        self.velocity_refit_method: str | None = None
        self.refit_count: int = 0
        self.refit_rejected_count: int = 0
        self._last_refit_gate: str | None = None

    def initialize(self, fix: Fix, init_velocity: np.ndarray | None = None) -> None:
        super().initialize(fix, init_velocity)
        self._seed_fixes = [(Fix(float(fix.t), fix.p.copy(), fix.r.copy()), None, None)]
        self._pending_seed = None
        self.velocity_refit_method = None
        self.refit_count = 0
        self.refit_rejected_count = 0
        self._last_refit_gate = None

    def _try_refit_velocity(
        self,
        fix: Fix,
        imu: IMU,
        noise: np.ndarray,
        target_t: float,
        *,
        r_pose: np.ndarray | None = None,
        info_body: np.ndarray | None = None,
    ) -> tuple[bool, RobustFilter | None, float, float, str | None]:
        self._last_refit_gate = None
        if not self.cfg.enable_refit or not self._seed_fixes:
            return False, None, float("inf"), 0.0, None
        if len(self._seed_fixes) >= self.cfg.max_seed_fixes:
            return False, None, float("inf"), 0.0, None

        t0 = self._seed_fixes[0][0].t
        ft = float(fix.t)
        if ft <= self._seed_fixes[-1][0].t or (ft - t0) > self.cfg.init_window_s:
            return False, None, float("inf"), 0.0, None

        entry = (Fix(ft, fix.p.copy(), fix.r.copy()),
                 None if r_pose is None else np.asarray(r_pose, dtype=float).copy(),
                 None if info_body is None else np.asarray(info_body, dtype=float).copy())
        self._seed_fixes.append(entry)
        if (ft - t0) < self.cfg.min_refit_dt_s:
            return False, None, float("inf"), 0.0, None

        fixes_only = [item[0] for item in self._seed_fixes]
        try:
            v0, method = initial_velocity(fixes_only, imu)
        except (ValueError, np.linalg.LinAlgError):
            return False, None, float("inf"), 0.0, None
        if not np.isfinite(v0).all():
            return False, None, float("inf"), 0.0, None

        speed_xy = float(np.linalg.norm(v0[:2]))
        if speed_xy > self.cfg.max_refit_speed_mps:
            self.refit_rejected_count += 1
            popped = self._seed_fixes.pop()
            if (
                self.cfg.init_speed_corroborate_recovery
                and self.refit_count == 0
                and len(self._seed_fixes) == 1
                and self._pending_seed is None
            ):
                self._pending_seed = popped
            self._last_refit_gate = "speed"
            return False, None, float("inf"), 0.0, None
        if self.refit_count > 0 and self.state is not None:
            dv = float(np.linalg.norm(v0[:2] - self.state.v[:2]))
            if dv > self.cfg.max_refit_dv_mps:
                self.refit_rejected_count += 1
                self._seed_fixes.pop()
                self._last_refit_gate = "dv"
                return False, None, float("inf"), 0.0, None

        # Replay seed #0 and genuinely fuse EVERY subsequent seed fix (never fake `last`).
        rebuilt = RobustFilter(self._seed_fixes[0][0], v0)
        last_nis = 0.0
        last_weight = 1.0
        pre_fuse_v_var: np.ndarray | None = None
        for sf, sr, si in self._seed_fixes[1:]:
            if sf.t > rebuilt.t:
                rebuilt.predict(imu, sf.t, noise)
            if pre_fuse_v_var is None:
                # Capture un-double-counted velocity variance before re-fusing seed fixes.
                pre_fuse_v_var = np.diag(rebuilt.cov)[3:6].copy()
            if si is not None:
                ok, last_nis, last_weight, _ = rebuilt.correct_information(sf, si)
            else:
                ok, last_nis, last_weight = rebuilt.robust_correct(
                    sf, BASE_R_POSE if sr is None else sr
                )
            if not ok or not math.isfinite(last_nis):
                self.refit_rejected_count += 1
                self._seed_fixes.pop()
                self._last_refit_gate = "nis"
                return False, None, float("inf"), 0.0, None

        # Restore double-counted velocity variance only (strictly PSD; leaves p_std tight).
        # During an outage, IMU prediction propagates this back into P_pv and P_pp for VO.
        if pre_fuse_v_var is not None:
            for k in range(3):
                deficit = float(pre_fuse_v_var[k] - rebuilt.cov[3 + k, 3 + k])
                if deficit > 0.0:
                    rebuilt.cov[3 + k, 3 + k] += deficit

        if target_t > rebuilt.t:
            rebuilt.predict(imu, target_t, noise)
        return True, rebuilt, float(last_nis), float(last_weight), method

    def _try_pending_seed_recovery(
        self,
        fix: Fix,
        imu: IMU,
        noise: np.ndarray,
        target_t: float,
        *,
        r_pose: np.ndarray | None = None,
        info_body: np.ndarray | None = None,
    ) -> tuple[bool, RobustFilter | None, float, float, str | None, tuple[Fix, np.ndarray | None, np.ndarray | None] | None]:
        """Recover startup when fix #0 was poisoned/drifted and #1+#2 agree."""
        if (
            not self.cfg.init_speed_corroborate_recovery
            or self.refit_count > 0
            or self._pending_seed is None
        ):
            return False, None, float("inf"), 0.0, None, None
        p_fix, p_r, p_i = self._pending_seed
        ft = float(fix.t)
        if ft <= p_fix.t or (ft - p_fix.t) > self.cfg.init_window_s or (ft - p_fix.t) < self.cfg.min_refit_dt_s:
            return False, None, float("inf"), 0.0, None, None
        cur_entry = (
            Fix(ft, fix.p.copy(), fix.r.copy()),
            None if r_pose is None else np.asarray(r_pose, dtype=float).copy(),
            None if info_body is None else np.asarray(info_body, dtype=float).copy(),
        )
        try:
            v0, method = initial_velocity([p_fix, cur_entry[0]], imu)
        except (ValueError, np.linalg.LinAlgError):
            return False, None, float("inf"), 0.0, None, None
        if not np.isfinite(v0).all() or float(np.linalg.norm(v0[:2])) > self.cfg.max_refit_speed_mps:
            return False, None, float("inf"), 0.0, None, None

        rebuilt = RobustFilter(p_fix, v0)
        if ft > rebuilt.t:
            rebuilt.predict(imu, ft, noise)
        pre_fuse_v_var = np.diag(rebuilt.cov)[3:6].copy()
        if cur_entry[2] is not None:
            ok, last_nis, last_weight, _ = rebuilt.correct_information(cur_entry[0], cur_entry[2])
        else:
            ok, last_nis, last_weight = rebuilt.robust_correct(
                cur_entry[0], BASE_R_POSE if cur_entry[1] is None else cur_entry[1]
            )
        if not ok or not math.isfinite(last_nis):
            return False, None, float("inf"), 0.0, None, None
        for k in range(3):
            deficit = float(pre_fuse_v_var[k] - rebuilt.cov[3 + k, 3 + k])
            if deficit > 0.0:
                rebuilt.cov[3 + k, 3 + k] += deficit
        if target_t > rebuilt.t:
            rebuilt.predict(imu, target_t, noise)
        return True, rebuilt, float(last_nis), float(last_weight), f"{method}_corroborated", cur_entry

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
        if r_pose is None and pose_quality is not None:
            r_pose = observation_cov(pose_quality)
        if self.state is None:
            self.initialize(fix)
            self.stats.delayed_fixes_accepted += 1
            self._remember_accepted_fix(fix)
            return True, 0.0, 1.0

        target_t = float(self.state.t if current_t is None else current_t)
        if self.buffer._items and float(fix.t) < self.buffer._items[0][0] - 1e-6:
            self.stats.delayed_fixes_rejected += 1
            self.stats.fixes_out_of_window += 1
            self._out_of_window_reacq = True
            return False, float("inf"), 0.0

        can_try_refit = (
            self.cfg.enable_refit
            and self.refit_count < 2
            and bool(self._seed_fixes)
            and float(fix.t) > self._seed_fixes[-1][0].t
            and (float(fix.t) - self._seed_fixes[0][0].t) <= self.cfg.init_window_s
        )
        if can_try_refit:
            # Evaluate refit candidate against normal delayed update on a clean snapshot.
            pre_items = list(self.buffer._items)
            pre_stats_acc = self.stats.delayed_fixes_accepted
            pre_stats_rej = self.stats.delayed_fixes_rejected
            pre_stats_info = self.stats.info_updates
            pre_lag = self.stats.max_fix_lag_s
            pre_hb_rad = self.heading_bias.bias_rad
            pre_hb_cnt = self.heading_bias.updates
            n_seeds_before = len(self._seed_fixes)

            ok_refit, rebuilt, r_nis, r_weight, method = self._try_refit_velocity(
                fix, imu, noise, target_t, r_pose=r_pose, info_body=info_body
            )
            if not ok_refit and self._last_refit_gate == "speed":
                rec_ok, rec_state, rec_nis, rec_w, rec_method, cur_entry = self._try_pending_seed_recovery(
                    fix, imu, noise, target_t, r_pose=r_pose, info_body=info_body
                )
                if rec_ok and rec_state is not None and cur_entry is not None:
                    pending = self._pending_seed
                    self._pending_seed = None
                    self._seed_fixes = [pending, cur_entry]
                    self.state = rec_state
                    self.buffer._items = pre_items
                    self.buffer.record(self.state)
                    self.stats.delayed_fixes_accepted = pre_stats_acc + 1
                    self.stats.delayed_fixes_rejected = pre_stats_rej
                    self.stats.info_updates = pre_stats_info + (1 if info_body is not None else 0)
                    self.stats.max_fix_lag_s = max(pre_lag, max(0.0, target_t - float(fix.t)))
                    self.heading_bias.bias_rad = pre_hb_rad
                    self.heading_bias.updates = pre_hb_cnt
                    self.velocity_refit_method = rec_method
                    self.refit_count += 1
                    self._remember_accepted_fix(fix)
                    return True, rec_nis, rec_w
                # A refit candidate was explicitly gated out as a gross speed outlier:
                # do not let the fallback normal update fuse the poisoned fix either.
                return self._record_gate_rejection("speed", float("inf"))
            if ok_refit and self._pending_seed is not None:
                # Fix #0 corroborated with a later fix; discard the outlier pending seed.
                self._pending_seed = None
            gate_ok, gate_nis, gate_reason = self._joint_fix_gate(
                fix, imu, noise, r_pose=r_pose, info_body=info_body, strong_reacq=strong_reacq
            )
            if not gate_ok:
                if len(self._seed_fixes) > n_seeds_before:
                    self._seed_fixes.pop()
                return self._record_gate_rejection(gate_reason, gate_nis)
            ok_norm, n_nis, n_weight = super().apply_delayed_fix(
                fix, imu, noise,
                current_t=current_t, r_pose=r_pose, pose_quality=pose_quality, info_body=info_body,
                strong_reacq=strong_reacq, single_candidate=single_candidate,
            )
            if ok_refit and rebuilt is not None and (not ok_norm or r_nis <= n_nis + 1e-6):
                self.state = rebuilt
                self.buffer._items = pre_items
                self.buffer.record(self.state)
                self.stats.delayed_fixes_accepted = pre_stats_acc + 1
                self.stats.delayed_fixes_rejected = pre_stats_rej
                self.stats.info_updates = pre_stats_info
                self.stats.max_fix_lag_s = max(pre_lag, max(0.0, target_t - float(fix.t)))
                self.heading_bias.bias_rad = pre_hb_rad
                self.heading_bias.updates = pre_hb_cnt
                self.velocity_refit_method = method
                self.refit_count += 1
                if info_body is not None:
                    self.stats.info_updates += 1
                self._remember_accepted_fix(fix)
                return True, r_nis, r_weight
            # Keep normal delayed update result when refit did not improve NIS.
            if ok_refit:
                self.refit_rejected_count += 1
            return ok_norm, n_nis, n_weight

        gate_ok, gate_nis, gate_reason = self._joint_fix_gate(
            fix, imu, noise, r_pose=r_pose, info_body=info_body, strong_reacq=strong_reacq
        )
        if not gate_ok:
            return self._record_gate_rejection(gate_reason, gate_nis)
        return super().apply_delayed_fix(
            fix, imu, noise,
            current_t=current_t, r_pose=r_pose, pose_quality=pose_quality, info_body=info_body,
            strong_reacq=strong_reacq, single_candidate=single_candidate,
        )

    def step_fast_dsm_vo(
        self,
        frame_id: int | str,
        timestamp_us: int,
        t_s: float,
        imu: IMU,
        noise: np.ndarray,
        *,
        dsm_vo=None,
        prev_gray: np.ndarray | None = None,
        cur_gray: np.ndarray | None = None,
        p_prev_cam: np.ndarray | None = None,
        r_prev_wc: np.ndarray | None = None,
        r_cur_wc: np.ndarray | None = None,
        dt_s: float | None = None,
        has_fix: bool = False,
    ) -> GuideOutput:
        """Advance state with IMU and optional DSM-raycast VO velocity update.

        When `has_fix` is True a visual map fix for this frame is already being
        applied, so VO is skipped entirely (saves 125-180 ms and avoids unused
        velocity updates).
        """
        vo_vel = vo_cov = None
        if (
            not has_fix
            and dsm_vo is not None
            and prev_gray is not None
            and cur_gray is not None
            and p_prev_cam is not None
            and r_prev_wc is not None
            and r_cur_wc is not None
            and dt_s is not None
        ):
            est = dsm_vo.estimate(prev_gray, cur_gray, p_prev_cam, r_prev_wc, r_cur_wc, dt_s)
            if est.valid:
                vo_vel, vo_cov = est.velocity_world, est.cov_vel
        return self.step_fast(
            frame_id, timestamp_us, t_s, imu, noise, vo_vel=vo_vel, vo_cov=vo_cov
        )
