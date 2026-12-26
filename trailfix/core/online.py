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
    ACCEPTANCE_COV_SCALES, BASE_R_POSE, H_POSE, REACQ_AGE_S, DelayedStateBuffer, Fix,
    HeadingBiasEstimator, IMU, RobustFilter, exp, log_so3, observation_cov,
    to_guide_output, transform_camera_info_to_body,
)
from .types import GuideOutput

SearchMode = Literal["local_prior", "global_full"]
# Main joint visual-fix speed gate; derived gates express themselves relative
# to this scale (e.g. RefitOnlineConfig.max_refit_speed_mps).
DEFAULT_FIX_GATE_MAX_SPEED_MPS = 95.0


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
    fix_gate_max_speed_mps: float = DEFAULT_FIX_GATE_MAX_SPEED_MPS
    fix_gate_max_heading_deg: float = 25.0
    fix_gate_reacq_max_heading_deg: float = 60.0
    fix_gate_hard_nis: float = 100.0
    fix_gate_min_dt_s: float = 0.2
    # Multi-candidate visual-fix fusion (Stage12 Phase 1).
    multi_fix_max_candidates: int = 4
    multi_fix_ambiguity_m: float = 25.0
    multi_fix_min_position_weight: float = 1e-6
    multi_fix_cov_floor: float = 1e-4
    # Candidates within this horizontal radius are one spatial mode; only the
    # dominant mode is fused and secondary modes only inflate the covariance.
    multi_fix_cluster_m: float = 15.0
    # A secondary mode farther than this makes the frame unreliable: reject.
    multi_fix_multimodal_reject_m: float = 75.0
    # Gaussian kernel width (m) around the strongest candidate: intra-mode
    # neighbours farther than a few metres are tile-quantisation noise, so
    # their weight decays as exp(-d^2 / (2 h^2)).  0 disables the kernel
    # (default: equal inverse-variance weights inside the dominant mode).
    multi_fix_kernel_m: float = 0.0
    # Scales (0 = off, 1 = full) for the two covariance inflation terms:
    # candidate scatter around the fused mean, and secondary-mode selection
    # uncertainty w_dom * w_sec * d^2.  Candidate solutions sharing one map
    # region are correlated and the fused estimate is a weighted average
    # rather than a random mixture component, so full mixture scatter
    # double-counts uncertainty and full mode inflation starves the ESKF at
    # speed (forest02 ablation).  Both default to 0; the knobs remain for
    # calibration, while extreme multimodal frames are still rejected.
    multi_fix_scatter_scale: float = 0.0
    multi_fix_mode_inflation: float = 0.0
    # Stage13: fuse anisotropic 6x6 PnP Fisher information matrices (Woodbury-
    # Cholesky partial update) instead of scalar-scaled isotropic covariance.
    # Defaults to False so frozen Stage11/12 baselines remain bit-exact.
    use_info_matrix: bool = False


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
    multi_fix_updates: int = 0
    multi_fix_ambiguous: int = 0
    multi_fix_rejected: int = 0
    multi_fix_candidates_used: int = 0
    info_updates: int = 0
    max_fix_lag_s: float = 0.0


def body_info_from_quality(
    quality: dict | None,
    r_world_body: np.ndarray,
    t_bc: np.ndarray,
) -> np.ndarray | None:
    """Convert camera-frame ``info_6x6`` in pose quality dict to body frame.

    Applies the congruent extrinsic transform and scales relaxed-acceptance
    modes down by ``1 / mode_scale**2`` so soft fixes stay conservative in
    information form as well as covariance form.
    """
    if not isinstance(quality, dict) or quality.get("info_6x6") is None:
        return None
    try:
        info_cam = np.asarray(quality["info_6x6"], dtype=float)
    except (TypeError, ValueError):
        return None
    if info_cam.shape != (6, 6) or not np.isfinite(info_cam).all():
        return None
    acceptance = str(quality.get("acceptance_mode") or "strict")
    mode_scale = ACCEPTANCE_COV_SCALES.get(acceptance, ACCEPTANCE_COV_SCALES["strict"])
    info_body = transform_camera_info_to_body(info_cam, r_world_body, t_bc)
    if mode_scale > 0.0 and mode_scale != 1.0:
        info_body = info_body / (mode_scale ** 2)
    info_body = 0.5 * (info_body + info_body.T)
    return info_body if np.isfinite(info_body).all() else None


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
                    if info_body is not None:
                        self.stats.info_updates += 1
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
        if info_body is not None:
            self.stats.info_updates += 1
        return True, nis, weight

    def apply_multi_fix(
        self,
        fixes: list[Fix],
        qualities: list[dict | None] | None,
        imu: IMU,
        noise: np.ndarray,
        *,
        current_t: float | None = None,
        strong_reacq: bool = False,
        single_candidate: bool = True,
        info_bodies: list[np.ndarray | None] | None = None,
    ) -> tuple[bool, float, float]:
        """Fuse several visual-fix hypotheses from one frame by moment matching.

        Algorithm
        ---------
        1. Sanitise every candidate pose and its quality-scaled measurement
           covariance ``R_i``.  Candidates with non-finite state/covariance are
           dropped; an empty result is a rejection, not an exception.
        2. Run the same speed/heading/NIS gate on every candidate.  Only
           candidates that pass are eligible for fusion.  If none pass, the
           frame is rejected exactly like the single-fix path.
        3. Rank surviving candidates by inverse position variance
           (``1 / mean(diag(R_i[:3, :3]))``) and keep at most
           ``multi_fix_max_candidates`` of them.
        4. Cluster the kept candidates by horizontal proximity
           (``multi_fix_cluster_m``).  Adjacent map-tile solutions of the same
           physical location form one mode; only the dominant mode (the cluster
           containing the best candidate) is fused.  This prevents a scattered
           cloud of secondary tile solutions from dragging the fused mean.
        5. Moment-match the dominant-mode Gaussian hypotheses, with equal
           inverse-variance weights by default (an optional Gaussian kernel
           ``multi_fix_kernel_m`` can decay weights by distance around the
           strongest candidate):
           - position mean is the weighted average within the mode;
           - rotation mean is computed in the tangent space of the highest
             weighted reference candidate (``r_ref @ exp(sum w_i log(r_ref^T r_i))``);
           - the fused measurement covariance is the weighted average of the
             individual covariances.  For a deterministic weighted average of
             mutually consistent candidates this is already conservative
             relative to ``sum w_i^2 R_i``; an optional scatter term
             (``multi_fix_scatter_scale``, default 0) can add the weighted
             candidate scatter.
        6. If a secondary mode exists, its separation ``d`` is checked:
           - ``d > multi_fix_multimodal_reject_m`` rejects the frame outright;
           - otherwise the frame is counted as ambiguous, and an optional
             isotropic mode-selection inflation
             (``multi_fix_mode_inflation * w_dom * w_sec * d^2``, default 0)
             can be added to the position covariance.  The fused mean itself
             is never pulled toward the secondary mode and defaults to the
             dominant mode's weighted average covariance, because full
             mixture inflation left the ESKF without usable corrections at
             speed in the forest02 ablation.
        7. Intra-mode horizontal spread beyond ``multi_fix_ambiguity_m`` is
           also counted as ambiguous (beyond ``3x`` it is rejected).  The fused
           fix and ``R_mix`` are then delegated to ``self.apply_delayed_fix``
           with explicit ``r_pose`` so subclasses (velocity refit), the joint
           fix gate, heading-bias handling and delayed-state buffering behave
           exactly like a single-fix update.

        Returns ``(accepted, nis, weight)``.
        """
        if not fixes:
            return False, float("inf"), 0.0
        if qualities is None:
            qualities = [None] * len(fixes)
        if len(qualities) < len(fixes):
            qualities = list(qualities) + [None] * (len(fixes) - len(qualities))

        if info_bodies is None:
            info_bodies = [None] * len(fixes)
        elif len(info_bodies) < len(fixes):
            info_bodies = list(info_bodies) + [None] * (len(fixes) - len(info_bodies))

        t_ref = float(fixes[0].t)
        candidates: list[tuple[Fix, np.ndarray, float, np.ndarray | None]] = []
        for fix, quality, info_b in zip(fixes, qualities, info_bodies):
            if abs(float(fix.t) - t_ref) > 1e-3:
                raise ValueError("multi-candidate fixes must share one timestamp")
            p = np.asarray(fix.p, dtype=float).reshape(3)
            r = np.asarray(fix.r, dtype=float).reshape(3, 3)
            if not (np.isfinite(p).all() and np.isfinite(r).all()):
                continue
            try:
                r_pose = observation_cov(quality) if quality is not None else BASE_R_POSE.copy()
            except (AttributeError, TypeError, ValueError):
                continue
            if not np.isfinite(r_pose).all():
                continue
            valid_info = None
            if self.cfg.use_info_matrix and info_b is not None:
                arr = np.asarray(info_b, dtype=float)
                if arr.shape == (6, 6) and np.isfinite(arr).all():
                    valid_info = 0.5 * (arr + arr.T)
            pos_var = float(np.trace(r_pose[:3, :3]) / 3.0)
            if not np.isfinite(pos_var) or pos_var <= 0.0:
                continue
            weight = 1.0 / max(pos_var, float(self.cfg.multi_fix_min_position_weight))
            candidates.append((Fix(float(fix.t), p, r), r_pose, weight, valid_info))

        if not candidates:
            self.stats.multi_fix_rejected += 1
            return False, float("inf"), 0.0

        if self.state is None:
            # Stage13 fix: initialize with the highest-weight candidate rather
            # than arbitrary input list order.
            best0 = max(candidates, key=lambda item: item[2])
            return self.apply_delayed_fix(
                best0[0], imu, noise, current_t=current_t, r_pose=best0[1],
                info_body=best0[3], strong_reacq=strong_reacq,
                single_candidate=single_candidate,
            )

        target_t = float(self.state.t if current_t is None else current_t)
        lag_s = max(0.0, target_t - t_ref)
        self.stats.max_fix_lag_s = max(self.stats.max_fix_lag_s, lag_s)

        if self.buffer._items and t_ref < self.buffer._items[0][0] - 1e-6:
            self.stats.delayed_fixes_rejected += 1
            self.stats.fixes_out_of_window += 1
            self._out_of_window_reacq = True
            return False, float("inf"), 0.0

        if strong_reacq:
            # Reacquisition uses the inflated-snapshot path; keep it single-fix.
            best = max(candidates, key=lambda item: item[2])
            return self.apply_delayed_fix(
                best[0], imu, noise, current_t=current_t, r_pose=best[1],
                info_body=best[3], strong_reacq=True,
                single_candidate=single_candidate,
            )

        kept: list[tuple[Fix, np.ndarray, float, np.ndarray | None]] = []
        for fix, r_pose, weight, info_b in candidates:
            gate_ok, gate_nis, _gate_reason = self._joint_fix_gate(
                fix, imu, noise, r_pose=r_pose, info_body=info_b, strong_reacq=False
            )
            if gate_ok:
                kept.append((fix, r_pose, weight, info_b))
        if not kept:
            self.stats.delayed_fixes_rejected += 1
            self.stats.fixes_gate_rejected += 1
            self.stats.multi_fix_rejected += 1
            return False, float("inf"), 0.0

        kept.sort(key=lambda item: item[2], reverse=True)
        kept = kept[: max(1, int(self.cfg.multi_fix_max_candidates))]

        # Greedy horizontal clustering around the strongest candidate: the
        # first member of each cluster is its seed, so the dominant cluster
        # always contains kept[0].  Distances use the horizontal components
        # only; height differences carry no mode-separation information here.
        cluster_radius = float(self.cfg.multi_fix_cluster_m)
        clusters: list[list[int]] = []
        for i, (fix, _r, _w, _info) in enumerate(kept):
            for members in clusters:
                seed = kept[members[0]][0].p
                if math.hypot(float(fix.p[0]) - float(seed[0]),
                              float(fix.p[1]) - float(seed[1])) <= cluster_radius:
                    members.append(i)
                    break
            else:
                clusters.append([i])
        dominant = clusters[0]
        dominant_set = set(dominant)

        all_weights = np.array([item[2] for item in kept], dtype=float)
        total_w = float(np.sum(all_weights))
        if not np.isfinite(total_w) or total_w <= 0.0:
            self.stats.multi_fix_rejected += 1
            return False, float("inf"), 0.0
        w_dom = float(np.sum(all_weights[dominant])) / total_w
        w_sec = 1.0 - w_dom

        # Separation between the dominant mode and the nearest secondary mode.
        secondary_m = 0.0
        if w_sec > 0.0:
            secondary_m = min(
                math.hypot(float(kept[i][0].p[0]) - float(kept[j][0].p[0]),
                           float(kept[i][0].p[1]) - float(kept[j][0].p[1]))
                for i in range(len(kept)) if i not in dominant_set
                for j in dominant
            )
            if secondary_m > float(self.cfg.multi_fix_multimodal_reject_m):
                self.stats.delayed_fixes_rejected += 1
                self.stats.multi_fix_ambiguous += 1
                self.stats.multi_fix_rejected += 1
                return False, float("inf"), 0.0

        fused = [kept[i] for i in dominant]
        weights = np.array([item[2] for item in fused], dtype=float)
        # Mode-seeking kernel: down-weight intra-mode neighbours by their
        # horizontal distance to the strongest candidate.  Overlapping map
        # tiles reproduce the same physical location with metre-level PnP
        # scatter, so a neighbour 10+ m away contributes mostly tile
        # quantisation noise rather than independent information.
        kernel_m = float(self.cfg.multi_fix_kernel_m)
        if kernel_m > 0.0 and len(fused) > 1:
            seed_p = np.asarray(fused[0][0].p, dtype=float)[:2]
            dists = np.array([
                math.hypot(float(item[0].p[0]) - float(seed_p[0]),
                           float(item[0].p[1]) - float(seed_p[1]))
                for item in fused
            ], dtype=float)
            weights = weights * np.exp(-(dists ** 2) / (2.0 * kernel_m ** 2))
        weights = weights / float(np.sum(weights))
        if not np.isfinite(weights).all() or float(np.sum(weights)) <= 0.0:
            self.stats.multi_fix_rejected += 1
            return False, float("inf"), 0.0

        ref_fix = fused[0][0]
        positions = np.array([item[0].p[:3] for item in fused], dtype=float)
        rotations = [np.asarray(item[0].r, dtype=float).reshape(3, 3) for item in fused]
        p_bar = np.sum(weights[:, None] * positions, axis=0)
        deltas = np.array([log_so3(ref_fix.r.T @ r) for r in rotations], dtype=float)
        if not (np.isfinite(p_bar).all() and np.isfinite(deltas).all()):
            self.stats.multi_fix_rejected += 1
            return False, float("inf"), 0.0
        d_bar = np.sum(weights[:, None] * deltas, axis=0)
        r_bar = ref_fix.r @ exp(d_bar)

        dp = positions - p_bar[None, :]
        dd = deltas - d_bar[None, :]
        scatter_scale = float(self.cfg.multi_fix_scatter_scale)
        cov_pos_scatter = scatter_scale * np.einsum("i,ij,ik->jk", weights, dp, dp)
        cov_rot_scatter = scatter_scale * np.einsum("i,ij,ik->jk", weights, dd, dd)
        cov_pos = np.sum(
            weights[:, None, None] * np.array([item[1][:3, :3] for item in fused], dtype=float), axis=0
        ) + cov_pos_scatter
        cov_rot = np.sum(
            weights[:, None, None] * np.array([item[1][3:, 3:] for item in fused], dtype=float), axis=0
        ) + cov_rot_scatter
        r_mix = np.zeros((6, 6), dtype=float)
        r_mix[:3, :3] = cov_pos
        r_mix[3:, 3:] = cov_rot
        # Mode-selection uncertainty: an isotropic upper bound of the variance
        # of a two-mode mixture, w_dom * w_sec * d^2, added to the position
        # block only.  The fused mean stays inside the dominant mode.
        if w_sec > 0.0 and secondary_m > 0.0:
            inflate = (float(self.cfg.multi_fix_mode_inflation)
                       * w_dom * w_sec * secondary_m ** 2)
            r_mix[0, 0] += inflate
            r_mix[1, 1] += inflate
            r_mix[2, 2] += inflate
        r_mix = 0.5 * (r_mix + r_mix.T)
        floor = float(self.cfg.multi_fix_cov_floor)
        try:
            eigvals, eigvecs = np.linalg.eigh(r_mix)
            eigvals = np.maximum(eigvals, floor)
            r_mix = eigvecs @ np.diag(eigvals) @ eigvecs.T
        except np.linalg.LinAlgError:
            r_mix = r_mix + np.eye(6, dtype=float) * floor
        if not np.isfinite(r_mix).all():
            self.stats.multi_fix_rejected += 1
            return False, float("inf"), 0.0

        ambiguous = w_sec > 0.0
        spread = math.sqrt(max(float(r_mix[0, 0] + r_mix[1, 1]) / 2.0, 0.0))
        ambiguity_m = float(self.cfg.multi_fix_ambiguity_m)
        if spread > 3.0 * ambiguity_m:
            self.stats.delayed_fixes_rejected += 1
            self.stats.multi_fix_ambiguous += 1
            self.stats.multi_fix_rejected += 1
            return False, float("inf"), 0.0
        if spread > ambiguity_m:
            ambiguous = True
        if ambiguous:
            self.stats.multi_fix_ambiguous += 1

        # Weighted average (not sum) of dominant-mode body information matrices
        # avoids double-counting correlated overlapping-tile matches.
        info_mix = None
        if self.cfg.use_info_matrix and all(item[3] is not None for item in fused):
            info_mix = np.sum(
                weights[:, None, None] * np.array([item[3] for item in fused], dtype=float),
                axis=0,
            )
            info_mix = 0.5 * (info_mix + info_mix.T)
            if not np.isfinite(info_mix).all():
                info_mix = None

        mix_fix = Fix(t_ref, p_bar, r_bar)
        ok, nis, weight = self.apply_delayed_fix(
            mix_fix, imu, noise, current_t=current_t, r_pose=r_mix,
            info_body=info_mix, strong_reacq=False, single_candidate=single_candidate,
        )
        if not ok:
            self.stats.multi_fix_rejected += 1
            return False, nis, 0.0
        self.stats.multi_fix_updates += 1
        self.stats.multi_fix_candidates_used += len(dominant)
        return True, nis, weight
