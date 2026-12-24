"""Lightweight conditional Multi-Hypothesis ESKF (Gaussian Sum Filter).

Runs as a single deterministic ESKF in unambiguous frames (zero overhead).
Only when a frame emits two or more spatially separated valid candidate modes
(e.g. repeating forest tiles or drifted cross-season suburb locks) does it
branch into at most ``max_hypotheses`` hypotheses. Subsequent causal IMU+VO
propagations and visual observations score each live hypothesis with exact
Gaussian / Woodbury-safe information-form log-likelihood, prune weak modes,
and automatically collapse back to a single-mode ESKF once separated.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from .filter import (
    BASE_R_POSE,
    HARD_NIS,
    HUBER_NIS,
    H_POSE,
    Fix,
    Hypothesis,
    IMU,
    RobustFilter,
    log_so3,
    observation_cov,
)


@dataclass(frozen=True)
class MultiHypothesisConfig:
    """Configuration for conditional 2-4 mode cross-frame disambiguation."""

    max_hypotheses: int = 4
    split_separation_m: float = 15.0
    max_split_separation_m: float = 120.0
    prune_log_weight_delta: float = -6.0
    collapse_dom_weight: float = 0.90
    collapse_sep_m: float = 8.0
    max_ambiguous_steps: int = 4
    likelihood_temp: float = 1.0
    min_dof: float = 1.0


@dataclass
class MultiHypothesisStats:
    splits: int = 0
    prunes: int = 0
    collapses: int = 0
    forced_collapses: int = 0
    max_active: int = 1
    info_updates: int = 0
    updates_accepted: int = 0
    updates_rejected: int = 0


def _logsumexp(values: list[float]) -> float:
    m = max(values)
    if not math.isfinite(m):
        return float("-inf")
    return m + math.log(sum(math.exp(v - m) for v in values))


def _gaussian_pose_loglik(
    state: RobustFilter,
    fix: Fix,
    r_pose: np.ndarray | None,
    info_body: np.ndarray | None,
    *,
    temp: float = 1.0,
) -> tuple[bool, float, float]:
    """Compute (valid, nis, log_likelihood) without mutating ``state``.

    Uses exact covariance innovation ``S = P_pp + R`` when ``r_pose`` is used,
    and Woodbury-safe marginal likelihood via ``S = I + L^T Lambda L`` when a
    potentially rank-deficient 6x6 body information matrix is supplied.
    """
    res = np.r_[fix.p - state.p, log_so3(state.r.T @ fix.r)]
    p_pp = 0.5 * (state.pose_cov_6x6 + state.pose_cov_6x6.T)
    inv_t = 1.0 / max(float(temp), 1e-3)

    if info_body is not None:
        info = 0.5 * (np.asarray(info_body, dtype=float) + np.asarray(info_body, dtype=float).T)
        if info.shape != (6, 6) or not np.isfinite(info).all():
            return False, float("inf"), float("-inf")
        try:
            chol = np.linalg.cholesky(p_pp)
            a_core = 0.5 * (chol.T @ info @ chol + (chol.T @ info @ chol).T)
            s = np.eye(6) + a_core
            sign, logdet_s = np.linalg.slogdet(s)
            if sign <= 0 or not math.isfinite(logdet_s):
                return False, float("inf"), float("-inf")
            u = np.linalg.solve(s, chol.T @ info)
            a_mat = 0.5 * (np.linalg.solve(chol.T, u) + np.linalg.solve(chol.T, u).T)
            nis = float(res @ (a_mat @ res))
        except np.linalg.LinAlgError:
            return False, float("inf"), float("-inf")
        if not math.isfinite(nis) or nis < 0.0:
            return False, float("inf"), float("-inf")
        # Exact regularized marginal log-likelihood across distinct candidate
        # information matrices: |P_pp + (Lambda + F)^-1| = |(Lambda + F)^-1| * |I + L^T (Lambda + F) L|.
        # Dropping -0.5 * log|Lambda + F| would penalize sharper modes when comparing two candidates.
        floor = np.diag([100.0 ** -2] * 3 + [math.radians(30.0) ** -2] * 3)
        sign_l, logdet_l = np.linalg.slogdet(info + floor)
        logdet_eff = (logdet_s - logdet_l) if (sign_l > 0 and math.isfinite(logdet_l)) else logdet_s
        return True, nis, -0.5 * (logdet_eff + inv_t * nis)

    r_mat = BASE_R_POSE if r_pose is None else np.asarray(r_pose, dtype=float)
    s = 0.5 * ((p_pp + r_mat) + (p_pp + r_mat).T)
    try:
        sign, logdet = np.linalg.slogdet(s)
        if sign <= 0 or not math.isfinite(logdet):
            return False, float("inf"), float("-inf")
        nis = float(res @ np.linalg.solve(s, res))
    except np.linalg.LinAlgError:
        return False, float("inf"), float("-inf")
    if not math.isfinite(nis) or nis < 0.0:
        return False, float("inf"), float("-inf")
    return True, nis, -0.5 * (logdet + inv_t * nis)


def _cluster_modes(
    candidates: list[tuple[Fix, np.ndarray, np.ndarray | None, float]],
    radius_m: float,
) -> list[tuple[Fix, np.ndarray, np.ndarray | None, float]]:
    """Keep the strongest representative of each horizontally separated mode."""
    ordered = sorted(candidates, key=lambda c: c[3], reverse=True)
    modes: list[tuple[Fix, np.ndarray, np.ndarray | None, float]] = []
    for item in ordered:
        p = item[0].p
        if any(math.hypot(float(p[0] - m[0].p[0]), float(p[1] - m[0].p[1])) < radius_m for m in modes):
            continue
        modes.append(item)
    return modes


class MultiHypothesisESKF:
    """Conditional multi-hypothesis ESKF manager with automatic collapse."""

    def __init__(self, cfg: MultiHypothesisConfig = MultiHypothesisConfig()):
        self.cfg = cfg
        self.hypotheses: list[Hypothesis] = []
        self.ambiguous_steps: int = 0
        self.stats = MultiHypothesisStats()

    @property
    def num_hypotheses(self) -> int:
        return len(self.hypotheses)

    @property
    def is_multimodal(self) -> bool:
        return len(self.hypotheses) > 1

    def count_modes(
        self,
        fixes: list[Fix],
        qualities: list[dict | None] | None = None,
    ) -> int:
        """Count horizontally separated candidate modes without mutating state."""
        if len(fixes) <= 1:
            return len(fixes)
        if qualities is None:
            qualities = [None] * len(fixes)
        items: list[tuple[Fix, np.ndarray, np.ndarray | None, float]] = []
        for fix, q in zip(fixes, qualities):
            p = np.asarray(fix.p, dtype=float).reshape(3)
            r = np.asarray(fix.r, dtype=float).reshape(3, 3)
            if not (np.isfinite(p).all() and np.isfinite(r).all()):
                continue
            r_pose = observation_cov(q) if q is not None else BASE_R_POSE.copy()
            if not np.isfinite(r_pose).all():
                continue
            pos_var = max(float(np.trace(r_pose[:3, :3]) / 3.0), 1e-6)
            items.append((Fix(float(fix.t), p, r), r_pose, None, 1.0 / pos_var))
        if not items:
            return 0
        modes = _cluster_modes(items, float(self.cfg.split_separation_m))
        modes = [
            m for m in modes
            if math.hypot(
                float(m[0].p[0] - modes[0][0].p[0]),
                float(m[0].p[1] - modes[0][0].p[1]),
            ) <= float(self.cfg.max_split_separation_m)
        ]
        return len(modes)

    @property
    def active_hypothesis(self) -> Hypothesis | None:
        if not self.hypotheses:
            return None
        return max(self.hypotheses, key=lambda h: h.log_weight)

    @property
    def active_state(self) -> RobustFilter | None:
        h = self.active_hypothesis
        return None if h is None else h.state

    def initialize(self, fix: Fix, velocity: np.ndarray | None = None) -> None:
        v0 = np.zeros(3, dtype=float) if velocity is None else np.asarray(velocity, dtype=float).copy()
        self.hypotheses = [Hypothesis(state=RobustFilter(fix, v0), log_weight=0.0)]
        self.ambiguous_steps = 0
        self.stats.max_active = max(self.stats.max_active, 1)

    def normalize_weights(self) -> list[float]:
        if not self.hypotheses:
            return []
        lws = [h.log_weight for h in self.hypotheses]
        lse = _logsumexp(lws)
        if not math.isfinite(lse):
            w = 1.0 / len(self.hypotheses)
            for h in self.hypotheses:
                h.log_weight = math.log(w)
            return [w] * len(self.hypotheses)
        weights = [math.exp(lw - lse) for lw in lws]
        for h, lw in zip(self.hypotheses, lws):
            h.log_weight = lw - lse
        return weights

    def seed_from_state(self, state: RobustFilter) -> None:
        self.hypotheses = [Hypothesis(state=state.clone(), log_weight=0.0)]
        self.ambiguous_steps = 0

    def predict_all(
        self,
        imu: IMU,
        stop_t: float,
        noise: np.ndarray,
        *,
        vo_vel: np.ndarray | None = None,
        vo_cov: np.ndarray | None = None,
    ) -> None:
        """Advance every active hypothesis with causal IMU (and optional VO)."""
        for h in self.hypotheses:
            if float(stop_t) > h.state.t:
                h.state.predict(imu, float(stop_t), noise)
            if vo_vel is not None and vo_cov is not None:
                h.state.correct_velocity(vo_vel, vo_cov, float(stop_t))

    def _prune_and_collapse(self) -> None:
        if not self.hypotheses:
            return
        self.normalize_weights()
        if len(self.hypotheses) == 1:
            self.ambiguous_steps = 0
            return

        # 1) Prune negligible posterior modes.
        best_lw = max(h.log_weight for h in self.hypotheses)
        before = len(self.hypotheses)
        kept = [
            h for h in self.hypotheses
            if (h.log_weight - best_lw) >= float(self.cfg.prune_log_weight_delta)
        ]
        if not kept:
            kept = [max(self.hypotheses, key=lambda h: h.log_weight)]
        kept.sort(key=lambda h: h.log_weight, reverse=True)
        kept = kept[: max(1, int(self.cfg.max_hypotheses))]
        if len(kept) < before:
            self.stats.prunes += before - len(kept)
        self.hypotheses = kept
        weights = self.normalize_weights()

        if len(self.hypotheses) == 1:
            self.ambiguous_steps = 0
            self.stats.collapses += 1
            return

        # 2) Check dominance, spatial convergence, or ambiguous-step budget.
        best = self.hypotheses[0]
        dom_w = weights[0]
        max_sep = max(
            math.hypot(
                float(h.state.p[0] - best.state.p[0]),
                float(h.state.p[1] - best.state.p[1]),
            )
            for h in self.hypotheses[1:]
        )
        if dom_w >= float(self.cfg.collapse_dom_weight) or max_sep <= float(self.cfg.collapse_sep_m):
            best.log_weight = 0.0
            self.hypotheses = [best]
            self.ambiguous_steps = 0
            self.stats.collapses += 1
        elif self.ambiguous_steps >= int(self.cfg.max_ambiguous_steps):
            best.log_weight = 0.0
            self.hypotheses = [best]
            self.ambiguous_steps = 0
            self.stats.collapses += 1
            self.stats.forced_collapses += 1

    def observe_candidates(
        self,
        fixes: list[Fix],
        qualities: list[dict | None] | None,
        *,
        info_bodies: list[np.ndarray | None] | None = None,
        huber_nis: float = HUBER_NIS,
        hard_nis: float = HARD_NIS,
    ) -> tuple[bool, float, int]:
        """Update hypotheses with one frame's candidate fixes.

        Returns ``(accepted, best_nis, num_active_hypotheses)``.
        """
        if not fixes:
            return False, float("inf"), len(self.hypotheses)
        if qualities is None:
            qualities = [None] * len(fixes)
        if info_bodies is None:
            info_bodies = [None] * len(fixes)

        sanitized: list[tuple[Fix, np.ndarray, np.ndarray | None, float]] = []
        for fix, q, info_b in zip(fixes, qualities, info_bodies):
            p = np.asarray(fix.p, dtype=float).reshape(3)
            r = np.asarray(fix.r, dtype=float).reshape(3, 3)
            if not (np.isfinite(p).all() and np.isfinite(r).all()):
                continue
            r_pose = observation_cov(q) if q is not None else BASE_R_POSE.copy()
            if not np.isfinite(r_pose).all():
                continue
            info_valid = None
            if info_b is not None:
                arr = np.asarray(info_b, dtype=float)
                if arr.shape == (6, 6) and np.isfinite(arr).all():
                    info_valid = 0.5 * (arr + arr.T)
            pos_var = max(float(np.trace(r_pose[:3, :3]) / 3.0), 1e-6)
            sanitized.append((Fix(float(fix.t), p, r), r_pose, info_valid, 1.0 / pos_var))

        if not sanitized:
            self.stats.updates_rejected += 1
            return False, float("inf"), len(self.hypotheses)

        modes = _cluster_modes(sanitized, float(self.cfg.split_separation_m))
        modes = [
            m for m in modes
            if math.hypot(
                float(m[0].p[0] - modes[0][0].p[0]),
                float(m[0].p[1] - modes[0][0].p[1]),
            ) <= float(self.cfg.max_split_separation_m)
        ][: max(1, int(self.cfg.max_hypotheses))]

        if not self.hypotheses:
            best = modes[0]
            self.initialize(best[0])
            self.stats.updates_accepted += 1
            return True, 0.0, 1

        children: list[Hypothesis] = []
        used_info = False
        best_nis = float("inf")

        for parent in self.hypotheses:
            # Evaluate each candidate mode against this parent hypothesis.
            mode_accepted = False
            for fix, r_pose, info_b, inv_var in modes:
                ok_ll, nis, loglik = _gaussian_pose_loglik(
                    parent.state, fix, r_pose, info_b, temp=self.cfg.likelihood_temp
                )
                if not ok_ll or nis > hard_nis:
                    continue
                child_state = parent.state.clone()
                if info_b is not None:
                    ok, upd_nis, upd_w, _ = child_state.correct_information(
                        fix, info_b, huber_nis=huber_nis, hard_nis=hard_nis,
                        min_dof=self.cfg.min_dof,
                    )
                    if ok:
                        used_info = True
                else:
                    ok, upd_nis, upd_w = child_state.robust_correct(
                        fix, r_pose, huber_nis=huber_nis, hard_nis=hard_nis
                    )
                if not ok:
                    continue
                mode_accepted = True
                best_nis = min(best_nis, upd_nis)
                prior_bonus = 0.25 * math.log(max(inv_var, 1e-6))
                children.append(Hypothesis(
                    state=child_state,
                    log_weight=parent.log_weight + loglik + prior_bonus,
                    history=list(parent.history) + [fix.t],
                    velocity_init=parent.velocity_init,
                    velocity_refit=parent.velocity_refit,
                    nis=upd_nis,
                    weight=upd_w,
                ))
            if not mode_accepted and len(self.hypotheses) > 1:
                # Allow a hypothesis to coast past one missed/incompatible fix
                # with a hard-NIS penalty rather than prematurely killing truth.
                children.append(Hypothesis(
                    state=parent.state.clone(),
                    log_weight=parent.log_weight - 0.5 * min(hard_nis, 25.0),
                    history=list(parent.history),
                    velocity_init=parent.velocity_init,
                    velocity_refit=parent.velocity_refit,
                    nis=None,
                    weight=0.0,
                ))

        if not children:
            self.stats.updates_rejected += 1
            return False, float("inf"), len(self.hypotheses)

        prev_n = len(self.hypotheses)
        children.sort(key=lambda h: h.log_weight, reverse=True)
        self.hypotheses = children[: max(1, int(self.cfg.max_hypotheses))]
        just_split = prev_n == 1 and len(self.hypotheses) > 1
        if just_split:
            # Stage13.1 fix: keep newly split hypotheses alive for at least one
            # subsequent IMU-propagated observation before pruning/collapsing.
            self.normalize_weights()
            self.ambiguous_steps = 1
            self.stats.splits += 1
        else:
            if len(self.hypotheses) > 1:
                self.ambiguous_steps += 1
            self._prune_and_collapse()
        self.stats.max_active = max(self.stats.max_active, len(self.hypotheses))
        self.stats.updates_accepted += 1
        if used_info:
            self.stats.info_updates += 1
        return True, best_nis, len(self.hypotheses)
