"""DSM-raycast visual odometry (eliminates flat-ground AGL scale bias over canopy/hills).

Replaces the single nadir-depth assumption of planar KLT/VO with vectorized ray-marching
against the existing `Surface` (DSM) loaded by `MapStore`:
1) Track KLT points with forward-backward consistency.
2) Ray-cast previous frame pixels onto the exact DSM surface -> 3D world points `X_i`.
3) Given IMU-predicted current rotation `R_cur`, solve exact 3D camera translation `p_cur`
   via 2-ray RANSAC + Huber-weighted orthogonal ray projection:
       `(I - d_i d_i^T) p_cur = (I - d_i d_i^T) X_i`.
4) Emit world velocity `(p_cur - p_prev) / dt` with canopy-safe covariance floors so
   returning global visual fixes are never locked out.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np

from .scene_gate import low_texture_fraction
from .types import Surface


@dataclass(frozen=True)
class DsmVoEstimate:
    valid: bool
    velocity_world: np.ndarray | None
    delta_pos_world: np.ndarray | None
    cov_vel: np.ndarray | None
    cov_delta_pos: np.ndarray | None
    inliers: int
    total_tracked: int
    median_ray_err_m: float
    median_depth_m: float
    fb_median_px: float
    dt_s: float
    reason: str = "ok"


def pixels_to_world_rays(
    pts_xy: np.ndarray,
    r_wc: np.ndarray,
    k_mat: np.ndarray,
    dist: np.ndarray | None = None,
) -> np.ndarray:
    """Convert distorted image pixels `(N, 2)` into unit world ray vectors `(N, 3)`."""
    pts = np.asarray(pts_xy, dtype=np.float64).reshape(-1, 1, 2)
    if len(pts) == 0:
        return np.empty((0, 3), dtype=np.float64)
    k = np.asarray(k_mat, dtype=np.float64)
    d = np.zeros(5, dtype=np.float64) if dist is None else np.asarray(dist, dtype=np.float64)
    undist = cv2.undistortPoints(pts, k, d).reshape(-1, 2)
    rays_cam = np.column_stack((undist, np.ones(len(undist), dtype=np.float64)))
    rays_cam /= np.maximum(np.linalg.norm(rays_cam, axis=1, keepdims=True), 1e-12)
    rays_w = rays_cam @ np.asarray(r_wc, dtype=np.float64).T
    return rays_w / np.maximum(np.linalg.norm(rays_w, axis=1, keepdims=True), 1e-12)


def raycast_dsm_batch(
    p_cam: np.ndarray,
    rays_world: np.ndarray,
    surface: Surface,
    *,
    s_min: float = 20.0,
    s_max: float = 900.0,
    steps: int = 48,
    refine_iters: int = 6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized ray-marching + bisection against a DSM `Surface`.

    Returns `(points_xyz, depths_s, hit_mask)` with shape `((N,3), (N,), (N,))`.
    Only downward rays (`d_z < -0.15`) intersecting valid DSM cells are accepted.
    """
    p = np.asarray(p_cam, dtype=np.float64).reshape(3)
    d = np.asarray(rays_world, dtype=np.float64).reshape(-1, 3)
    n = len(d)
    pts_out = np.zeros((n, 3), dtype=np.float64)
    s_out = np.zeros(n, dtype=np.float64)
    hit = np.zeros(n, dtype=bool)
    if n == 0:
        return pts_out, s_out, hit

    downward = d[:, 2] < -0.15
    cand_idx = np.flatnonzero(downward)
    if len(cand_idx) == 0:
        return pts_out, s_out, hit

    dc = d[cand_idx]
    m = len(dc)
    s_grid = np.linspace(float(s_min), float(s_max), int(steps), dtype=np.float64)
    # Sample (m * steps, 2) world XY coordinates in one vectorized call.
    xy = (p[None, None, :2] + s_grid[None, :, None] * dc[:, None, :2]).reshape(-1, 2)
    z_ray = (p[2] + s_grid[None, :] * dc[:, None, 2]).reshape(m, len(s_grid))
    z_dsm_flat, valid_flat = surface.heights(xy)

    # `surface.heights` returns values packed for `valid_flat == True`; scatter back.
    z_dsm = np.full(m * len(s_grid), np.nan, dtype=np.float64)
    z_dsm[valid_flat] = z_dsm_flat
    z_dsm = z_dsm.reshape(m, len(s_grid))
    valid = valid_flat.reshape(m, len(s_grid))

    diff = z_ray - z_dsm
    # Find first transition from strictly above terrain (diff > 0) to at/below (diff <= 0).
    above = valid & (diff > 0.0)
    below = valid & (diff <= 0.0)
    crossed = above[:, :-1] & below[:, 1:]
    has_hit = np.any(crossed, axis=1)
    hit_rays = np.flatnonzero(has_hit)
    if len(hit_rays) == 0:
        return pts_out, s_out, hit

    first_step = np.argmax(crossed[hit_rays], axis=1)
    lo = s_grid[first_step].copy()
    hi = s_grid[first_step + 1].copy()
    dh = dc[hit_rays]

    for _ in range(int(refine_iters)):
        mid = 0.5 * (lo + hi)
        xy_m = p[None, :2] + mid[:, None] * dh[:, :2]
        z_m = p[2] + mid * dh[:, 2]
        zd_vals, ok = surface.heights(xy_m)
        ok_idx = np.flatnonzero(ok)
        if len(ok_idx) == 0:
            break
        go_hi = z_m[ok_idx] > zd_vals
        lo[ok_idx[go_hi]] = mid[ok_idx[go_hi]]
        hi[ok_idx[~go_hi]] = mid[ok_idx[~go_hi]]

    s_final = 0.5 * (lo + hi)
    p_final = p[None, :] + s_final[:, None] * dh
    global_idx = cand_idx[hit_rays]
    pts_out[global_idx] = p_final
    s_out[global_idx] = s_final
    hit[global_idx] = True
    return pts_out, s_out, hit


def _ray_perp_errors(p: np.ndarray, pts_w: np.ndarray, rays_w: np.ndarray) -> np.ndarray:
    rel = pts_w - p[None, :]
    proj = np.sum(rel * rays_w, axis=1, keepdims=True)
    perp = rel - proj * rays_w
    return np.linalg.norm(perp, axis=1)


def _solve_weighted_translation(
    pts_w: np.ndarray,
    rays_w: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    w = np.asarray(weights, dtype=np.float64)
    w_sum = float(np.sum(w))
    if w_sum <= 1e-12:
        return None, None
    # A = sum w_i (I - d_i d_i^T)
    a = w_sum * np.eye(3, dtype=np.float64) - (rays_w.T * w) @ rays_w
    # b = sum w_i (X_i - (X_i . d_i) d_i)
    dots = np.sum(pts_w * rays_w, axis=1)
    p_perp = pts_w - dots[:, None] * rays_w
    b = np.sum(p_perp * w[:, None], axis=0)
    try:
        eigvals = np.linalg.eigvalsh(a)
        if eigvals[0] < 1e-6 * max(eigvals[-1], 1.0):
            return None, None
        sol = np.linalg.solve(a, b)
        return sol, a
    except np.linalg.LinAlgError:
        return None, None


def solve_translation_given_rotation(
    pts_world: np.ndarray,
    rays_world: np.ndarray,
    *,
    inlier_thresh_m: float = 3.0,
    max_iters: int = 80,
    huber_iters: int = 5,
    rng_seed: int = 43,
) -> tuple[np.ndarray | None, np.ndarray, np.ndarray | None]:
    """Robustly solve camera position `p_cur` from 3D world points and unit rays `d_i`.

    Uses 2-ray RANSAC followed by Huber-weighted orthogonal ray projection IRLS.
    Returns `(p_cur, inlier_mask, normal_matrix_A)`.
    """
    pts = np.asarray(pts_world, dtype=np.float64).reshape(-1, 3)
    rays = np.asarray(rays_world, dtype=np.float64).reshape(-1, 3)
    n = len(pts)
    empty_mask = np.zeros(n, dtype=bool)
    if n < 4:
        return None, empty_mask, None

    rng = np.random.default_rng(rng_seed)
    best_p = None
    best_inliers = empty_mask
    best_score = -1.0

    for _ in range(int(max_iters)):
        i, j = rng.choice(n, size=2, replace=False)
        if abs(float(np.dot(rays[i], rays[j]))) > 0.999:
            continue
        cand, _ = _solve_weighted_translation(pts[[i, j]], rays[[i, j]], np.ones(2))
        if cand is None or not np.isfinite(cand).all():
            continue
        errs = _ray_perp_errors(cand, pts, rays)
        inl = errs <= float(inlier_thresh_m)
        cnt = int(np.count_nonzero(inl))
        if cnt < 3:
            continue
        # Tie-break by negative clamped residual sum.
        score = cnt - float(np.sum(np.minimum(errs, inlier_thresh_m))) / max(inlier_thresh_m * n, 1.0)
        if score > best_score:
            best_score = score
            best_p = cand
            best_inliers = inl

    if best_p is None:
        return None, empty_mask, None

    p_cur = best_p
    a_mat = None
    pts_in, rays_in = pts[best_inliers], rays[best_inliers]
    delta = max(0.5, float(inlier_thresh_m) * 0.5)
    for _ in range(int(huber_iters)):
        errs = _ray_perp_errors(p_cur, pts_in, rays_in)
        w = np.where(errs <= delta, 1.0, delta / np.maximum(errs, 1e-9))
        p_next, a_next = _solve_weighted_translation(pts_in, rays_in, w)
        if p_next is None or not np.isfinite(p_next).all():
            break
        p_cur, a_mat = p_next, a_next

    final_errs = _ray_perp_errors(p_cur, pts, rays)
    final_mask = final_errs <= float(inlier_thresh_m)
    if np.count_nonzero(final_mask) >= 4:
        p_ref, a_ref = _solve_weighted_translation(
            pts[final_mask], rays[final_mask], np.ones(int(np.count_nonzero(final_mask)))
        )
        if p_ref is not None and np.isfinite(p_ref).all():
            p_cur, a_mat = p_ref, a_ref
    return p_cur, final_mask, a_mat


class DsmVoBridge:
    """High-rate KLT visual odometry scaled directly against the DSM `Surface`."""

    def __init__(
        self,
        surface: Surface,
        k_mat: np.ndarray,
        dist: np.ndarray | None = None,
        *,
        max_corners: int = 350,
        fb_max_px: float = 1.5,
        min_inliers: int = 18,
        min_vel_std_mps: float = 1.2,
        speed_noise_frac: float = 0.08,
        max_vel_std_mps: float = 15.0,
        win_size: int = 31,
        pyramid_levels: int = 4,
        low_texture_skip_fraction: float = 0.35,
        gate_after_invalid: int = 6,
        gate_retry_interval: int = 6,
    ):
        self.surface = surface
        self.k_mat = np.asarray(k_mat, dtype=np.float64)
        self.dist = None if dist is None else np.asarray(dist, dtype=np.float64)
        self.max_corners = int(max_corners)
        self.fb_max_px = float(fb_max_px)
        self.min_inliers = int(min_inliers)
        self.min_vel_std_mps = float(min_vel_std_mps)
        self.speed_noise_frac = float(speed_noise_frac)
        self.max_vel_std_mps = float(max_vel_std_mps)
        self.low_texture_skip_fraction = float(low_texture_skip_fraction)
        self.gate_after_invalid = max(1, int(gate_after_invalid))
        self.gate_retry_interval = max(1, int(gate_retry_interval))
        self.attempts = 0
        self.valid_estimates = 0
        self.skipped_attempts = 0
        self.skipped_low_texture = 0
        self._invalid_streak = 0
        self._skip_remaining = 0
        # A 31 px window / 4 pyramid levels is required to follow the ~40 m/s
        # LTC displacement between 1 Hz forest frames (21 px / 3 levels lost
        # most KLT tracks as few_fb_tracks early in forest01).
        self._lk = dict(
            winSize=(int(win_size), int(win_size)),
            maxLevel=int(pyramid_levels),
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        )

    def estimate(
        self,
        prev_gray: np.ndarray,
        cur_gray: np.ndarray,
        p_prev_cam: np.ndarray,
        r_prev_wc: np.ndarray,
        r_cur_wc: np.ndarray,
        dt_s: float,
    ) -> DsmVoEstimate:
        """Run DSM-VO with validity gating.

        After `gate_after_invalid` consecutive failures (e.g. flat water / urban
        scenes where raycast/KLT invariants never hold), skip computation for
        `gate_retry_interval` calls and only periodically retry. This keeps
        occasional forest recovery while avoiding a 125-180 ms/frame tax on
        scenes where DSM-VO is known to be unavailable.
        """
        dt = float(dt_s)
        if self._skip_remaining > 0:
            self._skip_remaining -= 1
            self.skipped_attempts += 1
            return DsmVoEstimate(False, None, None, None, None, 0, 0, float("inf"), 0.0, float("inf"), dt, "gated_skip")
        if self.low_texture_skip_fraction > 0.0:
            texture_frac = low_texture_fraction(prev_gray)
            if texture_frac >= self.low_texture_skip_fraction:
                self.skipped_attempts += 1
                self.skipped_low_texture += 1
                return DsmVoEstimate(
                    False, None, None, None, None, 0, 0,
                    float("inf"), 0.0, float("inf"), dt, "low_texture_scene",
                )
        self.attempts += 1
        est = self._estimate_raw(prev_gray, cur_gray, p_prev_cam, r_prev_wc, r_cur_wc, dt_s)
        if est.valid:
            self.valid_estimates += 1
            self._invalid_streak = 0
        else:
            self._invalid_streak += 1
            if self._invalid_streak >= self.gate_after_invalid:
                self._skip_remaining = self.gate_retry_interval
                self._invalid_streak = 0
        return est

    def _estimate_raw(
        self,
        prev_gray: np.ndarray,
        cur_gray: np.ndarray,
        p_prev_cam: np.ndarray,
        r_prev_wc: np.ndarray,
        r_cur_wc: np.ndarray,
        dt_s: float,
    ) -> DsmVoEstimate:
        dt = float(dt_s)
        if not math.isfinite(dt) or dt <= 0.02 or dt > 5.0:
            return DsmVoEstimate(False, None, None, None, None, 0, 0, float("inf"), 0.0, float("inf"), dt, "bad_dt")

        pts0 = cv2.goodFeaturesToTrack(
            prev_gray, maxCorners=self.max_corners, qualityLevel=0.01, minDistance=12, blockSize=5
        )
        if pts0 is None or len(pts0) < self.min_inliers:
            return DsmVoEstimate(False, None, None, None, None, 0, 0, float("inf"), 0.0, float("inf"), dt, "few_corners")

        pts1, st1, _ = cv2.calcOpticalFlowPyrLK(prev_gray, cur_gray, pts0, None, **self._lk)
        pts0_b, st2, _ = cv2.calcOpticalFlowPyrLK(cur_gray, prev_gray, pts1, None, **self._lk)
        fb = np.linalg.norm((pts0 - pts0_b).reshape(-1, 2), axis=1)
        ok = (st1.ravel() == 1) & (st2.ravel() == 1) & (fb <= self.fb_max_px)
        if int(np.count_nonzero(ok)) < self.min_inliers:
            return DsmVoEstimate(False, None, None, None, None, 0, int(np.count_nonzero(ok)), float("inf"), 0.0, float("inf"), dt, "few_fb_tracks")

        p0 = pts0.reshape(-1, 2)[ok]
        p1 = pts1.reshape(-1, 2)[ok]
        fb_med = float(np.median(fb[ok]))

        rays_prev = pixels_to_world_rays(p0, r_prev_wc, self.k_mat, self.dist)
        pts_w, depths, hit = raycast_dsm_batch(p_prev_cam, rays_prev, self.surface)
        n_hit = int(np.count_nonzero(hit))
        if n_hit < self.min_inliers:
            return DsmVoEstimate(False, None, None, None, None, 0, n_hit, float("inf"), 0.0, fb_med, dt, "few_dsm_hits")

        pts_h = pts_w[hit]
        med_depth = float(np.median(depths[hit]))
        rays_cur = pixels_to_world_rays(p1[hit], r_cur_wc, self.k_mat, self.dist)
        inlier_thresh = max(2.0, 0.025 * med_depth)
        p_cur, inl_mask, a_mat = solve_translation_given_rotation(
            pts_h, rays_cur, inlier_thresh_m=inlier_thresh
        )
        n_inl = int(np.count_nonzero(inl_mask))
        if p_cur is None or n_inl < self.min_inliers:
            return DsmVoEstimate(False, None, None, None, None, n_inl, n_hit, float("inf"), med_depth, fb_med, dt, "few_inliers")

        errs = _ray_perp_errors(p_cur, pts_h[inl_mask], rays_cur[inl_mask])
        med_err = float(np.median(errs))
        dp = p_cur - np.asarray(p_prev_cam, dtype=np.float64).reshape(3)
        vel = dp / dt

        # Canopy-safe covariance floor: prevents outdated DSM/canopy height from locking out fixes.
        speed_xy = float(np.linalg.norm(vel[:2]))
        base_pos_std = max(med_err, 0.5) * math.sqrt(max(40.0 / n_inl, 1.0))
        if a_mat is not None:
            try:
                cov_ray = (max(med_err, 0.5) ** 2) * np.linalg.inv(a_mat)
                geom_xy = math.sqrt(max(float(cov_ray[0, 0]), float(cov_ray[1, 1]), 0.0))
                base_pos_std = max(base_pos_std, geom_xy)
            except np.linalg.LinAlgError:
                pass
        v_std_xy = float(np.clip(
            max(base_pos_std / dt, self.min_vel_std_mps, self.speed_noise_frac * speed_xy),
            self.min_vel_std_mps,
            self.max_vel_std_mps,
        ))
        v_std_z = float(max(v_std_xy * 2.5, 4.0))
        cov_dp = np.diag([base_pos_std ** 2, base_pos_std ** 2, (base_pos_std * 2.5) ** 2])
        cov_v = np.diag([v_std_xy ** 2, v_std_xy ** 2, v_std_z ** 2])

        return DsmVoEstimate(
            valid=True,
            velocity_world=vel,
            delta_pos_world=dp,
            cov_vel=cov_v,
            cov_delta_pos=cov_dp,
            inliers=n_inl,
            total_tracked=n_hit,
            median_ray_err_m=med_err,
            median_depth_m=med_depth,
            fb_median_px=fb_med,
            dt_s=dt,
            reason="ok",
        )
