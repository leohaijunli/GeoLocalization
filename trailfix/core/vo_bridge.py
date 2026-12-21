"""High-rate bidirectional KLT / AGL-referenced VO bridging between map fixes."""

from __future__ import annotations
import math
import cv2
import numpy as np
from .types import VoMeasurement


class KltVoBridge:
    """Tracks Shi-Tomasi features with forward-backward LK optical flow.

    When AGL altitude and camera-to-world orientation are available, tracked
    rays are intersected with the local horizontal ground plane so translation
    is recovered directly in meters without monocular scale drift.
    """

    def __init__(self, camera: dict, *, max_features: int = 350, min_features: int = 80,
                 min_inliers: int = 20, fb_thresh_px: float = 1.5, max_dt_s: float = 2.0,
                 min_agl_m: float = 15.0, min_parallax_px: float = 0.5,
                 win_size: int = 21, max_level: int = 3):
        self.k = np.asarray(camera["K"], dtype=np.float64)
        self.dist = np.asarray(camera["dist"], dtype=np.float64)
        self.max_features = max_features
        self.min_features = min_features
        self.min_inliers = min_inliers
        self.fb_thresh_px = fb_thresh_px
        self.max_dt_s = max_dt_s
        self.min_agl_m = min_agl_m
        self.min_parallax_px = min_parallax_px
        self._lk = dict(winSize=(win_size, win_size), maxLevel=max_level,
                        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
        self.reset()

    def reset(self) -> None:
        self._prev_gray: np.ndarray | None = None
        self._prev_pts: np.ndarray | None = None
        self._prev_t: float | None = None
        self._prev_r_wc: np.ndarray | None = None
        self._prev_agl: float | None = None

    def _detect(self, gray: np.ndarray, existing: np.ndarray | None = None) -> np.ndarray:
        mask = None
        need = self.max_features
        if existing is not None and len(existing):
            need = max(0, self.max_features - len(existing))
            if need == 0:
                return existing
            mask = np.full(gray.shape, 255, dtype=np.uint8)
            for pt in existing.reshape(-1, 2):
                cv2.circle(mask, (int(round(pt[0])), int(round(pt[1]))), 14, 0, -1)
        pts = cv2.goodFeaturesToTrack(gray, maxCorners=need, qualityLevel=0.01,
                                      minDistance=14, blockSize=5, mask=mask)
        if pts is None:
            return np.empty((0, 1, 2), np.float32) if existing is None else existing
        pts = pts.astype(np.float32)
        return pts if existing is None or not len(existing) else np.vstack([existing, pts])

    def _ground_vectors(self, pts: np.ndarray, r_wc: np.ndarray, agl_m: float):
        norm = cv2.undistortPoints(pts.reshape(-1, 1, 2).astype(np.float64), self.k, self.dist).reshape(-1, 2)
        dirs = np.column_stack([norm, np.ones(len(norm))]) @ r_wc.T
        valid = dirs[:, 2] < -0.15
        g = np.full((len(pts), 3), np.nan, dtype=np.float64)
        if np.any(valid):
            scale = -float(agl_m) / dirs[valid, 2]
            g[valid] = scale[:, None] * dirs[valid]
        return g, valid

    def _store(self, t: float, gray: np.ndarray, pts: np.ndarray, r_wc, agl_m) -> None:
        self._prev_gray = gray
        self._prev_pts = self._detect(gray, pts) if len(pts) < self.min_features else pts
        self._prev_t = float(t)
        self._prev_r_wc = None if r_wc is None else np.asarray(r_wc, dtype=np.float64).copy()
        self._prev_agl = None if agl_m is None else float(agl_m)

    def _empty(self, t_prev: float, t_curr: float, reason: str,
               tracked: int = 0, fb_med: float = 0., parallax: float = 0.) -> VoMeasurement:
        return VoMeasurement(t_prev, t_curr, max(0., t_curr - t_prev), None, None, None,
                             0, tracked, fb_med, parallax, None, None, False, reason)

    def track(self, t: float, gray: np.ndarray, *, r_world_camera: np.ndarray | None = None,
              agl_m: float | None = None) -> VoMeasurement:
        if gray.ndim != 2:
            raise ValueError("Expected single-channel grayscale image")
        t = float(t)
        if (self._prev_gray is None or self._prev_gray.shape != gray.shape
                or self._prev_t is None or t <= self._prev_t or (t - self._prev_t) > self.max_dt_s):
            self._store(t, gray, np.empty((0, 1, 2), np.float32), r_world_camera, agl_m)
            return self._empty(t, t, "initialized")

        t0, dt = self._prev_t, t - self._prev_t
        if self._prev_pts is None or len(self._prev_pts) < self.min_inliers:
            self._store(t, gray, np.empty((0, 1, 2), np.float32), r_world_camera, agl_m)
            return self._empty(t0, t, "reseeded")

        nxt, st_f, _ = cv2.calcOpticalFlowPyrLK(self._prev_gray, gray, self._prev_pts, None, **self._lk)
        if nxt is None or st_f is None:
            self._store(t, gray, np.empty((0, 1, 2), np.float32), r_world_camera, agl_m)
            return self._empty(t0, t, "lk_failed")
        back, st_b, _ = cv2.calcOpticalFlowPyrLK(gray, self._prev_gray, nxt, None, **self._lk)
        if back is None or st_b is None:
            self._store(t, gray, np.empty((0, 1, 2), np.float32), r_world_camera, agl_m)
            return self._empty(t0, t, "lk_backward_failed")

        h, w = gray.shape
        fb = np.linalg.norm((self._prev_pts - back).reshape(-1, 2), axis=1)
        p_xy = nxt.reshape(-1, 2)
        keep = ((st_f.ravel() == 1) & (st_b.ravel() == 1) & np.isfinite(fb) & (fb <= self.fb_thresh_px)
                & (p_xy[:, 0] >= 1) & (p_xy[:, 0] < w - 1) & (p_xy[:, 1] >= 1) & (p_xy[:, 1] < h - 1))
        prev_ok = self._prev_pts[keep].reshape(-1, 2)
        curr_ok = nxt[keep].reshape(-1, 2)
        tracked = int(len(curr_ok))
        if tracked < self.min_inliers:
            self._store(t, gray, nxt[keep], r_world_camera, agl_m)
            return self._empty(t0, t, "too_few_tracks", tracked=tracked)

        fb_med = float(np.median(fb[keep]))
        parallax = float(np.median(np.linalg.norm(curr_ok - prev_ok, axis=1)))
        prev_r, prev_agl = self._prev_r_wc, self._prev_agl
        self._store(t, gray, nxt[keep], r_world_camera, agl_m)

        if (r_world_camera is not None and prev_r is not None
                and agl_m is not None and prev_agl is not None
                and agl_m >= self.min_agl_m and prev_agl >= self.min_agl_m):
            g0, v0 = self._ground_vectors(prev_ok, prev_r, prev_agl)
            g1, v1 = self._ground_vectors(curr_ok, np.asarray(r_world_camera, np.float64), float(agl_m))
            both = v0 & v1
            if int(np.sum(both)) < self.min_inliers:
                return self._empty(t0, t, "insufficient_ground_rays", tracked, fb_med, parallax)
            # Fixed ground point shifts by -delta_p_cam in camera-centred world coordinates.
            disp = g0[both] - g1[both]
            med = np.median(disp, axis=0)
            err = np.linalg.norm(disp[:, :2] - med[:2], axis=1)
            mad = max(1.4826 * float(np.median(err)), 0.5)
            inl = err <= max(3.0 * mad, 1.5)
            n_inl = int(np.sum(inl))
            if n_inl < self.min_inliers or n_inl / len(disp) < 0.4:
                return self._empty(t0, t, "high_outlier_ratio", tracked, fb_med, parallax)
            dp = np.median(disp[inl], axis=0)
            dp[2] = 0.0  # Flat-ground plane constraint gives horizontal translation only.
            vel = dp / dt
            # Scale velocity std with AGL, FB error, residual spread, and inlier count.
            gsd = max(0.5 * (agl_m + prev_agl), 1.0) / max(float(self.k[0, 0]), 1.0)
            pos_std = max(mad, gsd * max(fb_med, 0.5)) * math.sqrt(max(40.0 / n_inl, 1.0))
            if parallax < self.min_parallax_px:
                pos_std *= 2.0
            speed_xy = float(np.linalg.norm(vel[:2]))
            # Over 3D canopy/relief, flat-ground AGL scale bias grows with speed.
            v_std_xy = float(np.clip(max(pos_std / dt, 1.5, 0.12 * speed_xy), 1.5, 15.0))
            v_std_z = float(max(v_std_xy * 3.0, 5.0))
            cov_dp = np.diag([pos_std ** 2, pos_std ** 2, (pos_std * 3.0) ** 2])
            cov_v = np.diag([v_std_xy ** 2, v_std_xy ** 2, v_std_z ** 2])
            delta_r = prev_r.T @ np.asarray(r_world_camera, np.float64)
            return VoMeasurement(t0, t, dt, dp, vel, delta_r, n_inl, tracked,
                                 fb_med, parallax, cov_v, cov_dp, True, "agl_ground_vo")

        # Fallback without metric AGL: recover rotation direction only (never fake metric scale).
        e_mat, mask = cv2.findEssentialMat(prev_ok, curr_ok, self.k, method=cv2.RANSAC,
                                           prob=0.999, threshold=1.5)
        delta_r = None
        n_inl = 0
        if e_mat is not None and e_mat.shape == (3, 3):
            n_inl, r_rel, _, _ = cv2.recoverPose(e_mat, prev_ok, curr_ok, self.k, mask=mask)
            delta_r = r_rel.T
        return VoMeasurement(t0, t, dt, None, None, delta_r, int(n_inl), tracked,
                             fb_med, parallax, None, None, False, "no_metric_scale")
