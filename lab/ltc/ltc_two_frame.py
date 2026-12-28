"""One-second causal pairs. No reference data or scene labels in the policy."""
import cv2
import numpy as np
from lab.ltc.ltc_landmark_vision import query_mask
from lab.ltc.ltc_window import MapWindow, project, select
from trailfix.core.matcher import MAX_REPROJECT_PX
from trailfix.core.filter import MAX_NIS


def triggered(mode, water, pose, cfg):
    wet = water > cfg["water"]
    weak = (not pose or pose.get("inliers", 0) < cfg["inliers"]
            or pose.get("hull_fraction", 0.) < cfg["hull"])
    return {"A": wet, "B": weak, "C": wet and weak, "D": wet and weak}[mode]


def unique_ground(old, now):
    # Keep at most one vote per map cell, preferring the current image.
    used = {tuple(x) for x in np.rint(now[0][:, :2]/5.)}
    keep = [tuple(x) not in used for x in np.rint(old[0][:, :2]/5.)]
    return old[0][keep], old[1][keep]


def translation(window, first, second, a, b):
    """A-C: fit one shared world translation with nominal relative motion fixed."""
    Hs, rs, errors = [], [], []
    for state, (xyz, uv) in ((first, a), (second, b)):
        pred, jac, depth = project(xyz, state, window.ext, window.origin, window.camera)
        if np.any(depth <= 0):
            return None
        err = uv - pred
        norm = np.linalg.norm(err, axis=1)
        errors.append(np.median(norm))
        sigma = np.sqrt(MAX_REPROJECT_PX**2 + norm**2 +
                        window.dsm_sigma**2*np.sum(jac[:, :, 2]**2, axis=1))
        Hs.append((jac[:, :, :3]/sigma[:, None, None]).reshape(-1, 3))
        rs.append((err/sigma[:, None]).ravel())
    H, r = np.vstack(Hs), np.concatenate(rs)
    # QR compress the whitened residuals before the Kalman update.
    Q, upper = np.linalg.qr(H, mode="reduced")
    J = np.zeros((3, 15))
    J[:, :3] = upper
    K = np.linalg.solve(J@second.cov@J.T + np.eye(3), J@second.cov).T
    dx = K@(Q.T@r)
    if not np.isfinite(dx).all() or dx@np.linalg.solve(second.cov, dx) > MAX_NIS:
        return None
    updated = second.clone()
    updated._apply(dx, K, np.eye(3), second.t, h_mat=J, update_visual_time=False)
    moved = first.clone()
    moved.p += dx[:3]
    for state, (xyz, uv), before in ((moved, a, errors[0]), (updated, b, errors[1])):
        pred, _, depth = project(xyz, state, window.ext, window.origin, window.camera)
        if np.any(depth <= 0) or np.median(np.linalg.norm(uv-pred, axis=1)) >= before:
            return None
    return updated


class TwoFrame:
    def __init__(self, window, cfg):
        self.w, self.cfg, self.prev = window, cfg, None

    def observe(self, row, gray, groups, state, prior):
        old, self.prev = self.prev, None
        w, cfg = self.w, self.cfg
        water = float(query_mask(gray).mean())
        fire = triggered(cfg["mode"], water, row.get("camera_pose"), cfg)
        log = row["pair_audit"] = dict(water=water, trigger=fire, reason="startup")
        # Preserve bootstrap, feedback expiry and existing window/velocity updates.
        if state is None or prior is None or state.t <= w.horizon:
            return
        if "_window_state" in row or "init_velocity" in row:
            log["reason"] = "protected"
            return
        self.prev = (state.clone(), list(groups), row["frame"])
        if not fire or old is None:
            log["reason"] = "no_pair" if fire else "single"
            return
        first, previous_groups, frame = old
        log.update(previous=frame, reason="gap")
        if not 0 < state.t-first.t <= cfg["max_dt_s"]:
            return
        # Roll back the last visual update. Repropagate the saved pre-update
        # snapshot exactly once, so neither the IMU nor old pixels vote twice.
        second = first.clone()
        second.predict(w.imu, state.t, w.noise)
        a = select(previous_groups, w.surface, first, w.ext, w.origin, w.camera)
        b = select(groups, w.surface, second, w.ext, w.origin, w.camera)
        log["reason"] = "support"
        if a is None or b is None:
            return
        a = unique_ground(a, b)
        log.update(new_cells=len(a[0]), current_cells=len(b[0]))
        if min(len(a[0]), len(b[0])) < cfg["min_cells"]:
            return
        try:
            if cfg["mode"] == "D":
                # Sequential Gaussian elimination with full error-state IMU
                # propagation between timestamps. Retain observable modes only.
                solver = MapWindow(w.imu, w.noise, w.ext, w.origin, w.surface,
                                   w.camera, w.horizon, w.dsm_sigma, partial=True)
                solver.frames = [(first, *a), (second, *b)]
                updated = solver.solve(narrow=True)
            else:
                updated = translation(w, first, second, a, b)
        except np.linalg.LinAlgError:
            log["reason"] = "singular"
            return
        log["reason"] = "validation"
        if updated is None or not np.isfinite(updated.cov).all():
            return
        delta = updated.p[:2] - state.p[:2]
        log["step_m"] = float(np.linalg.norm(delta))
        if not np.isfinite(log["step_m"]) or log["step_m"] > cfg["max_step_m"]:
            log["reason"] = "jump"
            return
        # Only one state can be delivered; keep the replaced proposal for audit.
        log.update(reason="applied", original_status=row["status"],
                   original_pose=row.get("camera_pose"))
        row.update(camera_pose=None, candidates=[], status="no_match",
                   window=dict(reason="rc7_pair"), _window_state=updated)
        row.pop("vo_obs", None)
        self.prev = None
        w.frames.clear()
