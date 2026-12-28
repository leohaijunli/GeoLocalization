"""Optional shoreline correction of an existing weak camera fix.

The local linearization freezes the projected DSM samples. A coherent boundary
contributes one scalar normal observation, never one vote per edge pixel.
"""
from dataclasses import replace

import cv2
import numpy as np

from . import ltc_landmark_vision as lm
from .ltc_forest_vision import _prior_consistent, _pose_dict
from trailfix.core.matcher import horizontal_covariance


def normal_update(pose, n, residual, variance):
    """Rank-one update in [world position, local camera rotation] coordinates."""
    F = np.asarray(pose.info_6x6, float)
    C = horizontal_covariance(F)
    if C is None or not np.isfinite(variance) or variance <= 0:
        return None
    h = np.r_[n, np.zeros(4)]
    updated = F + np.outer(h, h) / variance
    post = horizontal_covariance(updated)
    if post is None or np.linalg.eigvalsh(post)[-1] >= np.linalg.eigvalsh(C)[-1]:
        return None
    try:
        L = np.linalg.cholesky(updated)
        dx = np.linalg.solve(L.T, np.linalg.solve(L, -h * residual / variance))
    except np.linalg.LinAlgError:
        return None
    if not np.isfinite(dx).all():
        return None
    return replace(pose, easting_northing_height=pose.easting_northing_height + dx[:3],
                   r_world_camera=pose.r_world_camera @ cv2.Rodrigues(dx[3:])[0],
                   info_6x6=updated)


def point_error(pose, support, camera):
    xyz, uv = support
    points = (xyz - pose.easting_northing_height) @ pose.r_world_camera
    if not len(points) or np.any(points[:, 2] <= 0):
        return np.inf
    pixel = cv2.projectPoints(points, np.zeros(3), np.zeros(3),
                              np.asarray(camera["K"], float), np.asarray(camera["dist"], float))[0]
    return float(np.median(np.linalg.norm(pixel.reshape(-1, 2) - uv, axis=1)))


class ShoreUpdate:
    def __init__(self, ortho, affine, camera, surface):
        self.ortho, self.affine = ortho, affine
        self.camera, self.surface = camera, surface
        self.features = None

    def _project(self, uv, pose, height):
        return lm.backproject(*uv.T, pose.r_world_camera, pose.easting_northing_height,
                              self.camera, self.surface, height)[:, :2]

    def _sample(self, xy):
        f = self.features
        ok, y, x = lm.sample(f, *xy.T)
        h, w = f["water"].shape
        interior = (x > 0) & (y > 0) & (x < w-1) & (y < h-1)
        ok[ok] = interior
        y, x = y[interior], x[interior]
        def signed(i, j):
            return f["distance"][i,j] * (1.-2.*f["water"][i,j])
        # Signed map distance in metres, gradient in EN coordinates.
        d = signed(y,x) * f["gsd_m"]
        grid = f["affine"]
        grad = np.column_stack((signed(y,x+1)-signed(y,x-1), signed(y+1,x)-signed(y-1,x)))
        grad = grad @ np.linalg.inv(np.array([[grid.a,grid.b],[grid.d,grid.e]])) * (.5*f["gsd_m"])
        return ok, d, grad

    def refine(self, gray, pose, support, prior, cfg, bounds):
        try:
            return self._refine(gray, pose, support, prior, cfg, bounds)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError, cv2.error) as exc:
            return None, dict(reason="invalid_geometry", error=type(exc).__name__)

    def _refine(self, gray, pose, support, prior, cfg, bounds):
        if prior.cov_3x3 is None or not _prior_consistent(pose, prior, cfg):
            return None, dict(reason="prior")
        mask = lm.query_mask(gray)
        edge = mask - cv2.erode(mask, np.ones((3,3), np.uint8))
        uv = np.argwhere(edge)[:, ::-1]
        if len(uv) < 4:
            return None, dict(reason="no_edge")
        if self.features is None:
            self.features = lm.map_features(self.ortho, self.affine)
        f = self.features
        if f["distance"] is None:
            return None, dict(reason="no_map_edge")
        height = float(np.median(support[0][:,2]))
        score = lm.landmark_score(pose, mask, f, self.camera, self.surface, height)
        if not lm.landmark_ok(score):
            return None, dict(reason="mask")
        if len(uv) > lm.SHORELINE_SAMPLES:
            uv = uv[np.linspace(0,len(uv)-1,lm.SHORELINE_SAMPLES,dtype=int)]
        xy = self._project(uv, pose, height)
        ok, d, grad = self._sample(xy)
        if len(d) < 4 or ok.mean() < lm.MAP_SUPPORT_MIN:
            return None, dict(reason="support")
        # Fit and verify on spatially distinct halves of the boundary.
        points = xy[ok]
        order = np.argsort(points[:,np.ptp(points,axis=0).argmax()])
        train, test = np.array_split(order, 2)
        direction = np.median(grad[train], axis=0)
        length = np.linalg.norm(direction)
        if not np.isfinite(length) or length <= np.finfo(float).eps:
            return None, dict(reason="normal")
        n = direction / length
        offsets = d[train]
        residual = float(np.median(offsets))
        scale = max(f["gsd_m"], 1.4826 * np.median(np.abs(offsets-residual)))
        C = horizontal_covariance(pose.info_6x6)
        if C is None or residual == 0:
            return None, dict(reason="no_signal")
        # Bound the added precision by the existing normal precision.
        variance = max(scale**2, float(n @ C @ n))
        proposal = normal_update(pose,n,residual,variance)
        if proposal is None:
            return None, dict(reason="no_gain")
        x,y,z = proposal.easting_northing_height
        if not (bounds[0] <= x <= bounds[2] and bounds[1] <= y <= bounds[3]
                and 65 < z-height < 850 and proposal.r_world_camera[2,2] <= -.60
                and _prior_consistent(proposal,prior,cfg)):
            return None, dict(reason="innovation")
        held = self._project(uv[ok][test], proposal, height)
        valid, after, normals = self._sample(held)
        if len(after) < 2 or valid.mean() < lm.MAP_SUPPORT_MIN or np.median(normals @ n) <= 0:
            return None, dict(reason="orientation")
        old = float(np.median(abs(d[test][valid])))
        new = float(np.median(abs(after)))
        if not new < old:
            return None, dict(reason="edge_validation")
        before_px = point_error(pose,support,self.camera)
        after_px = point_error(proposal,support,self.camera)
        if not np.isfinite([before_px,after_px]).all() or after_px > before_px:
            return None, dict(reason="point_validation")
        final = lm.landmark_score(proposal,mask,f,self.camera,self.surface,height)
        if not lm.landmark_ok(final) or final["agreement"] < score["agreement"]:
            return None, dict(reason="mask_validation")
        # The original PnP quality fields describe the point fit, not a new point solve.
        return proposal, dict(reason="accepted", base=_pose_dict(pose), normal=n.tolist(),
                              residual_m=residual, variance_m2=variance, before_m=old, after_m=new,
                              before_px=before_px, after_px=after_px)
