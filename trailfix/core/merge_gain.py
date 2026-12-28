"""Screen supplementary correspondences at a fixed linearization point."""
import cv2
import numpy as np

from .matcher import horizontal_covariance, pnp_information_matrix, MAX_REPROJECT_PX


def worst_sigma(info):
    cov = horizontal_covariance(info)
    return None if cov is None else float(np.sqrt(np.linalg.eigvalsh(cov)[-1]))


def novel_pairs(anchor_pixels, pairs):
    """Count each new query bin once. Exclude competing map assignments."""
    chunks = [np.column_stack((u, xy)) for u, xy in pairs if len(u)]
    if not chunks:
        return np.empty((0, 4))
    points = np.vstack(chunks).astype(float)
    points = points[np.isfinite(points).all(axis=1)]
    anchor = np.asarray(anchor_pixels, float).reshape(-1, 2)
    anchor = anchor[np.isfinite(anchor).all(axis=1)]
    keys = np.rint(np.vstack((anchor, points[:, :2])) / 2).astype(np.int64)
    unique, ids = np.unique(keys, axis=0, return_inverse=True)
    ids = ids.ravel()
    occupied = np.zeros(len(unique), bool)
    occupied[ids[:len(anchor)]] = True
    idx = ids[len(anchor):]
    lo = np.full((len(unique), 2), np.inf)
    hi = -lo
    np.minimum.at(lo, idx, points[:, 2:])
    np.maximum.at(hi, idx, points[:, 2:])
    keep = ~occupied & (np.linalg.norm(hi - lo, axis=1) <= 5.)
    sums = np.zeros((len(unique), 4))
    np.add.at(sums, idx, points)
    return sums[keep] / np.bincount(idx, minlength=len(unique))[keep, None]


def predict_gain(pose, anchor_pixels, pairs, surface, camera, dsm_sigma_m):
    """Estimate fractional reduction in worst horizontal standard deviation.

    This score is used for scheduling only. Never add it to the ESKF.
    """
    initial = worst_sigma(pose.info_6x6)
    if initial is None or pose.pixel_sigma is None or not np.isfinite(pose.pixel_sigma):
        return dict(reason="unresolved", gain=None)
    pts = novel_pairs(anchor_pixels, pairs)
    report = dict(initial_m=initial, novel=len(pts), consistent=0, gain=0.)
    if not len(pts):
        return report
    z, good = surface.heights(pts[:, 2:])
    if not np.any(good):
        return report
    xyz = np.column_stack((pts[good, 2:], z)) - pose.easting_northing_height
    uv = np.ascontiguousarray(pts[good, :2])
    R = pose.r_world_camera.T
    rv = cv2.Rodrigues(R)[0]
    tv = np.zeros(3)
    K, dist = np.asarray(camera["K"], float), np.asarray(camera["dist"], float)
    positive = (xyz @ R[2]) > 0
    if not positive.any():
        return report
    xyz, uv = xyz[positive], uv[positive]
    pred = cv2.projectPoints(xyz, rv, tv, K, dist)[0].reshape(-1, 2)
    valid = np.linalg.norm(pred - uv, axis=1) <= MAX_REPROJECT_PX
    report["consistent"] = int(valid.sum())
    if not valid.any():
        return report
    extra = pnp_information_matrix(xyz[valid], uv[valid], rv, tv, K, dist,
                                   pixel_sigma=pose.pixel_sigma, dsm_sigma_m=dsm_sigma_m)[0]
    final = worst_sigma(pose.info_6x6 + extra)
    report.update(predicted_m=final, gain=None if final is None else float(1-final/initial))
    return report


def dominates(anchor, joint):
    """Require improvement in the worst axis without weakening another EN direction."""
    a = horizontal_covariance(anchor.info_6x6)
    b = horizontal_covariance(joint.info_6x6)
    if b is None:
        return False
    if a is None:
        return True
    tol = 64 * np.finfo(float).eps * max(np.linalg.norm(a), np.linalg.norm(b))
    return bool(np.linalg.eigvalsh(a - b)[0] >= -tol and
                np.linalg.eigvalsh(a)[-1] - np.linalg.eigvalsh(b)[-1] > tol)
