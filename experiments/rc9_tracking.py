"""RC9-A. Map-point tracks, no feedback to the RC8 filter."""
import cv2
import numpy as np
from trailfix.core.matcher import MAX_REPROJECT_PX, MIN_INLIERS, _solve_pnp_attempt


def support(pairs, pose, surface, camera):
    """Preserve the lowest-residual assignment per image AND map neighbourhood."""
    uv, xy = pairs[:, :2], pairs[:, 2:]
    z, ok = surface.heights(xy)
    uv, xy = uv[ok], xy[ok]
    if not len(uv):
        return np.empty((0, 4))
    points = (np.column_stack((xy, z)) - pose['enu_m']) @ np.asarray(pose['r_world_camera'])
    proj = cv2.projectPoints(points, np.zeros(3), np.zeros(3),
                             np.array(camera['K'], float), np.array(camera['dist'], float))[0]
    err = np.linalg.norm(proj.reshape(-1, 2) - uv, axis=1)
    pixels, ground, keep = set(), set(), []
    for i in np.argsort(err):
        if not (points[i, 2] > 0 and err[i] <= MAX_REPROJECT_PX):
            continue
        a, b = tuple(np.floor(uv[i]/4)), tuple(np.floor(xy[i]/1.0))
        if a not in pixels and b not in ground:
            pixels.add(a)
            ground.add(b)
            keep.append(i)
    return np.column_stack((uv[keep], xy[keep]))


def propagate(prev, frame, tracks, surface, camera, bounds):
    """One actual camera step. Failure clears tracks until a new map anchor."""
    empty = np.empty((0, 4))
    if len(tracks) < MIN_INLIERS:
        return empty, None, 'no_anchor'
    a = np.ascontiguousarray(tracks[:, :2], np.float32)
    params = dict(winSize=(31, 31), maxLevel=4)
    b, f, _ = cv2.calcOpticalFlowPyrLK(prev, frame, a, None, **params)
    back, r, _ = cv2.calcOpticalFlowPyrLK(frame, prev, b, None, **params)
    mask = (f.ravel() & r.ravel()).astype(bool)
    mask &= np.linalg.norm(back-a, axis=1) <= 1.
    mask &= ((b >= 0) & (b < frame.shape[::-1])).all(axis=1)
    if mask.sum() < MIN_INLIERS:
        return empty, None, 'few_tracks'
    uv, xy = b[mask], tracks[mask, 2:]
    solve = _solve_pnp_attempt(uv, xy, surface, camera, bounds, MIN_INLIERS)
    if solve.pose is None:
        return empty, None, solve.reason
    pos = solve.pose.easting_northing_height
    pose = dict(enu_m=pos, r_world_camera=solve.pose.r_world_camera)
    new = support(np.column_stack((uv, xy)), pose, surface, camera)
    if len(new) < MIN_INLIERS:
        return empty, None, 'few_inliers'
    return new, pos, 'ok'
