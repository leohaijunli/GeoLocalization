"""Causal bootstrap from weak matched images and inertial preintegration."""
from dataclasses import dataclass
import cv2
import numpy as np
from scipy.optimize import least_squares
from trailfix.core.filter import GRAVITY, exp, preintegrate
from trailfix.core.matcher import (MAX_REPROJECT_PX, MAX_MEDIAN_PX, MIN_HULL_COVERAGE,
    MIN_GRID_CELLS, SOFT_MIN_INLIER_RATIO, SOFT_MAX_MEDIAN_PX, merge_correspondences, _solve_pnp_attempt)


@dataclass
class Support:
    t: float
    xyz: np.ndarray
    uv: np.ndarray
    pose: object


def pool(t, pairs, surface, camera, bounds):
    # All keypoints are back in the original image coordinate system.
    src, dst = merge_correspondences(pairs, px_bin=MAX_MEDIAN_PX)
    if len(src) < 6:
        return None
    K = np.asarray(camera["K"], float)
    uv = cv2.undistortPoints(src.reshape(-1,1,2), K, np.asarray(camera["dist"]), P=K).reshape(-1,2)
    # Invert northing to match image handedness. This is only a proposal.
    ground = (dst - dst.mean(0))*[1.,-1.]
    A,mask = cv2.estimateAffinePartial2D(ground,uv,ransacReprojThreshold=3*MAX_REPROJECT_PX,
                                        maxIters=10000,confidence=.999)
    if A is None or not np.isfinite(A).all():
        return None
    keep = mask.ravel().astype(bool)
    source,xy = src[keep],dst[keep]
    # Six correspondences seed a fit; this never goes directly to the filter.
    a = _solve_pnp_attempt(source,xy,surface,camera,bounds,6,min_inlier_ratio=0,
        min_hull=0,min_cells=1,max_median_px=MAX_REPROJECT_PX,enforce_geometry_gate=False)
    if a.pose is None:
        return None
    z,valid = surface.heights(xy)
    return Support(t,np.column_stack((xy[valid],z[valid])),source[valid],a.pose)


def fit(sequence, imu, ext, camera, bounds, minimum, max_speed):
    """Solve initial body position, velocity and rotation using past observations only."""
    if len(sequence)<4:
        return None, {"reason":"warming_up"}
    first = sequence[0]
    dt = np.array([s.t-first.t for s in sequence])
    if not np.all(np.diff(dt)>0):
        raise ValueError("Non-increasing observation times")
    delta = [(np.zeros(3),np.zeros(3),np.eye(3))]
    for s in sequence[1:]:
        delta.append(preintegrate(imu,np.eye(3),first.t,s.t))
    origins = np.array([s.pose.easting_northing_height for s in sequence])
    R = first.pose.r_world_camera @ ext[:3,:3].T
    lever = ext[:3,3]
    K = np.asarray(camera["K"],float)
    dist = np.asarray(camera["dist"],float)
    def states(x):
        r = R @ exp(x[6:])
        for t,(dp,dv,dr) in zip(dt,delta):
            rb = r @ dr
            p = x[:3]+x[3:6]*t+r@(dp-.5*GRAVITY*t*t)+.5*GRAVITY*t*t
            v = x[3:6]+r@(dv-GRAVITY*t)+GRAVITY*t
            yield p+rb@lever,rb@ext[:3,:3],v

    def residual(x):
        errors = []
        for s,(p,r,_) in zip(sequence,states(x)):
            xyz = (s.xyz-p)@r
            image = cv2.projectPoints(xyz,np.zeros(3),np.zeros(3),K,dist)[0].reshape(-1,2)
            errors.append(image-s.uv)
        return np.vstack(errors).ravel()

    # Start from independent image estimates; avoid differentiating large UTM coordinates.
    p0 = origins[0]-R@lever
    v0 = np.median((origins[1:]-origins[0])/dt[1:,None],axis=0)
    offset = np.r_[p0,np.zeros(6)]
    x0 = np.r_[np.zeros(3),v0,np.zeros(3)]
    for loss in ("soft_l1","cauchy"):
        result = least_squares(lambda x:residual(x+offset),x0,loss=loss,f_scale=MAX_MEDIAN_PX,
                               x_scale="jac",max_nfev=60)
        x0 = result.x
    x = x0 + offset
    errors = np.linalg.norm(residual(x).reshape(-1,2),axis=1)
    good = errors <= MAX_REPROJECT_PX
    counts = [int(a.sum()) for a in np.split(good,np.cumsum([len(s.uv) for s in sequence])[:-1])]
    med = float(np.median(errors[good])) if good.any() else None
    log = dict(counts=counts,median_px=med,n=int(good.sum()),total=len(errors))
    # Count a repeated map location once, even across several observations.
    world = np.vstack([s.xyz[:,:2] for s in sequence])[good]
    unique = len(np.unique(np.rint(world/5.),axis=0))
    log["distinct_map_cells"] = unique
    if not result.success or not np.isfinite(x).all() or np.linalg.matrix_rank(result.jac)<9:
        return None,dict(log,reason="conditioning")
    if min(counts)<4 or unique<minimum or good.mean()<SOFT_MIN_INLIER_RATIO or med>SOFT_MAX_MEDIAN_PX:
        return None,dict(log,reason="support")
    pixels = np.vstack([s.uv for s in sequence])[good]
    hull = cv2.convexHull(pixels.astype(np.float32))
    size = np.array([camera["width"],camera["height"]])
    coverage = cv2.contourArea(hull)/np.prod(size)
    cells = np.clip(np.floor(pixels*3/size),0,2)
    if (coverage<MIN_HULL_COVERAGE or len(np.unique(cells,axis=0))<MIN_GRID_CELLS
        or cv2.pointPolygonTest(hull,K[:2,2].tolist(),False)<0):
        return None,dict(log,reason="coverage")
    for s,(p,r,v) in zip(sequence,states(x)):
        if not (bounds[0]<=p[0]<=bounds[2] and bounds[1]<=p[1]<=bounds[3]
                and 65<p[2]-np.median(s.xyz[:,2])<850 and r[2,2]<=-.60
                and np.linalg.norm(v[:2])<=max_speed and np.all((s.xyz-p)@r[:,2]>0)):
            return None,dict(log,reason="physical")
    return (p,r,v),dict(log,reason="verified",hull_fraction=float(coverage))

class MatchRecorder:
    """Record only the correspondences already computed for this frame."""
    def __init__(self, model):
        self.model = model
        self.groups = []

    def __getattr__(self, name):
        return getattr(self.model,name)

    def pairs(self, query, ref):
        pair = self.model.pairs(query,ref)
        self.groups.append(pair)
        return pair


class TemporalRecovery:
    def __init__(self,imu,ext,surface,camera,bounds,minimum,fusion,dsm):
        self.dsm = dsm
        self.imu,self.ext,self.surface = imu,ext,surface
        self.camera,self.bounds,self.minimum = camera,bounds,minimum
        self.fusion = fusion
        self.history = []

    def update(self, row, t, groups, prior, adaptive, initialized):
        from .ltc_forest_vision import _pose_dict, _prior_consistent
        from trailfix.core.matcher import solve_pose_relaxed
        if initialized or row["status"] != "no_match":
            self.history.clear()
        if row["status"] not in ("no_match","ambiguous"):
            return
        if initialized and (prior is None or row["status"]!="ambiguous"):
            return
        if not initialized and row["status"]!="no_match":
            return
        record = pool(t,groups,self.surface,self.camera,self.bounds)
        if record is None:
            row["temporal"] = {"reason":"no_seed"}
            return
        if not initialized:
            self.history = [s for s in self.history if t-s.t <= self.fusion.init_window_s]
            self.history.append(record)
            ans,log = fit(self.history,self.imu,self.ext,self.camera,self.bounds,
                          self.minimum,self.fusion.max_refit_speed_mps)
            row["temporal"] = log
            if ans is None:
                return
            p,r,v = ans
            row.update(status="temporal_init",init_velocity=v.tolist(),candidates=[],
                       camera_pose=dict(enu_m=p.tolist(),r_world_camera=r.tolist(),
                           inliers=log["distinct_map_cells"],median_px=log["median_px"],
                           hull_fraction=log["hull_fraction"],acceptance_mode="temporal_init",
                           geometry_ok=True))
            self.history.clear()
            return
        # Resolve an ambiguous frame only when a fresh fit is stronger than
        # the competing modes and agrees with the predicted camera pose.
        pose,a = solve_pose_relaxed(record.uv,record.xyz[:,:2],self.surface,self.camera,
            self.bounds,self.minimum,enforce_geometry_gate=True,dsm_sigma_m=self.dsm)
        row["temporal"] = dict(reason="keep_modes",inliers=a.count)
        if (pose is None or not pose.geometry_ok or not _prior_consistent(pose,prior,adaptive)
                or pose.inliers <= max((c["inliers"] for c in row["candidates"]),default=0)):
            return
        pose.acceptance_mode = "relaxed_prior"
        chosen = _pose_dict(pose)
        row.update(status="visual_fix",camera_pose=chosen,candidates=[chosen])
        row["temporal"]["reason"] = "pooled_prior"
