"""Bounded multi-frame map updates for intervals with no absolute PnP fix."""
import cv2
import numpy as np
from trailfix.core.matcher import (merge_correspondences, MAX_MEDIAN_PX,
    MAX_REPROJECT_PX, MIN_GRID_CELLS, MIN_HULL_COVERAGE)
from trailfix.core.filter import skew,MAX_NIS


def project(xyz,state,ext,origin,camera):
    """Pixel prediction and Jacobian w.r.t. body position and right rotation."""
    b = (xyz-origin-state.p)@state.r
    c = (b-ext[:3,3])@ext[:3,:3]
    pixels,J = cv2.projectPoints(c,np.zeros(3),np.zeros(3),np.asarray(camera["K"],float),
                                 np.asarray(camera["dist"],float))
    D = J[:,3:6].reshape(-1,2,3)@ext[:3,:3].T
    H = np.zeros((len(b),2,15))
    H[:,:,:3] = -D@state.r.T
    H[:,:,6:9] = D@np.array([skew(x) for x in b])
    return pixels.reshape(-1,2),H,c[:,2]


def select(groups,surface,state,ext,origin,camera):
    uv,xy = merge_correspondences(groups,px_bin=MAX_MEDIAN_PX)
    if not len(uv):
        return None
    z,valid = surface.heights(xy)
    if not valid.any():
        return None
    xyz = np.c_[xy[valid],z[valid]]
    uv = uv[valid]
    pred,_,depth = project(xyz,state,ext,origin,camera)
    error = np.linalg.norm(pred-uv,axis=1)
    # Prevent repeated tile and rotation matches from voting multiple times.
    keep,src,dst = [],set(),set()
    for i in np.argsort(error):
        if depth[i]<=0 or not np.isfinite(error[i]) or error[i]>3*MAX_REPROJECT_PX:
            continue
        a,b = tuple(np.rint(uv[i]/MAX_REPROJECT_PX)),tuple(np.rint(xyz[i,:2]/5.))
        if a not in src and b not in dst:
            keep.append(i)
            src.add(a)
            dst.add(b)
    if not keep:
        return None
    return xyz[keep],uv[keep]


class MapWindow:
    """Marginalize past states by forward Gaussian elimination, consuming a batch once."""
    def __init__(self,imu,noise,ext,origin,surface,camera,horizon,dsm_sigma,partial=False):
        self.partial = partial
        self.imu,self.noise,self.ext,self.origin = imu,noise,ext,origin
        self.surface,self.camera,self.horizon = surface,camera,horizon
        self.dsm_sigma = dsm_sigma
        self.frames = []

    def collect(self,groups,state):
        self.frames = [f for f in self.frames if 0<state.t-f[0].t<=self.horizon
                       and f[0].last==state.last and f[0].last_vo==state.last_vo]
        pts = select(groups,self.surface,state,self.ext,self.origin,self.camera)
        log = dict(reason="no_support",points=0)
        if pts is None:
            return None,log
        xyz,uv = pts
        log.update(points=len(uv),reason="collect")
        self.frames.append((state.clone(),xyz,uv))
        if len(self.frames)<2 or len(uv)<2:
            return None,log
        xy = np.vstack([x[:,:2] for _,x,_ in self.frames])
        image = np.vstack([u for _,_,u in self.frames])
        size = np.array([self.camera["width"],self.camera["height"]])
        cells = np.unique(np.floor(3*image/size),axis=0)
        area = cv2.contourArea(cv2.convexHull(image.astype(np.float32)))/np.prod(size)
        narrow = len(cells)<MIN_GRID_CELLS or area<MIN_HULL_COVERAGE
        if ((narrow and not self.partial) or len(np.unique(np.rint(xy/5.),axis=0))<2*MIN_GRID_CELLS):
            return None,dict(log,reason="coverage")
        log["narrow"] = bool(narrow)
        result = self.solve(narrow)
        log.update(times=[s.t for s,_,_ in self.frames],total=len(xy))
        if result is None:
            return None,dict(log,reason="validation")
        self.frames.clear()
        return result,dict(log,reason="partial_update")

    def solve(self,narrow=False):
        s = self.frames[0][0].clone()
        for ref,xyz,uv in self.frames:
            if ref.t>s.t:
                s.predict(self.imu,ref.t,self.noise)
            p,H,depth = project(xyz,s,self.ext,self.origin,self.camera)
            if np.any(depth<=0):
                return None
            err = uv-p
            norm = np.linalg.norm(err,axis=1)
            # Heavy-tailed pixel residuals and DSM height uncertainty.
            var = MAX_REPROJECT_PX**2+norm**2
            R = np.diag(np.repeat(var,2))
            for i,h in enumerate(H):
                R[2*i:2*i+2,2*i:2*i+2] += self.dsm_sigma**2*np.outer(h[:,2],h[:,2])
            H = H.reshape(-1,15)
            residual = err.ravel()
            if narrow:
                # Keep only directions with more visual precision than the inertial prior.
                L = np.linalg.cholesky(R)
                W = np.linalg.solve(L,H)
                U,sigma,_ = np.linalg.svd(W@np.linalg.cholesky(s.cov),full_matrices=False)
                axes = U[:,sigma>1.]
                if not axes.shape[1]:
                    return None
                residual = axes.T@np.linalg.solve(L,residual)
                H = axes.T@W
                R = np.eye(axes.shape[1])
            K = np.linalg.solve(H@s.cov@H.T+R,H@s.cov).T
            dx = K@residual
            if not np.isfinite(dx).all() or dx@np.linalg.solve(s.cov,dx)>MAX_NIS:
                return None
            s._apply(dx,K,R,ref.t,h_mat=H,update_visual_time=False)
            after = project(xyz,s,self.ext,self.origin,self.camera)[0]
            if np.median(np.linalg.norm(uv-after,axis=1))>=np.median(norm):
                return None
        return s
