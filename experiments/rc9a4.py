"""A4 directional bearing constraints for rejected LK/PnP frames."""
import cv2
import numpy as np
from trailfix.core.dsm_vo import solve_translation_given_rotation
from trailfix.core.matcher import MIN_INLIERS, MAX_REPROJECT_PX, MAX_MEDIAN_PX
from experiments.rc9a2 import project


def recover(tracks, pred, surface, cam, bounds):
    """Solve only translation conditional on propagated camera attitude."""
    if len(tracks)<MIN_INLIERS:
        return None
    z, valid=surface.heights(tracks[:,2:4])
    if len(z)<MIN_INLIERS:
        return None
    uv=tracks[valid,:2]
    center=pred['enu_m']
    local=np.column_stack((tracks[valid,2:4],z))-center
    rot=pred['r_world_camera']
    k=np.asarray(cam['K'],float)
    norm=cv2.undistortPoints(uv.reshape(-1,1,2),k,np.asarray(cam['dist'],float)).reshape(-1,2)
    rays=np.column_stack((norm,np.ones(len(norm))))@rot.T
    rays/=np.linalg.norm(rays,axis=1)[:,None]
    depth=(local@rot)[:,2]
    scale=np.median(depth)/np.mean([k[0,0],k[1,1]])
    if not scale>0:
        return None
    shift,_,_=solve_translation_given_rotation(local,rays,inlier_thresh_m=scale*MAX_REPROJECT_PX,max_iters=32)
    if shift is None or not np.linalg.norm(shift)<=12:
        return None
    pos=center+shift
    if not (bounds[0]<=pos[0]<=bounds[2] and bounds[1]<=pos[1]<=bounds[3]
            and 65<pos[2]-np.median(z)<850):
        return None
    pose=dict(enu_m=pos.tolist(),r_world_camera=rot.tolist())
    err=np.linalg.norm(project(local+center,pose,cam)-uv,axis=1)
    ok=(err<=MAX_REPROJECT_PX)&((local-shift)@rot[:,2]>0)
    count=int(ok.sum())
    if count<MIN_INLIERS or count<.5*len(tracks):
        return None
    median=float(np.median(err[ok]))
    if median>MAX_MEDIAN_PX:
        return None
    good=uv[ok]
    grid=np.floor(good*3/[cam['width'],cam['height']])
    if len(np.unique(grid,axis=0))<3:
        return None
    # Eigenvectors of perpendicular-ray normal matrix. Reject weak axis.
    normal=np.eye(3)-rays[ok].T@rays[ok]/count
    values,vectors=np.linalg.eigh(normal)
    keep=values>.15
    if keep.sum()<2:
        return None
    mask=np.zeros(len(tracks),bool)
    mask[valid]=ok
    pose.update(inliers=count,median_px=median)
    return pose,mask,vectors[:,keep].T,values[keep],float(np.median(depth[ok]))


def partial(state, shift, axes, strength, depth, ext):
    """One conservative projected camera-position correction, leaving absolute fix age intact."""
    from trailfix.core.filter import skew
    h=np.zeros((len(axes),15))
    h[:,:3]=axes
    h[:,6:9]=-axes@state.r@skew(ext[:3,3])
    # Attitude-conditioned estimate: inflate uncertainty for shared pose and map.
    variance=9+depth**2*max(np.linalg.eigvalsh(state.cov[6:9,6:9])[-1],np.deg2rad(.5)**2)
    noise=np.diag(variance/strength)
    res=axes@shift
    S=h@state.cov@h.T+noise
    if not res@np.linalg.solve(S,res)<9.21:
        return False
    gain=np.linalg.solve(S,h@state.cov).T
    state._apply(gain@res,gain,noise,state.t,h_mat=h,update_visual_time=False)
    return True
