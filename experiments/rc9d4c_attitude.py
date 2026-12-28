"""D4C attitude experiments. Reference data is accessible only to the INS0 control."""
import csv
from unittest.mock import patch
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from experiments.rc9d3 import CASE,HOME,load,matcher,LM
from lab.ltc.ltc_visual_recall import NED_TO_ENU
from trailfix.core.filter import log_so3,exp


def initial_attitude(stamp):
    # Read the nearest time-tagged quaternion only. Do not pass a reference trajectory.
    prev=None
    with (HOME/'long_assets'/f'ins-slice-{CASE}.csv').open() as f:
        for row in csv.DictReader(f):
            d=int(row['timestamp'])-stamp
            if d>=0:
                if prev is not None and -prev[0]<=d:
                    d,row=prev
                if abs(d)>5000:
                    raise ValueError('No synchronized initial attitude')
                quat=[float(row['quat.'+i]) for i in 'xyzw']
                ext=np.array(load(HOME/CASE/'extrinsics.json')['T_bc'])
                return NED_TO_ENU@Rotation.from_quat(quat).as_matrix()@ext[:3,:3],d
            prev=d,row
    raise ValueError('Missing initial quaternion')


def fix_position(pose,source,xy,surface,cam,ref):
    z,good=surface.heights(xy)
    xyz=np.column_stack((xy[good],z))
    p=np.array(pose['enu_m'])
    rot=np.array(pose['r_world_camera'])
    k,dist=np.array(cam['K']),np.array(cam['dist'])
    def error(q,R):
        rays=(xyz-q)@R
        return cv2.projectPoints(rays,np.zeros(3),np.zeros(3),k,dist)[0].reshape(-1,2)-source[good]
    keep=np.linalg.norm(error(p,rot),axis=1)<=8.
    assert keep.sum()==pose['inliers']
    result=least_squares(lambda dp:error(p+dp,ref)[keep].ravel(),np.zeros(3))
    q=p+result.x
    err=np.linalg.norm(error(q,ref)[keep],axis=1)
    if not result.success or not np.isfinite(q).all() or np.any(((xyz[keep]-q)@ref)[:,2]<=0):
        raise ValueError('Invalid fixed-attitude position')
    info=dict(action='fixed_rotation',support=int(keep.sum()),shift_m=np.linalg.norm(result.x),
              angle_deg=np.degrees(np.linalg.norm(log_so3(ref.T@rot))),median_px=np.median(err))
    # The initial filter uses the nominal seed covariance. Remove the old pose information.
    pose.update(enu_m=q.tolist(),r_world_camera=ref.tolist(),median_px=float(np.median(err)))
    pose.pop('info_6x6',None)
    return info


def soft_pose(xyz,uv,k,dist,r,t,prior,sigma):
    rv,tv=LM(xyz,uv,k,dist,r,t)
    R=cv2.Rodrigues(rv)[0].T
    p=-R@tv.ravel()
    def residual(x):
        rot=R@exp(x[3:])
        rays=(xyz-p-x[:3])@rot
        px=cv2.projectPoints(rays,np.zeros(3),np.zeros(3),k,dist)[0].reshape(-1,2)
        return np.r_[(px-uv.reshape(-1,2)).ravel()/4.,log_so3(prior.T@rot)/sigma]
    fit=least_squares(residual,np.zeros(6),max_nfev=15)
    if not fit.success or not np.isfinite(fit.x).all():
        return rv,tv
    rcw=(R@exp(fit.x[3:])).T
    return cv2.Rodrigues(rcw)[0],(-rcw@(p+fit.x[:3])).reshape(3,1)


def constrain(mode,original,args,kw,log):
    search,frame,gray,refs,model,surface,cam,bounds=args
    prior=kw.get('prior')
    if mode=='d4c4':
        if prior is None:
            return original(*args,**kw)
        sigma=float(np.clip(prior.heading_sigma_deg,.5,3.))
        calls=[]
        def refine(*a):
            calls.append(1)
            return soft_pose(*a,prior.rotation_world_camera,np.deg2rad(sigma))
        # Restrict to map PnP. Keep image-only information for downstream gating.
        with patch.object(cv2,'solvePnPRefineLM',refine):
            row=original(*args,**kw)
        log.append(dict(frame=frame['frame'],action='soft',sigma_deg=sigma,solves=len(calls),
                        visual=int(row.get('camera_pose') is not None)))
        return row
    if mode!='d4c_ins0':
        raise ValueError(mode)
    if search.count:
        return original(*args,**kw)
    original_fit=matcher._solve_pnp_attempt
    matches=[]
    def collect(source,xy,*a,**kwargs):
        fit=original_fit(source,xy,*a,**kwargs)
        if fit.pose is not None:
            matches.append((fit.pose.easting_northing_height,source,xy))
        return fit
    with patch.object(matcher,'_solve_pnp_attempt',collect):
        row=original(*args,**kw)
    pose=row['camera_pose']
    ref,offset=initial_attitude(frame['timestamp_us'])
    for p,source,xy in matches:
        if np.linalg.norm(np.array(p)-pose['enu_m'])<1e-5:
            info=fix_position(pose,source,xy,surface,cam,ref)
            row.update(candidates=[],status='visual_fix')
            log.append(dict(frame=frame['frame'],offset_us=offset,**info))
            print('INS0',log[-1],flush=True)
            return row
    raise RuntimeError('Missing original map inliers')
