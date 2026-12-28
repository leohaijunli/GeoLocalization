"""D5-C reference-attitude-aided benchmark. No reference position/velocity in estimation."""
import csv
from contextlib import contextmanager
from unittest.mock import patch
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation,Slerp
from experiments.rc9d4a import Startup,compare,replay,OUT,CASE,HOME,load
from experiments.rc9d3 import LM,RANSAC,save
from lab.ltc.ltc_visual_recall import NED_TO_ENU
from trailfix.core.filter import exp,log_so3

MODE='d5c'
SIGMA_DEG=(.1,.1,1.)


class Attitude:
    def __init__(self,path,extrinsics):
        with path.open() as f:
            data=[(int(row['timestamp']),*[float(row['quat.'+axis]) for axis in 'xyzw'])
                  for row in csv.DictReader(f)]
        times=np.array([a[0] for a in data],dtype=np.int64)
        if len(times)<2 or not np.all((np.diff(times)>0)&(np.diff(times)<=10001)):
            raise ValueError('INS quaternion timestamps out of order or missing')
        self.first=int(times[0])
        self.interp=Slerp(times-self.first,Rotation.from_quat(np.array(data)[:,1:]))
        self.bc=np.array(extrinsics['T_bc'])[:3,:3]

    def body(self,stamp):
        return NED_TO_ENU@self.interp(int(stamp)-self.first).as_matrix()


def refine(xyz,uv,k,dist,r,t,body,bc,lk):
    rv,tv=LM(xyz,uv,k,dist,r,t)
    R=cv2.Rodrigues(rv)[0].T
    p=-R@tv.ravel()
    sigma=np.deg2rad(SIGMA_DEG)
    def residual(x):
        rot=R@exp(x[3:])
        rays=(xyz-p-x[:3])@rot
        px=cv2.projectPoints(rays,np.zeros(3),np.zeros(3),k,dist)[0].reshape(-1,2)
        e=px-uv.reshape(-1,2)
        if lk:
            # Isotropic Huber with 4 pixel transition, as in D3.
            d=np.maximum(np.linalg.norm(e,axis=1)/2,1e-12)
            e=e/2*np.sqrt(np.where(d<=2,1.,(4*d-4)/d**2))[:,None]
        else:
            e=e/4
        # Local rotation error in aircraft axes, not camera axes.
        return np.r_[e.ravel(),log_so3(body.T@rot@bc.T)/sigma]
    fit=least_squares(residual,np.zeros(6),max_nfev=20)
    if not fit.success or not np.isfinite(fit.x).all():
        return rv,tv,False
    rcw=(R@exp(fit.x[3:])).T
    return cv2.Rodrigues(rcw)[0],(-rcw@(p+fit.x[:3])).reshape(3,1),True


def run(attitude=None, mode=MODE, *, case=CASE, destination=None):
    data=HOME/case
    seconds=len(load(data/'inputs.json')['camera']['frames'])-1
    folder=OUT/mode if destination is None else destination
    if attitude is None:
        if mode != MODE or case != CASE:
            raise ValueError("Explicit attitude source required")
        attitude=Attitude(HOME/'long_assets'/f'ins-slice-{CASE}.csv',load(data/'extrinsics.json'))
    window=Startup()
    window.name=mode
    window.handoff=True
    visual=replay.Capture.visual_row
    follow=replay.follow
    t0=load(data/'inputs.json')['camera']['frames'][0]['timestamp_us']
    log=[]
    @contextmanager
    def constraint(stamp,lk):
        body=attitude.body(stamp)
        audit=dict(timestamp_us=stamp,stage='lk' if lk else 'map',attempts=0,converged=0)
        def lm(*args):
            rv,tv,ok=refine(*args,body,attitude.bc,lk)
            audit['attempts']+=1
            audit['converged']+=int(ok)
            return rv,tv
        def ransac(*args,**kw):
            if lk:
                kw['flags']=cv2.SOLVEPNP_SQPNP
            return RANSAC(*args,**kw)
        with patch.object(cv2,'solvePnPRefineLM',lm),patch.object(cv2,'solvePnPRansac',ransac):
            yield audit
        log.append(audit)
    def keyframe(self,frame,*args,**kw):
        model=args[2]
        before=model.misses
        with constraint(int(frame['timestamp_us']),False) as audit:
            row=visual(self,frame,*args,**kw)
            audit['missing_pairs']=model.misses-before
            if audit['missing_pairs']:
                print('Missing pairs',frame['frame'],audit['missing_pairs'],flush=True)
            audit['pose']=int(row.get('camera_pose') is not None)
            return row
    def tracking(old,gray,tracks,before,now,surface,cam,bounds,t):
        with constraint(int(t0+round(t*1e6)),True) as audit:
            result=follow(old,gray,tracks,before,now,surface,cam,bounds,t)
            audit['missing_pairs']=0
            audit['pose']=int(result[1] is not None)
            return result
    with patch.object(replay.Capture,'visual_row',keyframe),patch.object(replay,'follow',tracking):
        replay.run(30,'fixed',seconds,'d1c',long_case=case,output_dir=folder,window=window)
    save('attitude_audit.csv',log,folder)
    if destination is None:
        compare(mode)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--cache-only',action='store_true')
    if parser.parse_args().cache_only:
        from experiments.rc9_readonly import offline
        with offline():
            run()
    else:
        run()
