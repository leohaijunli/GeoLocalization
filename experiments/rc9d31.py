"""D3.1 causal map ambiguity check on top of D3 LK-Huber."""
from unittest.mock import patch
import cv2
import numpy as np
from experiments.rc9d3 import matcher, replay, solver, CASE, OUT, RANSAC, LM, save
from experiments.rc9d3_score import compare

MODE='d31'
FOLDER=OUT/MODE


def attenuate(info,delta):
    # Add the covariance of two equally likely poses without inverting a weak matrix.
    a=np.asarray(info,float)
    w=np.asarray(delta,float)*0.5
    b=a@w
    result=a-np.outer(b,b)/(1+w@b)
    return (result+result.T)*.5


def check(a,surface,cam,bounds,gate,q,prior):
    z,good=surface.heights(a[:,2:])
    origin=np.r_[bounds[:2],0.]
    x=np.column_stack((a[good,2:],z))-origin
    u=np.ascontiguousarray(a[good,:2],float)
    k,dist=np.array(cam['K']),np.array(cam['dist'])
    ok,_,_,ii=RANSAC(x,u,k,dist,iterationsCount=2500,reprojectionError=gate,
                      confidence=.999,flags=cv2.SOLVEPNP_AP3P)
    if not ok:
        return dict(action='failed')
    X,U=x[ii.ravel()],u[ii.ravel()]
    size=np.array([cam['width'],cam['height']])
    hull=cv2.convexHull(np.float32(U))
    area=cv2.contourArea(hull)/np.prod(size)
    cells=len(np.unique(np.clip(np.floor(3*U/size),0,2),axis=0))
    centre=cv2.pointPolygonTest(hull,k[:2,2].tolist(),False)>=0
    poses=[]
    for flag in (cv2.SOLVEPNP_EPNP,cv2.SOLVEPNP_SQPNP):
        ok,r,t=cv2.solvePnP(X,U,k,dist,flags=flag)
        if not ok:
            return dict(action='failed')
        r,t=LM(X,U,k,dist,r,t)
        R=cv2.Rodrigues(r)[0].T
        poses.append((origin-R@t.ravel(),R))
    (p,R),(other,S)=poses
    local=(X+origin-p)@R
    J=cv2.projectPoints(local,np.zeros(3),np.zeros(3),k,dist)[1][:,:6]
    A,B=J[:,:3],J[:,3:]
    sv=np.linalg.svd(B-A@np.linalg.lstsq(A,B,rcond=None)[0],compute_uv=False)
    weak=1/max(sv[-1],1e-12)
    delta=np.r_[other-p,cv2.Rodrigues(R.T@S)[0].ravel()]
    gap=np.linalg.norm(delta[:3])
    angle=np.degrees(np.linalg.norm(delta[3:]))
    poor=area<.15 or cells<4 or not centre or weak>1.5
    split=gap>10 or angle>1.5
    action='keep'
    dp=dr=None
    if prior is not None:
        dp=np.linalg.norm(np.asarray(q['enu_m'])-prior.position_m)
        dr=np.degrees(np.linalg.norm(cv2.Rodrigues(prior.rotation_world_camera.T@q['r_world_camera'])[0]))
    if poor and split and q.get('info_6x6') is not None and prior is not None and (dp>5 or dr>.75):
        q['info_6x6']=attenuate(q['info_6x6'],delta).tolist()
        action='downweight'
    return dict(action=action,raw=len(U),hull=area,cells=cells,centre=centre,weak=weak,
                gap=gap,angle=angle,prior_m=dp,prior_deg=dr,poor=poor,split=split)


def run():
    FOLDER.mkdir(parents=True,exist_ok=True)
    visual=replay.Capture.visual_row
    original=matcher._solve_pnp_attempt
    log=[]
    def guarded(self,*args,**kwargs):
        pairs=[]
        def observe(source,xy,surface,camera,bounds,*rest,**kw):
            fit=original(source,xy,surface,camera,bounds,*rest,**kw)
            if fit.pose is not None:
                pairs.append((fit.pose.easting_northing_height,np.column_stack((source,xy)),
                              surface,camera,bounds,kw.get('max_reproject_px',matcher.MAX_REPROJECT_PX)))
            return fit
        with patch.object(matcher,'_solve_pnp_attempt',observe):
            row=visual(self,*args,**kwargs)
        seen=set()
        for n,q in enumerate([row.get('camera_pose')]+list(row.get('candidates') or [])):
            if not q or 'enu_m' not in q or id(q) in seen:
                continue
            seen.add(id(q))
            result=dict(action='unmatched')
            for p,*inputs in pairs:
                if np.linalg.norm(np.asarray(p)-q['enu_m'])<1e-5:
                    result=check(*inputs,q,kwargs.get('prior'))
                    break
            log.append(dict(frame=row['frame'],candidate=n,**result))
            if result['action']=='downweight':
                print('D31',log[-1],flush=True)
        return row
    with solver('lk_huber'),patch.object(replay.Capture,'visual_row',guarded):
        replay.run(30,'fixed',65,'d1c',long_case=CASE,output_dir=FOLDER)
    keys=dict.fromkeys(k for r in log for k in r)
    save('guard.csv',[{**keys,**r} for r in log],FOLDER)
    compare(MODE)


if __name__=='__main__':
    run()
