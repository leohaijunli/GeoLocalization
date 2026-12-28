"""RC9-B2. Frame-to-frame velocity innovation from shared LK tracks and terrain depth."""
import cv2
import numpy as np
from trailfix.core.filter import H_VEL

MIN=20


def rays(uv,cam,rotation):
    xy=cv2.undistortPoints(np.ascontiguousarray(uv,dtype=float).reshape(-1,1,2),
                            np.asarray(cam['K'],float),np.asarray(cam['dist'],float))
    v=np.column_stack((xy.reshape(-1,2),np.ones(len(xy)))) @ rotation.T
    return v/np.linalg.norm(v,axis=1)[:,None]


def velocity_residual(old,current,before,now,surface,cam,dt):
    """Change in endpoint velocity from the observed minus predicted mean motion.

    Intersect previous rays with DSM elevation only. Fixed world XY is used as a
    track identity and height lookup, never as an absolute position observation.
    Camera centres include the lever arm and both rotations come from the IMU.
    """
    if not .01<dt<.12:
        return None,'gap'
    if len(current)<MIN:
        return None,'few'
    lookup={tuple(r[2:]):r[:2] for r in old}
    prev=np.array([lookup[tuple(r[2:])] for r in current])
    z,mask=surface.heights(current[:,2:4])
    if len(z)<MIN:
        return None,'terrain'
    a=rays(prev[mask],cam,before['r_world_camera'])
    b=rays(current[mask,:2],cam,now['r_world_camera'])
    d=now['enu_m']-before['enu_m']
    ok=(a[:,2]<-.3)&(b[:,2]<-.3)&(before['enu_m'][2]-z>65)&(before['enu_m'][2]-z<850)
    if ok.sum()<MIN:
        return None,'depth'
    a,b,z=a[ok],b[ok],z[ok]
    lengths=(z-before['enu_m'][2])/a[:,2]
    rel=a*lengths[:,None]-d
    # Solve in velocity units. Only two transverse constraints per ray.
    proj=np.eye(3)-b[:,:,None]*b[:,None,:]
    rhs=np.einsum('nij,nj->ni',proj,rel)/dt
    f=float(cam['K'][0][0])
    scale=max(.35,.35*np.median(lengths)/(f*dt))
    weights=np.ones(len(rhs))
    for _ in range(4):
        normal=np.average(proj,axis=0,weights=weights)
        if np.linalg.eigvalsh(normal)[0]<.002:
            return None,'geometry'
        dv=np.linalg.solve(normal,np.average(rhs,axis=0,weights=weights))
        err=np.linalg.norm(rhs-proj@dv,axis=1)
        weights=np.minimum(1.,1.5*scale/np.maximum(err,1e-8))
    count=int(sum(err<=2.5*scale))
    if count<MIN or count<.6*len(err) or not np.isfinite(dv).all():
        return None,'residual'
    # Cap effective independent points and inflate for temporally shared tracks.
    var=(.7**2+max(scale,np.median(err))**2/min(8,count)) * max(1.,.2/dt)
    return (dv,var*np.linalg.inv(normal),count),'candidate'


def apply_velocity(state,measurement,*,velocity_only=False):
    dv,noise,count=measurement
    s=state.cov[3:6,3:6]+noise
    nis=float(dv@np.linalg.solve(s,dv))
    log=dict(nis=nis,dv=dv.tolist(),support=count)
    if not 0<=nis<=11.345:
        return dict(log,reason='innovation')
    gain=np.linalg.solve(s,H_VEL@state.cov).T
    if velocity_only:
        # Schmidt-style constrained gain. Keep the other state means and their
        # marginal covariance unchanged in this correction; Joseph update keeps
        # cross covariance consistent with the constrained gain.
        gain[:3]=0.
        gain[6:]=0.
    state._apply(gain@dv,gain,noise,state.t,h_mat=H_VEL,update_visual_time=False)
    state.last_vo=state.t
    return dict(log,reason='accepted')


if __name__=='__main__':
    import argparse
    from experiments.rc9a3 import run
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--control',action='store_true')
    mode.add_argument('--velocity-only',action='store_true')
    parser.add_argument('--seconds',type=int,choices=range(1,32),default=31)
    args=parser.parse_args()
    variant='bcontrol' if args.control else ('bonly' if args.velocity_only else 'bvelocity')
    run(30,'fixed',args.seconds,variant)
