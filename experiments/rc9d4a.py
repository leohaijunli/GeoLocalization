"""Causal D4-A startup batch, with a separate ideal initial position control."""
import argparse
import numpy as np
from scipy.optimize import least_squares
from experiments.rc9d3 import replay,solver,OUT,CASE,HOME,load
from experiments.rc9d3_score import compare
from trailfix.core.filter import exp,log_so3,GRAVITY,preintegrate,RobustFilter,Fix
from experiments.geofusion import body_fix


def terminal_covariance(fit,p,v,R,t,imu,noise):
    # The robust least-squares Jacobian is in additive rotation-vector coordinates.
    # Transform its covariance to the filter's right-local attitude coordinates.
    _,sv,vt=np.linalg.svd(fit.jac,full_matrices=False)
    if sv[-1]<=sv[0]*1e-10:
        return None
    root=vt.T/sv
    theta=fit.x[6:]
    eps=1e-6
    jr=np.column_stack([log_so3(exp(theta).T@exp(theta+eps*axis))/eps for axis in np.eye(3)])
    root[6:]=jr@root[6:]
    initial=RobustFilter(Fix(0.,p,R),v)
    initial.cov[:9,:9]=root@root.T
    initial.predict(imu,t,noise)
    cov=(initial.cov+initial.cov.T)*.5
    if np.isfinite(cov).all() and np.linalg.eigvalsh(cov).min()>0:
        return cov
    return None


class Startup:
    def __init__(self,start=None):
        self.start=start
        self.name='d4a' if start is None else 'd4a_known'
        self.fixes=[]
        self.v0=None
        self.handoff=False

    def boot(self,state):
        self.v0=state.v.copy()
        self.tb=state.t

    def update(self,loc,pose,t,imu,ext,origin,row):
        s=loc.state
        if t>5.001 or pose is None or abs(s.last-t)>1e-6:
            return
        f=body_fix(pose,t,ext,origin)
        if not self.fixes and t!=0:
            return
        if np.linalg.norm(s.p-f.p)>20:
            return
        self.fixes.append(f)
        seed=self.fixes[0]
        p0=seed.p if self.start is None else self.start-origin
        if not t:
            if hasattr(self,'first'):
                row['first_search']=self.first
            if self.start is not None:
                s.p[:]=p0
                loc.buffer.record(s)
                row['known_start']=True
            return
        if self.v0 is None:
            return
        # Preintegrate in the first body frame. Remove world gravity before rotation.
        def delta(dt):
            if dt==0:
                return np.zeros(3),np.zeros(3),np.eye(3)
            dp,dv,dr=preintegrate(imu,np.eye(3),0.,dt)
            return dp-.5*GRAVITY*dt**2,dv-GRAVITY*dt,dr
        data=[(m,*delta(m.t)) for m in self.fixes]
        _,dv,_=delta(self.tb)
        v0=self.v0-seed.r@dv-GRAVITY*self.tb
        def unpack(x):
            return p0+x[:3],v0+x[3:6],seed.r@exp(x[6:])
        def residual(x):
            p,v,R=unpack(x)
            res=[x[3:6]/[1.5,1.5,2.]]
            if self.start is not None:
                res.append(x[:3]/.25)
            for m,d,_,dr in data:
                pred=p+v*m.t+R@d+.5*GRAVITY*m.t**2
                res.extend([(pred-m.p)/[7.,7.,4.],log_so3((R@dr).T@m.r)/np.deg2rad(1.5)])
            return np.concatenate(res)
        fit=least_squares(residual,np.zeros(9),loss='soft_l1',max_nfev=35)
        p,v,R=unpack(fit.x)
        if not fit.success or np.linalg.norm(v)>70 or np.linalg.norm(fit.x[6:])>.15:
            row['window_skip']=True
            return
        m,d,dv,dr=data[-1]
        new_p=p+v*t+R@d+.5*GRAVITY*t*t
        new_v=v+R@dv+GRAVITY*t
        row['window']=dict(n=len(data),pre_velocity=s.v.tolist(),pre_position=(s.p+origin).tolist(),
                           delta_v=float(np.linalg.norm(new_v-s.v)),cost=float(fit.cost))
        # Independent batch restart, no second correction with the latest map fix.
        s.p[:],s.v[:],s.r[:]=new_p,new_v,R@dr
        s.ba[:]=0.
        s.bg[:]=0.
        s.cov=RobustFilter(Fix(t,s.p,s.r),s.v).cov
        if self.handoff and abs(t-5.)<.001:
            cov=terminal_covariance(fit,p,v,R,t,imu,self.noise)
            if cov is not None:
                s.cov=cov
                row['handoff_std']=np.sqrt(np.diag(cov)).tolist()
                print('Handoff std',row['handoff_std'][:9],flush=True)
        loc.buffer.record(s)
        print(self.name,round(t,3),len(data),np.round(s.v,2),flush=True)


def start_position(stamp):
    import csv
    from experiments.rc9a2 import height_transform,OLD,GEOID_NAME
    prev=None
    with (HOME/'long_assets'/f'ins-slice-{CASE}.csv').open() as f:
        for row in csv.DictReader(f):
            ts=int(row['timestamp'])
            xyz=np.array([float(row['longitude']),float(row['latitude']),
                          float(row['altitude'])+float(row['undulation'])])
            if ts>=stamp:
                if prev is None or not 0<ts-prev[0]<=10001:
                    raise ValueError('Missing initial position bracket')
                xyz=prev[1]+(xyz-prev[1])*((stamp-prev[0])/(ts-prev[0]))
                return np.array(height_transform(OLD/GEOID_NAME).transform(*xyz,errcheck=True))
            prev=ts,xyz
    raise ValueError('Missing initial position')


def run(known=False,handoff=False):
    if known and handoff:
        raise ValueError('The handoff control uses no position prior')
    start=None
    if known:
        stamp=load(HOME/CASE/'inputs.json')['camera']['frames'][0]['timestamp_us']
        start=start_position(stamp)
    window=Startup(start)
    if handoff:
        window.name='d4a_cov'
        window.handoff=True
    with solver('lk_huber'):
        replay.run(30,'fixed',65,'d1c',long_case=CASE,output_dir=OUT/window.name,window=window)
    compare(window.name)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--known',action='store_true')
    parser.add_argument('--handoff',action='store_true')
    run(**vars(parser.parse_args()))
