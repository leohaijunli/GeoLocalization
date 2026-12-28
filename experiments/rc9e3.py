"""RC9-E3 water trials. Single ESKF, no recycled attitude residual in PnP."""
import argparse
import csv
from contextlib import ExitStack
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation
from experiments.rc9e2 import CASE,ROOT,FILE,BASE,validate,e
from experiments.rc9d1_score import save
from trailfix.core.filter import Filter,exp,skew,GRAVITY
from lab.ltc.ltc_visual_recall import NED_TO_ENU

DATA=e.src.HOME/CASE.name
REF=e.src.HOME/'long_assets'/f'ins-slice-{CASE.name}.csv'
predict_raw=Filter.predict
original_view=e.rc9a3.view
original_load=e.rc9a3.g.load_imu
original_refine=e.pnp.refine


def gravity_update(state, specific, rate):
    # Observation is the horizontal part of the measured specific force in ENU.
    # Right-local error dtheta and residual body accelerometer bias dba.
    a=state.r @ (specific-state.ba)
    v=abs(a[2]+GRAVITY[2])
    h=np.linalg.norm(a[:2])
    out=dict(time=state.t,vertical=v,horizontal=h,rate=rate,nis=None,accepted=0)
    if v>.45 or h>.5 or rate>.18:
        return out
    H=np.zeros((2,15))
    H[:,6:9]=(skew(-GRAVITY)@state.r)[:2]
    H[:,9:12]=state.r[:2]
    R=np.eye(2)*(.15**2+v*v+h*h+(2*rate)**2)
    S=H@state.cov@H.T+R
    out['nis']=float(a[:2]@np.linalg.solve(S,a[:2]))
    if out['nis']>9.21:
        return out
    K=np.linalg.solve(S,H@state.cov).T
    state._apply(K@a[:2],K,R,state.t,h_mat=H,update_visual_time=False)
    out['accepted']=1
    return out


class Single:
    def __init__(self):
        self.bc=np.array(e.src.load(DATA/'extrinsics.json')['T_bc'])[:3,:3]
        self.t0=e.src.load(DATA/'inputs.json')['camera']['frames'][0]['timestamp_us']
        with REF.open() as f:
            row=next(csv.DictReader(f))
        first=int(row['timestamp'])
        self.bias=e.ahrs.ground_bias(first,DATA)
        self.initial=NED_TO_ENU@Rotation.from_quat([float(row['quat.'+k]) for k in 'xyzw']).as_matrix()
        before=original_load(DATA/'imu.csv',self.t0)
        if round(before.t[0]*1e6)!=first-self.t0:
            raise ValueError('Initial time mismatch')
        for dt,w,_ in before.intervals(before.t[0],0.):
            self.initial=self.initial@exp((w-self.bias)*dt)
        self.states={}
        self.events={}

    def load(self,path,stamp):
        imu=original_load(path,stamp)
        imu.axes[:,:3]-=self.bias
        return imu

    def view(self,state,ext,origin):
        stamp=self.t0+round(state.t*1e6)
        self.states[stamp]=state.r.copy()
        return original_view(state,ext,origin)

    def body(self,stamp):
        self.first=stamp==self.t0
        return self.initial if self.first else self.states[stamp]

    def refine(self,*args):
        if self.first:
            return original_refine(*args)
        # Zero precision on attitude after startup; keep E2 pixel loss and solvers.
        with patch.object(e.pnp,'SIGMA_DEG',(np.inf,)*3):
            return original_refine(*args)

    def predict(self,state,imu,stop,noise):
        # Absolute epochs ensure cloned states and replayed intervals see the same updates.
        for tick in range(int(state.t*4)+1,int(stop*4)+1):
            t=tick/4
            predict_raw(state,imu,t,noise)
            # Rotate each sample into the body frame at the window end.
            delta=np.eye(3)
            force=np.zeros(3)
            rate=0.
            for dt,w,a in reversed(list(imu.intervals(t-.25,t))):
                delta=delta@exp(-(w-state.bg)*dt)
                force+=delta@a*dt
                rate+=np.linalg.norm(w-state.bg)*dt
            self.events[tick]=gravity_update(state,force*4,rate*4)
        if state.t<stop:
            predict_raw(state,imu,stop,noise)

    def score(self,folder,rows):
        stamps=np.array([r['timestamp_us'] for r in rows])
        attitude=Rotation.from_matrix(NED_TO_ENU.T@np.stack([self.states[t] for t in stamps]))
        truth=e.pnp.Attitude(REF,e.src.load(DATA/'extrinsics.json'))
        ref=truth.interp(stamps-truth.first)
        err=(attitude.as_euler('xyz',degrees=True)-ref.as_euler('xyz',degrees=True)+180)%360-180
        np.savetxt(folder/'attitude_errors.csv',np.column_stack((stamps,err)),delimiter=',',
                   header='timestamp_us,roll_deg,pitch_deg,yaw_deg',comments='',fmt=['%d']+['%.9f']*3)
        save('attitude_stats.csv',[dict(axis=axis,rmse_deg=np.sqrt(np.mean(a*a)),
            p95_deg=np.percentile(abs(a),95),max_deg=max(abs(a)),end_deg=a[-1])
            for axis,a in zip(('roll','pitch','yaw'),err.T)],folder)


def run(label):
    manifest=validate()
    adapter=Single()
    name='E3-'+label
    folder=ROOT/name
    folder.mkdir(exist_ok=True)
    manifest.pop('imu_updates')
    manifest.update(experiment=name,attitude='single ESKF',gravity=label=='C',
        preflight_bias_rad_s=adapter.bias.tolist(),prior='initial only',
        runner=e.src.fingerprint(e.src.ROOT/'experiments/rc9e3.py'))
    e.src.save(folder/'protocol.json',manifest)
    def propagate(state,imu,stop,noise):
        adapter.predict(state,imu,stop,noise)
    with ExitStack() as stack:
        stack.enter_context(e.offline())
        stack.enter_context(patch.object(e.rc9a3.g,'load_imu',adapter.load))
        stack.enter_context(patch.object(e.rc9a3,'view',adapter.view))
        stack.enter_context(patch.object(e.pnp,'refine',adapter.refine))
        if label=='C':
            stack.enter_context(patch.object(Filter,'predict',propagate))
        e.pnp.run(adapter,name,case=CASE.name,destination=folder)
    validate()
    data=e.src.load(folder/FILE)
    assert data['summary']['experiment']==name and not data['summary']['known_start']
    if label=='C':
        save('gravity.csv',list(adapter.events.values()),folder)
        print('Gravity',sum(r['accepted'] for r in adapter.events.values()),len(adapter.events))
    adapter.score(folder,data['rows'])
    e.rc9_long_score.score(CASE,folder)
    print('COMPLETE',name,data['summary']['nav'])

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('label',choices=['B','C'])
    run(parser.parse_args().label)
