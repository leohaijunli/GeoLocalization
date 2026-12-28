"""E4 controlled startup tests on the frozen E3-B water and forest clips."""
import argparse
from unittest.mock import patch
import numpy as np
from experiments import rc9e3 as base, rc9e3_forest as forest, rc9e2 as water
from experiments.rc9e import OUT, CASES, src, offline, pnp, rc9a3, rc9_long_score
from experiments.rc9d1_score import save
from trailfix.core.filter import exp

SIGMA=np.array([.1,.1,1.])
BIAS_STD=.08  # residual gyro uncertainty in deg/s, as in preflight D5D
END={'A':5.,'B':10.}

def sigmas(mode,t,cov):
    # Allow sub-ms jitter on nominal integer-second map epochs.
    if mode=='A':
        return SIGMA.copy() if t<=5.001 else np.full(3,np.inf)
    if t>=9.999:
        return np.full(3,np.inf)
    return np.rad2deg(np.sqrt(np.diag(cov)[:3]))/np.cos(t*np.pi/20)


class StartupPrior(base.Single):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        self.imu=self.load(base.DATA/'imu.csv',self.t0)
        noise=src.load(base.DATA/'imu_noise.json')
        self.q=np.diag(np.repeat([noise['gyroscope_noise_density'],
                                  noise['gyroscope_random_walk']],3)**2)
        self.cov=np.diag(np.deg2rad(np.r_[SIGMA,[BIAS_STD]*3])**2)
        self.rot=self.initial.copy()
        self.stamp=self.t0
        self.log=[]

    def body(self,stamp):
        if stamp<self.stamp:
            raise ValueError('Non-causal prior')
        t=(stamp-self.t0)*1e-6
        if t<=END[self.mode]+.001 and stamp>self.stamp:
            for dt,w,_ in self.imu.intervals((self.stamp-self.t0)*1e-6,t):
                step=exp(w*dt)
                self.rot=self.rot@step
                F=np.eye(6)
                F[:3,:3]=step.T
                F[:3,3:]=-np.eye(3)*dt
                self.cov=F@self.cov@F.T+self.q*dt
        self.stamp=stamp
        self.sigma=sigmas(self.mode,t,self.cov)
        active=bool(np.isfinite(self.sigma).all())
        self.log.append(dict(timestamp_us=stamp,seconds=t,active=int(active),
            roll_deg=self.sigma[0],pitch_deg=self.sigma[1],yaw_deg=self.sigma[2]))
        return self.rot if active else self.states[stamp]

    def refine(self,*args):
        with patch.object(pnp,'SIGMA_DEG',tuple(self.sigma)):
            return base.original_refine(*args)


def run(key,mode):
    case=CASES[key]
    name='E4-'+mode
    data=src.HOME/case.name
    folder=OUT/case.name/name
    folder.mkdir(exist_ok=True)
    validate=forest.validate if key=='forest' else water.validate
    baseline=src.load(folder.parent/'E3-B'/'protocol.json')
    protocol=validate()
    for k in ('baseline','case','mode','files'):
        assert baseline[k]==protocol[k]
    assert baseline['runner']==src.fingerprint(src.ROOT/'experiments/rc9e3.py')
    protocol.pop('imu_updates')
    with patch.multiple(base,CASE=case,DATA=data,REF=src.HOME/'long_assets'/f'ins-slice-{case.name}.csv'):
        att=StartupPrior(mode)
        assert att.bias.tolist()==baseline['preflight_bias_rad_s']
        protocol.update(experiment=name,runner=src.fingerprint(src.ROOT/'experiments/rc9e4.py'),
            parent=baseline['runner'],preflight_bias_rad_s=att.bias.tolist(),sigma_deg=SIGMA.tolist(),
            end_s=END[mode],bias_std_deg_s=BIAS_STD,prior='first INS quaternion and calibrated gyro only',
            schedule='constant' if mode=='A' else 'propagated covariance with cosine taper')
        src.save(folder/'protocol.json',protocol)
        print(name,case.name,flush=True)
        with offline(),patch.object(rc9a3.g,'load_imu',att.load),patch.object(rc9a3,'view',att.view),patch.object(pnp,'refine',att.refine):
            pnp.run(att,name,case=case.name,destination=folder)
        validate()
        save('startup_prior.csv',att.log,folder)
        result=src.load(folder/(case.name+'_30hz_fixed_d1c.json'))
        assert result['summary']['experiment']==name and not result['summary']['known_start']
        att.score(folder,result['rows'])
        rc9_long_score.score(case,folder)
        print('COMPLETE',key,name,result['summary']['nav'],flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('case',choices=CASES)
    parser.add_argument('mode',choices=END)
    args=parser.parse_args()
    run(args.case,args.mode)
