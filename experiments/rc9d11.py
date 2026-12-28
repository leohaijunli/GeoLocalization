"""D1.1 startup refit ablation. Only the live state changes, never published rows."""
from dataclasses import replace
import numpy as np
from experiments.rc9c import correct_position
from trailfix.core.filter import BASE_R_POSE, RobustFilter, initial_velocity
from trailfix.core.online_refit import VelocityRefitOnlineLocalizer


def replace_velocity(normal, rebuilt):
    # This diagnostic reset has no estimated cross-covariance between branches.
    # Use a block diagonal approximation, retaining the full non-velocity block.
    normal.v[:] = rebuilt.v
    normal.cov[3:6,:] = 0.
    normal.cov[:,3:6] = 0.
    normal.cov[3:6,3:6] = rebuilt.cov[3:6,3:6]
    return normal


class Trial(VelocityRefitOnlineLocalizer):
    def __init__(self, cfg, variant, ext, origin, hz):
        super().__init__(replace(cfg,enable_refit=False) if variant=='d11b' else cfg)
        self.variant, self.arm, self.origin, self.hz = variant, ext, origin, hz
        self.history, self.events = [], []

    def remember(self, t, camera):
        if self.history and t <= self.history[-1][0]:
            raise ValueError('Out-of-order PnP fix')
        self.history.append((float(t), np.asarray(camera)-self.origin))

    def _try_refit_velocity(self, fix, imu, noise, target_t, **kw):
        result = super()._try_refit_velocity(fix,imu,noise,target_t,**kw)
        if not result[0] or self.variant not in ('d11c','d11d'):
            return result
        _, rebuilt, nis, weight, method = result
        seeds = self._seed_fixes
        event = dict(t=float(fix.t), method=method, replayed=0, rejected=0, selected=False)
        self.events.append(event)
        if self.variant=='d11d':
            ok, normal, _, _ = self.buffer.apply_delayed_fix(fix,imu,noise,current_t=target_t,**kw)
            if not ok:
                event['normal_failed']=True
                self._seed_fixes.pop()
                return False,None,float('inf'),0.,None
            event['dv_mps']=float(np.linalg.norm(normal.v-rebuilt.v))
            return True,replace_velocity(normal,rebuilt),nis,weight,method

        # Use the same seed estimate and variance floor as the original refit.
        # Insert the measured camera centres once in each fresh reconstruction.
        velocity,_ = initial_velocity([s[0] for s in seeds],imu)
        state = RobustFilter(seeds[0][0],velocity)
        probe = state.clone()
        probe.predict(imu,seeds[1][0].t,noise)
        floor = np.diag(probe.cov)[3:6]
        for sf,sr,si in seeds[1:]:
            for t,xyz in self.history:
                if state.t < t < sf.t:
                    state.predict(imu,t,noise)
                    residual = xyz-state.p-state.r@self.arm[:3,3]
                    update = correct_position(state,residual,self.arm,self.hz)
                    event['replayed' if update['reason']=='accepted' else 'rejected'] += 1
            state.predict(imu,sf.t,noise)
            if si is not None:
                ok,nis,weight,_ = state.correct_information(sf,si)
            else:
                ok,nis,weight = state.robust_correct(sf, BASE_R_POSE if sr is None else sr)
            if not ok or not np.isfinite(nis):
                event['seed_failed']=True
                self._seed_fixes.pop()
                return False,None,float('inf'),0.,None
        state.cov[3:6,3:6] += np.diag(np.maximum(0.,floor-np.diag(state.cov)[3:6]))
        if target_t > state.t:
            state.predict(imu,target_t,noise)
        return True,state,nis,weight,method

    def apply_delayed_fix(self,*args,**kw):
        count, n = self.refit_count, len(self.events)
        result = super().apply_delayed_fix(*args,**kw)
        if len(self.events)>n:
            self.events[-1]['selected'] = self.refit_count>count
        return result


if __name__=='__main__':
    import argparse
    from experiments.rc9a3 import run
    groups = ('d11b','d11c','d11d','d11a')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--groups',nargs='+',choices=groups,default=groups)
    for group in parser.parse_args().groups:
        print('LTC trial',group,flush=True)
        run(30,'fixed',31,group)
