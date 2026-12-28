import unittest
import numpy as np
from experiments.rc9d11 import Trial, replace_velocity
from trailfix.core.filter import Fix, RobustFilter
from trailfix.core.online_refit import RefitOnlineConfig


class RefitTests(unittest.TestCase):
    def test_velocity_reset(self):
        state = RobustFilter(Fix(0.,np.zeros(3),np.eye(3)),np.zeros(3))
        state.cov[0,3] = state.cov[3,0] = .5
        other = state.clone()
        other.p[:] = 5.
        other.v[:] = 2.
        other.cov[3:6,3:6] *= 2
        normal = replace_velocity(state.clone(),other)
        for k in ('p','r','ba','bg'):
            np.testing.assert_array_equal(getattr(state,k),getattr(normal,k))
        keep = np.r_[0:3,6:15]
        np.testing.assert_array_equal(normal.cov[np.ix_(keep,keep)],state.cov[np.ix_(keep,keep)])
        np.testing.assert_array_equal(normal.cov[3:6,3:6],other.cov[3:6,3:6])
        np.testing.assert_array_equal(normal.v,other.v)
        self.assertGreater(np.linalg.eigvalsh(normal.cov).min(),0.)

    def test_startup_controls(self):
        cfg = RefitOnlineConfig()
        trial = Trial(cfg,'d11b',np.eye(4),np.zeros(3),30)
        self.assertFalse(trial.cfg.enable_refit)
        self.assertTrue(cfg.enable_refit)
        trial.remember(.2,np.zeros(3))
        with self.assertRaises(ValueError):
            trial.remember(.2,np.zeros(3))

    def test_rebuild_on_ltc(self):
        from experiments.rc9a2 import CASE,read,CACHE,source,g
        if not source(CASE).exists():
            self.skipTest('LTC cached replay not available')
        data = CACHE/CASE
        jobs = read(source(CASE))['jobs']
        ext = np.array(read(data/'extrinsics.json')['T_bc'])
        origin = np.r_[read(data/'map.json')['bounds_m'][:2],0.]
        ts = [r['timestamp_us'] for r in read(data/'inputs.json')['camera']['frames']]
        imu = g.load_imu(data/'imu.csv',ts[0])
        noise = g.imu_noise(read(data/'imu_noise.json'))
        fixes = [g.body_fix(jobs[i]['visual']['camera_pose'],(ts[i]-ts[0])*1e-6,ext,origin)
                 for i in (0,1)]
        def rebuild(variant, obs=None):
            trial = Trial(RefitOnlineConfig(),variant,ext,origin,30)
            trial.initialize(fixes[0])
            if obs is not None:
                trial.remember(.5,obs)
            ok,state,*_ = trial._try_refit_velocity(fixes[1],imu,noise,fixes[1].t)
            self.assertTrue(ok)
            return state,trial.events
        plain,_ = rebuild('d11a')
        empty,_ = rebuild('d11c')
        np.testing.assert_allclose(plain.cov,empty.cov,atol=1e-12)
        np.testing.assert_allclose(plain.p,empty.p,atol=1e-12)
        centre = np.mean([j['visual']['camera_pose']['enu_m'] for j in jobs[:2]],axis=0)
        new,events = rebuild('d11c',centre)
        self.assertEqual(events[0]['replayed'],1)
        self.assertGreater(np.linalg.eigvalsh(new.cov).min(),0.)
        self.assertEqual(new.last,fixes[1].t)
