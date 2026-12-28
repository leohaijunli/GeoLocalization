import unittest
import numpy as np
from experiments.rc9e3 import gravity_update, Single
from trailfix.core.filter import Fix,RobustFilter,IMU,exp


class TestE3(unittest.TestCase):
    def setUp(self):
        self.state=RobustFilter(Fix(0.,np.zeros(3),exp([.02,-.01,0.])),np.zeros(3))
        self.up=np.array([0.,0.,9.81])

    def test_tilt_update(self):
        s=self.state
        s.t=1.
        start=np.linalg.norm(s.r@self.up-self.up)
        self.assertEqual(gravity_update(s,self.up,0.)['accepted'],1)
        self.assertLess(np.linalg.norm(s.r@self.up-self.up),start)
        self.assertGreater(np.linalg.eigvalsh(s.cov).min(),0)
        self.assertEqual(s.last,0.)
        self.assertIsNone(s.last_vo)

    def test_rejections(self):
        s=self.state
        p=s.cov.copy()
        for a,w in [(self.up,.2),(self.up+[1,0,0],0.),(self.up*1.2,0.)]:
            self.assertEqual(gravity_update(s,a,w)['accepted'],0)
        np.testing.assert_equal(p,s.cov)

    def test_replay_consistency(self):
        imu=IMU(np.arange(201)*.005,np.tile(np.r_[np.zeros(3),self.up],(201,1)))
        adapter=Single.__new__(Single)
        adapter.events={}
        alt=self.state.clone()
        noise=np.eye(15)*1e-8
        adapter.predict(self.state,imu,1.,noise)
        for t in [.10,.25,.45,.60,.75,1.]:
            adapter.predict(alt,imu,t,noise)
        np.testing.assert_allclose(alt.cov,self.state.cov,atol=1e-10)
        np.testing.assert_allclose(alt.r,self.state.r,atol=1e-10)
        self.assertEqual(len(adapter.events),4)
        self.assertEqual(alt.last,0.)
