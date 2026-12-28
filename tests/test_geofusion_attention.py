import unittest
from copy import deepcopy
import numpy as np
from lab.ltc.ltc_attention import GeometricAttention
from trailfix.core.types import PriorHint
from trailfix.core.filter import IMU,exp


class AttentionTests(unittest.TestCase):
    def setUp(self):
        self.a = GeometricAttention(IMU(np.arange(12.),np.zeros((12,6))),np.eye(4),np.eye(15)*1e-6,8)
        self.p = dict(enu_m=[0.,0.,100.],r_world_camera=np.eye(3).tolist(),
                      acceptance_mode="strict",geometry_ok=True,
                      inliers=30,hull_fraction=.3,median_px=3.,
                      info_6x6=np.diag([1.,1.,1.,1e4,1e4,1e4]).tolist())
        self.prior = PriorHint(np.array([0.,0.,100.]),np.eye(3),cov_3x3=np.eye(3))
        for t in [0.,1.]:
            self.a.update(dict(camera_pose=self.p,candidates=[self.p]),t,None,9.21)

    def test_direction_and_memory(self):
        bad = dict(self.p,r_world_camera=exp(np.array([0.,0.,.7])).tolist())
        row = dict(candidates=[bad,self.p],camera_pose=None)
        self.a.update(row,2.,self.prior,9.21)
        self.assertIs(row["camera_pose"],self.p)
        self.assertEqual(len(self.a.history),2)
        self.assertAlmostEqual(sum(row["attention"]["weights"][1]),1.)

    def test_abstain(self):
        for d in (0.,100.):
            p = dict(self.p,enu_m=[d,0.,100.])
            row = dict(candidates=[p,deepcopy(p)],camera_pose=None)
            self.a.update(row,2.,self.prior,9.21)
            self.assertEqual(len(row["candidates"]),2)
            self.assertEqual(row["attention"]["reason"],"abstain")

    def test_expiry(self):
        row = dict(candidates=[self.p,self.p])
        self.a.update(row,10.,self.prior,9.21)
        self.assertNotIn("attention",row)
        self.assertFalse(self.a.history)


class FlowTests(unittest.TestCase):
    def test_velocity_consensus(self):
        from types import SimpleNamespace
        from lab.ltc.ltc_attention import VelocityAttention
        flow = VelocityAttention(None,dict(K=np.eye(3),dist=np.zeros(5)),4.)
        def sample(v):
            return SimpleNamespace(valid=True,delta_pos_world=np.array([v,0.,0.]),
                cov_vel=np.eye(3),inliers=30,total_tracked=40)
        def step(t):
            return flow.observe(t,None,np.zeros(3),np.eye(3),np.zeros(3),np.eye(3)*100,True)
        flow.bridge.estimate = lambda *args: sample(args[-1])
        step(0.)
        self.assertEqual(step(1.)[1]["reason"],"single_track")
        obs,log = step(2.)
        np.testing.assert_allclose(obs[0],[1,0,0])
        np.testing.assert_allclose(obs[1],np.eye(3))
        self.assertAlmostEqual(sum(log["weights"]),1.)
        flow.bridge.estimate = lambda *args: sample(10 if args[-1]==1 else -10)
        self.assertEqual(step(3.)[1]["reason"],"flow_conflict")

    def test_delayed_velocity_does_not_refresh_absolute_fix(self):
        from trailfix.core.filter import IMU,DelayedStateBuffer,Fix,RobustFilter
        buf = DelayedStateBuffer()
        buf.record(RobustFilter(Fix(0.,np.zeros(3),np.eye(3)),np.zeros(3)))
        imu=IMU(np.arange(4.),np.tile([0.,0.,0.,0.,0.,9.81],(4,1)))
        state=buf.apply_delayed_velocity(1.,np.ones(3),np.eye(3),imu,np.eye(15)*1e-6,2.)
        self.assertEqual(state.t,2.)
        self.assertEqual(state.last,0.)
        self.assertEqual(state.last_vo,1.)

    def test_protect_unambiguous(self):
        a = GeometricAttention(None,np.eye(4),np.eye(15),8,ambiguous_only=True)
        p = dict(geometry_ok=True,acceptance_mode="strict",info_6x6=np.eye(6),
                 r_world_camera=np.eye(3))
        row=dict(status="visual_fix",camera_pose=p,candidates=[p,p])
        a.update(row,1.,None,9.21)
        self.assertNotIn("attention",row)
        self.assertEqual(len(row["candidates"]),2)
