import unittest
from types import SimpleNamespace
import numpy as np
from lab.ltc.ltc_bootstrap import fit, Support
from trailfix.core.filter import IMU
from experiments.geofusion import replay
from trailfix.core.online_refit import VelocityRefitOnlineLocalizer, RefitOnlineConfig


class TemporalTests(unittest.TestCase):
    def setUp(self):
        self.cam = dict(K=[[500.,0,500.],[0,500.,400.],[0,0,1]],dist=[0.]*5,width=1000,height=800)
        self.bounds = (-500.,-500.,500.,500.)
        self.ext = np.eye(4)
        self.ext[:3,:3] = np.diag([1.,-1.,-1.])
        self.imu = IMU(np.arange(6.),np.tile([0.,0.,0.,0.,0.,9.81],(6,1)))
        self.seq = []
        for i in range(4):
            p = np.array([12.*i,0.,150.])
            xy = np.random.default_rng(i).uniform([-100,-85],[100,85],(25,2))
            xyz = np.c_[xy+p[:2],np.zeros(len(xy))]
            uv = xy*[500/150,-500/150]+[500,400]
            pose = SimpleNamespace(r_world_camera=self.ext[:3,:3],easting_northing_height=p)
            self.seq.append(Support(float(i),xyz,uv,pose))

    def solve(self,seq):
        return fit(seq,self.imu,self.ext,self.cam,self.bounds,20,70)

    def test_velocity_and_attitude(self):
        ans,log = self.solve(self.seq)
        self.assertEqual(log['reason'],'verified')
        pos,rot,vel = ans
        np.testing.assert_allclose(pos,[36,0,150],atol=1e-6)
        np.testing.assert_allclose(vel,[12,0,0],atol=1e-6)
        np.testing.assert_allclose(rot,self.ext[:3,:3],atol=1e-6)

    def test_insufficient_history(self):
        self.assertIsNone(self.solve(self.seq[:3])[0])

    def test_duplicate_locations(self):
        for s in self.seq:
            s.xyz = self.seq[0].xyz[:8].copy()
            s.uv = (s.xyz[:,:2]-s.pose.easting_northing_height[:2])*[500/150,-500/150]+[500,400]
        self.assertIsNone(self.solve(self.seq)[0])

    def test_delayed_seed(self):
        frames = [dict(frame=i,timestamp_us=i*1000000) for i in range(4)]
        def match(row,prior):
            if row['frame']>0:
                return dict(camera_pose=None)
            pose = dict(enu_m=[0,0,150],r_world_camera=self.ext[:3,:3].tolist())
            return dict(camera_pose=pose,init_velocity=[12,0,0])
        loc = VelocityRefitOnlineLocalizer(RefitOnlineConfig())
        _,out = replay(frames,match,loc,self.imu,np.eye(15)*1e-6,self.ext,np.zeros(3),.5)
        self.assertIsNone(out[0])
        np.testing.assert_allclose(out[3],[36,0],atol=1e-6)
