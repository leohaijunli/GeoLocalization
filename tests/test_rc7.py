import unittest
from unittest.mock import patch
import numpy as np
from experiments.rc7 import settings
from lab.ltc.ltc_two_frame import TwoFrame, triggered, unique_ground, project
from lab.ltc.ltc_window import MapWindow
from trailfix.core.filter import IMU, RobustFilter, Fix


class Flat:
    def heights(self, xy):
        return np.zeros(len(xy)), np.ones(len(xy), bool)


class PairTests(unittest.TestCase):
    def setUp(self):
        self.cam = dict(K=[[500.,0,500],[0,500.,400],[0,0,1]],dist=[0.]*5,width=1000,height=800)
        self.imu = IMU(np.arange(12.),np.tile([0.,0.,0.,0.,0.,9.81],(12,1)))
        self.w = MapWindow(self.imu,np.eye(15)*1.e-6,np.diag([1.,-1.,-1.,1.]),
                           np.zeros(3),Flat(),self.cam,4.,1.5,True)
        self.s = RobustFilter(Fix(5.,np.array([0.,0.,150.]),np.eye(3)),np.zeros(3))
        self.xyz = np.array([[x,y,0.] for x in (-75.,0.,75.) for y in (-60.,0.,60.)])
        self.gray = np.zeros((10,10),np.uint8)

    def groups(self, xyz):
        uv = project(xyz,self.s,self.w.ext,self.w.origin,self.cam)[0]
        return [(uv+[4.,-2.],xyz[:,:2])]

    def test_trigger(self):
        cfg = settings("A")["two_frame"]
        strong = dict(hull_fraction=.4,inliers=60)
        for w,p,modes in [(.8,strong,"A"),(.5,None,"B"),(.8,None,"ABCD"),(.5,strong,"")]:
            self.assertEqual("".join(m for m in "ABCD" if triggered(m,w,p,cfg)),modes)

    def test_duplicate_map_points(self):
        a = self.xyz,np.zeros((9,2))
        self.assertEqual(len(unique_ground(a,a)[0]),0)

    def test_timeout_and_fallback(self):
        policy = TwoFrame(self.w,settings("B")["two_frame"])
        row=dict(frame=1,status="no_match")
        policy.observe(row,self.gray,self.groups(self.xyz),self.s,True)
        later=self.s.clone()
        later.predict(self.imu,7.,self.w.noise)
        policy.observe(row,self.gray,self.groups(self.xyz),later,True)
        self.assertEqual(row["pair_audit"]["reason"],"gap")
        later.predict(self.imu,8.,self.w.noise)
        policy.observe(row,self.gray,self.groups(self.xyz),later,True)
        self.assertEqual(row["pair_audit"]["reason"],"support")
        self.assertNotIn("_window_state",row)

    @patch("lab.ltc.ltc_two_frame.query_mask",return_value=np.ones((10,10)))
    def test_nonoverlap_and_single_delivery(self, mask):
        for mode in "ABCD":
            policy = TwoFrame(self.w,settings(mode)["two_frame"])
            policy.observe(dict(frame=1,status="no_match"),self.gray,self.groups(self.xyz),self.s,True)
            next_state = self.s.clone()
            next_state.predict(self.imu,6.,self.w.noise)
            row=dict(frame=2,status="visual_fix",camera_pose=dict(inliers=25,hull_fraction=.1),
                     candidates=[{}],vo_obs=[1,2])
            policy.observe(row,self.gray,self.groups(self.xyz+[15.,0.,0.]),next_state,True)
            self.assertEqual(row["pair_audit"]["reason"],"applied",mode)
            self.assertIsNone(policy.prev)
            self.assertFalse(row["candidates"])
            self.assertIsNone(row["camera_pose"])
            self.assertNotIn("vo_obs",row)
            self.assertGreater(np.linalg.eigvalsh(row["_window_state"].cov).min(),0)
            np.testing.assert_allclose(next_state.p,self.s.p,atol=1.e-9)
