import unittest
from unittest.mock import patch
import numpy as np
from affine import Affine
from experiments.rc7 import settings
from experiments.rc7_tiles import crop, Views
from experiments.rc7_triplet import SequenceWindow
from lab.ltc.ltc_window import MapWindow, project
from trailfix.core.filter import IMU, RobustFilter, Fix
from trailfix.core.types import Features
from tests.test_rc7 import Flat


class MapViewTests(unittest.TestCase):
    def test_crops(self):
        shape = (10000,6000)
        boxes = set()
        for i in range(28):
            x,y,n = crop(shape,.2,i,"shift")
            u,v,m = crop(shape,.2,i,"zoom")
            self.assertEqual(n,2750)
            self.assertEqual(m,2062)
            for a,b,c in ((x,y,n),(u,v,m)):
                self.assertTrue(0<=a<=shape[1]-c and 0<=b<=shape[0]-c)
                boxes.add((a,b,c))
            self.assertAlmostEqual(abs((x+n/2)-(u+m/2)),688)
            self.assertAlmostEqual(abs((y+n/2)-(v+m/2)),688)
        self.assertEqual(len(boxes),56)

    def test_world_coordinates(self):
        class Fake:
            def features(self,img,size):
                return Features(np.array([[0.,0.]]),None,None)
        obj=Views("shift", Fake())
        obj.image=np.zeros((10000,6000),dtype=np.uint8)
        obj.affine=Affine(.2,0,372900,0,-.2,5611200)
        f,(x,y,n)=obj.reference(0)
        np.testing.assert_allclose(f.xy[0],[372900+.2*(x+.5),5611200-.2*(y+.5)])

    @patch("lab.ltc.ltc_two_frame.query_mask",return_value=np.ones((10,10)))
    def test_triple(self,mask):
        cam=dict(K=[[500.,0,500],[0,500.,400],[0,0,1]],dist=[0.]*5,width=1000,height=800)
        imu=IMU(np.arange(12.),np.tile([0.,0.,0.,0.,0.,9.81],(12,1)))
        w=MapWindow(imu,np.eye(15)*1.e-6,np.diag([1.,-1.,-1.,1.]),np.zeros(3),Flat(),cam,4.,1.5,True)
        s=RobustFilter(Fix(5.,np.array([0.,0.,150.]),np.eye(3)),np.zeros(3))
        policy=SequenceWindow(w,dict(settings("D")["two_frame"],length=3))
        for i in range(3):
            if i: s.predict(imu,5.+i,w.noise)
            xyz=np.array([[x+i*12,y,0.] for x in (-75.,0.,75.) for y in (-60.,0.,60.)])
            uv=project(xyz,s,w.ext,w.origin,cam)[0]
            row=dict(frame=i,status="no_match")
            policy.observe(row,None,[(uv+[4.,-2.],xyz[:,:2])],s,True)
            if i<2: self.assertNotIn("_window_state",row)
        self.assertEqual(row["pair_audit"]["frames"],[0,1,2])
        self.assertEqual(row["pair_audit"]["reason"],"applied")
        self.assertFalse(policy.history)
