import unittest
from unittest.mock import patch
import numpy as np
import cv2
from experiments.rc9d4c_sensitivity import inputs
from experiments.rc9d4c_attitude import soft_pose,fix_position,log_so3,constrain
from experiments.rc9d3 import OUT


class AttitudeTest(unittest.TestCase):
    def test_unobservable_initial_attitude(self):
        with patch('experiments.rc9d4c_attitude.initial_attitude',side_effect=AssertionError):
            result=constrain('d4c4',lambda *args,**kw: 'unchanged',
                             (None,{},None,None,None,None,None,None),dict(prior=None),[])
            self.assertEqual(result,'unchanged')


@unittest.skipUnless((OUT/'correspondences.npz').exists(),'requires LTC first frame')
class FirstFrameTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sample=inputs()

    def test_fixed_orientation(self):
        q,a,surface,cam,R,offset,_=self.sample
        self.assertLessEqual(abs(offset),5000)
        pose=q.copy()
        out=fix_position(pose,a[:,:2],a[:,2:],surface,cam,R)
        self.assertEqual(out['support'],47)
        np.testing.assert_allclose(pose['r_world_camera'],R)
        self.assertGreater(out['shift_m'],10.)

    def test_soft_constraint(self):
        q,a,surface,cam,R,_,_=self.sample
        p=np.array(q['enu_m'])
        z,good=surface.heights(a[:,2:])
        x=np.column_stack((a[good,2:],z))-p
        u=a[good,:2].copy()
        k,d=np.array(cam['K']),np.array(cam['dist'])
        r=cv2.Rodrigues(np.array(q['r_world_camera']).T)[0]
        t=np.zeros((3,1))
        proj=cv2.projectPoints(x,r,t,k,d)[0].reshape(-1,2)
        mask=np.linalg.norm(proj-u,axis=1)<=8
        soft,_=soft_pose(x[mask],u[mask],k,d,r.copy(),t.copy(),R,np.deg2rad(.5))
        angle=lambda rv:np.linalg.norm(log_so3(R.T@cv2.Rodrigues(rv)[0].T))
        self.assertLess(angle(soft),angle(r))
        self.assertGreater(angle(soft),1e-6)
