import unittest
import numpy as np
from experiments.rc9d31 import attenuate,CASE
from experiments.ltc_long_download import HOME,RAW,load,CASES,timeline
from experiments.geofusion import body_fix


class D31Test(unittest.TestCase):
    def test_directional_information(self):
        a=np.diag([1.,2.,3.,4.,5.,6.])
        delta=np.array([30.,2.,1.,.1,0.,0.])
        reduced=attenuate(a,delta)
        np.testing.assert_allclose(np.linalg.inv(reduced),np.linalg.inv(a)+np.outer(delta,delta)/4,atol=1e-9)
        a[0,0]=0
        reduced=attenuate(a,delta)
        self.assertGreaterEqual(np.linalg.eigvalsh(reduced).min(),-1e-10)
        self.assertGreaterEqual(np.linalg.eigvalsh(a-reduced).min(),-1e-10)
        np.testing.assert_allclose(attenuate(a,delta*0),a)

    @unittest.skipUnless((HOME/CASE/'extrinsics.json').exists(),'needs LTC forest')
    def test_campaign_calibration(self):
        data=HOME/CASE
        for name in ('camera.json','extrinsics.json','imu_noise.json'):
            self.assertEqual((RAW/name).read_bytes(),(data/name).read_bytes())
        cal=load(data/'extrinsics.json')
        ext=np.array(cal['T_bc'])
        np.testing.assert_allclose(ext@cal['T_cb'],np.eye(4),atol=1e-7)
        np.testing.assert_allclose(ext[:3,:3].T@ext[:3,:3],np.eye(3),atol=1e-7)
        self.assertAlmostEqual(np.linalg.det(ext[:3,:3]),1.,places=6)
        fix=body_fix(dict(enu_m=ext[:3,3],r_world_camera=ext[:3,:3]),0,ext,np.zeros(3))
        np.testing.assert_allclose(fix.p,0,atol=1e-7)
        np.testing.assert_allclose(fix.r,np.eye(3),atol=1e-7)
