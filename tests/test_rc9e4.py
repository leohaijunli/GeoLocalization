import unittest
import numpy as np
from experiments.rc9e4 import StartupPrior,sigmas,SIGMA
from trailfix.core.filter import IMU

class TestE4(unittest.TestCase):
    def test_prior(self):
        cov=np.diag(np.deg2rad(np.r_[SIGMA,[.08]*3])**2)
        np.testing.assert_allclose(sigmas('B',0.,cov),SIGMA)
        np.testing.assert_allclose(sigmas('A',5.0001,cov),SIGMA)
        self.assertTrue(np.isinf(sigmas('A',5.02,cov)).all())
        self.assertTrue(np.isinf(sigmas('B',9.9999,cov)).all())
        self.assertTrue((sigmas('B',5.,cov)>SIGMA).all())

    def test_causal(self):
        att=StartupPrior.__new__(StartupPrior)
        att.mode='B'
        att.t0=att.stamp=1000000
        att.imu=IMU(np.arange(401)*.005,np.tile(np.array([0.,0.,.1,0.,0.,-9.81]),(401,1)))
        att.q=np.eye(6)*1e-9
        att.rot=np.eye(3)
        att.log=[]
        att.cov=np.diag(np.deg2rad(np.r_[SIGMA,[.08]*3])**2)
        att.body(att.t0)
        s=att.sigma.copy()
        rot=att.body(2000000)
        self.assertTrue((att.sigma>s).all())
        self.assertAlmostEqual(rot[0,0],np.cos(.1))
        np.testing.assert_array_equal(att.body(2000000),rot)
        with self.assertRaises(ValueError):
            att.body(1999999)
        att.states={11020000:np.eye(3)}
        np.testing.assert_array_equal(att.body(11020000),np.eye(3))
        self.assertFalse(att.log[-1]['active'])
