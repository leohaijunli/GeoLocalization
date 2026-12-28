from types import SimpleNamespace
import unittest
import numpy as np
from experiments.rc9d4a import terminal_covariance,HOME,CASE,load
from experiments.geofusion import load_imu,imu_noise


class HandoffTest(unittest.TestCase):
    def test_degenerate_window_falls_back(self):
        fit=SimpleNamespace(jac=np.zeros((12,9)))
        self.assertIsNone(terminal_covariance(fit,None,None,None,5,None,None))

    @unittest.skipUnless((HOME/CASE/'imu.csv').exists(),'requires LTC long flight')
    def test_propagated_covariance(self):
        data=HOME/CASE
        start=load(data/'inputs.json')['camera']['frames'][0]['timestamp_us']
        imu=load_imu(data/'imu.csv',start)
        noise=imu_noise(load(data/'imu_noise.json'))
        fit=SimpleNamespace(jac=np.eye(9),x=np.zeros(9))
        cov=terminal_covariance(fit,np.zeros(3),np.zeros(3),np.eye(3),5.,imu,noise)
        np.testing.assert_allclose(cov,cov.T,atol=1e-10)
        self.assertGreater(np.linalg.eigvalsh(cov).min(),0.)
        self.assertGreater(np.linalg.norm(cov[:3,3:6]),0.)
