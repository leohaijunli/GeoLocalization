import unittest
import numpy as np
from experiments.rc9d5d import GravityESKF, ImuAttitude, VQF6, Madgwick
from trailfix.core.filter import exp


class TestD5D(unittest.TestCase):
    def test_johnson_real_ltc(self):
        from experiments.rc9d5d import OUT, DATA, JohnsonMadgwick
        if not (OUT/'native'/'madgwick_ltc.dll').exists() or not (DATA/'imu.csv').exists():
            self.skipTest('Requires local LTC and Build_RC9_Madgwick.cmd')
        r = exp([3.1,.1,.02])
        native = JohnsonMadgwick(r,.005)
        ref = Madgwick(r,.005)
        samples = np.loadtxt(DATA/'imu.csv',skiprows=1,max_rows=400,delimiter=',')
        for row in samples:
            args = row[1:4], row[4:], .005
            np.testing.assert_allclose(native.step(*args),ref.step(*args),atol=2e-5)
        self.assertEqual(native.updates,400)
        with self.assertRaises(ValueError):
            native.step(*args[:2], .01)

    def test_madgwick_tilt_and_norm(self):
        up = np.array([0.,0.,1.])
        initial = exp([.06,-.04,0.])
        filt = Madgwick(initial)
        for _ in range(150):
            r = filt.step(np.zeros(3), 9.81*up, .005)
        self.assertLess(np.linalg.norm(r@up-up), .03)
        self.assertAlmostEqual(np.linalg.norm(filt.q), 1.)
        self.assertEqual(filt.updates,150)
        with self.assertRaises(ValueError):
            Madgwick(initial,0.)

    def test_madgwick_ltc_specific_force(self):
        initial = np.diag([1.,-1.,-1.])
        filt = Madgwick(initial)
        for _ in range(200):
            r = filt.step(np.array([0.,0.,.2]),np.array([0.,0.,-9.81]),.005)
        np.testing.assert_allclose(r, initial@exp([0,0,.2]),atol=1e-7)

    def test_madgwick_vs_ahrs_if_installed(self):
        try:
            from ahrs.filters import Madgwick as Reference
        except ImportError:
            self.skipTest('Optional AHRS package not installed')
        filt = Madgwick(exp([.2,-.3,.1]))
        ref = Reference(frequency=200.,gain=.033)
        q = filt.q.copy()
        for _ in range(50):
            w, a = np.array([.02,.04,-.03]), np.array([.2,.1,-9.8])
            q = ref.updateIMU(q,gyr=w,acc=a)
            filt.step(w,a,.005)
            np.testing.assert_allclose(filt.q,q,atol=1e-10)

    def make_filter(self):
        return GravityESKF(np.eye(3), dict(gyroscope_noise_density=8e-5,
                                           gyroscope_random_walk=5e-6))

    def test_gravity_correction_sign(self):
        f = self.make_filter()
        f.r = exp([.01, -.02, 0])
        up = np.array([0.,0.,9.81])
        before = np.linalg.norm(f.r@up-up)
        for _ in range(50):
            f.step(np.zeros(3), up, .005)
        self.assertLess(np.linalg.norm(f.r@up-up), before)
        self.assertEqual(f.updates,1)
        self.assertGreater(np.linalg.eigvalsh(f.p).min(),0)

    def test_reject_linear_acceleration_and_rate(self):
        f = self.make_filter()
        for a, w in [([1,0,9.81],0),([0,0,11],0),([0,0,9.81],.5)]:
            f.correct(np.array(a), w)
        self.assertEqual(f.updates,0)

    def test_no_lookahead_across_update(self):
        att = ImuAttitude.__new__(ImuAttitude)
        att.times = np.array([0,5000])
        att.rot = [np.eye(3),exp([0,.1,0])]
        att.omega = [np.array([0,0,.2])]
        np.testing.assert_allclose(att.body(2500),exp([0,0,.0005]))
        np.testing.assert_equal(att.body(5000),att.rot[1])
        for t in [-1,5001]:
            with self.assertRaises(ValueError):
                att.body(t)

    def test_vqf_if_installed(self):
        try:
            import vqf
        except ImportError:
            self.skipTest('Optional vqf not installed')
        r = exp([0,0,1.])
        engine = VQF6(r)
        for _ in range(100):
            result = engine.step(np.zeros(3),np.array([0.,0.,9.81]),.005)
        np.testing.assert_allclose(result,r,atol=1e-7)
