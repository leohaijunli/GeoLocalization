import unittest
import numpy as np
from experiments.rc9c import correct_position
from trailfix.core.filter import RobustFilter, Fix, POSITION_STD


class PositionUpdates(unittest.TestCase):
    def setUp(self):
        self.state = RobustFilter(Fix(0., np.zeros(3), np.eye(3)), np.zeros(3))
        self.state.t = 5.
        self.ext = np.eye(4)

    def test_correlated_tracks(self):
        s = self.state
        s.cov = np.eye(15)
        for _ in range(90):
            result = correct_position(s, np.ones(3) - s.p, self.ext, 30)
            self.assertEqual(result['reason'], 'accepted')
        np.testing.assert_allclose(s.p, 1/(1+POSITION_STD**2))
        np.testing.assert_array_equal(s.v, np.zeros(3))
        self.assertEqual(s.last, 0.)
        self.assertGreater(np.linalg.eigvalsh(s.cov).min(), 0.)

    def test_cross_covariance(self):
        s = self.state
        s.cov = np.eye(15)
        s.cov[0,3] = s.cov[3,0] = .5
        self.ext[1,3] = .2
        correct_position(s, np.array([1.,0.,0.]), self.ext, 30)
        self.assertGreater(s.v[0], 0.)
        self.assertLess(s.r[1,0], 0.)
        self.assertAlmostEqual(s.v[0], .5*s.p[0])

    def test_gate_before_tempering(self):
        s = self.state
        s.cov = np.eye(15)
        for v in (12., np.nan):
            result = correct_position(s, np.array([v,0.,0.]), self.ext, 30)
            self.assertEqual(result['reason'], 'innovation')
            np.testing.assert_array_equal(s.cov, np.eye(15))
            np.testing.assert_array_equal(s.p, np.zeros(3))
