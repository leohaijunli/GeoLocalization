"""Unit tests for Stage 3: VO anti-lockout, GeoAnchor pre-gate, delayed ESKF, heading bias."""

from importlib.util import find_spec
import math
import unittest

HAS_NUMPY = find_spec("numpy") is not None
HAS_CV2 = find_spec("cv2") is not None

if HAS_NUMPY:
    import numpy as np
    from trailfix.core.filter import (
        BASE_R_POSE, DelayedStateBuffer, Fix, HeadingBiasEstimator, IMU, RobustFilter, exp,
    )
if HAS_NUMPY and HAS_CV2:
    from trailfix.core.pregate import assess_matchability


class Stage3GeoAnchorTests(unittest.TestCase):
    @unittest.skipUnless(HAS_NUMPY, "requires numpy")
    def test_vo_velocity_preserves_pos_cov_and_reacquires(self):
        state = RobustFilter(Fix(0., np.zeros(3), np.eye(3)), np.array([10., 0., 0.]))
        pre_x, pre_y = float(state.cov[0, 0]), float(state.cov[1, 1])
        ok, _, _ = state.correct_velocity(np.array([12., 0., 0.]), np.diag([4., 4., 25.]), 1.0)
        self.assertTrue(ok)
        self.assertEqual(state.last, 0.)
        self.assertGreater(float(state.cov[0, 0]), pre_x)
        self.assertGreater(float(state.cov[1, 1]), pre_y)

        # Simulate VO-drifted state after 4 s coast, then strong global fix snaps back.
        state.p = np.array([40., 0., 0.])
        state.inflate_for_reacquisition(4.0)
        ok, nis, w = state.robust_correct(Fix(4., np.array([5., 0., 0.]), np.eye(3)), BASE_R_POSE)
        self.assertTrue(ok)
        self.assertEqual(w, 1.0)
        self.assertLess(nis, 20.0)
        self.assertLess(abs(float(state.p[0]) - 5.0), 3.0)

    @unittest.skipUnless(HAS_NUMPY and HAS_CV2, "requires numpy and cv2")
    def test_pregate_skips_flat_and_keeps_structured(self):
        flat = np.full((240, 320), 120, dtype=np.uint8)
        self.assertFalse(assess_matchability(flat).matchable)
        tex = np.zeros((240, 320), dtype=np.uint8)
        for y in range(0, 240, 20):
            for x in range(0, 320, 20):
                if ((x + y) // 20) % 2 == 0:
                    tex[y:y + 20, x:x + 20] = 220
        self.assertTrue(assess_matchability(tex).matchable)

    @unittest.skipUnless(HAS_NUMPY, "requires numpy")
    def test_delayed_state_buffer_and_heading_bias(self):
        t = np.linspace(0., 3., 301)
        axes = np.zeros((len(t), 6)); axes[:, 5] = 9.81
        imu = IMU(t, axes)
        noise = np.zeros((15, 15))
        s = RobustFilter(Fix(0., np.zeros(3), np.eye(3)), np.array([10., 0., 0.]))
        buf = DelayedStateBuffer()
        buf.record(s)
        s.predict(imu, 1.0, noise); buf.record(s)
        s.predict(imu, 2.0, noise); buf.record(s)
        ok, upd, _, _ = buf.apply_delayed_fix(Fix(1.0, np.array([15., 0., 0.]), np.eye(3)),
                                              imu, noise, current_t=2.0)
        self.assertTrue(ok)
        self.assertEqual(upd.t, 2.0)
        self.assertGreater(float(upd.p[0]), 22.0)  # Corrected at t=1 and re-propagated to t=2.

        hb = HeadingBiasEstimator(alpha=0.5)
        self.assertTrue(hb.observe(np.eye(3), exp([0., 0., math.radians(5.)])))
        self.assertAlmostEqual(hb.bias_deg, 5.0, places=5)
        self.assertFalse(hb.observe(np.eye(3), exp([0., 0., math.radians(80.)])))


if __name__ == "__main__":
    unittest.main()
