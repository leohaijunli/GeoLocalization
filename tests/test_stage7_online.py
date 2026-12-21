"""Unit tests for Stage 7: kinematic mode gating and async delayed-fix fusion."""

from importlib.util import find_spec
import unittest

HAS_NUMPY = find_spec("numpy") is not None

if HAS_NUMPY:
    import numpy as np
    from trailfix.core.filter import Fix, IMU
    from trailfix.core.online import AsyncOnlineLocalizer, OnlineConfig, choose_search_mode


class Stage7OnlineTests(unittest.TestCase):
    @unittest.skipUnless(HAS_NUMPY, "requires numpy")
    def test_search_mode_switches_safely_to_global_full(self):
        cfg = OnlineConfig(max_prior_age_s=5.0, max_prior_sigma_m=30.0)
        self.assertEqual(choose_search_mode(None, 0.0, cfg), "global_full")

        loc = AsyncOnlineLocalizer(cfg)
        loc.initialize(Fix(0.0, np.zeros(3), np.eye(3)), np.array([10.0, 0.0, 0.0]))
        self.assertEqual(choose_search_mode(loc.state, 2.0, cfg), "local_prior")
        self.assertEqual(choose_search_mode(loc.state, 6.0, cfg), "global_full")

        loc.state.cov[0, 0] = 2000.0  # sigma > 44 m > 30 m
        self.assertEqual(choose_search_mode(loc.state, 2.0, cfg), "global_full")

    @unittest.skipUnless(HAS_NUMPY, "requires numpy")
    def test_delayed_background_fix_snaps_live_state(self):
        t = np.linspace(0.0, 6.0, 601)
        axes = np.zeros((len(t), 6))
        axes[:, 5] = 9.81
        imu = IMU(t, axes)
        noise = np.zeros((15, 15))

        loc = AsyncOnlineLocalizer(OnlineConfig(max_horizon_s=10.0))
        loc.initialize(Fix(0.0, np.zeros(3), np.eye(3)), np.array([10.0, 0.0, 0.0]))
        for k in range(1, 7):
            out = loc.step_fast(k, k * 1_000_000, float(k), imu, noise)
            self.assertEqual(out.source, "online_fast")

        # Background worker finishes a slow fix for t=2.0s (true x=28m instead of 20m) at t=6.0s.
        ok, _, w = loc.apply_delayed_fix(
            Fix(2.0, np.array([28.0, 0.0, 0.0]), np.eye(3)),
            imu, noise, current_t=6.0,
        )
        self.assertTrue(ok)
        self.assertGreater(w, 0.0)
        self.assertAlmostEqual(float(loc.state.t), 6.0, places=5)
        self.assertGreater(float(loc.state.p[0]), 66.0)
        self.assertAlmostEqual(loc.stats.max_fix_lag_s, 4.0, places=5)


if __name__ == "__main__":
    unittest.main()
