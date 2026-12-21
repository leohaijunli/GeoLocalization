"""Stage 11 tests: water scene pre-gate, tuned KLT, latency tail, visual branch."""

from importlib.util import find_spec
import unittest

HAS_NUMPY = find_spec("numpy") is not None
HAS_CV2 = find_spec("cv2") is not None

if HAS_NUMPY:
    import numpy as np
    from trailfix.core.filter import Fix, IMU
    from trailfix.core.online import AsyncOnlineLocalizer, OnlineConfig
    from trailfix.core.scene_gate import choose_visual_branch, is_water_like, low_texture_fraction

if HAS_NUMPY and HAS_CV2:
    from trailfix.core.dsm_vo import DsmVoBridge


def _imu(n_seconds: float, hz: int = 10) -> IMU:
    n = int(round(n_seconds * hz))
    t = np.linspace(0.0, n_seconds, n + 1)
    axes = np.zeros((len(t), 6))
    axes[:, 5] = 9.81
    return IMU(t, axes)


class Stage11RobustnessTests(unittest.TestCase):
    @unittest.skipUnless(HAS_NUMPY and HAS_CV2, "requires numpy and cv2")
    def test_scene_gate_separates_flat_water_from_textured(self):
        flat = np.full((256, 256), 128, dtype=np.uint8)
        rng = np.random.default_rng(11)
        textured = rng.integers(0, 256, size=(256, 256), dtype=np.uint8)
        self.assertGreater(low_texture_fraction(flat), 0.95)
        self.assertLess(low_texture_fraction(textured), 0.05)
        self.assertTrue(is_water_like(flat))
        self.assertFalse(is_water_like(textured))
        self.assertEqual(choose_visual_branch(flat), "water_landmark")
        self.assertEqual(choose_visual_branch(textured), "default")

    @unittest.skipUnless(HAS_NUMPY and HAS_CV2, "requires numpy and cv2")
    def test_dsm_vo_low_texture_pre_gate_skips_before_klt(self):
        dsm = DsmVoBridge(None, np.eye(3))
        flat = np.full((128, 128), 120, dtype=np.uint8)
        p = np.array([0.0, 0.0, 10.0])
        r = np.eye(3)
        est = dsm.estimate(flat, flat, p, r, r, 1.0)
        self.assertFalse(est.valid)
        self.assertEqual(est.reason, "low_texture_scene")
        self.assertEqual(dsm.attempts, 0)
        self.assertEqual(dsm.skipped_low_texture, 1)
        self.assertEqual(dsm.skipped_attempts, 1)

    @unittest.skipUnless(HAS_NUMPY and HAS_CV2, "requires numpy and cv2")
    def test_dsm_vo_tuned_klt_defaults(self):
        dsm = DsmVoBridge(None, np.eye(3))
        self.assertEqual(dsm._lk["winSize"], (31, 31))
        self.assertEqual(dsm._lk["maxLevel"], 4)

    @unittest.skipUnless(HAS_NUMPY, "requires numpy")
    def test_delayed_fix_latency_tail_6_to_27s(self):
        imu = _imu(35.0, hz=10)
        noise = np.zeros((15, 15))
        for delay in (6.0, 12.0, 20.0, 27.0):
            loc = AsyncOnlineLocalizer(OnlineConfig(max_horizon_s=40.0))
            loc.initialize(Fix(0.0, np.zeros(3), np.eye(3)), np.array([20.0, 0.0, 0.0]))
            end_t = 5.0 + delay
            for sec in range(1, int(round(end_t)) + 1):
                loc.step_fast(sec, sec * 1_000_000, float(sec), imu, noise)
            ok, _, _ = loc.apply_delayed_fix(
                Fix(5.0, np.array([100.0, 0.0, 0.0]), np.eye(3)),
                imu, noise, current_t=end_t,
            )
            self.assertTrue(ok, f"latency {delay}s should be inside 40s horizon")
            self.assertAlmostEqual(loc.stats.max_fix_lag_s, delay, places=5)


if __name__ == "__main__":
    unittest.main()
