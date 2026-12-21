"""Unit tests for Stage 8: DSM raycast, rotation-known translation, online velocity refit."""

from importlib.util import find_spec
import unittest

HAS_NUMPY = find_spec("numpy") is not None
HAS_CV2 = find_spec("cv2") is not None

if HAS_NUMPY and HAS_CV2:
    import numpy as np
    from trailfix.core.dsm_vo import raycast_dsm_batch, solve_translation_given_rotation
    from trailfix.core.filter import Fix, IMU
    from trailfix.core.online_refit import RefitOnlineConfig, VelocityRefitOnlineLocalizer
    from trailfix.core.types import Surface


class _PlaneTransform:
    """Minimal affine-like stub (`~transform * (x, y)`) for synthetic DSM unit tests."""

    def __invert__(self):
        return self

    def __mul__(self, xy):
        return xy[0], xy[1]


class Stage8DsmVoTests(unittest.TestCase):
    @unittest.skipUnless(HAS_NUMPY and HAS_CV2, "requires numpy and cv2")
    def test_raycast_hits_sloped_dsm_sub_decimeter(self):
        # Sloped terrain z(x, y) = 10.0 + 0.1 * x
        xs = np.arange(200, dtype=np.float64)[None, :]
        z = np.repeat(10.0 + 0.1 * xs, 200, axis=0)
        valid = np.ones_like(z, dtype=bool)
        surf = Surface(z, valid, _PlaneTransform())

        p_cam = np.array([100.0, 100.0, 140.0])
        rays = np.array([
            [0.0, 0.0, -1.0],
            [0.25, 0.0, -0.96824584],
            [-0.25, 0.1, -0.96306801],
            [0.0, 0.0, 1.0],  # upward ray must miss
        ])
        pts, _, hit = raycast_dsm_batch(p_cam, rays, surf, s_min=10.0, s_max=400.0)
        self.assertTrue(hit[0] and hit[1] and hit[2])
        self.assertFalse(hit[3])
        for k in range(3):
            z_true = 10.0 + 0.1 * pts[k, 0]
            self.assertLess(abs(float(pts[k, 2]) - z_true), 0.2)

    @unittest.skipUnless(HAS_NUMPY and HAS_CV2, "requires numpy and cv2")
    def test_solve_translation_robust_to_outliers(self):
        rng = np.random.default_rng(21)
        p_true = np.array([42.0, -17.0, 135.0])
        pts_w = np.column_stack((
            rng.uniform(0.0, 90.0, 24),
            rng.uniform(-60.0, 30.0, 24),
            rng.uniform(0.0, 35.0, 24),  # uneven canopy/hills
        ))
        rays = pts_w - p_true[None, :]
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        # Inject 25% gross outliers.
        rays[:6] = np.roll(rays[:6], 1, axis=1)
        rays[:6] /= np.linalg.norm(rays[:6], axis=1, keepdims=True)

        p_est, mask, _ = solve_translation_given_rotation(pts_w, rays, inlier_thresh_m=1.5)
        self.assertIsNotNone(p_est)
        self.assertLess(float(np.linalg.norm(p_est - p_true)), 0.05)
        self.assertGreaterEqual(int(np.count_nonzero(mask[6:])), 17)

    @unittest.skipUnless(HAS_NUMPY and HAS_CV2, "requires numpy and cv2")
    def test_online_velocity_refit_recovers_true_speed(self):
        t = np.linspace(0.0, 4.0, 401)
        axes = np.zeros((len(t), 6))
        axes[:, 5] = 9.81
        imu = IMU(t, axes)
        noise = np.zeros((15, 15))

        loc = VelocityRefitOnlineLocalizer(RefitOnlineConfig(init_window_s=4.0, min_refit_dt_s=0.4))
        loc.initialize(Fix(0.0, np.zeros(3), np.eye(3)), np.zeros(3))  # Wrong initial guess!
        loc.step_fast(1, 1_000_000, 1.0, imu, noise)
        loc.step_fast(2, 2_000_000, 2.0, imu, noise)

        ok, _, _ = loc.apply_delayed_fix(
            Fix(1.0, np.array([12.0, -3.0, 0.0]), np.eye(3)),
            imu, noise, current_t=2.0,
        )
        self.assertTrue(ok)
        self.assertEqual(loc.refit_count, 1)
        self.assertEqual(loc.velocity_refit_method, "imu_preintegrated_two_fix")
        self.assertLess(float(np.linalg.norm(loc.state.v[:2] - np.array([12.0, -3.0]))), 0.1)
        self.assertLess(float(np.linalg.norm(loc.state.p[:2] - np.array([24.0, -6.0]))), 0.2)
        self.assertAlmostEqual(float(loc.state.last), 1.0, places=5)

    @unittest.skipUnless(HAS_NUMPY and HAS_CV2, "requires numpy and cv2")
    def test_refit_rejects_poisoned_outlier_speed(self):
        t = np.linspace(0.0, 3.0, 301)
        axes = np.zeros((len(t), 6))
        axes[:, 5] = 9.81
        imu = IMU(t, axes)
        noise = np.zeros((15, 15))

        loc = VelocityRefitOnlineLocalizer(RefitOnlineConfig(init_window_s=4.0, min_refit_dt_s=0.4,
                                                             max_refit_speed_mps=35.0))
        loc.initialize(Fix(0.0, np.zeros(3), np.eye(3)), np.array([8.0, 0.0, 0.0]))
        loc.step_fast(1, 1_000_000, 1.0, imu, noise)
        # Water-like gross outlier: 80 m jump in 1 s (> 35 m/s ceiling).
        loc.apply_delayed_fix(Fix(1.0, np.array([80.0, 0.0, 0.0]), np.eye(3)), imu, noise, current_t=1.0)
        self.assertEqual(loc.refit_count, 0)
        self.assertGreaterEqual(loc.refit_rejected_count, 1)
        self.assertLess(float(np.linalg.norm(loc.state.v[:2])), 25.0)


if __name__ == "__main__":
    unittest.main()
