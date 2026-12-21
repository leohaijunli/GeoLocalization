"""Stage 10 tests: real latency horizon, joint fix gating, DSM-VO gating."""

from importlib.util import find_spec
import math
import unittest

HAS_NUMPY = find_spec("numpy") is not None
HAS_CV2 = find_spec("cv2") is not None

if HAS_NUMPY:
    import numpy as np
    from trailfix.core.filter import Fix, IMU, exp
    from trailfix.core.online import AsyncOnlineLocalizer, OnlineConfig
    from trailfix.core.online_refit import RefitOnlineConfig, VelocityRefitOnlineLocalizer

if HAS_NUMPY and HAS_CV2:
    from trailfix.core.dsm_vo import DsmVoBridge


def _imu(n_seconds: float, hz: int = 10) -> IMU:
    n = int(round(n_seconds * hz))
    t = np.linspace(0.0, n_seconds, n + 1)
    axes = np.zeros((len(t), 6))
    axes[:, 5] = 9.81
    return IMU(t, axes)


class Stage10RobustnessTests(unittest.TestCase):
    @unittest.skipUnless(HAS_NUMPY, "requires numpy")
    def test_delayed_fix_latency_0_to_30s_accepted(self):
        imu = _imu(35.0, hz=10)
        noise = np.zeros((15, 15))
        for delay in (0.0, 5.0, 10.0, 20.0, 30.0):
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

    @unittest.skipUnless(HAS_NUMPY, "requires numpy")
    def test_high_rate_buffer_keeps_40s_horizon(self):
        imu = _imu(45.0, hz=100)
        noise = np.zeros((15, 15))
        loc = AsyncOnlineLocalizer(OnlineConfig(max_horizon_s=40.0, max_snapshots=300))
        loc.initialize(Fix(0.0, np.zeros(3), np.eye(3)), np.zeros(3))
        for k in range(1, 1126):  # 25 Hz for 45 s
            t = k * 0.04
            loc.step_fast(k, int(round(t * 1_000_000)), t, imu, noise)
        self.assertLessEqual(len(loc.buffer._items), 300)
        earliest_t = loc.buffer._items[0][0]
        self.assertLessEqual(earliest_t, 45.0 - 39.5)
        ok, _, _ = loc.apply_delayed_fix(
            Fix(earliest_t, np.zeros(3), np.eye(3)),
            imu, noise, current_t=45.0,
        )
        self.assertTrue(ok)
        self.assertGreaterEqual(loc.stats.max_fix_lag_s, 39.5)

    @unittest.skipUnless(HAS_NUMPY, "requires numpy")
    def test_out_of_window_fix_requests_global_reacquisition(self):
        imu = _imu(30.0, hz=10)
        noise = np.zeros((15, 15))
        loc = AsyncOnlineLocalizer(OnlineConfig(max_horizon_s=10.0, max_snapshots=100))
        loc.initialize(Fix(0.0, np.zeros(3), np.eye(3)), np.array([10.0, 0.0, 0.0]))
        for sec in range(1, 26):
            loc.step_fast(sec, sec * 1_000_000, float(sec), imu, noise)
        loc._last_dispatch_t = 24.9  # would normally be rate-limited
        ok, _, _ = loc.apply_delayed_fix(
            Fix(2.0, np.array([20.0, 0.0, 0.0]), np.eye(3)),
            imu, noise, current_t=25.0,
        )
        self.assertFalse(ok)
        self.assertEqual(loc.stats.fixes_out_of_window, 1)
        job = loc.maybe_dispatch_job("late-fix", 25_000_000, 25.0)
        self.assertIsNotNone(job)
        self.assertEqual(job.mode, "global_full")
        self.assertIsNone(loc.maybe_dispatch_job("next", 25_500_000, 25.5))

    @unittest.skipUnless(HAS_NUMPY, "requires numpy")
    def test_joint_fix_gate_rejects_speed_heading_and_nis(self):
        imu = _imu(2.0, hz=10)
        noise = np.zeros((15, 15))

        # Speed: 220 m/s jump relative to last accepted fix.
        loc_speed = AsyncOnlineLocalizer(OnlineConfig())
        loc_speed.initialize(Fix(0.0, np.zeros(3), np.eye(3)), np.array([20.0, 0.0, 0.0]))
        loc_speed.step_fast(1, 1_000_000, 1.0, imu, noise)
        ok, _, _ = loc_speed.apply_delayed_fix(
            Fix(1.0, np.array([220.0, 0.0, 0.0]), np.eye(3)),
            imu, noise, current_t=1.0,
        )
        self.assertFalse(ok)
        self.assertEqual(loc_speed.stats.gate_rejected_speed, 1)

        # Heading: 60 deg yaw error.
        loc_head = AsyncOnlineLocalizer(OnlineConfig())
        loc_head.initialize(Fix(0.0, np.zeros(3), np.eye(3)), np.zeros(3))
        loc_head.step_fast(1, 1_000_000, 1.0, imu, noise)
        ok, _, _ = loc_head.apply_delayed_fix(
            Fix(1.0, np.zeros(3), exp(np.array([0.0, 0.0, math.radians(60.0)]))),
            imu, noise, current_t=1.0,
        )
        self.assertFalse(ok)
        self.assertEqual(loc_head.stats.gate_rejected_heading, 1)

        # NIS: 70 m position residual at 1 s -> NIS > 100 (speed 70 m/s passes).
        loc_nis = AsyncOnlineLocalizer(OnlineConfig())
        loc_nis.initialize(Fix(0.0, np.zeros(3), np.eye(3)), np.zeros(3))
        loc_nis.step_fast(1, 1_000_000, 1.0, imu, noise)
        ok, _, _ = loc_nis.apply_delayed_fix(
            Fix(1.0, np.array([70.0, 0.0, 0.0]), np.eye(3)),
            imu, noise, current_t=1.0,
        )
        self.assertFalse(ok)
        self.assertEqual(loc_nis.stats.gate_rejected_nis, 1)

    @unittest.skipUnless(HAS_NUMPY, "requires numpy")
    def test_pose_quality_scales_measurement_covariance(self):
        imu = _imu(2.0, hz=10)
        noise = np.zeros((15, 15))
        good = {"inliers": 40, "hull_fraction": 0.40, "median_px": 4.0}
        poor = {"inliers": 1, "hull_fraction": 0.01, "median_px": 8.0}

        def run(pose_quality):
            loc = AsyncOnlineLocalizer(OnlineConfig())
            loc.initialize(Fix(0.0, np.zeros(3), np.eye(3)), np.array([20.0, 0.0, 0.0]))
            loc.step_fast(1, 1_000_000, 1.0, imu, noise)
            ok, _, w = loc.apply_delayed_fix(
                Fix(1.0, np.array([22.0, 0.0, 0.0]), np.eye(3)),
                imu, noise, current_t=1.0, pose_quality=pose_quality,
            )
            self.assertTrue(ok)
            return float(loc.state.p[0]), w

        p_good, _ = run(good)
        p_poor, _ = run(poor)
        self.assertGreater(p_good, p_poor)
        self.assertLess(abs(p_poor - 20.0), abs(p_good - 20.0))

    @unittest.skipUnless(HAS_NUMPY and HAS_CV2, "requires numpy and cv2")
    def test_dsm_vo_gate_skips_after_repeated_invalid(self):
        dsm = DsmVoBridge(
            None, np.eye(3), gate_after_invalid=3, gate_retry_interval=2,
            low_texture_skip_fraction=0.0,
        )
        blank = np.zeros((64, 64), dtype=np.uint8)
        p = np.array([0.0, 0.0, 10.0])
        r = np.eye(3)
        reasons = [dsm.estimate(blank, blank, p, r, r, 1.0).reason for _ in range(8)]
        self.assertEqual(reasons[3], "gated_skip")
        self.assertEqual(reasons[4], "gated_skip")
        self.assertEqual(dsm.skipped_attempts, 2)
        self.assertEqual(dsm.attempts, 6)

    @unittest.skipUnless(HAS_NUMPY and HAS_CV2, "requires numpy and cv2")
    def test_step_fast_dsm_vo_skips_estimate_when_fix_present(self):
        class _Boom:
            def estimate(self, *args, **kwargs):
                raise AssertionError("DSM-VO must not run on a fix frame")

        imu = _imu(2.0, hz=10)
        noise = np.zeros((15, 15))
        loc = VelocityRefitOnlineLocalizer(RefitOnlineConfig())
        loc.initialize(Fix(0.0, np.zeros(3), np.eye(3)), np.zeros(3))
        dummy = np.zeros((8, 8), dtype=np.uint8)
        out = loc.step_fast_dsm_vo(
            1, 1_000_000, 1.0, imu, noise,
            dsm_vo=_Boom(), prev_gray=dummy, cur_gray=dummy,
            p_prev_cam=np.zeros(3), r_prev_wc=np.eye(3), r_cur_wc=np.eye(3),
            dt_s=1.0, has_fix=True,
        )
        self.assertAlmostEqual(float(loc.state.t), 1.0, places=5)
        self.assertIsNotNone(out)


if __name__ == "__main__":
    unittest.main()
