"""Stage12 Phase 1 tests: multi-candidate moment-matched visual-fix fusion."""

from importlib.util import find_spec
import math
import unittest

HAS_NUMPY = find_spec("numpy") is not None

if HAS_NUMPY:
    import numpy as np
    from trailfix.core.filter import Fix, IMU
    from trailfix.core.online import AsyncOnlineLocalizer, OnlineConfig


def _imu(n_seconds: float, hz: int = 10) -> IMU:
    n = int(round(n_seconds * hz))
    t = np.linspace(0.0, n_seconds, n + 1)
    axes = np.zeros((len(t), 6))
    axes[:, 5] = 9.81
    return IMU(t, axes)


def _loc(config: OnlineConfig | None = None, v=(10.0, 0.0, 0.0)):
    imu = _imu(3.0, hz=10)
    noise = np.zeros((15, 15))
    loc = AsyncOnlineLocalizer(config or OnlineConfig())
    loc.initialize(Fix(0.0, np.zeros(3), np.eye(3)), np.array(v, dtype=float))
    loc.step_fast(1, 1_000_000, 1.0, imu, noise)
    return loc, imu, noise


class Stage12MultiFixTests(unittest.TestCase):
    @unittest.skipUnless(HAS_NUMPY, "requires numpy")
    def test_consistent_candidates_fuse_near_weighted_mean(self):
        loc, imu, noise = _loc()
        fixes = [
            Fix(1.0, np.array([11.0, 0.0, 0.0]), np.eye(3)),
            Fix(1.0, np.array([12.0, 0.0, 0.0]), np.eye(3)),
        ]
        ok, _, _ = loc.apply_multi_fix(fixes, [None, None], imu, noise, current_t=1.0)
        self.assertTrue(ok)
        self.assertGreater(float(loc.state.p[0]), 10.0)
        self.assertLess(float(loc.state.p[0]), 12.5)
        self.assertEqual(loc.stats.multi_fix_updates, 1)

    @unittest.skipUnless(HAS_NUMPY, "requires numpy")
    def test_all_candidates_gated_rejects_frame(self):
        loc, imu, noise = _loc()
        far = Fix(1.0, np.array([1000.0, 0.0, 0.0]), np.eye(3))
        yaw = Fix(1.0, np.array([11.0, 0.0, 0.0]), np.eye(3))
        # 90 degree heading error is beyond the 25 degree gate.
        from trailfix.core.filter import exp
        yaw = Fix(1.0, np.array([11.0, 0.0, 0.0]), exp(np.array([0.0, 0.0, math.radians(90.0)])))
        ok, _, _ = loc.apply_multi_fix([far, yaw], [None, None], imu, noise, current_t=1.0)
        self.assertFalse(ok)
        self.assertGreaterEqual(loc.stats.multi_fix_rejected, 1)

    @unittest.skipUnless(HAS_NUMPY, "requires numpy")
    def test_secondary_mode_inflates_then_extreme_rejects(self):
        cfg = OnlineConfig(multi_fix_ambiguity_m=5.0, multi_fix_multimodal_reject_m=40.0,
                           multi_fix_mode_inflation=1.0, fix_gate_hard_nis=1e4)
        loc, imu, noise = _loc(cfg)
        fixes = [
            Fix(1.0, np.array([10.0, 0.0, 0.0]), np.eye(3)),
            Fix(1.0, np.array([30.0, 0.0, 0.0]), np.eye(3)),
        ]
        ok, _, _ = loc.apply_multi_fix(fixes, [None, None], imu, noise, current_t=1.0)
        self.assertTrue(ok)
        self.assertEqual(loc.stats.multi_fix_ambiguous, 1)
        # The fused mean stays in the dominant mode instead of averaging
        # towards the secondary mode.
        self.assertLess(float(loc.state.p[0]), 15.0)

        loc2, imu2, noise2 = _loc(cfg)
        extreme = [
            Fix(1.0, np.array([10.0, 0.0, 0.0]), np.eye(3)),
            Fix(1.0, np.array([80.0, 0.0, 0.0]), np.eye(3)),
        ]
        ok2, _, _ = loc2.apply_multi_fix(extreme, [None, None], imu2, noise2, current_t=1.0)
        self.assertFalse(ok2)
        self.assertGreaterEqual(loc2.stats.multi_fix_rejected, 1)

    @unittest.skipUnless(HAS_NUMPY, "requires numpy")
    def test_secondary_mode_does_not_drag_fused_mean(self):
        cfg = OnlineConfig(fix_gate_hard_nis=1e4)
        loc, imu, noise = _loc(cfg)
        fixes = [
            Fix(1.0, np.array([10.5, 0.0, 0.0]), np.eye(3)),
            Fix(1.0, np.array([11.5, 0.0, 0.0]), np.eye(3)),
            Fix(1.0, np.array([60.0, 0.0, 0.0]), np.eye(3)),
        ]
        ok, _, _ = loc.apply_multi_fix(fixes, [None, None], imu, noise, current_t=1.0)
        self.assertTrue(ok)
        # Only the two candidates of the dominant mode are fused; the naive
        # centroid of all three would be near 27 m.
        self.assertLess(float(loc.state.p[0]), 15.0)
        self.assertEqual(loc.stats.multi_fix_candidates_used, 2)
        self.assertEqual(loc.stats.multi_fix_ambiguous, 1)

    @unittest.skipUnless(HAS_NUMPY, "requires numpy")
    def test_nonfinite_candidate_is_dropped(self):
        loc, imu, noise = _loc()
        bad = Fix(1.0, np.array([np.nan, 0.0, 0.0]), np.eye(3))
        good = Fix(1.0, np.array([11.0, 0.0, 0.0]), np.eye(3))
        ok, _, _ = loc.apply_multi_fix([bad, good], [None, None], imu, noise, current_t=1.0)
        self.assertTrue(ok)
        self.assertEqual(loc.stats.multi_fix_candidates_used, 1)

    @unittest.skipUnless(HAS_NUMPY, "requires numpy")
    def test_single_candidate_matches_single_fix_path(self):
        loc_a, imu, noise = _loc()
        loc_b, _, _ = _loc()
        fix = Fix(1.0, np.array([11.0, 0.0, 0.0]), np.eye(3))
        ok_a, nis_a, w_a = loc_a.apply_delayed_fix(fix, imu, noise, current_t=1.0)
        ok_b, nis_b, w_b = loc_b.apply_multi_fix([fix], [None], imu, noise, current_t=1.0)
        self.assertEqual(ok_a, ok_b)
        self.assertAlmostEqual(nis_a, nis_b, places=6)
        self.assertAlmostEqual(w_a, w_b, places=6)
        np.testing.assert_allclose(loc_a.state.p, loc_b.state.p, atol=1e-9)
        np.testing.assert_allclose(loc_a.state.v, loc_b.state.v, atol=1e-9)

    @unittest.skipUnless(HAS_NUMPY, "requires numpy")
    def test_eval_candidate_filter_ignores_landmark_and_invalid_schema(self):
        from lab.ltc.ltc_stage11_eval import _stage12_multi_fixes

        t_bc = np.eye(4)
        origin = np.zeros(3)
        pose = np.eye(3).tolist()
        landmark = {"pose": {"enu_m": [1.0, 2.0, 3.0]}, "window": 1}
        good_a = {"enu_m": [10.0, 0.0, 0.0], "r_world_camera": pose, "inliers": 100}
        good_b = {"enu_m": [14.0, 0.0, 0.0], "r_world_camera": pose, "inliers": 90}
        nan_c = {"enu_m": [np.nan, 0.0, 0.0], "r_world_camera": pose, "inliers": 80}
        bad_c = {"enu_m": [20.0], "r_world_camera": pose, "inliers": 70}
        row = {"status": "visual_fix", "candidates": [landmark, good_a, good_b, nan_c, bad_c]}
        fixes, qualities = _stage12_multi_fixes(row, 1.0, t_bc, origin)
        self.assertEqual(len(fixes), 2)
        self.assertEqual([q["inliers"] for q in qualities], [100, 90])
        # Landmark-schema candidates alone must not enter the multi-fix path.
        row_landmark = {"status": "visual_fix", "candidates": [landmark, landmark]}
        fixes, _ = _stage12_multi_fixes(row_landmark, 1.0, t_bc, origin)
        self.assertEqual(fixes, [])

    @unittest.skipUnless(HAS_NUMPY, "requires numpy")
    def test_fused_fix_delegates_to_apply_delayed_fix(self):
        class RecordingLocalizer(AsyncOnlineLocalizer):
            def __init__(self, config):
                super().__init__(config)
                self.delayed_calls = []

            def apply_delayed_fix(self, fix, imu, noise, **kwargs):
                self.delayed_calls.append((fix, kwargs.get("r_pose")))
                return super().apply_delayed_fix(fix, imu, noise, **kwargs)

        loc = RecordingLocalizer(OnlineConfig())
        imu = _imu(3.0, hz=10)
        noise = np.zeros((15, 15))
        loc.initialize(Fix(0.0, np.zeros(3), np.eye(3)), np.array([10.0, 0.0, 0.0]))
        loc.step_fast(1, 1_000_000, 1.0, imu, noise)
        fixes = [
            Fix(1.0, np.array([10.0, 0.0, 0.0]), np.eye(3)),
            Fix(1.0, np.array([12.0, 0.0, 0.0]), np.eye(3)),
        ]
        ok, _, _ = loc.apply_multi_fix(fixes, [None, None], imu, noise, current_t=1.0)
        self.assertTrue(ok)
        self.assertEqual(len(loc.delayed_calls), 1)
        fused, r_pose = loc.delayed_calls[0]
        self.assertAlmostEqual(float(fused.p[0]), 11.0, places=6)
        self.assertEqual(r_pose.shape, (6, 6))

    @unittest.skipUnless(HAS_NUMPY, "requires numpy")
    def test_velocity_refit_runs_through_multi_fix_path(self):
        from trailfix.core.online_refit import RefitOnlineConfig, VelocityRefitOnlineLocalizer

        loc = VelocityRefitOnlineLocalizer(RefitOnlineConfig())
        imu = _imu(3.0, hz=10)
        noise = np.zeros((15, 15))
        loc.initialize(Fix(0.0, np.zeros(3), np.eye(3)))
        loc.step_fast(1, 1_000_000, 1.0, imu, noise)
        fixes = [
            Fix(1.0, np.array([10.0, 0.0, 0.0]), np.eye(3)),
            Fix(1.0, np.array([12.0, 0.0, 0.0]), np.eye(3)),
        ]
        ok, _, _ = loc.apply_multi_fix(fixes, [None, None], imu, noise, current_t=1.0)
        self.assertTrue(ok)
        self.assertGreaterEqual(loc.refit_count, 1)
        self.assertAlmostEqual(float(loc.state.v[0]), 11.0, delta=1.0)

    @unittest.skipUnless(HAS_NUMPY, "requires numpy")
    def test_mismatched_timestamps_raise(self):
        loc, imu, noise = _loc()
        fixes = [
            Fix(1.0, np.array([11.0, 0.0, 0.0]), np.eye(3)),
            Fix(2.0, np.array([12.0, 0.0, 0.0]), np.eye(3)),
        ]
        with self.assertRaises(ValueError):
            loc.apply_multi_fix(fixes, [None, None], imu, noise, current_t=1.0)


if __name__ == "__main__":
    unittest.main()
