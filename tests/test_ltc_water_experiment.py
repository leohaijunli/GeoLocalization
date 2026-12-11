from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from rasterio.transform import from_origin

from lab import ltc_landmark_vision as landmark
from lab.ltc_forest_cases import MAP_CRS, RANDOM_WATER
from lab.ltc_forest_vision import Surface
from lab.uav_visloc_check import fingerprint, write_json


HAS_SCIPY = find_spec("scipy") is not None
if HAS_SCIPY:
    from lab import ltc_fusion_robust as robust
    from lab.ltc_forest_fusion import Fix, IMU


class LandmarkTests(unittest.TestCase):
    def test_map_samples_follow_resized_pixel_edges(self):
        features = landmark.map_features(np.zeros((40, 44), dtype=np.uint8), from_origin(10., 30., 1., 1.))
        inside, row, col = landmark.sample(features, np.array([9.9, 10.1, 11.9, 12.1, 53.9, 54.]),
                                           np.full(6, 29.5))
        np.testing.assert_array_equal(inside, [False, True, True, True, True, False])
        np.testing.assert_array_equal(row, [0, 0, 0, 0])
        np.testing.assert_array_equal(col, [0, 0, 1, 21])
        self.assertIsNone(features["distance"])  # Flat image has no shoreline.

    def test_projection_excludes_out_of_map_and_upward_rays(self):
        surface = Surface(np.zeros((20, 20)), np.ones((20, 20), dtype=bool), from_origin(0., 20., 1., 1.))
        camera = {"K": [[100., 0., 0.], [0., 100., 0.], [0., 0., 1.]], "dist": [0.] * 4}
        pixels = np.array([0., 100.])
        centre = np.array([10., 10., 20.])
        points = landmark.backproject(pixels, np.zeros(2), np.diag([1., -1., -1.]), centre, camera, surface, 0.)
        np.testing.assert_allclose(points[0], [10., 10., 0.])
        self.assertTrue(np.isnan(points[1]).all())
        upward = landmark.backproject(pixels, np.zeros(2), np.eye(3), centre, camera, surface, 0.)
        self.assertTrue(np.isnan(upward).all())

    def test_landmark_gate_rejects_missing_shore_and_thin_map_support(self):
        good = {"map_support": 1., "shore_support": 1., "agreement": .9, "shore_median_m": 5.}
        self.assertTrue(landmark.landmark_ok(good))
        for change in ({"map_support": .1}, {"shore_support": .1}, {"shore_median_m": None},
                       {"shore_median_m": 16.}, {"agreement": .79}):
            with self.subTest(change=change):
                self.assertFalse(landmark.landmark_ok(dict(good, **change)))

    def test_scoring_checks_trajectory_hash_before_opening_reference(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            tracks = root / "tracks.json"
            out = root / "score.json"
            write_json(tracks, {"schema": "ltc-robust-trajectories-v1"})
            with self.assertRaisesRegex(ValueError, "Incorrect freeze record"):
                landmark.score(root / "visual.json", tracks, "0" * 64, out, root / "ins.csv", "0" * 64)
            self.assertFalse(out.exists())

    def test_scoring_rejects_misaligned_trajectory_before_opening_reference(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            visual, tracks, out = (root / name for name in ("visual.json", "tracks.json", "score.json"))
            metadata = {"case": RANDOM_WATER.name, "campaign": RANDOM_WATER.campaign, "horizontal_crs": MAP_CRS}
            rows = [{"frame": frame, "timestamp_us": k * 1_000_000} for k, frame in enumerate(RANDOM_WATER.frame_ids)]
            write_json(visual, dict(metadata, schema="ltc-landmark-visual-v1", rows=rows))
            write_json(tracks, dict(metadata, schema="ltc-robust-trajectories-v1", natural=rows,
                                    controlled_blackout=rows[::-1], frozen_visual={"sha256": fingerprint(visual)}))
            with self.assertRaisesRegex(ValueError, "Trajectory timeline differs"):
                landmark.score(visual, tracks, fingerprint(tracks), out, root / "ins.csv", "0" * 64)
            self.assertFalse(out.exists())


@unittest.skipUnless(HAS_SCIPY, "LTC robust fusion needs optional SciPy")
class RobustReplayTests(unittest.TestCase):
    @staticmethod
    def pose(east):
        return {"enu_m": [east, 0., 100.], "r_world_camera": np.eye(3).tolist(),
                "inliers": 40, "hull_fraction": .4, "median_px": 3.}

    @staticmethod
    def imu(acceleration=0.):
        t = np.arange(-.1, 10., .005)
        axes = np.tile([0., 0., 0., acceleration, 0., 9.81], (len(t), 1))
        return IMU(t, axes)

    def test_weak_visual_fix_inflates_pose_covariance(self):
        pose = self.pose(0.)
        weak = dict(pose, inliers=20, hull_fraction=.1)
        np.testing.assert_allclose(robust.observation_cov(weak), 6 * robust.observation_cov(pose))

    def test_imu_preintegrated_velocity_includes_acceleration(self):
        fixes = [Fix(0., np.zeros(3), np.eye(3)), Fix(1., np.array([3., 0., 0.]), np.eye(3))]
        velocity, method = robust.initial_velocity(fixes, self.imu(acceleration=2.))
        np.testing.assert_allclose(velocity, [4., 0., 0.], atol=1e-10)
        self.assertEqual(method, "imu_preintegrated_two_fix")

    def test_huber_downweights_then_rejects_extreme_residual(self):
        state = robust.RobustFilter(Fix(0., np.zeros(3), np.eye(3)), np.zeros(3))
        nominal = robust.observation_cov(self.pose(0.))
        ok, nis, weight = state.robust_correct(Fix(1., np.array([30., 0., 0.]), np.eye(3)), nominal)
        self.assertTrue(ok)
        self.assertGreater(nis, robust.HUBER_NIS)
        self.assertGreater(weight, 0.)
        self.assertLess(weight, 1.)
        self.assertGreater(state.p[0], 0.)
        self.assertLess(state.p[0], 15.)
        before = state.p.copy()
        ok, nis, weight = state.robust_correct(Fix(2., np.array([2000., 0., 0.]), np.eye(3)), nominal)
        self.assertFalse(ok)
        self.assertGreater(nis, robust.HARD_NIS)
        self.assertEqual(weight, 0.)
        np.testing.assert_array_equal(state.p, before)

    def test_multi_hypothesis_can_recover_from_biased_first_choice(self):
        rows = []
        for index, east in enumerate([80., 82., 4., None]):
            pose = None if east is None else self.pose(east)
            rows.append({"frame": index, "timestamp_us": index * 1_000_000,
                         "status": "no_match" if east is None else "visual_fix", "camera_pose": pose,
                         "candidates": [{"pose": self.pose(2. * index), "fusion_eligible": True}]
                         if index < 2 else [{"pose": self.pose(200.), "fusion_eligible": False}]})
        inputs = (self.imu(), np.zeros((15, 15)), np.eye(4))
        result = robust.replay(rows, *inputs, origin=np.zeros(3))
        self.assertEqual(result[:2], robust.replay(rows[:2], *inputs, origin=np.zeros(3)))
        self.assertEqual(result[1]["vision_imu_en_m"], [82., 0.])
        self.assertGreater(result[1]["hypotheses"], 1)
        self.assertEqual(result[2]["fusion_status"], "vision_imu")
        self.assertTrue(result[2]["velocity_refit"])
        np.testing.assert_allclose(result[2]["vision_imu_en_m"], [4., 0.], atol=1e-8)
        self.assertEqual(result[3]["fusion_status"], "imu_only")
        self.assertIsNone(result[3]["visual_en_m"])
        np.testing.assert_allclose(result[3]["vision_imu_en_m"], [6., 0.], atol=1e-8)
