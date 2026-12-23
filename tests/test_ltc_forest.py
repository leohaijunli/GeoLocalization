from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

import cv2
import numpy as np
from rasterio.transform import from_origin

from lab.ltc import RESULTS_DIR, ltc_forest_vision as vision, ltc_match_evidence as match_evidence
from lab.ltc.ltc_demo_video import CYAN, GOLD, bearing, camera_panel, draw_camera_track, motion, scaled
from lab.ltc.ltc_forest_cases import AUTUMN, CASES, MAP_CRS, ORIGINAL, SUBURB, SUMMER, URBAN, WATER, case_for
from lab.ltc.ltc_forest_inputs import fetch_file
from lab.ltc.ltc_forest_map import map_grid, snapped_window
from lab.ltc.ltc_forest_score import METHODS, compare, score
from lab.ltc.ltc_forest_summary import case_files, case_group, continuity, controlled_comparison, join_scores
from lab.ltc.ltc_pnp_compare import compare_case, compare_method, variant_files
from lab.ltc.ltc_scene_selection import PIXELS, candidates, draw_each, fixed_box
from lab.ltc.io_utils import fingerprint, write_json


HAS_SCIPY = find_spec("scipy") is not None
if HAS_SCIPY:
    from lab.ltc import ltc_forest_fusion as fusion


class ForestTests(unittest.TestCase):
    def test_rotated_resized_points_restore_original_pixels(self):
        original = np.arange(35).reshape(5, 7)
        for turns in range(4):
            rotated = np.rot90(original, turns)
            y, x = np.indices(rotated.shape)
            sample = np.stack((x.ravel(), y.ravel()), axis=1)
            wh = np.array(rotated.shape[::-1])
            model_pixels = (sample + .5) * 2 - .5
            restored = vision.source_pixels(model_pixels, original.shape, wh * 2, turns).astype(int)
            np.testing.assert_equal(original[restored[:, 1], restored[:, 0]], rotated.ravel())

    def pose_fixture(self):
        origin = np.array([*ORIGINAL.bounds[:2], 0.])
        x, y = origin[:2] + [420, 520]
        transform = from_origin(x - 175, y + 135, 5., 5.)
        i, j = np.meshgrid(np.arange(70), np.arange(54))
        heights = 150 + 3 * np.cos(.35*i) * np.sin(.25*j)
        surface = vision.Surface(heights, np.ones_like(heights, dtype=bool), transform)
        e, n = transform @ (i[4:50:7, 4:66:7]+.5, j[4:50:7, 4:66:7]+.5)
        xy = np.column_stack((e.ravel(), n.ravel()))
        camera = {"width": 1600, "height": 1100, "K": [[1200, 0, 800], [0, 1200, 550], [0, 0, 1]],
                  "dist": [-.11, .03, .001, 0.]}
        rvec = np.array([np.pi - .05, .02, .01])
        center = np.array([x - 21, y + 14, 535.])
        z, good = surface.heights(xy)
        self.assertTrue(good.all())
        image, _ = cv2.projectPoints(np.column_stack((xy, z)) - origin, rvec,
                                     -cv2.Rodrigues(rvec)[0] @ (center - origin),
                                     np.array(camera["K"], dtype=float), np.array(camera["dist"]))
        return image.reshape(-1, 2), xy, surface, camera, center

    def test_pnp_reports_camera_position_not_ground_intersection(self):
        image, xy, surface, camera, center = self.pose_fixture()
        pose, inliers = vision.solve_pose(image, xy, surface, camera)
        self.assertIsNotNone(pose)
        self.assertEqual(inliers, len(image))
        np.testing.assert_allclose(pose.easting_northing_height, center, atol=1e-3, rtol=0)

    def test_pnp_inlier_gate_is_configurable(self):
        image, xy, surface, camera, center = self.pose_fixture()
        spread = np.array([0, 4, 8, 18, 22, 26, 36, 54, 58, 62])
        self.assertEqual(vision.solve_pose(image[spread], xy[spread], surface, camera), (None, 0))
        pose, inliers = vision.solve_pose(image[spread], xy[spread], surface, camera, minimum_inliers=10)
        self.assertIsNotNone(pose)
        self.assertEqual(inliers, 10)
        np.testing.assert_allclose(pose.easting_northing_height, center, atol=1e-3, rtol=0)
        fewer = spread[:-1]
        self.assertEqual(vision.solve_pose(image[fewer], xy[fewer], surface, camera, minimum_inliers=10), (None, 0))

    def test_pnp_10_inliers_still_require_image_coverage(self):
        image, xy, surface, camera, _ = self.pose_fixture()
        nearby = np.argsort(np.linalg.norm(image - np.array(camera["K"])[:2, 2], axis=1))[:10]
        pose, inliers = vision.solve_pose(image[nearby], xy[nearby], surface, camera, minimum_inliers=10)
        self.assertIsNone(pose)
        self.assertEqual(inliers, 10)

    def test_pnp_10_inliers_still_require_30_percent_of_valid_pairs(self):
        image, xy, surface, camera, _ = self.pose_fixture()
        raw = (True, np.zeros((3, 1)), np.zeros((3, 1)), np.arange(10).reshape(-1, 1))
        with patch.object(cv2, "solvePnPRansac", return_value=raw), patch.object(cv2, "solvePnPRefineLM") as refine:
            result = vision.solve_pose(image[:34], xy[:34], surface, camera, minimum_inliers=10)
            self.assertEqual(result, (None, 10))
            refine.assert_not_called()

    @unittest.skipUnless(HAS_SCIPY, "LTC IMU experiment needs optional SciPy")
    def test_imu_preintegration_is_causal_and_keeps_gravity_out_of_position(self):
        t = np.arange(-1., 3., .005)
        axes = np.zeros((len(t), 6))
        axes[:, 5] = 9.81
        axes[t > 1.031, 3] = 1000
        imu = fusion.IMU(t, axes)
        state = fusion.Filter(fusion.Fix(0., np.zeros(3), np.eye(3)), np.array([2., 1., 0.]))
        state.predict(imu, 1.031, np.zeros((15, 15)))
        np.testing.assert_allclose(state.p, [2.062, 1.031, 0], atol=1e-10)

    @unittest.skipUnless(HAS_SCIPY, "LTC IMU experiment needs optional SciPy")
    def test_no_seed_no_fix_and_coast_expires(self):
        rows = [{"frame": i, "timestamp_us": int(i*1e6), "cov_forest": 1., "status": "visual_fix" if i < 2 else "no_match",
                 "camera_pose": {"enu_m": (fusion.ORIGIN + [2*i, 1, 200]).tolist(),
                                 "r_world_camera": np.eye(3).tolist()} if i < 2 else None} for i in range(9)]
        t = np.arange(-1., 9.01, .005)
        axes = np.tile([0., 0., 0., 0., 0., 9.81], (len(t), 1))
        imu = fusion.IMU(t, axes)
        noise = np.eye(15)*1e-8
        result = fusion.replay(rows, imu, noise, np.eye(4))
        self.assertEqual([r["fusion_status"] for r in result],
                         ["visual_seed", "initialized", *(["imu_only"]*5), "no_position", "no_position"])
        np.testing.assert_allclose(result[5]["vision_imu_en_m"], (fusion.ORIGIN + [10., 1, 0])[:2], rtol=0, atol=1e-8)
        result = fusion.replay(rows, imu, noise, np.eye(4), (0, 1))
        self.assertTrue(all(r["vision_imu_en_m"] is None for r in result))

    def test_match_evidence_only_accepts_a_pose_that_reproduces_the_frozen_row(self):
        pose = vision.Pose(np.array([10., 20., 30.]), np.eye(3), 42, .61, 1.75)
        frozen = {"inliers": 42, "hull_fraction": .61, "median_px": 1.75, "enu_m": [10., 20., 30.]}
        candidate = {"pose": pose}
        self.assertEqual(match_evidence.pick([candidate], frozen), (candidate, True))
        moved = vision.Pose(np.array([10.01, 20., 30.]), np.eye(3), 42, .61, 1.75)
        self.assertEqual(match_evidence.pick([{"pose": moved}], frozen), ({"pose": moved}, False))

    def test_demo_overlay_scales_onboard_pixels_to_the_camera_panel(self):
        np.testing.assert_allclose(scaled([[0, 0], [1600, 1100]]), [[0, 0], [528, 363]], rtol=0, atol=1e-9)

    def test_demo_motion_uses_only_previously_output_positions(self):
        positions = [[0., 0.], [3., 4.], None, [6., 8.], [6., 8.]]
        self.assertIsNone(motion(positions, 0))
        self.assertEqual(motion(positions, 1), (3., 4.))
        self.assertIsNone(motion(positions, 2))
        self.assertIsNone(motion(positions, 3))
        self.assertIsNone(motion(positions, 4))

    def test_demo_bearing_is_north_up_and_clockwise(self):
        for east, north, degrees, name in ((0., 10., 0., "N"), (7., 7., 45., "NE"), (10., 0., 90., "E"),
                                           (7., -7., 135., "SE"), (0., -10., 180., "S"),
                                           (-7., -7., 225., "SW"), (-10., 0., 270., "W"),
                                           (-7., 7., 315., "NW")):
            with self.subTest(name=name):
                angle, point = bearing(east, north)
                self.assertAlmostEqual(angle, degrees, places=9)
                self.assertEqual(point, name)

    def test_demo_track_and_arrow_share_the_cross_and_follow_camera_axes(self):
        query = np.full((1100, 1600, 3), 91, np.uint8)
        observation = {"status": "no_match", "camera_pose": None}
        x, y = centre = 266, 185
        # An eastward displacement moves down in this rotated nadir camera.
        rotation = np.array([[0., 1., 0.], [1., 0., 0.], [0., 0., -1.]])
        past = [[0., 20.], [60., 20.], [160., 20.]]
        panel = camera_panel(query, observation, None, past + [[160., 400.]], 2, centre, rotation)
        np.testing.assert_array_equal(panel, camera_panel(query, observation, None, past, 2, centre, rotation))
        np.testing.assert_array_equal(panel[y - 22, x], GOLD)
        self.assertTrue(np.all(panel[y, x] > 225))  # white cross overlays the junction
        np.testing.assert_array_equal(panel[y + 23, x], CYAN)
        self.assertTrue((panel[-130:, -150:] == 91).all())  # no lower-right inset

    def test_demo_camera_track_stops_at_gaps_and_omits_a_stationary_arrow(self):
        centre = 264, 185
        rotation = np.diag([1., -1., -1.])
        positions = [[0., 0.], [180., 0.], None, [40., 0.], [100., 0.], [100., 0.]]
        for index, axes in ((0, rotation), (2, rotation), (3, rotation), (4, None)):
            with self.subTest(index=index):
                panel = np.zeros((363, 528, 3), np.uint8)
                draw_camera_track(panel, positions, index, centre, axes)
                self.assertFalse(panel.any())
        panel = np.zeros((363, 528, 3), np.uint8)
        draw_camera_track(panel, positions, 5, centre, rotation)
        np.testing.assert_array_equal(panel[185, 244], GOLD)
        self.assertFalse(panel[:, :225].any())  # earlier run is not connected to the resumed trail
        self.assertFalse(np.any(np.all(panel == CYAN, axis=2)))

    @unittest.skipUnless(HAS_SCIPY, "LTC IMU experiment needs optional SciPy")
    def test_demo_camera_rotation_uses_current_imu_attitude_during_coast(self):
        t_bc = np.eye(4)
        t_bc[:3, :3] = fusion.exp([.20, .12, 0.])
        initial_rotation = np.diag([1., -1., -1.])
        observations = [{"frame": i, "timestamp_us": i * 1_000_000, "cov_forest": 1.,
                         "status": "visual_fix" if i < 2 else "no_match",
                         "camera_pose": {"enu_m": (fusion.ORIGIN + [i, 1., 200.]).tolist(),
                                         "r_world_camera": initial_rotation.tolist()} if i < 2 else None}
                        for i in range(3)]
        t = np.arange(-.01, 2.02, .005)
        imu = fusion.IMU(t, np.tile([0., 0., .14, 0., 0., 9.81], (len(t), 1)))
        rotations = []
        noise = np.eye(15) * 1e-8
        result = fusion.replay(observations, imu, noise, t_bc, camera_rotations=rotations)
        self.assertEqual(result, fusion.replay(observations, imu, noise, t_bc))
        self.assertEqual(result[2]["fusion_status"], "imu_only")
        np.testing.assert_allclose(rotations[1], initial_rotation, rtol=0, atol=1e-10)
        mount = t_bc[:3, :3]
        np.testing.assert_allclose(rotations[2], initial_rotation @ mount.T @ fusion.exp([0., 0., .14]) @ mount,
                                   rtol=0, atol=1e-10)

    def test_pnp_variant_files_sit_beside_the_frozen_baseline(self):
        base = case_files(RESULTS_DIR, ORIGINAL)
        trial = variant_files(RESULTS_DIR, ORIGINAL)
        self.assertEqual([p.name for p in trial],
                         ["ltc-forest-pnp10-visual.json", "ltc-forest-pnp10-trajectories.json",
                          "ltc-forest-pnp10-scores.json"])
        self.assertEqual({p.parent for p in trial}, {base[0].parent})
        self.assertFalse(set(base) & set(trial))

    def test_pnp_comparison_keeps_all_frames_and_flags_large_new_errors(self):
        result = compare_method([1., None, 8., None, None], [2., 30., None, 10., None])
        self.assertEqual(result["pnp10"]["samples"], 5)
        self.assertEqual(result["pnp10"]["within_m_all_samples"], {"5": 1, "10": 2, "25": 2})
        self.assertEqual(result["shared_outputs"]["samples"], 1)
        self.assertEqual(result["new_outputs_at_10"]["outputs"], 2)
        self.assertEqual(result["new_outputs_over_25m"], 1)
        self.assertEqual(result["lost_outputs_at_10"], 1)

    def test_pnp_comparison_rejects_other_changes(self):
        sample = {"frame": ORIGINAL.first, "timestamp_us": 1}
        inputs = {"inputs_sha256": "camera-and-imu", "map_sha256": "map", "model_sha256": "models",
                  "rows": [dict(sample, status="no_match", camera_pose=None)]}
        scores = {"reference": {"normalized_slice_sha256": "reference"}, "map_match_status_counts": {},
                  "natural": {"rows": [dict(sample, errors_m=dict.fromkeys(METHODS, None))]}}
        tracks = {"parameters": {}, "imu_sha256": "imu"}
        base = dict(inputs, method={"inliers_min": 20, "inlier_ratio_min": .30}), tracks, scores, "baseline"
        trial = dict(inputs, method={"inliers_min": 10, "inlier_ratio_min": .30}), tracks, scores, "trial"
        with patch("lab.ltc.ltc_pnp_compare.load_run", side_effect=(base, trial)):
            self.assertEqual(compare_case(RESULTS_DIR, ORIGINAL)["methods"][METHODS[0]]["pnp10"]["outputs"], 0)
        for change in ({"map_sha256": "different-map"}, {"method": {"inliers_min": 10, "inlier_ratio_min": .20}}):
            with self.subTest(change=change), patch("lab.ltc.ltc_pnp_compare.load_run",
                                                  side_effect=(base, (dict(trial[0], **change), *trial[1:]))):
                with self.assertRaisesRegex(ValueError, "same frames, map, reference and settings"):
                    compare_case(RESULTS_DIR, ORIGINAL)

    def test_score_keeps_missing_samples_and_compares_shared_times(self):
        rows = [{"frame": i, "timestamp_us": i, "t_s": float(i), "fusion_status": status, "map_match_status": status,
                 "visual_withheld": False, "imu_age_s": float(i), "visual_en_m": [3, 4] if i == 0 else None,
                 "vision_imu_en_m": [3, 4] if i != 2 else None,
                 "constant_velocity_en_m": [8, 6] if i != 2 else None}
                for i, status in enumerate(("visual_seed", "imu_only", "no_position"))]
        result = compare(rows, np.zeros((3, 2)))
        self.assertEqual(result["summary"]["visual_en_m"]["within_m_all_samples"]["5"], 1)
        self.assertEqual(result["summary"]["vision_imu_en_m"]["output_fraction"], 2 / 3)
        self.assertEqual(result["on_shared_visual_timestamps"]["samples"], 1)
        self.assertEqual(result["imu_only_vs_constant_velocity"]["samples"], 1)
        self.assertEqual(result["imu_only_vs_constant_velocity"]["constant_velocity_en_m"]["rmse_m"], 10)

    def test_scoring_requires_a_frozen_trajectory_before_opening_reference(self):
        with patch.object(Path, "read_bytes", return_value=b"{}"), patch.object(Path, "read_text") as reference:
            with self.assertRaisesRegex(ValueError, "freeze"):
                score(Path("visual.json"), Path("tracks.json"), "0"*64, Path("unused-scores.json"), Path("ins.csv"))
            reference.assert_not_called()

    def test_case_registry_preserves_original_and_rejects_mismatched_campaign(self):
        self.assertEqual(case_for({"campaign": ORIGINAL.campaign}), ORIGINAL)
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            case_for({"case": ORIGINAL.name, "campaign": "wrong"})
        complete = [{"frame": i, "timestamp_us": t * 1_000_000} for t, i in enumerate(ORIGINAL.frame_ids)]
        ORIGINAL.validate_timeline(complete)
        with self.assertRaisesRegex(ValueError, "query frames"):
            ORIGINAL.validate_timeline(complete[:-1])

    def test_case_maps_cover_every_pixel_once_without_seam_shift(self):
        for case in CASES.values():
            with self.subTest(case=case.name):
                transform, (h, w) = map_grid(.2, case.bounds)
                coverage = np.zeros((h, w), dtype=np.uint8)
                x0, y0, x1, y1 = case.bounds
                for tile in case.tiles:
                    bounds = (max(x0, tile.east*1000), max(y0, tile.north*1000),
                              min(x1, (tile.east+1)*1000), min(y1, (tile.north+1)*1000))
                    coverage[snapped_window(bounds, transform).toslices()] += 1
                self.assertTrue((coverage == 1).all())

    def test_scene_selection_checks_every_frame_and_separates_land_cover_classes(self):
        frames = np.arange(651)
        camera = np.column_stack((frames, frames * 20_000))
        footprint = np.tile([3300, 5300, 3600, 5600], (651, 1))
        available = {(3, 4), (3, 5), (4, 5)}
        self.assertIsNone(fixed_box((3300, 5300, 3600, 5600), {(8, 5)}))
        counts = {code: np.zeros(len(frames), dtype=np.int64) for code in ("111", "112", "511", "512")}
        counts["112"][:] = .8 * PIXELS

        def matches(terrain):
            return list(candidates("fixture", camera, counts, footprint, terrain, available, 13))

        self.assertEqual(len(matches(SUBURB)), 1)
        self.assertEqual(matches(URBAN), [])
        counts["111"][23] = .11 * PIXELS  # An intermediate (not sampled at 1 Hz) frame.
        self.assertEqual(matches(SUBURB), [])
        counts["111"][:] = 0
        counts["112"][:] = 0
        counts["511"][:] = .30 * PIXELS
        counts["512"][:] = .35 * PIXELS
        rows = matches(WATER)
        self.assertEqual(len(rows), 1)
        self.assertAlmostEqual(rows[0]["minimum_share"], .65)

    def test_shared_campaign_download_is_written_once(self):
        response = MagicMock(status_code=200, headers={"Content-Length": "3"})
        response.__enter__.return_value = response
        response.iter_content.return_value = [b"a", b"bc"]
        request = Mock(return_value=response)
        with TemporaryDirectory() as temp, patch.dict("sys.modules", {"requests": SimpleNamespace(get=request)}):
            path = Path(temp) / "camera.json"
            with ThreadPoolExecutor(2) as pool:
                jobs = [pool.submit(fetch_file, "https://example.org/calibration/camera.json", path, 10)
                        for _ in range(2)]
                for job in jobs:
                    job.result()
            self.assertEqual(path.read_bytes(), b"abc")
            request.assert_called_once()

    def test_random_sampling_is_reproducible_and_not_ordered_by_purity(self):
        items = [{"campaign": "fixture", "first": i, "minimum_share": purity}
                 for i, purity in enumerate((.99, .61, .8))]
        one = draw_each({"water": items}, 0)["water"]
        self.assertEqual(one["eligible_starts"], 3)
        self.assertEqual(one["selected"]["minimum_share"], .61)
        self.assertEqual(one, draw_each({"water": list(reversed(items))}, 0)["water"])
        with self.assertRaisesRegex(ValueError, "No eligible"):
            draw_each({"water": []}, 0)

    def test_random_cases_do_not_enter_the_initial_terrain_summary(self):
        initial = {c.terrain.name for c in CASES.values() if case_group(c) == "terrain"}
        random = [c for c in CASES.values() if case_group(c) == "random-terrain"]
        self.assertEqual(initial, {"suburb", "urban", "water"})
        self.assertCountEqual([c.terrain.name for c in random], initial)
        # Long validation cases intentionally overlap the short frozen clips,
        # so the overlap invariant only applies to the original fixed cases.
        fixed = [c for c in CASES.values() if case_group(c) not in ("random-terrain", "long")]
        for case in random:
            self.assertFalse(any(other.campaign == case.campaign and case.first <= other.last
                                 and other.first <= case.last for other in fixed))

    def test_long_cases_form_their_own_group(self):
        long_cases = {c.name for c in CASES.values() if case_group(c) == "long"}
        self.assertEqual(long_cases, {"suburb_long_31s", "forest_long_31s", "water_long_31s"})
        for case in CASES.values():
            if case.name not in long_cases:
                continue
            self.assertIn("_long", case.name)
            self.assertNotIn(case.name, {c.name for c in CASES.values()
                                         if case_group(c) in ("terrain", "forest", "random-terrain")})

    def test_fixed_random_cases_match_the_frozen_draw(self):
        frozen = json.loads((RESULTS_DIR / "ltc-terrain-random-selection.json").read_bytes())
        for case in CASES.values():
            if case_group(case) != "random-terrain":
                continue
            with self.subTest(case=case.name):
                row = frozen["draws"][case.terrain.name]["selected"]
                self.assertEqual((case.campaign, case.first, case.last, case.chunk),
                                 (row["campaign"], row["first"], row["last"], row["chunk"]))
                self.assertEqual(case.bounds, tuple(row["bounds"]))
                self.assertEqual([(tile.east, tile.north) for tile in case.tiles], list(map(tuple, row["tiles"])))

    def test_scoring_rejects_cross_case_vision_before_opening_reference(self):
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            visual, trajectory = directory / "visual.json", directory / "trajectory.json"
            write_json(visual, {"schema": "ltc-forest-visual-v1", "horizontal_crs": MAP_CRS,
                                "case": SUMMER.name, "campaign": SUMMER.campaign})
            write_json(trajectory, {"schema": "ltc-forest-trajectories-v1", "horizontal_crs": MAP_CRS,
                                    "case": AUTUMN.name, "campaign": AUTUMN.campaign,
                                    "frozen_visual": {"sha256": fingerprint(visual)}})
            with patch.object(Path, "read_text") as reference:
                with self.assertRaisesRegex(ValueError, "corresponding visual"):
                    score(visual, trajectory, fingerprint(trajectory), directory / "scores.json",
                          directory / "ins.csv")
                reference.assert_not_called()

    def test_multicase_summary_retains_failures_and_pairs_only_shared_outputs(self):
        def sample(t, status, errors):
            return {"t_s": t, "fusion_status": status, "errors_m": dict(zip(METHODS, errors, strict=True)),
                    "map_match_status": "visual_fix" if errors[0] is not None else "no_match",
                    "visual_withheld": False}

        rows = [sample(0., "initialized", (2., 2., 2.)), sample(1., "imu_only", (None, 25., 4.)),
                sample(2., "no_position", (None, None, None)), sample(3., "imu_only", (None, None, 8.))]
        result = join_scores(rows)
        self.assertEqual(result["summary"][METHODS[2]]["output_fraction"], .75)
        self.assertEqual(result["summary"][METHODS[0]]["within_m_all_samples"]["5"], 1)
        self.assertEqual(result["imu_only_vs_constant_velocity"]["samples"], 1)
        self.assertEqual(result["imu_only_vs_constant_velocity"][METHODS[2]]["rmse_m"], 4.)
        self.assertEqual(continuity(rows, METHODS[2]), {"longest_interval_between_outputs_s": 2.,
                                                        "longest_consecutive_output_samples": 2})
        control = [dict(rows[1], visual_withheld=True), dict(rows[1], visual_withheld=True)]
        gap = controlled_comparison(rows[:2], control)
        self.assertEqual(gap["withheld_usable_visual_fixes"], 1)
        self.assertEqual(gap["paired_extrapolation_samples"], 1)
        self.assertEqual(gap[METHODS[2]]["rmse_m"], 4.)


if __name__ == "__main__":
    unittest.main()
