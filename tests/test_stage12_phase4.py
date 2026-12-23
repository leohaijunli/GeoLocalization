"""Stage12 Phase 4 tests: adaptive relaxed acceptance gated by prior/consensus."""

from importlib.util import find_spec
import unittest
from unittest.mock import patch

HAS_NUMPY = find_spec("numpy") is not None
HAS_CV2 = find_spec("cv2") is not None
HAS_AFFINE = find_spec("affine") is not None

if HAS_NUMPY:
    import math

    import numpy as np
    from trailfix.core.filter import ACCEPTANCE_COV_SCALES, observation_cov, quality_scale
    from trailfix.core.matcher import (
        MAX_MEDIAN_PX, MIN_INLIER_RATIO, PnpAttempt, solve_pose, solve_pose_relaxed,
    )
    from trailfix.core.types import Pose, PriorHint
    from lab.ltc import ltc_forest_vision as vision
    from lab.ltc.ltc_forest_vision import AdaptiveAcceptance, _accept_soft_records, _strict_attempt


def _pose(x, y=0.0, *, geometry_ok=True, inliers=25, hull=.25, median=3.0,
          rotation=None, mode="strict"):
    rot = np.eye(3) if rotation is None else np.asarray(rotation, float)
    return Pose(np.array([float(x), float(y), 500.0]), rot, inliers, hull, median,
                geometry_ok=geometry_ok, acceptance_mode=mode)


def _soft(pose, *, tile=0, turns=2, count=None, total=40, median=None, hull=None,
          cells=5, centre_in=True, physical_ok=True):
    attempt = PnpAttempt(
        pose=pose,
        count=pose.inliers if count is None else int(count),
        total=int(total),
        raw_inliers=pose.inliers,
        median_px=pose.median_px if median is None else float(median),
        hull_fraction=pose.hull_fraction if hull is None else float(hull),
        grid_cells=int(cells),
        centre_in=bool(centre_in),
        physical_ok=bool(physical_ok),
        reason="ok",
    )
    return {"pose": pose, "turns": turns, "tile": tile, "attempt": attempt}


class Stage12Phase4Tests(unittest.TestCase):
    @unittest.skipUnless(HAS_NUMPY, "requires numpy")
    def test_consensus_accepts_two_tiles_and_rejects_single_tile(self):
        cfg = AdaptiveAcceptance(enabled=True, use_prior=False)
        r1 = _soft(_pose(100.0, 200.0, inliers=28, median=5.0), tile=0)
        r2 = _soft(_pose(108.0, 204.0, inliers=22, median=5.5), tile=1)
        accepted, summary = _accept_soft_records([r1, r2], None, cfg)
        self.assertEqual(len(accepted), 1)
        self.assertEqual(accepted[0].acceptance_mode, "relaxed_consensus")
        self.assertEqual(accepted[0].inliers, 28)
        self.assertEqual(summary["soft_records_valid"], 2)
        self.assertEqual(summary["soft_clusters"], 1)

        # Same tile with different rotations is not multi-tile consensus.
        same_a = _soft(_pose(100.0, 200.0), tile=4, turns=0)
        same_b = _soft(_pose(104.0, 202.0), tile=4, turns=2)
        accepted, summary = _accept_soft_records([same_a, same_b], None, cfg)
        self.assertEqual(accepted, [])
        self.assertEqual(summary["soft_clusters"], 1)
        self.assertEqual(summary["soft_cluster_modes"][0]["mode"], "rejected")

        # A single soft pose with no prior and no consensus is not accepted.
        accepted, _ = _accept_soft_records([_soft(_pose(100.0, 200.0))], None, cfg)
        self.assertEqual(accepted, [])

    @unittest.skipUnless(HAS_NUMPY, "requires numpy")
    def test_strict_attempt_preserves_raw_ransac_ratio_gate(self):
        # Relaxed PnP refines from raw ratio 0.20, but strict eligibility must
        # still require the pre-Phase4 raw ratio >= 0.30 even if refinement
        # happens to lift the post-refine ratio above 0.30.
        pose = _pose(100.0, 200.0, inliers=31, median=3.0, hull=.3)
        attempt = PnpAttempt(
            pose=pose, count=31, total=100, raw_inliers=25,
            median_px=3.0, hull_fraction=.3, grid_cells=6,
            centre_in=True, physical_ok=True, reason="ok",
        )
        self.assertFalse(_strict_attempt(attempt, False, 2))
        attempt.raw_inliers = 30
        self.assertTrue(_strict_attempt(attempt, False, 2))
        attempt.physical_ok = False
        self.assertFalse(_strict_attempt(attempt, False, 2))

    @unittest.skipUnless(HAS_NUMPY, "requires numpy")
    def test_prior_gate_requires_xy_radius_and_heading(self):
        prior = PriorHint(np.array([100.0, 200.0, 500.0]), np.eye(3),
                          sigma_m=20.0, heading_sigma_deg=5.0)
        cfg = AdaptiveAcceptance(enabled=True, use_prior=True, use_consensus=False)
        near = _soft(_pose(120.0, 200.0, median=5.0))
        accepted, summary = _accept_soft_records([near], prior, cfg)
        self.assertEqual(len(accepted), 1)
        self.assertEqual(accepted[0].acceptance_mode, "relaxed_prior")

        far = _soft(_pose(300.0, 200.0))
        accepted, _ = _accept_soft_records([far], prior, cfg)
        self.assertEqual(accepted, [])

        # 90 deg heading error exceeds max(10 deg floor, 2 * 5 deg).
        yaw90 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        wrong_heading = _soft(_pose(110.0, 200.0, rotation=yaw90))
        accepted, _ = _accept_soft_records([wrong_heading], prior, cfg)
        self.assertEqual(accepted, [])

        # Disabling the prior gate rejects the otherwise identical pose.
        no_prior_gate = AdaptiveAcceptance(enabled=True, use_prior=False, use_consensus=False)
        accepted, _ = _accept_soft_records([near], prior, no_prior_gate)
        self.assertEqual(accepted, [])

    @unittest.skipUnless(HAS_NUMPY, "requires numpy")
    def test_prior_and_consensus_mode_plus_partial_geometry_policy(self):
        prior = PriorHint(np.array([100.0, 200.0, 500.0]), np.eye(3),
                          sigma_m=20.0, heading_sigma_deg=5.0)
        cfg = AdaptiveAcceptance(enabled=True, use_prior=True, use_consensus=True)
        records = [
            _soft(_pose(102.0, 201.0, inliers=26, median=5.2), tile=0),
            _soft(_pose(106.0, 199.0, inliers=24, median=5.4), tile=3),
        ]
        accepted, _ = _accept_soft_records(records, prior, cfg)
        self.assertEqual(len(accepted), 1)
        self.assertEqual(accepted[0].acceptance_mode, "relaxed_prior_consensus")

        partial = [
            _soft(_pose(102.0, 201.0, geometry_ok=False, hull=.07), tile=0),
            _soft(_pose(106.0, 199.0, geometry_ok=False, hull=.08), tile=3),
        ]
        accepted, _ = _accept_soft_records(partial, prior, cfg)
        self.assertEqual(accepted, [])
        allow_partial = AdaptiveAcceptance(
            enabled=True, use_prior=True, use_consensus=True, require_strict_geometry=False,
        )
        accepted, _ = _accept_soft_records(partial, prior, allow_partial)
        self.assertEqual(len(accepted), 1)

        # Physical / coverage gate failures never enter soft clustering.
        bad = [
            _soft(_pose(100.0, 200.0), tile=0, physical_ok=False),
            _soft(_pose(101.0, 200.0), tile=1, centre_in=False),
            _soft(_pose(102.0, 200.0), tile=2, cells=2),
            _soft(_pose(103.0, 200.0), tile=3, median=8.0),
        ]
        accepted, summary = _accept_soft_records(bad, prior, cfg)
        self.assertEqual(accepted, [])
        self.assertEqual(summary["soft_records_valid"], 0)

    @unittest.skipUnless(HAS_NUMPY, "requires numpy")
    def test_visual_row_soft_is_fallback_only_and_never_outranks_strict(self):
        cfg = AdaptiveAcceptance(enabled=True, use_prior=False, use_consensus=True)
        row = {"frame": 1, "timestamp_us": 1_000_000, "forest_fraction": 1.0}
        strict = _pose(100.0, 200.0, inliers=40, hull=.3, median=2.0)
        soft_a = _soft(_pose(110.0, 200.0, inliers=45, hull=.4, median=5.0), tile=0)
        soft_b = _soft(_pose(114.0, 201.0, inliers=42, hull=.4, median=5.2), tile=1)
        with patch.object(vision, "_run_search", return_value=([strict], 50, 40, 4, [soft_a, soft_b])):
            result = vision.visual_row(
                row, np.zeros((8, 8), np.uint8), [None], object(), object(),
                {"width": 8, "height": 8, "K": [[1, 0, 4], [0, 1, 4], [0, 0, 1]], "dist": [0, 0, 0, 0]},
                (0.0, 0.0, 10.0, 10.0), adaptive=cfg,
            )
        self.assertEqual(result["status"], "visual_fix")
        self.assertEqual(result["camera_pose"]["acceptance_mode"], "strict")
        self.assertEqual(result["adaptive"]["soft_accepted"], 0)
        self.assertTrue(result["adaptive"]["skipped_strict_present"])
        self.assertEqual([c["acceptance_mode"] for c in result["candidates"]], ["strict"])

        # With no strict pose, consensus-gated soft candidates are exposed.
        with patch.object(vision, "_run_search", return_value=([], 50, 20, 4, [soft_a, soft_b])):
            result = vision.visual_row(
                row, np.zeros((8, 8), np.uint8), [None], object(), object(),
                {"width": 8, "height": 8, "K": [[1, 0, 4], [0, 1, 4], [0, 0, 1]], "dist": [0, 0, 0, 0]},
                (0.0, 0.0, 10.0, 10.0), adaptive=cfg,
            )
        self.assertEqual(result["status"], "visual_fix")
        self.assertIsNotNone(result["camera_pose"])
        self.assertEqual(result["camera_pose"]["acceptance_mode"], "relaxed_consensus")
        self.assertEqual(result["adaptive"]["soft_accepted"], 1)

        # A lone ungated near-miss stays no_match.
        with patch.object(vision, "_run_search", return_value=([], 50, 20, 4, [soft_a])):
            result = vision.visual_row(
                row, np.zeros((8, 8), np.uint8), [None], object(), object(),
                {"width": 8, "height": 8, "K": [[1, 0, 4], [0, 1, 4], [0, 0, 1]], "dist": [0, 0, 0, 0]},
                (0.0, 0.0, 10.0, 10.0), adaptive=cfg,
            )
        self.assertEqual(result["status"], "no_match")
        self.assertIsNone(result["camera_pose"])
        self.assertEqual(result["adaptive"]["soft_accepted"], 0)

    @unittest.skipUnless(HAS_NUMPY, "requires numpy")
    def test_consensus_support_suppresses_single_tile_prior_candidates(self):
        prior = PriorHint(np.array([100.0, 200.0, 500.0]), np.eye(3),
                          sigma_m=20.0, heading_sigma_deg=5.0)
        cfg = AdaptiveAcceptance(enabled=True, use_prior=True, use_consensus=True)
        # Two clusters: a two-tile consensus near the prior and a single-tile
        # prior-only near-miss 45 m away.  Only the consensus mode survives.
        records = [
            _soft(_pose(100.0, 200.0, inliers=30, median=5.0), tile=0),
            _soft(_pose(106.0, 201.0, inliers=25, median=5.2), tile=3),
            _soft(_pose(145.0, 200.0, inliers=38, median=4.5), tile=7),
        ]
        accepted, summary = _accept_soft_records(records, prior, cfg)
        self.assertEqual(len(accepted), 1)
        self.assertEqual(accepted[0].acceptance_mode, "relaxed_prior_consensus")
        self.assertAlmostEqual(accepted[0].easting_northing_height[0], 100.0)
        self.assertEqual(summary["soft_suppressed_prior_only"], 1)
        modes = [m["mode"] for m in summary["soft_cluster_modes"]]
        self.assertIn("suppressed_prior_only", modes)

        # Without any consensus cluster, the single-tile prior candidate is kept.
        single = [_soft(_pose(145.0, 200.0, inliers=38, median=4.5), tile=7)]
        accepted, summary = _accept_soft_records(single, prior, cfg)
        self.assertEqual(len(accepted), 1)
        self.assertEqual(accepted[0].acceptance_mode, "relaxed_prior")

    @unittest.skipUnless(HAS_NUMPY, "requires numpy")
    def test_visual_row_local_soft_skips_global_fallback(self):
        prior = PriorHint(np.array([100.0, 200.0, 500.0]), np.eye(3),
                          sigma_m=20.0, heading_sigma_deg=5.0)
        cfg = AdaptiveAcceptance(enabled=True, use_prior=True, use_consensus=True)
        row = {"frame": 1, "timestamp_us": 1_000_000, "forest_fraction": 1.0}
        soft_a = _soft(_pose(100.0, 200.0, inliers=28, median=5.0), tile=0)
        soft_b = _soft(_pose(105.0, 201.0, inliers=24, median=5.1), tile=1)
        cam = {"width": 8, "height": 8, "K": [[1, 0, 4], [0, 1, 4], [0, 0, 1]],
               "dist": [0, 0, 0, 0]}
        with patch.object(vision, "prior_search_plan", return_value=((0,), [0, 1], None)), \
                patch.object(vision, "_run_search", return_value=([], 40, 20, 2, [soft_a, soft_b])) as search:
            result = vision.visual_row(row, np.zeros((8, 8), np.uint8), [None], object(), object(),
                                       cam, (0.0, 0.0, 200.0, 400.0), prior=prior,
                                       tile_boxes=[(0, 0, 10, 10), (10, 10, 20, 20)],
                                       adaptive=cfg)
        self.assertEqual(search.call_count, 1)
        self.assertEqual(result["status"], "visual_fix")
        self.assertEqual(result["search_mode"], "prior_local")
        self.assertTrue(result["adaptive"]["fallback_skipped_soft"])
        self.assertEqual(result["adaptive"]["soft_accepted"], 1)

        # If the local soft gate rejects every candidate, fall back to global.
        soft_bad = _soft(_pose(400.0, 200.0, inliers=28, median=5.0), tile=0)
        side_effect = [
            ([], 40, 20, 2, [soft_bad]),
            ([_pose(100.0, 200.0, inliers=40, median=2.0)], 80, 40, 4, []),
        ]
        with patch.object(vision, "prior_search_plan", return_value=((0,), [0], None)), \
                patch.object(vision, "_run_search", side_effect=side_effect) as search:
            result = vision.visual_row(row, np.zeros((8, 8), np.uint8), [None], object(), object(),
                                       cam, (0.0, 0.0, 200.0, 400.0), prior=prior,
                                       tile_boxes=[(0, 0, 10, 10)], adaptive=cfg)
        self.assertEqual(search.call_count, 2)
        self.assertEqual(result["status"], "visual_fix")
        self.assertEqual(result["search_mode"], "fallback_global")
        self.assertNotIn("fallback_skipped_soft", result["adaptive"])
        self.assertEqual(result["adaptive"]["strict_poses"], 1)

    @unittest.skipUnless(HAS_NUMPY, "requires numpy")
    def test_visual_row_weak_prior_only_soft_forces_global_fallback(self):
        prior = PriorHint(np.array([100.0, 200.0, 500.0]), np.eye(3),
                          sigma_m=20.0, heading_sigma_deg=5.0)
        cfg = AdaptiveAcceptance(enabled=True, use_prior=True, use_consensus=True)
        row = {"frame": 1, "timestamp_us": 1_000_000, "forest_fraction": 1.0}
        cam = {"width": 8, "height": 8, "K": [[1, 0, 4], [0, 1, 4], [0, 0, 1]],
               "dist": [0, 0, 0, 0]}
        # Low-hull prior-only soft pose (0.20 < 0.30) must not skip global fallback.
        weak = _soft(_pose(100.0, 200.0, inliers=28, median=5.0, hull=0.20), tile=0)
        side_effect = [
            ([], 40, 20, 2, [weak]),
            ([_pose(100.0, 200.0, inliers=40, median=2.0)], 80, 40, 4, []),
        ]
        with patch.object(vision, "prior_search_plan", return_value=((0,), [0], None)), \
                patch.object(vision, "_run_search", side_effect=side_effect) as search:
            result = vision.visual_row(row, np.zeros((8, 8), np.uint8), [None], object(), object(),
                                       cam, (0.0, 0.0, 200.0, 400.0), prior=prior,
                                       tile_boxes=[(0, 0, 10, 10)], adaptive=cfg)
        self.assertEqual(search.call_count, 2)
        self.assertEqual(result["status"], "visual_fix")
        self.assertEqual(result["search_mode"], "fallback_global")
        self.assertNotIn("fallback_skipped_soft", result["adaptive"])
        self.assertEqual(result["camera_pose"]["acceptance_mode"], "strict")

        # Strong-hull prior-only local soft pose still skips the global fallback.
        strong = _soft(_pose(100.0, 200.0, inliers=28, median=5.0, hull=0.35), tile=0)
        with patch.object(vision, "prior_search_plan", return_value=((0,), [0], None)), \
                patch.object(vision, "_run_search", return_value=([], 40, 20, 2, [strong])) as search:
            result = vision.visual_row(row, np.zeros((8, 8), np.uint8), [None], object(), object(),
                                       cam, (0.0, 0.0, 200.0, 400.0), prior=prior,
                                       tile_boxes=[(0, 0, 10, 10)], adaptive=cfg)
        self.assertEqual(search.call_count, 1)
        self.assertEqual(result["status"], "visual_fix")
        self.assertEqual(result["search_mode"], "prior_local")
        self.assertEqual(result["camera_pose"]["acceptance_mode"], "relaxed_prior")
        self.assertTrue(result["adaptive"]["fallback_skipped_soft"])

    @unittest.skipUnless(HAS_NUMPY, "requires numpy")
    def test_default_prior_gate_caps_radius_and_heading(self):
        prior = PriorHint(np.array([100.0, 200.0, 500.0]), np.eye(3),
                          sigma_m=1.0, heading_sigma_deg=1.0)
        cfg = AdaptiveAcceptance(enabled=True)
        # Conservative sigma floor still keeps the 100 m radius cap: 90 m is
        # allowed, 110 m is rejected even with a tiny prior covariance.
        at_90 = _soft(_pose(190.0, 200.0, median=5.0))
        accepted, _ = _accept_soft_records([at_90], prior, cfg)
        self.assertEqual(len(accepted), 1)
        far = _soft(_pose(210.0, 200.0, median=5.0))
        accepted, _ = _accept_soft_records([far], prior, cfg)
        self.assertEqual(accepted, [])

        # A 12 degree heading mismatch passes the old 25 degree gate but is
        # rejected by the 10 degree default.
        angle = math.radians(12.0)
        yaw = np.array([[math.cos(angle), -math.sin(angle), 0.0],
                        [math.sin(angle), math.cos(angle), 0.0],
                        [0.0, 0.0, 1.0]])
        bad_heading = _soft(_pose(120.0, 200.0, rotation=yaw, median=5.0))
        accepted, _ = _accept_soft_records([bad_heading], prior, cfg)
        self.assertEqual(accepted, [])

    @unittest.skipUnless(HAS_NUMPY, "requires numpy")
    def test_non_strict_geometry_does_not_seed_consensus(self):
        cfg = AdaptiveAcceptance(enabled=True, use_prior=False)
        strict = _soft(_pose(100.0, 200.0, geometry_ok=True), tile=0)
        partial = _soft(_pose(104.0, 201.0, geometry_ok=False, hull=.07), tile=1)
        accepted, summary = _accept_soft_records([strict, partial], None, cfg)
        self.assertEqual(accepted, [])
        self.assertEqual(summary["soft_records_valid"], 1)
        allow_partial = AdaptiveAcceptance(
            enabled=True, use_prior=False, require_strict_geometry=False,
        )
        accepted, _ = _accept_soft_records([strict, partial], None, allow_partial)
        self.assertEqual(len(accepted), 1)
        self.assertEqual(accepted[0].acceptance_mode, "relaxed_consensus")

    @unittest.skipUnless(HAS_NUMPY, "requires numpy")
    def test_relaxed_acceptance_inflates_observation_covariance(self):
        base = {"inliers": 40, "hull_fraction": .4, "median_px": 4.0}
        self.assertAlmostEqual(quality_scale(base), 1.0, places=9)
        nominal = observation_cov(base)
        for mode, factor in ACCEPTANCE_COV_SCALES.items():
            with self.subTest(mode=mode):
                quality = dict(base, acceptance_mode=mode)
                self.assertAlmostEqual(quality_scale(quality), factor, places=9)
                np.testing.assert_allclose(observation_cov(quality), nominal * factor ** 2,
                                           rtol=0, atol=1e-12)
        # Missing/unknown mode keeps the strict baseline.
        self.assertAlmostEqual(quality_scale(dict(base, acceptance_mode="unknown")), 1.0, places=9)

    @unittest.skipUnless(HAS_NUMPY, "requires numpy")
    def test_multi_fix_quality_preserves_acceptance_mode(self):
        from lab.ltc.ltc_stage11_eval import _stage12_multi_fixes

        t_bc = np.eye(4)
        row = {"status": "visual_fix", "candidates": [
            {"enu_m": [10.0, 0.0, 0.0], "r_world_camera": np.eye(3).tolist(),
             "inliers": 30, "hull_fraction": .3, "median_px": 5.0,
             "acceptance_mode": "relaxed_consensus"},
            {"enu_m": [13.0, 0.0, 0.0], "r_world_camera": np.eye(3).tolist(),
             "inliers": 28, "hull_fraction": .3, "median_px": 5.2,
             "acceptance_mode": "relaxed_prior_consensus"},
        ]}
        fixes, qualities = _stage12_multi_fixes(row, 1.0, t_bc, np.zeros(3))
        self.assertEqual(len(fixes), 2)
        self.assertEqual([q["acceptance_mode"] for q in qualities],
                         ["relaxed_consensus", "relaxed_prior_consensus"])

    @unittest.skipUnless(HAS_NUMPY and HAS_CV2 and HAS_AFFINE, "requires numpy, cv2, affine")
    def test_solve_pose_relaxed_accepts_low_ratio_near_miss_strict_rejects(self):
        from rasterio.transform import from_origin
        import cv2
        from lab.ltc.ltc_forest_cases import ORIGINAL
        from lab.ltc.ltc_forest_vision import Surface

        origin = np.array([*ORIGINAL.bounds[:2], 0.0])
        x, y = origin[:2] + [420, 520]
        transform = from_origin(x - 175, y + 135, 5.0, 5.0)
        i, j = np.meshgrid(np.arange(70), np.arange(54))
        heights = 150 + 3 * np.cos(.35 * i) * np.sin(.25 * j)
        surface = Surface(heights, np.ones_like(heights, dtype=bool), transform)
        rows, cols = np.meshgrid(np.arange(6), np.arange(7), indexing="ij")
        grid_i, grid_j = 4 + rows * 10, 4 + cols * 8
        e, n = transform @ (grid_i.ravel() + .5, grid_j.ravel() + .5)
        xy_grid = np.column_stack((e, n))
        # Put 12 spatially spread points first so the genuine inlier set
        # covers several image grid cells rather than a collinear row.
        inlier_idx = [r * 7 + c for r in range(6) for c in (0, 6)]
        rest_idx = [k for k in range(len(xy_grid)) if k not in inlier_idx]
        xy_all = xy_grid[inlier_idx + rest_idx]
        camera = {"width": 1600, "height": 1100, "K": [[1200, 0, 800], [0, 1200, 550], [0, 0, 1]],
                  "dist": [-.11, .03, .001, 0.0]}
        rvec = np.array([np.pi - .05, .02, .01])
        center = np.array([x - 21, y + 14, 535.0])
        z, good = surface.heights(xy_all)
        self.assertTrue(good.all())
        rmat = cv2.Rodrigues(rvec)[0]
        tvec = -rmat @ (center - origin)
        projection, _ = cv2.projectPoints(np.column_stack((xy_all, z)) - origin, rvec, tvec,
                                          np.array(camera["K"], float), np.array(camera["dist"]))
        image = projection.reshape(-1, 2)
        # Only the first 12 pairs are genuine; the remaining 30 are gross outliers.
        image[12:] = image[12:] + np.array([300.0, 250.0])
        # 12 / 42 = 0.286 passes the soft 0.20 ratio but fails strict 0.30.
        with patch("trailfix.core.matcher.cv2.solvePnPRansac",
                   return_value=(True, rvec.reshape(3, 1), tvec.reshape(3, 1),
                                 np.arange(12, dtype=np.int32).reshape(-1, 1))):
            payload, strict_count = solve_pose(image, xy_all, surface, camera,
                                               ORIGINAL.bounds, minimum_inliers=10)
            self.assertIsNone(payload)
            self.assertEqual(strict_count, 12)
            relaxed, attempt = solve_pose_relaxed(image, xy_all, surface, camera,
                                                  ORIGINAL.bounds, minimum_inliers=10)
        self.assertIsNotNone(relaxed)
        self.assertEqual(attempt.reason, "ok")
        self.assertEqual(attempt.total, 42)
        self.assertEqual(attempt.count, 12)
        self.assertAlmostEqual(attempt.count / attempt.total, 12 / 42, places=9)
        self.assertLess(attempt.count / attempt.total, MIN_INLIER_RATIO)
        self.assertLessEqual(attempt.median_px, MAX_MEDIAN_PX)
        self.assertTrue(attempt.physical_ok)
        self.assertTrue(relaxed.geometry_ok)
        np.testing.assert_allclose(relaxed.easting_northing_height, center, atol=1e-2, rtol=0)


if __name__ == "__main__":
    unittest.main()
