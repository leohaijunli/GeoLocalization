"""Unit tests for the opt-in fast-search shortcuts in ltc_forest_vision.

Two independent, default-off switches are covered:
1. ``early_exit_on_strict`` / ``--early-exit-on-strict``: stop evaluating the
   remaining tiles and rotations once a strict pose has been accepted.
2. ``prior_heading_fallback_only`` / ``--prior-heading-fallback-only``: during
   global fallback retry only the prior heading rotation (single quarter-turn)
   instead of all four rotations.

The defaults must remain bit-exact with the frozen baseline, so every test
asserts both the optimised path and the unchanged default path.
"""

from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np

from lab.ltc import ltc_forest_vision as fv


class _CountingDetector:
    """Dummy matcher that records every features()/pairs() call."""

    model_id = "counting-dummy"

    def __init__(self):
        self.query_turns = []
        self.pair_calls = 0

    def features(self, gray, edge, turns):
        self.query_turns.append(turns)
        return object()

    def pairs(self, query, ref):
        self.pair_calls += 1
        return np.zeros((12, 2), dtype=float), np.zeros((12, 2), dtype=float)


def _strict_pose(inliers=35):
    return fv.Pose(
        easting_northing_height=np.array([10.0, 20.0, 400.0]),
        r_world_camera=np.eye(3),
        inliers=inliers,
        hull_fraction=0.35,
        median_px=1.5,
        geometry_ok=True,
        acceptance_mode="strict",
    )


def _camera():
    return {
        "width": 8, "height": 8,
        "K": [[1, 0, 4], [0, 1, 4], [0, 0, 1]],
        "dist": [0, 0, 0, 0],
    }


class TestEarlyExitOnStrict(unittest.TestCase):
    def test_default_evaluates_all_tiles_and_rotations(self):
        det = _CountingDetector()
        with patch.object(fv, "solve_pose", return_value=(_strict_pose(), 35)):
            poses, *_ = fv._run_search(
                np.zeros((16, 16), dtype=np.uint8), [object(), object(), object()], det,
                object(), _camera(), (0, 0, 100, 100), 20, (0, 2), None, False, 2,
            )
        self.assertTrue(poses)
        # 3 tiles * 2 rotations, no early exit.
        self.assertEqual(det.pair_calls, 6)

    def test_early_exit_stops_after_first_confident_strict_pose(self):
        det = _CountingDetector()
        # 3 * minimum_inliers = 60; 65 is a confident strict solution.
        with patch.object(fv, "solve_pose", return_value=(_strict_pose(65), 65)):
            poses, *_ = fv._run_search(
                np.zeros((16, 16), dtype=np.uint8), [object(), object(), object()], det,
                object(), _camera(), (0, 0, 100, 100), 20, (0, 2), None, False, 2,
                early_exit_on_strict=True,
            )
        self.assertTrue(poses)
        # First tile yields a confident strict pose; remaining tiles/rotations skipped.
        self.assertEqual(det.pair_calls, 1)

    def test_early_exit_ignores_weak_strict_pose(self):
        # Regression guard for the cross-season 11 s first-frame lock: a weak
        # strict pose (35 < 3 * 20 = 60 inliers) must not short-circuit the search.
        det = _CountingDetector()
        with patch.object(fv, "solve_pose", return_value=(_strict_pose(35), 35)):
            poses, *_ = fv._run_search(
                np.zeros((16, 16), dtype=np.uint8), [object(), object(), object()], det,
                object(), _camera(), (0, 0, 100, 100), 20, (0, 2), None, False, 2,
                early_exit_on_strict=True,
            )
        self.assertTrue(poses)
        self.assertEqual(det.pair_calls, 6)

    def test_early_exit_keeps_searching_when_no_strict_pose(self):
        det = _CountingDetector()
        with patch.object(fv, "solve_pose", return_value=(None, 4)):
            poses, *_ = fv._run_search(
                np.zeros((16, 16), dtype=np.uint8), [object(), object()], det,
                object(), _camera(), (0, 0, 100, 100), 20, (0, 2), None, False, 2,
                early_exit_on_strict=True,
            )
        self.assertFalse(poses)
        self.assertEqual(det.pair_calls, 4)


class TestGlobalPairPruning(unittest.TestCase):
    def test_pruned_search_evaluates_only_top_k_pairs(self):
        det = _CountingDetector()
        with patch.object(fv, "_rank_global_pairs", return_value=[(2, 1), (0, 3)]) as rank, \
             patch.object(fv, "solve_pose", return_value=(_strict_pose(35), 35)):
            poses, *_ = fv._run_search(
                np.zeros((16, 16), dtype=np.uint8), [object()] * 4, det,
                object(), _camera(), (0, 0, 100, 100), 20, (0, 2), None, False, 2,
                prune_global_pairs=True, prune_top_k=2,
            )
        self.assertTrue(poses)
        self.assertEqual(rank.call_count, 1)
        # Both rotations' features are extracted once, but LightGlue runs only on
        # the two pruned pairs instead of all 8 (2 rotations x 4 tiles).
        self.assertEqual(sorted(det.query_turns), [0, 2])
        self.assertEqual(det.pair_calls, 2)

    def test_pruned_search_falls_back_to_remaining_pairs_when_nothing_found(self):
        det = _CountingDetector()
        side_effect = [(None, 4)] * 2 + [(None, 4)] * 6
        with patch.object(fv, "_rank_global_pairs", return_value=[(2, 1), (0, 3)]), \
             patch.object(fv, "solve_pose", side_effect=side_effect):
            poses, *_ = fv._run_search(
                np.zeros((16, 16), dtype=np.uint8), [object()] * 4, det,
                object(), _camera(), (0, 0, 100, 100), 20, (0, 2), None, False, 2,
                prune_global_pairs=True, prune_top_k=2,
            )
        self.assertFalse(poses)
        # 2 pruned pairs + 6 remaining pairs = all 8 pairs searched.
        self.assertEqual(det.pair_calls, 8)

    def test_pruned_search_falls_back_when_soft_records_are_rejected(self):
        det = _CountingDetector()
        soft_pose = _strict_pose(15)
        attempt = type("_A", (), {
            "pose": soft_pose, "count": 15, "raw_inliers": 15, "total": 60,
            "physical_ok": True, "centre_in": False, "median_px": 2.0,
            "hull_fraction": 0.25, "grid_cells": 2,
        })()
        with patch.object(fv, "_rank_global_pairs", return_value=[(2, 1), (0, 3)]), \
             patch.object(fv, "solve_pose_relaxed", return_value=(soft_pose, attempt)), \
             patch.object(fv, "_accept_soft_records", return_value=([], {})) as acc:
            poses, *_ = fv._run_search(
                np.zeros((16, 16), dtype=np.uint8), [object()] * 4, det,
                object(), _camera(), (0, 0, 100, 100), 20, (0, 2), None, False, 2,
                adaptive=fv.AdaptiveAcceptance(enabled=True, require_centre_in=False),
                prune_global_pairs=True, prune_top_k=2,
            )
        self.assertFalse(poses)
        self.assertEqual(acc.call_count, 1)
        # Rejected soft records must NOT suppress fallback: all 8 pairs searched.
        self.assertEqual(det.pair_calls, 8)

    def test_pruned_search_skips_fallback_when_soft_record_accepted(self):
        det = _CountingDetector()
        soft_pose = _strict_pose(15)
        attempt = type("_A", (), {
            "pose": soft_pose, "count": 15, "raw_inliers": 15, "total": 60,
            "physical_ok": True, "centre_in": False, "median_px": 2.0,
            "hull_fraction": 0.25, "grid_cells": 2,
        })()
        with patch.object(fv, "_rank_global_pairs", return_value=[(2, 1), (0, 3)]), \
             patch.object(fv, "solve_pose_relaxed", return_value=(soft_pose, attempt)), \
             patch.object(fv, "_accept_soft_records", return_value=([soft_pose], {})) as acc:
            poses, *_, soft_out = fv._run_search(
                np.zeros((16, 16), dtype=np.uint8), [object()] * 4, det,
                object(), _camera(), (0, 0, 100, 100), 20, (0, 2), None, False, 2,
                adaptive=fv.AdaptiveAcceptance(enabled=True, require_centre_in=False),
                prune_global_pairs=True, prune_top_k=2,
            )
        self.assertFalse(poses)
        self.assertTrue(soft_out)
        self.assertEqual(acc.call_count, 1)
        # Accepted soft candidate skips remaining pairs (only 2 pruned pairs evaluated).
        self.assertEqual(det.pair_calls, 2)

    def test_pruned_fallback_pools_all_rotation_pairs_for_joint_pnp(self):
        det = _CountingDetector()
        joint_sizes = []

        def _fake_joint(rot_pairs, *a, **kw):
            joint_sizes.append(len(rot_pairs))
            attempt = type("_A", (), {
                "pose": None, "count": 0, "raw_inliers": 0, "total": 0,
                "physical_ok": False, "centre_in": False, "median_px": 99.0,
                "hull_fraction": 0.0, "grid_cells": 0,
            })()
            return None, attempt

        with patch.object(fv, "_rank_global_pairs", return_value=[(0, 0), (0, 1)]), \
             patch.object(fv, "solve_pose", return_value=(None, 4)), \
             patch.object(fv, "solve_pose_joint", side_effect=_fake_joint):
            poses, *_ = fv._run_search(
                np.zeros((16, 16), dtype=np.uint8), [object()] * 5, det,
                object(), _camera(), (0, 0, 100, 100), 20, (0,), None, False, 2,
                merge_tile_correspondences=True,
                prune_global_pairs=True, prune_top_k=2,
            )
        self.assertFalse(poses)
        self.assertEqual(det.pair_calls, 5)
        # First pass pools top-2 tiles; fallback pass pools ALL 5 tiles (2 + 3),
        # never an isolated 3-tile chunk.
        self.assertEqual(joint_sizes, [2, 5])

    def test_rank_global_pairs_prefers_descriptor_matching_pair(self):
        rng = np.random.default_rng(0)

        class _Feat:
            def __init__(self, desc, xy):
                self.desc = desc[None, :, :].astype(np.float32)
                self.xy = xy.astype(np.float32)
                self.normalized = np.zeros((1, len(xy), 2), np.float32)

        def _unit(n):
            v = rng.normal(size=(n, 8)).astype(np.float32)
            return v / np.linalg.norm(v, axis=1, keepdims=True)

        base = _unit(12)
        noise_a, noise_b = _unit(12), _unit(12)
        xy = np.arange(24, dtype=np.float32).reshape(12, 2)
        queries = {0: _Feat(noise_a, xy), 2: _Feat(base, xy)}
        refs = [_Feat(base, xy), _Feat(noise_b, xy)]
        ranked = fv._rank_global_pairs(queries, refs, (0, 2), range(2), set())
        self.assertEqual(ranked[0], (2, 0))
        self.assertEqual(set(ranked), {(0, 0), (0, 1), (2, 0), (2, 1)})


class TestPriorHeadingFallbackOnly(unittest.TestCase):
    def test_fallback_retries_only_prior_heading_when_enabled(self):
        caps = {}

        def _run_search(gray, refs, detector, surface, camera, bounds, minimum_inliers,
                        rotations, tile_indices, allow_partial_geometry, min_pos_rank, **kw):
            caps.setdefault("calls", []).append(tuple(rotations))
            # First (prior-local) call misses; fallback call returns a strict pose.
            if len(caps["calls"]) == 1:
                return [], 10, 5, 1, []
            return [_strict_pose()], 20, 35, 1, []

        prior = fv.PriorHint(np.array([100.0, 200.0, 500.0]), np.eye(3),
                             sigma_m=20.0, heading_sigma_deg=2.0)
        row = {"frame": 1, "timestamp_us": 1_000_000, "forest_fraction": 1.0}
        with patch.object(fv, "prior_search_plan", return_value=((0,), [0], None)), \
             patch.object(fv, "_run_search", side_effect=_run_search):
            result = fv.visual_row(
                row, np.zeros((8, 8), dtype=np.uint8), [None], _CountingDetector(),
                object(), _camera(), (0.0, 0.0, 200.0, 400.0), prior=prior,
                tile_boxes=[(0, 0, 10, 10)],
                prior_heading_fallback_only=True,
            )
        self.assertEqual(result["status"], "visual_fix")
        self.assertEqual(result["search_mode"], "fallback_global")
        self.assertEqual(caps["calls"][0], (0,))
        # Fallback must not reintroduce the other three quarter-turns.
        self.assertEqual(caps["calls"][1], (0,))

    def test_prior_heading_fallback_escalates_when_single_rotation_misses(self):
        caps = {}

        def _run_search(gray, refs, detector, surface, camera, bounds, minimum_inliers,
                        rotations, tile_indices, allow_partial_geometry, min_pos_rank, **kw):
            caps.setdefault("calls", []).append(tuple(rotations))
            if len(caps["calls"]) <= 2:
                return [], 10, 5, 1, []
            return [_strict_pose()], 20, 35, 1, []

        prior = fv.PriorHint(np.array([100.0, 200.0, 500.0]), np.eye(3),
                             sigma_m=20.0, heading_sigma_deg=2.0)
        row = {"frame": 1, "timestamp_us": 1_000_000, "forest_fraction": 1.0}
        with patch.object(fv, "prior_search_plan", return_value=((0,), [0], None)), \
             patch.object(fv, "_run_search", side_effect=_run_search):
            result = fv.visual_row(
                row, np.zeros((8, 8), dtype=np.uint8), [None], _CountingDetector(),
                object(), _camera(), (0.0, 0.0, 200.0, 400.0), prior=prior,
                tile_boxes=[(0, 0, 10, 10)],
                prior_heading_fallback_only=True,
            )
        self.assertEqual(result["status"], "visual_fix")
        self.assertEqual(caps["calls"][0], (0,))      # prior_local
        self.assertEqual(caps["calls"][1], (0,))      # single-heading fallback
        self.assertEqual(caps["calls"][2], (2, 1, 3))  # escalation to the rest

    def test_prior_heading_fallback_skips_escalation_when_soft_records_exist(self):
        caps = {}

        def _run_search(gray, refs, detector, surface, camera, bounds, minimum_inliers,
                        rotations, tile_indices, allow_partial_geometry, min_pos_rank, **kw):
            caps.setdefault("calls", []).append(tuple(rotations))
            if len(caps["calls"]) == 1:
                return [], 10, 5, 1, []
            return [], 10, 5, 1, [{"soft": True}]

        prior = fv.PriorHint(np.array([100.0, 200.0, 500.0]), np.eye(3),
                             sigma_m=20.0, heading_sigma_deg=2.0)
        row = {"frame": 1, "timestamp_us": 1_000_000, "forest_fraction": 1.0}
        with patch.object(fv, "prior_search_plan", return_value=((0,), [0], None)), \
             patch.object(fv, "_run_search", side_effect=_run_search):
            fv.visual_row(
                row, np.zeros((8, 8), dtype=np.uint8), [None], _CountingDetector(),
                object(), _camera(), (0.0, 0.0, 200.0, 400.0), prior=prior,
                tile_boxes=[(0, 0, 10, 10)],
                prior_heading_fallback_only=True,
            )
        # Soft near-miss records exist -> escalation is skipped (2 calls only).
        self.assertEqual(len(caps["calls"]), 2)

    def test_fallback_retries_all_rotations_by_default(self):
        caps = {}

        def _run_search(gray, refs, detector, surface, camera, bounds, minimum_inliers,
                        rotations, tile_indices, allow_partial_geometry, min_pos_rank, **kw):
            caps.setdefault("calls", []).append(tuple(rotations))
            if len(caps["calls"]) == 1:
                return [], 10, 5, 1, []
            return [_strict_pose()], 20, 35, 1, []

        prior = fv.PriorHint(np.array([100.0, 200.0, 500.0]), np.eye(3),
                             sigma_m=20.0, heading_sigma_deg=2.0)
        row = {"frame": 1, "timestamp_us": 1_000_000, "forest_fraction": 1.0}
        with patch.object(fv, "prior_search_plan", return_value=((0,), [0], None)), \
             patch.object(fv, "_run_search", side_effect=_run_search):
            fv.visual_row(
                row, np.zeros((8, 8), dtype=np.uint8), [None], _CountingDetector(),
                object(), _camera(), (0.0, 0.0, 200.0, 400.0), prior=prior,
                tile_boxes=[(0, 0, 10, 10)],
            )
        self.assertEqual(caps["calls"][1], (0, 2, 1, 3))


if __name__ == "__main__":
    unittest.main()
