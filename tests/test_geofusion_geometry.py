"""Unit tests for the GeoFusion geometry and fusion.

Covers:
1. Cross-tile 2D-3D correspondence merging (overlap deduplication + conflict preservation)
2. First-order DSM vertical uncertainty propagation in pnp_information_matrix
3. Observability-aware partial-geometry acceptance replacing hard centre_in rejection
4. Anisotropic body_info_from_quality scaling and AsyncOnlineLocalizer.apply_multi_fix init/info path
5. MultiHypothesisESKF conditional branching, IMU propagation, likelihood pruning, and collapse
6. Conditional SE2-LoFTR cascade invocation only on no_match / low-hull frames
"""

from __future__ import annotations

import unittest
import numpy as np

from lab.ltc import ltc_forest_vision as fv
from trailfix.core.filter import Fix, IMU, RobustFilter
from trailfix.core.matcher import (
    PnpAttempt,
    merge_correspondences,
    pnp_information_matrix,
)
from trailfix.core.multi_hypothesis import MultiHypothesisConfig, MultiHypothesisESKF
from trailfix.core.online import OnlineConfig, AsyncOnlineLocalizer, body_info_from_quality
from trailfix.core.types import Pose, PriorHint


def _make_static_imu(t_end: float = 10.0, hz: int = 200) -> IMU:
    t = np.linspace(0.0, t_end, int(t_end * hz) + 1)
    axes = np.zeros((len(t), 6), dtype=float)
    axes[:, 5] = 9.81
    return IMU(t=t, axes=axes)


def _make_pose(x: float, y: float, z: float = 400.0, *, inliers: int = 28,
               hull: float = 0.08, median_px: float = 3.0, obs_rank: int = 2,
               acceptance_mode: str = "soft") -> Pose:
    info = np.diag([0.5, 0.02, 0.1, 100.0, 100.0, 100.0])
    return Pose(
        easting_northing_height=np.array([x, y, z], dtype=float),
        r_world_camera=np.eye(3, dtype=float),
        inliers=inliers,
        hull_fraction=hull,
        median_px=median_px,
        info_6x6=info,
        pixel_sigma=2.0,
        geometry_ok=False,
        observability_rank=obs_rank,
        pos_sigma_range_m=(1.4, 7.1),
        acceptance_mode=acceptance_mode,
    )


class TestGeoFusionGeometry(unittest.TestCase):
    def test_merge_correspondences_dedup_and_conflict(self):
        # Overlapping tile duplicate within (2px, 5m) merges into one averaged match.
        tile_a = (
            np.array([[100.0, 200.0], [300.0, 400.0]], dtype=np.float32),
            np.array([[1000.0, 2000.0], [1100.0, 2100.0]], dtype=np.float32),
        )
        tile_b = (
            np.array([[100.8, 200.4], [300.0, 400.0]], dtype=np.float32),
            # First point agrees (merged); second point disagrees by 50m (kept distinct).
            np.array([[1001.0, 2000.5], [1150.0, 2100.0]], dtype=np.float32),
        )
        src, dst = merge_correspondences([tile_a, tile_b], px_bin=2.0, map_tol_m=5.0)
        self.assertEqual(len(src), 3)
        self.assertEqual(src.shape, dst.shape)

    def test_pnp_info_dsm_sigma_monotonically_reduces_info(self):
        rng = np.random.default_rng(7)
        xs = rng.uniform(-120.0, 120.0, size=30)
        ys = rng.uniform(-90.0, 90.0, size=30)
        zs = rng.uniform(-5.0, 5.0, size=30)
        xyz = np.column_stack((xs, ys, zs))
        k = np.array([[800.0, 0.0, 320.0], [0.0, 800.0, 240.0], [0.0, 0.0, 1.0]])
        dist = np.zeros(5)
        rv = np.zeros(3)
        tv = np.array([0.0, 0.0, 400.0])
        xc = xyz + tv[None, :]
        img_xy = (xc[:, :2] / xc[:, 2:3]) @ k[:2, :2].T + k[:2, 2]

        info_zero, _, rank0, _ = pnp_information_matrix(xyz, img_xy, rv, tv, k, dist, dsm_sigma_m=0.0)
        info_dsm, _, rank1, _ = pnp_information_matrix(xyz, img_xy, rv, tv, k, dist, dsm_sigma_m=5.0)
        self.assertGreaterEqual(rank0, 2)
        self.assertGreaterEqual(rank1, 2)
        # Adding vertical DSM uncertainty must never increase total Fisher information.
        self.assertLessEqual(float(np.trace(info_dsm)), float(np.trace(info_zero)) + 1e-9)

    def test_accept_soft_records_observability_replaces_centre_in(self):
        pose = _make_pose(10.0, 20.0, obs_rank=2)
        attempt = PnpAttempt(
            pose=pose, count=28, total=60, raw_inliers=28, median_px=3.0,
            hull_fraction=0.18, grid_cells=3, centre_in=False, physical_ok=True,
            reason="ok", observability_ok=True,
        )
        rec = {"pose": pose, "turns": 0, "tile": 0, "attempt": attempt}
        prior = PriorHint(
            position_m=np.array([12.0, 22.0, 400.0]),
            rotation_world_camera=np.eye(3),
            cov_3x3=np.diag([100.0, 100.0, 100.0]),
            heading_sigma_deg=5.0,
        )
        cfg_strict = fv.AdaptiveAcceptance(enabled=True, require_strict_geometry=False, require_centre_in=True)
        acc_strict, _ = fv._accept_soft_records([rec], prior, cfg_strict)
        self.assertEqual(len(acc_strict), 0)

        cfg_obs = fv.AdaptiveAcceptance(enabled=True, require_centre_in=False)
        acc_obs, _ = fv._accept_soft_records([rec], prior, cfg_obs, min_pos_rank=2)
        self.assertEqual(len(acc_obs), 1)
        self.assertEqual(acc_obs[0].acceptance_mode, "relaxed_prior")

    def test_horizontal_and_merge(self):
        from trailfix.core.matcher import horizontal_covariance
        pose = _make_pose(0, 0, inliers=80)
        pose.acceptance_mode = "strict"
        pose.info_6x6 = np.diag([1., 0., 1., 1., 1., 1.])
        self.assertIsNone(horizontal_covariance(pose.info_6x6))
        self.assertFalse(fv._strict_pose_since([pose], 0, 60, 10))
        pose.info_6x6 = np.diag([1., 1., 0., 1., 1., 1.])
        self.assertTrue(fv._strict_pose_since([pose], 0, 60, 10))
        a = np.arange(36).reshape(6, 6) / 30
        f = a.T @ a + np.eye(6)
        np.testing.assert_allclose(horizontal_covariance(f), np.linalg.inv(f)[:2, :2])

    def test_prior_direction(self):
        prior = PriorHint(np.zeros(3), np.eye(3), cov_3x3=np.diag([100.,1.,1.]))
        cfg = fv.AdaptiveAcceptance(prior_chi2=9.21)
        pose = _make_pose(10, 0)
        pose.info_6x6 = np.eye(6)
        self.assertTrue(fv._prior_consistent(pose, prior, cfg))
        pose.easting_northing_height[:2] = [0., 10.]
        self.assertFalse(fv._prior_consistent(pose, prior, cfg))

    def test_joint_cannot_vote_as_independent_tile(self):
        def candidate(tile):
            pose = _make_pose(10, 20)
            a = PnpAttempt(pose=pose, count=28, total=60, raw_inliers=28,
                           median_px=3, hull_fraction=.18, grid_cells=3,
                           centre_in=False, physical_ok=True, reason="ok")
            return dict(pose=pose, tile=tile, attempt=a, turns=0, joint=tile == -1)
        cfg = fv.AdaptiveAcceptance(enabled=True, require_centre_in=False)
        for tiles, count in [([3, -1], 0), ([3, 3], 0), ([3, 4, -1], 1)]:
            accepted, _ = fv._accept_soft_records([candidate(t) for t in tiles], None, cfg)
            self.assertEqual(len(accepted), count)

    def test_body_info_scales_relaxed_mode_and_multi_fix_init_picks_best(self):
        q_strict = {
            "inliers": 40, "hull_fraction": 0.4, "median_px": 2.0,
            "acceptance_mode": "strict", "info_6x6": np.eye(6).tolist(),
        }
        q_soft = {
            "inliers": 25, "hull_fraction": 0.2, "median_px": 4.0,
            "acceptance_mode": "relaxed_prior", "info_6x6": np.eye(6).tolist(),
        }
        t_bc = np.eye(4)
        info_strict = body_info_from_quality(q_strict, np.eye(3), t_bc)
        info_soft = body_info_from_quality(q_soft, np.eye(3), t_bc)
        self.assertIsNotNone(info_strict)
        self.assertIsNotNone(info_soft)
        self.assertLess(float(np.trace(info_soft)), float(np.trace(info_strict)))

        imu = _make_static_imu()
        noise = np.eye(15) * 1e-4
        loc = AsyncOnlineLocalizer(OnlineConfig(use_info_matrix=True))
        f_bad = Fix(0.0, np.array([100.0, 200.0, 400.0]), np.eye(3))
        f_good = Fix(0.0, np.array([1.0, 2.0, 400.0]), np.eye(3))
        # f_good is placed SECOND to verify initialization selects by inverse variance.
        ok, _, _ = loc.apply_multi_fix(
            [f_bad, f_good], [q_soft, q_strict], imu, noise,
            info_bodies=[info_soft, info_strict],
        )
        self.assertTrue(ok)
        self.assertTrue(np.allclose(loc.state.p, f_good.p))
        # Subsequent update at t=1.0 exercises the anisotropic info_6x6 path.
        loc.step_fast(1, 1_000_000, 1.0, imu, noise)
        f_next = Fix(1.0, np.array([1.1, 2.0, 400.0]), np.eye(3))
        ok2, _, _ = loc.apply_multi_fix(
            [f_next], [q_strict], imu, noise, current_t=1.0, info_bodies=[info_strict],
        )
        self.assertTrue(ok2)
        self.assertEqual(loc.stats.info_updates, 1)

    def test_multi_hypothesis_splits_and_collapses_to_true_mode(self):
        imu = _make_static_imu(t_end=6.0)
        noise = np.eye(15) * 1e-3
        mh = MultiHypothesisESKF(MultiHypothesisConfig(
            max_hypotheses=4, split_separation_m=15.0, collapse_dom_weight=0.85,
        ))
        mh.initialize(Fix(0.0, np.array([0.0, 0.0, 400.0]), np.eye(3)))
        q = {"inliers": 35, "hull_fraction": 0.35, "median_px": 2.0, "acceptance_mode": "strict"}

        # t=1: bimodal ambiguous frame splits into 2 hypotheses (0,0) vs (35,0).
        mh.predict_all(imu, 1.0, noise)
        f_true_1 = Fix(1.0, np.array([0.2, 0.0, 400.0]), np.eye(3))
        f_false_1 = Fix(1.0, np.array([35.0, 0.0, 400.0]), np.eye(3))
        ok, _, n_active = mh.observe_candidates([f_true_1, f_false_1], [q, q])
        self.assertTrue(ok)
        self.assertGreaterEqual(n_active, 2)
        self.assertEqual(mh.stats.splits, 1)

        # t=2..3: subsequent consistent true fixes prune/collapse the false branch.
        for t in (2.0, 3.0):
            mh.predict_all(imu, t, noise)
            mh.observe_candidates([Fix(t, np.array([0.1, 0.0, 400.0]), np.eye(3))], [q])
        self.assertEqual(mh.num_hypotheses, 1)
        self.assertGreaterEqual(mh.stats.collapses, 1)
        self.assertLess(abs(float(mh.active_state.p[0])), 5.0)

    def test_multi_hypothesis_count_modes_unimodal_vs_bimodal(self):
        mh = MultiHypothesisESKF(MultiHypothesisConfig(split_separation_m=15.0))
        q = {"inliers": 35, "hull_fraction": 0.35, "median_px": 2.0, "acceptance_mode": "strict"}
        f0 = Fix(1.0, np.array([0.0, 0.0, 400.0]), np.eye(3))
        f_close = Fix(1.0, np.array([4.0, 3.0, 400.0]), np.eye(3))
        f_far = Fix(1.0, np.array([30.0, 0.0, 400.0]), np.eye(3))
        self.assertEqual(mh.count_modes([f0, f_close], [q, q]), 1)
        self.assertEqual(mh.count_modes([f0, f_far], [q, q]), 2)

    def test_refit_info_updates_not_double_counted(self):
        from trailfix.core.online_refit import RefitOnlineConfig, VelocityRefitOnlineLocalizer
        imu = _make_static_imu(t_end=5.0)
        noise = np.eye(15) * 1e-4
        loc = VelocityRefitOnlineLocalizer(RefitOnlineConfig(use_info_matrix=True))
        info = np.eye(6) * 0.2
        q = {"inliers": 40, "hull_fraction": 0.4, "median_px": 2.0, "acceptance_mode": "strict"}
        loc.initialize(Fix(0.0, np.array([0.0, 0.0, 400.0]), np.eye(3)))
        loc.step_fast(1, 1_000_000, 1.0, imu, noise)
        ok, _, _ = loc.apply_delayed_fix(
            Fix(1.0, np.array([0.1, 0.0, 400.0]), np.eye(3)),
            imu, noise, current_t=1.0, pose_quality=q, info_body=info,
        )
        self.assertTrue(ok)
        self.assertEqual(loc.stats.info_updates, 1)

    def test_load_causal_priors_accepts_str_path(self):
        import json
        import tempfile
        from pathlib import Path
        from lab.ltc.ltc_forest_vision import _load_causal_priors

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "prior.json"
            p.write_text(json.dumps({"rows": []}), encoding="utf-8")
            self.assertEqual(_load_causal_priors(str(p), np.eye(4), np.zeros(3)), {})
            self.assertEqual(_load_causal_priors(p, np.eye(4), np.zeros(3)), {})

    def test_conditional_merge_skips_joint_when_single_tile_strict(self):
        import types
        from unittest.mock import patch
        from lab.ltc import ltc_forest_vision as fv

        class _DummyDet:
            def features(self, gray, edge, turns):
                return object()

            def pairs(self, q, r):
                return np.zeros((12, 2), dtype=float), np.zeros((12, 2), dtype=float)

        calls = {"joint": 0}
        strong_pose = fv.Pose(
            easting_northing_height=np.array([10.0, 20.0, 400.0]),
            r_world_camera=np.eye(3),
            inliers=35,
            hull_fraction=0.35,
            median_px=1.5,
            geometry_ok=True,
            acceptance_mode="strict",
        )
        weak_strict_pose = fv.Pose(
            easting_northing_height=np.array([10.0, 20.0, 400.0]),
            r_world_camera=np.eye(3),
            inliers=25,
            hull_fraction=0.35,
            median_px=1.5,
            geometry_ok=True,
            acceptance_mode="strict",
        )

        def _fake_strong(src, dst, surface, camera, bounds, min_inl):
            return strong_pose, 35

        def _fake_weak(src, dst, surface, camera, bounds, min_inl):
            return weak_strict_pose, 25

        def _fake_joint(*args, **kwargs):
            calls["joint"] += 1
            return None, types.SimpleNamespace(total=0, count=0)

        with patch.object(fv, "solve_pose", side_effect=_fake_strong), \
             patch.object(fv, "solve_pose_joint", side_effect=_fake_joint):
            # Default skip threshold is 3 * minimum_inliers = 30; 35 >= 30 skips joint PnP.
            fv._run_search(
                np.zeros((16, 16), dtype=np.uint8), [object(), object()], _DummyDet(),
                object(), {}, (0, 0, 100, 100), 10, (0,), None, False, 2,
                merge_tile_correspondences=True, merge_only_on_weak=True,
            )
            self.assertEqual(calls["joint"], 0)
            fv._run_search(
                np.zeros((16, 16), dtype=np.uint8), [object(), object()], _DummyDet(),
                object(), {}, (0, 0, 100, 100), 10, (0,), None, False, 2,
                merge_tile_correspondences=True, merge_only_on_weak=False,
            )
            self.assertEqual(calls["joint"], 1)

        # Weak strict pose (25 < 3 * 10 = 30) still triggers joint PnP.
        calls["joint"] = 0
        with patch.object(fv, "solve_pose", side_effect=_fake_weak), \
             patch.object(fv, "solve_pose_joint", side_effect=_fake_joint):
            fv._run_search(
                np.zeros((16, 16), dtype=np.uint8), [object(), object()], _DummyDet(),
                object(), {}, (0, 0, 100, 100), 10, (0,), None, False, 2,
                merge_tile_correspondences=True, merge_only_on_weak=True,
            )
            self.assertEqual(calls["joint"], 1)

        def _fake_miss(src, dst, surface, camera, bounds, min_inl):
            return None, 4

        calls["joint"] = 0
        with patch.object(fv, "solve_pose", side_effect=_fake_miss),              patch.object(fv, "solve_pose_joint", side_effect=_fake_joint):
            fv._run_search(
                np.zeros((16, 16), dtype=np.uint8), [object(), object()], _DummyDet(),
                object(), {}, (0, 0, 100, 100), 10, (0,), None, False, 2,
                merge_tile_correspondences=True, merge_only_on_weak=True,
            )
            self.assertEqual(calls["joint"], 1)

    def test_refit_corroborated_recovery_after_poisoned_seed(self):
        from trailfix.core.online_refit import RefitOnlineConfig, VelocityRefitOnlineLocalizer
        imu = _make_static_imu(t_end=5.0)
        noise = np.eye(15) * 1e-4
        loc = VelocityRefitOnlineLocalizer(
            RefitOnlineConfig(init_window_s=4.0, min_refit_dt_s=0.4, max_refit_speed_mps=35.0,
                              use_info_matrix=True)
        )
        info = np.eye(6) * 0.2
        q = {"inliers": 40, "hull_fraction": 0.4, "median_px": 2.0, "acceptance_mode": "strict"}
        # Frame #0 is poisoned (+80 m away from true track at x=0).
        loc.initialize(Fix(0.0, np.array([80.0, 0.0, 400.0]), np.eye(3)))
        loc.step_fast(1, 1_000_000, 1.0, imu, noise)
        # Frame #1 (true x=1) trips speed gate against poisoned #0, stashed as pending.
        ok1, _, _ = loc.apply_delayed_fix(
            Fix(1.0, np.array([1.0, 0.0, 400.0]), np.eye(3)),
            imu, noise, current_t=1.0, pose_quality=q, info_body=info,
        )
        self.assertFalse(ok1)
        self.assertEqual(loc.refit_count, 0)
        # Frame #2 (true x=2) corroborates #1 (1 m/s <= 35 m/s) and recovers cleanly.
        loc.step_fast(2, 2_000_000, 2.0, imu, noise)
        ok2, _, _ = loc.apply_delayed_fix(
            Fix(2.0, np.array([2.0, 0.0, 400.0]), np.eye(3)),
            imu, noise, current_t=2.0, pose_quality=q, info_body=info,
        )
        self.assertTrue(ok2)
        self.assertEqual(loc.refit_count, 1)
        self.assertEqual(loc.stats.info_updates, 1)
        self.assertLess(abs(float(loc.state.p[0]) - 2.0), 1.0)

    def test_refit_default_speed_ceiling_accepts_borderline_cruise(self):
        from trailfix.core.online_refit import RefitOnlineConfig, VelocityRefitOnlineLocalizer
        cfg = RefitOnlineConfig(use_info_matrix=True)
        self.assertEqual(cfg.max_refit_speed_mps, 70.0)
        imu = _make_static_imu(t_end=3.0)
        noise = np.eye(15) * 1e-4
        loc = VelocityRefitOnlineLocalizer(cfg)
        info = np.eye(6) * 0.2
        q = {"inliers": 22, "hull_fraction": 0.17, "median_px": 2.67, "acceptance_mode": "strict"}
        loc.initialize(Fix(0.0, np.array([0.0, 0.0, 400.0]), np.eye(3)))
        loc.step_fast(1, 1_000_000, 1.0, imu, noise)
        # Borderline 60.58 m/s startup displacement (as on suburb_summer_11s frame 215750).
        ok, _, _ = loc.apply_delayed_fix(
            Fix(1.0, np.array([60.58, 0.0, 400.0]), np.eye(3)),
            imu, noise, current_t=1.0, pose_quality=q, info_body=info,
        )
        self.assertTrue(ok)
        self.assertEqual(loc.stats.gate_rejected_speed, 0)
        self.assertEqual(loc.refit_count, 1)


if __name__ == "__main__":
    unittest.main()
