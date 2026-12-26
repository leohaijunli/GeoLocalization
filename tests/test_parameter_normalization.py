"""Tests that normalized parameter defaults remain bit-identical.

Stage 13 parameter audit: non-transferable absolute gates are expressed as
factors of their reference scale (strict PnP gates, candidate dedup radius,
MIN_INLIERS, main fix speed gate) while preserving the exact frozen defaults.
"""

from importlib.util import find_spec
import unittest

HAS_NUMPY = find_spec("numpy") is not None

if HAS_NUMPY:
    from lab.ltc.ltc_forest_vision import (
        CONFIDENT_STRICT_INLIER_FACTOR,
        CONSENSUS_RADIUS_M,
        AdaptiveAcceptance,
        resolve_inlier_threshold,
    )
    from trailfix.core.matcher import (
        MAX_MEDIAN_PX,
        MIN_GRID_CELLS,
        MIN_HULL_COVERAGE,
        MIN_INLIER_RATIO,
        SOFT_MAX_MEDIAN_PX,
        SOFT_MIN_GRID_CELLS,
        SOFT_MIN_HULL,
        SOFT_MIN_INLIER_RATIO,
    )
    from trailfix.core.online import DEFAULT_FIX_GATE_MAX_SPEED_MPS
    from trailfix.core.online_refit import (
        DEFAULT_MAX_REFIT_SPEED_MPS,
        REFIT_SPEED_GATE_RATIO,
        RefitOnlineConfig,
    )


@unittest.skipUnless(HAS_NUMPY, "requires numpy")
class ParameterNormalizationTests(unittest.TestCase):
    def test_soft_pnp_floors_are_relative_but_numerically_unchanged(self):
        self.assertEqual(MIN_INLIER_RATIO, 0.30)
        self.assertEqual(SOFT_MIN_INLIER_RATIO, 0.20)
        self.assertEqual(MAX_MEDIAN_PX, 4.0)
        self.assertEqual(SOFT_MAX_MEDIAN_PX, 7.0)
        self.assertEqual(MIN_HULL_COVERAGE, 0.10)
        self.assertEqual(SOFT_MIN_HULL, 0.06)
        self.assertEqual(MIN_GRID_CELLS, 4)
        self.assertEqual(SOFT_MIN_GRID_CELLS, 3)
        # The derived expressions really are anchored to the strict gates.
        self.assertAlmostEqual(SOFT_MIN_INLIER_RATIO / MIN_INLIER_RATIO, 2.0 / 3.0, places=12)
        self.assertEqual(SOFT_MAX_MEDIAN_PX / MAX_MEDIAN_PX, 1.75)
        self.assertEqual(SOFT_MIN_HULL / MIN_HULL_COVERAGE, 0.6)

    def test_consensus_radius_default_is_unchanged(self):
        self.assertEqual(CONSENSUS_RADIUS_M, 20.0)
        self.assertEqual(AdaptiveAcceptance(enabled=True).consensus_radius_m, 20.0)

    def test_confident_strict_inlier_threshold_resolution(self):
        self.assertEqual(CONFIDENT_STRICT_INLIER_FACTOR, 3)
        self.assertEqual(resolve_inlier_threshold(20, None), 60)
        self.assertEqual(resolve_inlier_threshold(25, None), 75)
        self.assertEqual(resolve_inlier_threshold(20, 45), 45)
        self.assertEqual(resolve_inlier_threshold(20, 0), 0)
        # Explicit 3 * MIN_INLIERS and default resolution coincide.
        self.assertEqual(resolve_inlier_threshold(20, None), 3 * 20)

    def test_refit_speed_gate_default_is_unchanged(self):
        self.assertEqual(DEFAULT_FIX_GATE_MAX_SPEED_MPS, 95.0)
        self.assertAlmostEqual(REFIT_SPEED_GATE_RATIO, 70.0 / 95.0, places=12)
        self.assertEqual(DEFAULT_MAX_REFIT_SPEED_MPS, 70.0)
        cfg = RefitOnlineConfig()
        self.assertEqual(cfg.max_refit_speed_mps, 70.0)
        self.assertEqual(cfg.fix_gate_max_speed_mps, 95.0)
        self.assertLess(cfg.max_refit_speed_mps, cfg.fix_gate_max_speed_mps)


if __name__ == "__main__":
    unittest.main()
