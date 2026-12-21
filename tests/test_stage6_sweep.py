"""Unit tests for Stage 6: single-pass cascade K-sweep & ambiguous->fix FAR guard."""

from importlib.util import find_spec
import math
import unittest

HAS_NUMPY = find_spec("numpy") is not None
HAS_CV2 = find_spec("cv2") is not None

if HAS_NUMPY and HAS_CV2:
    from lab.ltc.ltc_sweep_cascade import evaluate_k_cutoff


class Stage6SweepTests(unittest.TestCase):
    @unittest.skipUnless(HAS_NUMPY and HAS_CV2, "requires numpy and cv2")
    def test_detects_ambiguous_to_fix_and_missed_fix(self):
        eye = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]
        fr_amb = {
            "frame": "f1", "total_pairs": 6, "extract_ms": 100.0, "rank_ms": 10.0,
            "pairs": [
                {"rank": 1, "match_ms": 100.0, "pnp_ms": 10.0,
                 "pose": {"enu_m": [0., 0., 100.], "r_world_camera": eye,
                          "inliers": 40, "hull_fraction": 0.3, "median_px": 1.0}},
                {"rank": 2, "match_ms": 100.0, "pnp_ms": 10.0, "pose": None},
                {"rank": 3, "match_ms": 100.0, "pnp_ms": 10.0, "pose": None},
                {"rank": 4, "match_ms": 100.0, "pnp_ms": 10.0,
                 "pose": {"enu_m": [120., 0., 100.], "r_world_camera": eye,
                          "inliers": 35, "hull_fraction": 0.3, "median_px": 1.2}},
                {"rank": 5, "match_ms": 100.0, "pnp_ms": 10.0, "pose": None},
                {"rank": 6, "match_ms": 100.0, "pnp_ms": 10.0, "pose": None},
            ],
        }
        r2 = evaluate_k_cutoff([fr_amb], 2)
        self.assertEqual(r2["visual_fix"], 1)
        self.assertEqual(r2["ambiguous_to_fix"], 1)
        r4 = evaluate_k_cutoff([fr_amb], 4)
        self.assertEqual(r4["ambiguous"], 1)
        self.assertEqual(r4["ambiguous_to_fix"], 0)
        self.assertEqual(r4["status_agreement"], 1)
        self.assertGreater(r4["speedup_vs_all"], 1.2)


if __name__ == "__main__":
    unittest.main()
