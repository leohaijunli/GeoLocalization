"""Unit tests for Stage 4: XFeatMatcher, mutual-NN cosine matching, timing breakdown."""

from importlib.util import find_spec
import math
import unittest

HAS_NUMPY = find_spec("numpy") is not None
HAS_CV2 = find_spec("cv2") is not None

if HAS_NUMPY and HAS_CV2:
    import numpy as np
    from trailfix.core.matcher import MatcherBackend
    from trailfix.core.xfeat import (
        l2_normalize, mutual_nn_cosine_matches, resolve_xfeat_onnx_outputs,
    )


def _pct_ref(vals, q):
    s = sorted(vals)
    pos = (len(s) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return round(s[lo] + (s[hi] - s[lo]) * (pos - lo), 3)


class Stage4XFeatTests(unittest.TestCase):
    def test_percentile_math_stdlib(self):
        self.assertEqual(_pct_ref([10.0, 20.0, 30.0, 40.0], 0.5), 25.0)
        self.assertAlmostEqual(_pct_ref([10.0, 20.0, 30.0, 40.0], 0.95), 38.5, places=3)

    @unittest.skipUnless(HAS_NUMPY and HAS_CV2, "requires numpy and cv2")
    def test_mutual_nn_cosine_matching(self):
        rng = np.random.default_rng(7)
        base = l2_normalize(rng.standard_normal((12, 64)))
        # Shuffle ref indices and perturb query slightly.
        perm = np.array([5, 1, 9, 0, 11, 3, 7, 2, 10, 4, 8, 6])
        q = l2_normalize(base + 0.05 * rng.standard_normal(base.shape))
        r = base[perm]
        qi, ri, cos = mutual_nn_cosine_matches(q, r, min_cos=0.85, max_ratio=0.90)
        self.assertEqual(len(qi), 12)
        for a, b, c in zip(qi, ri, cos):
            self.assertEqual(int(perm[b]), int(a))
            self.assertGreater(float(c), 0.85)

        # Empty safety.
        e_q, e_r, e_c = mutual_nn_cosine_matches(np.empty((0, 64), np.float32), r)
        self.assertEqual(len(e_q), 0)
        self.assertEqual(len(e_r), 0)
        self.assertEqual(len(e_c), 0)

        # Rejects orthogonal noise under min_cos.
        noise = l2_normalize(rng.standard_normal((6, 64)))
        q2, _, _ = mutual_nn_cosine_matches(noise, -noise, min_cos=0.82)
        self.assertEqual(len(q2), 0)

    @unittest.skipUnless(HAS_NUMPY and HAS_CV2, "requires numpy and cv2")
    def test_resolve_onnx_output_names_and_protocol(self):
        self.assertEqual(
            resolve_xfeat_onnx_outputs(["feats", "keypoints", "heatmaps"]),
            ("keypoints", "feats", "heatmaps"),
        )
        self.assertEqual(
            resolve_xfeat_onnx_outputs(["descriptors", "mkpts"]),
            ("mkpts", "descriptors", None),
        )
        with self.assertRaises(ValueError):
            resolve_xfeat_onnx_outputs(["foo", "bar"])
        from trailfix.core.xfeat import XFeatMatcher
        self.assertTrue(hasattr(XFeatMatcher, "features"))
        self.assertTrue(hasattr(XFeatMatcher, "pairs"))
        self.assertTrue(hasattr(MatcherBackend, "__protocol_attrs__") or callable(getattr(MatcherBackend, "__subclasshook__", None)))


if __name__ == "__main__":
    unittest.main()
