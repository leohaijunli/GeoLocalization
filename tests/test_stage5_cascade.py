"""Unit tests for Stage 5: MNN->LightGlue cascade ranking and comparison logic."""

from importlib.util import find_spec
import unittest

HAS_NUMPY = find_spec("numpy") is not None
HAS_CV2 = find_spec("cv2") is not None

if HAS_NUMPY and HAS_CV2:
    import numpy as np
    from lab.ltc.ltc_bench_cascade import mnn_pair_score, rank_pairs_mnn
    from trailfix.core.types import Features


class Stage5CascadeTests(unittest.TestCase):
    @unittest.skipUnless(HAS_NUMPY and HAS_CV2, "requires numpy and cv2")
    def test_mnn_ranking_puts_true_tile_first(self):
        rng = np.random.default_rng(13)
        base = rng.standard_normal((24, 128)).astype(np.float32)
        base /= np.linalg.norm(base, axis=1, keepdims=True)
        q_desc = base + 0.05 * rng.standard_normal(base.shape).astype(np.float32)
        q_desc /= np.linalg.norm(q_desc, axis=1, keepdims=True)

        decoy0 = rng.standard_normal((24, 128)).astype(np.float32)
        decoy1 = rng.standard_normal((24, 128)).astype(np.float32)
        refs = [
            Features(np.zeros((24, 2), np.float32), np.zeros((24, 2), np.float32), decoy0),
            Features(np.zeros((24, 2), np.float32), np.zeros((24, 2), np.float32), base),
            Features(np.zeros((24, 2), np.float32), np.zeros((24, 2), np.float32), decoy1),
        ]
        queries = {0: Features(np.zeros((24, 2), np.float32), np.zeros((24, 2), np.float32), q_desc)}
        ranked = rank_pairs_mnn(queries, refs, (0,), min_cos=0.70)
        self.assertEqual(ranked[0][2], 1)
        self.assertGreaterEqual(ranked[0][0][0], 20)

        # Empty safety
        cnt, scos, mtop = mnn_pair_score(np.empty((0, 128), np.float32), base)
        self.assertEqual((cnt, scos, mtop), (0, 0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
