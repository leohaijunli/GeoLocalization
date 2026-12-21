"""Unit tests for Stage 1 core contracts, MapStore cache, FAR, and latency."""

from importlib.util import find_spec
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from lab.ltc.ltc_ablation_se2 import compare_reports, verify_single_variable

HAS_NUMPY = find_spec("numpy") is not None
HAS_SCIPY = find_spec("scipy") is not None
if HAS_NUMPY:
    import numpy as np
    from trailfix.core.types import Features, GuideOutput, HealthCode
    from trailfix.core.filter import Filter, Fix, exp, log_so3, to_guide_output
    from trailfix.core.map_store import MapStore
if HAS_NUMPY and HAS_SCIPY:
    from scipy.spatial.transform import Rotation
    from lab.ltc.ltc_visual_recall import score_rows


class Stage1CoreTests(unittest.TestCase):
    @unittest.skipUnless(HAS_NUMPY, "requires numpy")
    def test_guide_output_and_so3_filter(self):
        c6 = np.diag([4., 9., 16., .01, .01, .02])
        out = GuideOutput(1, 1000, HealthCode.OK, [1., 2., 3.], np.eye(3), cov_6x6=c6, latency_ms=12.)
        np.testing.assert_allclose(GuideOutput.from_dict(out.to_dict()).cov_3x3, c6[:3, :3])
        v = np.array([.12, -.08, .35])
        np.testing.assert_allclose(log_so3(exp(v)), v, atol=1e-9)
        msg = to_guide_output(1, 500, "vision_imu", 0., Filter(Fix(0., np.zeros(3), np.eye(3)), np.zeros(3)))
        self.assertEqual((msg.health, msg.cov_6x6.shape), (HealthCode.OK, (6, 6)))

    @unittest.skipUnless(HAS_NUMPY, "requires numpy")
    def test_map_store_cache_and_mbtiles(self):
        from affine import Affine
        class Fake:
            model_id, model_sha256, runtime, rotation_equivariant, calls = "f", {"m": "a"}, "f", False, 0
            def features(self, g, le, turns=0):
                self.calls += 1
                xy = np.array([[1., 2.]], np.float32)
                return Features(xy, xy / 10., np.ones((1, 4), np.float32))
            def pairs(self, q, r): return q.xy, r.xy
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            ortho = root / "ortho.tif"; ortho.write_bytes(b"map-v1")
            st, m = MapStore(ortho, cache_dir=root / "c"), Fake()
            img = np.zeros((10, 10), np.uint8)
            _, h1 = st.load_or_extract_tiles(img, Affine.translation(0, 0), m, 10., 10., 64)
            _, h2 = st.load_or_extract_tiles(img, Affine.translation(0, 0), m, 10., 10., 64)
            self.assertEqual((h1, h2, m.calls), (False, True, 1))
            mbt = root / "m.mbtiles"
            con = sqlite3.connect(mbt)
            con.execute("CREATE TABLE tiles (zoom_level INT, tile_column INT, tile_row INT, tile_data BLOB)")
            con.execute("INSERT INTO tiles VALUES (1, 0, 1, ?)", (b"ok",)); con.commit(); con.close()
            self.assertEqual(MapStore(mbt).read_mbtiles_tile(1, 0, 0), b"ok")

    @unittest.skipUnless(HAS_NUMPY and HAS_SCIPY, "requires numpy and scipy")
    def test_far_and_latency(self):
        rows = [{"frame": i, "status": "no_match" if x is None else "visual_fix", "latency_ms": lat,
                 "camera_pose": None if x is None else {"enu_m": [x, 0., 0.],
                     "r_world_camera": Rotation.from_euler("z", a, degrees=True).as_matrix()}}
                for i, (x, a, lat) in enumerate(((2., 1., 10.), (8., 0., 20.), (30., 0., 30.), (None, None, 40.)))]
        res = score_rows(rows, np.zeros((4, 3)), np.zeros((4, 3)), np.tile(np.eye(3), (4, 1, 1)))
        self.assertEqual((res["false_accepts"], res["far_over_25m"]), (2, 1))
        self.assertAlmostEqual(res["far_on_outputs"], 2 / 3)
        self.assertAlmostEqual(res["latency_ms_p50"], 25.)
        self.assertAlmostEqual(res["latency_ms_p95"], 38.5)

    def test_ablation_guard(self):
        b = {"campaign": "c", "horizontal_crs": "EPSG:25832", "inputs_sha256": "i", "map_sha256": "m",
             "method": {"inliers_min": 20, "tile_m": 550}, "rows": [{"frame": 1, "timestamp_us": 1}]}
        verify_single_variable(b, {**b, "method": {"inliers_min": 20, "tile_m": 550, "matcher_id": "se2"}})
        with self.assertRaisesRegex(ValueError, "Single-variable violation"):
            verify_single_variable(b, {**b, "method": {"inliers_min": 10, "tile_m": 550}})
        rep = {"cases": {"f": {"case": "f02", "queries": 14, "reference_sha256": "r",
                               "r5_5": .5, "far_on_outputs": .2, "far_over_25m": 0}},
               "totals": {"queries": 14, "r5_5": .5, "far_on_outputs": .2, "far_over_25m": 0}}
        self.assertEqual(compare_reports(rep, rep)["totals"]["delta_r5_5"], 0.)


if __name__ == "__main__":
    unittest.main()
