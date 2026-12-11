from importlib.util import find_spec
import json
import unittest

import numpy as np

from lab.ltc import DEMO_DIR, RESULTS_DIR


HAS_SCIPY = find_spec("scipy") is not None
if HAS_SCIPY:
    from scipy.spatial.transform import Rotation
    from lab.ltc.ltc_visual_recall import score_rows


class VisualRecallTests(unittest.TestCase):
    @unittest.skipUnless(HAS_SCIPY, "LTC visual pose evaluation needs optional SciPy")
    def test_requires_both_thresholds_and_counts_missing_queries(self):
        trials = [(3., 4.), (6., 0.), (0., 6.), (None, None)]
        rows = [{"frame": i, "status": "no_match" if x is None else "visual_fix",
                 "camera_pose": None if x is None else {
                     "enu_m": [x, 0., 0.], "r_world_camera": Rotation.from_euler("z", a, degrees=True).as_matrix()}}
                for i, (x, a) in enumerate(trials)]
        xyz = np.zeros((4, 3))
        result = score_rows(rows, xyz, xyz, np.tile(np.eye(3), (4, 1, 1)))
        self.assertEqual(result["queries"], 4)
        self.assertEqual(result["visual_poses"], 3)
        self.assertEqual(result["hits_5m_5deg"], 1)
        self.assertEqual(result["r5_5"], .25)

    def test_frozen_recall_uses_the_same_keyframes_and_reference_as_the_replay(self):
        report = json.loads((RESULTS_DIR / "ltc-visual-recall.json").read_bytes())
        manifest = json.loads((DEMO_DIR / "ltc-vision-imu-replay.json").read_bytes())
        for terrain, selected in manifest["cases"].items():
            with self.subTest(terrain=terrain):
                result = report["cases"][terrain]
                self.assertEqual(result["reference_sha256"], selected["ins_slice_sha256"])
                self.assertEqual(result["visual"]["sha256"], selected["visual_sha256"])
                self.assertEqual([row["frame"] for row in result["rows"]], selected["query_frames"])
                self.assertEqual(result["hits_5m_5deg"], result["hits_5m_5deg_if_using_msl"])
        water = report["cases"]["water"]
        self.assertEqual((water["without_shoreline"]["hits_5m_5deg"], water["hits_5m_5deg"]), (0, 2))
