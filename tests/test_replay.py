from contextlib import closing
from dataclasses import replace
from io import BytesIO
from pathlib import Path
import unittest

import cv2
import numpy as np
from werkzeug.test import EnvironBuilder

from run import create_app
from trailfix.geo import InputError, load_reference
from trailfix.matching import Alignment, Match, project
from trailfix.replay import Sample, common_region, read_mp4
from trailfix.workflow import Run, coordinate


ROOT = Path(__file__).resolve().parents[1]
ORTHO = ROOT / "examples" / "bc" / "botanical-reference-2025.tif"
CLIP = ROOT / "demo" / "sync-simulated-playback.mp4"


class ReplayAPITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        app = create_app()
        app.testing = True
        cls.client = app.test_client()
        reply = cls.client.post("/api/v1/sync-demo")
        assert reply.status_code == 200, reply.get_json()
        cls.demo = reply.get_json()

    def test_adjacent_matches_gaps_and_isolated_frame(self):
        seen = self.demo["samples"]
        self.assertTrue(self.demo["demo"])
        self.assertEqual(self.demo["confirmed_samples"], 5)
        self.assertEqual(self.demo["duration_s"], 8.0)
        self.assertEqual([p["status"] for p in seen], ["candidate"] * 3 + ["no_match"] * 2
                         + ["candidate"] * 2 + ["no_match", "uncorroborated"])
        self.assertTrue(all(p["run_id"] is None and p["neighbors"] == [] and "latitude" not in p
                            for p in seen if p["status"] != "candidate"))
        for i, sample in enumerate(seen):
            for link in sample["neighbors"]:
                self.assertEqual(abs(i - link["index"]), 1)
                self.assertGreaterEqual(link["inliers"], 12)
                self.assertIn(i, [x["index"] for x in seen[link["index"]]["neighbors"]])

    def test_supported_demo_marker_requires_confirmation_and_exports_sample_time(self):
        sample = self.demo["samples"][1]
        self.assertIsNotNone(sample["demo_marker"])
        params = {"run_id": sample["run_id"], "xy": sample["demo_marker"], "point_type": "self"}
        self.assertEqual(self.client.post("/api/v1/point", json={**params, "visually_checked": False}).status_code, 422)
        res = self.client.post("/api/v1/point", json={**params, "visually_checked": True})
        self.assertEqual(res.status_code, 200, res.get_json())
        location = res.get_json()
        self.assertTrue(location["demo"])
        self.assertFalse(location["verified_in_field"])
        self.assertEqual(location["input_mode"], "sync_sampled_video")
        self.assertEqual(location["sample_time_s"], 1.0)
        self.assertEqual(location["source_frame_index"], 10)
        self.assertIsNone(location["ground_elevation_m"])

    def test_import_of_mp4_uses_the_same_guarded_flow(self):
        app = create_app()
        client = app.test_client()
        payload = {"clip": (BytesIO(CLIP.read_bytes()), "clip.mp4"),
                   "ortho": (BytesIO(ORTHO.read_bytes()), "botanical.tif")}
        with closing(EnvironBuilder(path="/api/v1/sync", method="POST", data=payload)) as form:
            environ = form.get_environ()
            with environ["wsgi.input"]:
                reply = client.open(environ, buffered=True)
        self.assertEqual(reply.status_code, 200)
        decoded = reply.get_json()
        self.assertFalse(decoded["demo"])
        self.assertEqual(decoded["confirmed_samples"], 5)
        self.assertTrue(all(p["demo_marker"] is None for p in decoded["samples"]))


class PairGeometryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref = load_reference(ORTHO.read_bytes(), "BC base")
        # Two easy synthetic frames with an independently defined inter-frame translation.
        rng = np.random.default_rng(73)
        gray = rng.integers(0, 255, (280, 340), dtype=np.uint8)
        cls.rgb = cv2.cvtColor(cv2.GaussianBlur(gray, (5, 5), 1), cv2.COLOR_GRAY2RGB)
        cls.other = np.roll(cls.rgb, 6, axis=1)
        cls.hull = np.float32([[25, 25], [300, 25], [300, 240], [25, 240]])

    def make_sample(self, rgb, time, x):
        h = np.array([[1, 0, x], [0, 1, 320], [0, 0, 1]], dtype=float)
        fit = Alignment(h, self.hull, project(h, self.hull), self.hull, project(h, self.hull), 1, .62, .2)
        run = Run(self.ref, None, rgb.shape[:2], Match("candidate", "test", fit), False, None)
        return Sample(round(time * 10), time, rgb, run)

    def test_shared_features_not_just_spatial_overlap(self):
        a = self.make_sample(self.rgb, 0, 270)
        b = self.make_sample(self.other, 1, 264)
        self.assertIsNotNone(common_region(a, b))
        c = self.make_sample(self.other, 1, 282)  # Almost same footprint, same physical points project differently.
        self.assertIsNone(common_region(a, c))
        self.assertIsNone(common_region(a, replace(b, time_s=4.0)))
        self.assertIsNone(common_region(a, self.make_sample(self.rgb, 1, 270)))  # Frozen frame.
        self.assertIsNone(common_region(a, replace(b, rgb=None, run=None)))

    def test_marker_outside_consensus_rejected_even_inside_single_frame_hull(self):
        sample = self.make_sample(self.rgb, 0, 270)
        available = np.array([[410, 410], [490, 410], [490, 490], [410, 490]], dtype=np.float32)
        with self.assertRaisesRegex(InputError, "共同支持"):
            coordinate(sample.run, [100, 120], "self", True, map_support=[available])
        location = coordinate(sample.run, [180, 130], "self", True, map_support=[available])
        self.assertTrue(-125 < location["longitude"] < -124)

    def test_non_mp4_is_rejected(self):
        with self.assertRaisesRegex(InputError, "标准 MP4"):
            read_mp4(b"not a video")


if __name__ == "__main__":
    unittest.main()
