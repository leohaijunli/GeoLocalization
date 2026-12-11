import json
import unittest

import numpy as np

from lab.ltc import DEMO_DIR, RESULTS_DIR
from lab.ltc.ltc_flight_overview import GEOID_SHA256, ins_at_camera_times
from lab.ltc.ltc_forest_cases import CASES
from lab.ltc.ltc_forest_summary import case_files


INS_CSV = """timestamp,longitude,latitude,altitude,undulation,velocity.x,velocity.y
0,7,50,100,47,3,-4
5000,7.001,50.001,102,47.2,9,-12
10000,7.002,50.002,104,47.4,15,-20
"""


class FlightOverviewTests(unittest.TestCase):
    def test_resamples_msl_ellipsoid_height_and_horizontal_speed(self):
        lon, lat, msl, ellipsoid, speed = ins_at_camera_times(INS_CSV, np.array([2500, 7500]))
        np.testing.assert_allclose(lon, [7.0005, 7.0015])
        np.testing.assert_allclose(lat, [50.0005, 50.0015])
        np.testing.assert_allclose(msl, [101, 103])
        np.testing.assert_allclose(ellipsoid, [148.1, 150.3])
        np.testing.assert_allclose(speed, [10, 20])

    def test_rejects_an_unsupported_camera_timeline(self):
        with self.assertRaisesRegex(ValueError, "bracket"):
            ins_at_camera_times(INS_CSV, np.array([2500, 10001]))

    def test_flight_overview_covers_the_verified_video_keyframes(self):
        overview = json.loads((RESULTS_DIR / "ltc-flight-overview.json").read_bytes())
        demo = json.loads((DEMO_DIR / "ltc-vision-imu-replay.json").read_bytes())
        self.assertEqual(overview["vertical_grid"]["sha256"], GEOID_SHA256)
        self.assertEqual(overview["cases"].keys(), demo["cases"].keys())
        for terrain, record in overview["cases"].items():
            with self.subTest(terrain=terrain):
                video = demo["cases"][terrain]
                self.assertEqual(record["reference_sha256"], video["ins_slice_sha256"])
                self.assertEqual([row["frame"] for row in record["rows"]], video["query_frames"])
                visual = case_files(RESULTS_DIR, CASES[video["case"]])[0]
                self.assertEqual(record["map_manifest_sha256"], json.loads(visual.read_bytes())["map_sha256"])
                for row in record["rows"]:
                    self.assertAlmostEqual(row["height_above_dsm_m"], row["ins_dhhn2016_m"] - row["dsm_dhhn2016_m"])
