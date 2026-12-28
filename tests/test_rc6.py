import tempfile
import unittest
from pathlib import Path
from lab.ltc.io_utils import fingerprint

import cv2
import numpy as np
import rasterio
from rasterio.transform import from_origin

from experiments.rc6 import Batvik, load_maps, predict, score


class AdapterTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = root = Path(tmp.name)
        for d in ("camera", "gimbal", "mavlink"):
            (root/d).mkdir()
        (root/"camera/image_timestamps.csv").write_text(
            "timestamp [s];filename\n1.5;a.png\n2;b.png\n")
        for name in ("a.png","b.png"):
            (root/"camera"/name).write_bytes(cv2.imencode(".png",np.zeros((1080,1920),np.uint8))[1].tobytes())
        (root/"gimbal/realtime_data_custom.csv").write_text(
            "ts [s];statorRotorAngleYaw [deg];statorRotorAnglePitch [deg];statorRotorAngleRoll [deg];"
            "gyroX [deg/s];gyroY [deg/s];gyroZ [deg/s];accX [m/s^2];accY [m/s^2];accZ [m/s^2]\n"
            "1;179;0;0;180;0;0;1;2;3\n2;-179;0;0;0;0;0;1;2;3\n")
        for name,count,scale in (("rgb",3,1),("dem",1,2)):
            side = 600//scale
            with rasterio.open(root/name,"w",driver="GTiff",width=side,height=side,count=count,
                               dtype="uint8",crs="EPSG:3067",transform=from_origin(0,600,scale,scale)) as f:
                f.write(np.ones((count,side,side),np.uint8))
        self.seq = Batvik(root,root/"rgb",root/"dem")

    def test_encoder_wrap_units_and_coverage(self):
        self.assertEqual(self.seq.image(0).shape,(540,960))
        self.assertAlmostEqual(self.seq.gimbal_imu()[1][0,0],np.pi)
        self.assertAlmostEqual(self.seq.rotation_at(1500000)[0,2],-1)
        with self.assertRaises(ValueError):
            self.seq.rotation_at(500000)

    def test_no_reference_needed_for_pose(self):
        maps = load_maps(self.seq,[0,0,600,600])
        with self.assertRaises(ValueError):
            load_maps(self.seq,[-1,0,600,600])
        from trailfix.core.matcher import SiftMatcherBackend
        result = predict(self.seq,[0],maps,SiftMatcherBackend())
        self.assertIsNone(result["rows"][0]["camera_pose"])
        self.assertEqual(result["surface"],"DEM")

    def test_scoring_counts_missing(self):
        (self.root/"mavlink/AHRS3.csv").write_text(
            "timestamp [s];lng;lat\n1;270000000;0\n2;270000000;0\n")
        rows = [dict(timestamp_us=1500000,camera_pose=dict(enu_m=[500003,4,0])),
                dict(timestamp_us=2000000,camera_pose=None)]
        pred = dict(rows=rows,dataset="batvik",crs="EPSG:3067",
                    timeline_sha256=fingerprint(self.root/"camera/image_timestamps.csv"))
        result = score(self.root,pred)
        self.assertAlmostEqual(result["rmse_m"],5)
        self.assertEqual(result["within10_all"],.5)
        rows[1]["timestamp_us"] += 1
        with self.assertRaises(ValueError):
            score(self.root,pred)
        pred["timeline_sha256"] = "wrong"
        with self.assertRaisesRegex(ValueError, "Flight timeline"):
            score(self.root,pred)
