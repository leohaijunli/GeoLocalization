import unittest
from pathlib import Path
import numpy as np
from tests import test_rc6
from batvik import rc8 as b


class BatvikRC8(unittest.TestCase):
    setUp = test_rc6.AdapterTests.setUp

    def test_bgc_clock(self):
        from batvik.dataset import align_bgc
        t = np.arange(100)*5000
        host = 1600000000000000 + t//10000*10000
        ticks = ((65531+t//1000)%65536)/1000
        stamps,info = align_bgc(host,ticks)
        self.assertEqual(info["wraps"],1)
        self.assertEqual(info["host_duplicates"],50)
        self.assertEqual(info["device_max_gap_us"],5000)
        self.assertTrue(np.all(np.diff(stamps)>0))
        ticks[5] = ticks[4]
        with self.assertRaises(ValueError):
            align_bgc(host,ticks)

    def calibration(self):
        return dict(frame="gimbal_imu",imu_to_camera_us=0,T_ic=np.eye(4).tolist(),
            noise={k:0.001 for k in ("accelerometer_noise_density","gyroscope_noise_density",
                                     "accelerometer_random_walk","gyroscope_random_walk")})

    def samples(self):
        f=self.root/b.SENSOR
        header=f.read_text().splitlines()[0]
        f.write_text(header+"\n"+"".join(f"{t/1000};0;0;0;0;0;0;0;0;9.81\n" for t in range(1490,2010,5)))
        self.seq=b.Batvik(self.root,self.root/"rgb",self.root/"dem")

    def test_gap(self):
        with self.assertRaisesRegex(ValueError,"gap"):
            b.prepare(self.seq,[0,1],self.calibration())

    def test_transform_and_time(self):
        self.samples()
        cal=self.calibration()
        cal["T_ic"][0][0]=-1
        with self.assertRaisesRegex(ValueError,"transform"):
            b.prepare(self.seq,[0,1],cal)
        cal=self.calibration()
        cal["imu_to_camera_us"]=100000
        with self.assertRaisesRegex(ValueError,"cover"):
            b.prepare(self.seq,[0,1],cal)

    def test_score(self):
        (self.root/"mavlink/AHRS3.csv").write_text("timestamp [s];lng;lat\n1;270000000;0\n2;270000000;0\n")
        rows=[dict(frame=i,timestamp_us=int(t),xy_m=None if i else [500003,4],pairs=5)
              for i,t in enumerate(self.seq.stamps)]
        pred=dict(dataset="batvik",mode="RC8",crs="EPSG:3067",rows=rows,
                  timeline_sha256=b.g.fingerprint(self.root/b.TIMELINE))
        result=b.score(self.root,pred)
        self.assertAlmostEqual(result["rmse_m"],5)
        self.assertEqual(result["within10_all"],.5)
        rows[0]["timestamp_us"]+=1
        with self.assertRaises(ValueError):
            b.score(self.root,pred)

    def test_model_without_reference(self):
        models=Path.home()/"AppData/Local/Temp/opencode/trailfix-ltc"
        if not (models/"lightglue_matcher_k512.onnx").exists():
            self.skipTest("Local model cache unavailable")
        self.samples()
        import json,sys
        from unittest.mock import patch
        (self.root/"cal.json").write_text(json.dumps(self.calibration()))
        out=self.root/"pred.json"
        with patch.object(sys,"argv",["batvik_rc8","run",str(self.root),
             "--models",str(models),"--ortho",str(self.root/"rgb"),"--dem",str(self.root/"dem"),
             "--bounds","0","0","600","600","--calibration",str(self.root/"cal.json"),"--out",str(out)]):
            b.main()
        rows=json.loads(out.read_bytes())["rows"]
        self.assertEqual([r["xy_m"] for r in rows],[None,None])
        self.assertGreater(rows[0]["pairs"],0)

    def test_fusion_with_known_pose(self):
        from unittest.mock import patch
        self.samples()
        cal=self.calibration()
        cal["T_ic"][0][3]=1.
        sensors=b.prepare(self.seq,[0,1],cal)
        maps=b.load_maps(self.seq,[0,0,600,600])
        pose=dict(enu_m=[301.,300.,100.],r_world_camera=np.eye(3).tolist(),
                  inliers=80,info_6x6=np.eye(6).tolist(),median_px=.1)
        def visual(row,*args,**kw):
            return dict(frame=row["frame"],timestamp_us=row["timestamp_us"],
                        status="visual_fix",camera_pose=pose.copy(),candidates=[],
                        max_pnp_inliers=80,pairs_evaluated=0)
        class Stub:
            model_sha256={}
        with patch.object(b,"extract_reference_tiles",return_value=[object()]), patch.object(
                b.Adaptive,"visual_row",side_effect=visual):
            r=b.navigate(self.seq,[0,1],maps,sensors,Stub())
        np.testing.assert_allclose(r["rows"][0]["xy_m"],[300,300],atol=.001)
        self.assertIsNotNone(r["rows"][1]["xy_m"])
