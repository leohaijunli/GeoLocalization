import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import cv2
import numpy as np
from experiments.rc9d5c import Attitude,refine,SIGMA_DEG,HOME,CASE,OUT,load
from experiments.rc9d4c_sensitivity import inputs
from trailfix.core.filter import log_so3,exp


class TestD5C(unittest.TestCase):
    def test_strong_tilt(self):
        self.assertEqual(SIGMA_DEG[0],SIGMA_DEG[1])
        self.assertAlmostEqual((SIGMA_DEG[2]/SIGMA_DEG[0])**2,100)

    def test_quaternion_only(self):
        import csv
        path=HOME/'long_assets'/f'ins-slice-{CASE}.csv'
        if not path.exists():
            self.skipTest('LTC assets missing')
        with path.open() as src,TemporaryDirectory() as tmp:
            minimal=Path(tmp)/'orientation.csv'
            with minimal.open('w',newline='') as dst:
                w=csv.DictWriter(dst,fieldnames=['timestamp','quat.x','quat.y','quat.z','quat.w'],extrasaction='ignore')
                w.writeheader()
                w.writerows(csv.DictReader(src))
            ext=load(HOME/CASE/'extrinsics.json')
            a,b=Attitude(path,ext),Attitude(minimal,ext)
            for row in load(HOME/CASE/'inputs.json')['camera']['frames']:
                np.testing.assert_allclose(a.body(row['timestamp_us']),b.body(row['timestamp_us']),atol=1e-10)

    @unittest.skipUnless((OUT/'correspondences.npz').exists(),'needs D3 capture')
    def test_real_frame(self):
        q,a,surface,cam,_,_,ts=inputs()
        ins=Attitude(HOME/'long_assets'/f'ins-slice-{CASE}.csv',load(HOME/CASE/'extrinsics.json'))
        body=ins.body(ts[0])
        z,good=surface.heights(a[:,2:])
        x=np.column_stack((a[good,2:],z))-np.array(q['enu_m'])
        u=a[good,:2].copy()
        k,d=np.array(cam['K']),np.array(cam['dist'])
        r=cv2.Rodrigues(np.array(q['r_world_camera']).T)[0]
        t=np.zeros((3,1))
        mask=np.linalg.norm(cv2.projectPoints(x,r,t,k,d)[0].reshape(-1,2)-u,axis=1)<=8
        for lk in (False,True):
            rv,tv,ok=refine(x[mask],u[mask],k,d,r.copy(),t.copy(),body,ins.bc,lk)
            self.assertTrue(ok)
            rot=cv2.Rodrigues(rv)[0].T
            diff=log_so3(body.T@rot@ins.bc.T)
            self.assertLess(np.linalg.norm(diff[:2]),np.deg2rad(.5))
            self.assertGreater(np.linalg.norm(diff),1e-7)
            self.assertTrue(np.isfinite(tv).all())
