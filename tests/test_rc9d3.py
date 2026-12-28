import unittest
import cv2
import numpy as np
from experiments import rc9d3 as d


class SolverTest(unittest.TestCase):
    def test_restore(self):
        original=d.tr._solve_pnp_attempt
        with self.assertRaises(RuntimeError):
            with d.solver('lk_huber'):
                self.assertIsNot(original,d.tr._solve_pnp_attempt)
                self.assertIs(d.RANSAC,cv2.solvePnPRansac)
                raise RuntimeError()
        self.assertIs(original,d.tr._solve_pnp_attempt)
        self.assertIs(d.LM,cv2.solvePnPRefineLM)

    @unittest.skipUnless((d.OUT/'observations.json').exists(),'needs D3 LTC capture')
    def test_ltc_solver_scope(self):
        data=d.HOME/d.CASE
        cfg=d.load(data/'map.json')
        bounds=tuple(cfg['bounds_m'])
        cam=d.load(data/'camera.json')
        surface=d.tr.g.MapStore(data/'ortho.tif',data/'dsm.tif',expected_crs=d.tr.g.MAP_CRS,
            expected_bounds=bounds,expected_ortho_sha256=cfg['ortho']['sha256'],
            expected_dsm_sha256=cfg['dsm']['sha256']).load_surface()
        obs=d.load(d.OUT/'observations.json')
        with np.load(d.OUT/'correspondences.npz') as bank:
            r=next(o for o in obs if o['kind']=='lk' and o['xyz'] is not None)
            a=bank[r['key']]
        def pose(fn):
            fit=fn(a[:,:2],a[:,2:],surface,cam,bounds,*r['args'],**r['kw'])
            return fit.pose.easting_northing_height
        with d.solver('huber'):
            expected=pose(d.matcher._solve_pnp_attempt)
        with d.solver('lk_huber'):
            np.testing.assert_allclose(pose(d.tr._solve_pnp_attempt),expected,rtol=0,atol=1e-6)
            np.testing.assert_allclose(pose(d.matcher._solve_pnp_attempt),r['xyz'],rtol=0,atol=1e-5)
        self.assertGreater(np.linalg.norm(np.array(expected)-r['xyz']),1e-5)
