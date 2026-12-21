"""Unit tests for Stage 2 upgrades: prior projection, KLT/VO bridge, PnP info update."""

from importlib.util import find_spec
import math
import unittest

HAS_NUMPY = find_spec("numpy") is not None
HAS_CV2 = find_spec("cv2") is not None
HAS_AFFINE = find_spec("affine") is not None

if HAS_NUMPY:
    import numpy as np
    from trailfix.core.types import PriorHint
    from trailfix.core.filter import (
        Filter, Fix, RobustFilter, transform_camera_info_to_body,
    )
if HAS_NUMPY and HAS_CV2:
    import cv2
    from trailfix.core.matcher import (
        pnp_information_matrix, prior_search_plan, select_prior_rotation,
        select_prior_tiles, tile_bounds,
    )
    from trailfix.core.vo_bridge import KltVoBridge


class Stage2UpgradesTests(unittest.TestCase):
    @unittest.skipUnless(HAS_NUMPY and HAS_CV2, "requires numpy and cv2")
    def test_select_prior_rotation_all_headings(self):
        # Nadir camera with optical axis [0, 0, -1]:
        # North-up (0), heading West (1 CCW), South (2), heading East (3 CCW).
        r_north = np.array([[1., 0., 0.], [0., -1., 0.], [0., 0., -1.]])
        r_west = np.array([[0., 1., 0.], [1., 0., 0.], [0., 0., -1.]])
        r_south = np.array([[-1., 0., 0.], [0., 1., 0.], [0., 0., -1.]])
        r_east = np.array([[0., -1., 0.], [-1., 0., 0.], [0., 0., -1.]])
        self.assertEqual(select_prior_rotation(r_north), 0)
        self.assertEqual(select_prior_rotation(r_west), 1)
        self.assertEqual(select_prior_rotation(r_south), 2)
        self.assertEqual(select_prior_rotation(r_east), 3)

    @unittest.skipUnless(HAS_NUMPY and HAS_CV2 and HAS_AFFINE, "requires numpy, cv2, affine")
    def test_prior_search_plan_narrows_to_single_heading(self):
        from affine import Affine
        affine = Affine(1., 0., 0., 0., -1., 1000.)
        boxes = tile_bounds((1000, 1000), affine, 500., 250.)
        cam = {"width": 640, "height": 480, "K": [[500., 0., 320.], [0., 500., 240.], [0., 0., 1.]],
               "dist": [0., 0., 0., 0., 0.]}
        r_wc = np.array([[1., 0., 0.], [0., -1., 0.], [0., 0., -1.]])
        tight = PriorHint([200., 800., 150.], r_wc, sigma_m=15., heading_sigma_deg=10.)
        rots, idx, fp = prior_search_plan(tight, boxes, cam, None, max_tiles=2)
        self.assertEqual(rots, (0,))
        self.assertIsNotNone(fp)
        self.assertLessEqual(len(idx), 2)
        wide = PriorHint([200., 800., 150.], r_wc, sigma_m=15., heading_sigma_deg=90.)
        rots_w, _, _ = prior_search_plan(wide, boxes, cam, None)
        self.assertEqual(len(rots_w), 4)
        self.assertEqual(rots_w[0], 0)
        self.assertEqual(select_prior_tiles(boxes, (5000., 5000., 5100., 5100.)),
                         [select_prior_tiles(boxes, (5000., 5000., 5100., 5100.))[0]])

    @unittest.skipUnless(HAS_NUMPY and HAS_CV2, "requires numpy and cv2")
    def test_klt_vo_bridge_and_velocity_update(self):
        rng = np.random.default_rng(7)
        base = rng.integers(0, 255, (360, 480), dtype=np.uint8)
        base = cv2.GaussianBlur(base, (5, 5), 1.2)
        cam = {"width": 320, "height": 240, "K": [[250., 0., 160.], [0., 250., 120.], [0., 0., 1.]],
               "dist": [0., 0., 0., 0., 0.]}
        # Shift image west by 10 px -> camera moved east (+x) at 100 m AGL: dx = 10 * 100 / 250 = 4 m.
        f0 = base[60:300, 80:400]
        f1 = base[60:300, 90:410]
        r_wc = np.array([[1., 0., 0.], [0., -1., 0.], [0., 0., -1.]])
        vo = KltVoBridge(cam)
        m0 = vo.track(0.0, f0, r_world_camera=r_wc, agl_m=100.)
        self.assertFalse(m0.valid)
        m1 = vo.track(0.5, f1, r_world_camera=r_wc, agl_m=100.)
        self.assertTrue(m1.valid, m1.reason)
        self.assertAlmostEqual(float(m1.delta_p_world[0]), 4.0, delta=0.8)
        self.assertAlmostEqual(float(m1.delta_p_world[1]), 0.0, delta=0.8)
        flt = Filter(Fix(0., np.zeros(3), np.eye(3)), np.array([2., 0., 0.]))
        ok, _, _ = flt.correct_velocity(m1.velocity_world, m1.cov_v_3x3, 0.5)
        self.assertTrue(ok)
        self.assertEqual(flt.last, 0.)       # Global visual fix time stays honest.
        self.assertEqual(flt.last_vo, 0.5)   # VO timestamp advances.
        self.assertGreater(float(flt.v[0]), 4.0)

    @unittest.skipUnless(HAS_NUMPY, "requires numpy")
    def test_information_update_matches_kalman_and_handles_rank_deficient(self):
        r_pose = np.diag([4., 9., 16., 0.01, 0.02, 0.03])
        fix = Fix(1., np.array([2., -1., 0.5]), np.eye(3))
        f_cov = RobustFilter(Fix(0., np.zeros(3), np.eye(3)), np.zeros(3))
        f_inf = f_cov.clone()
        ok1, nis1, w1 = f_cov.robust_correct(fix, r_pose)
        ok2, nis2, w2, dof = f_inf.correct_information(fix, np.linalg.inv(r_pose))
        self.assertEqual((ok1, ok2), (True, True))
        self.assertAlmostEqual(nis1, nis2, places=9)
        self.assertAlmostEqual(w1, w2, places=9)
        self.assertGreater(dof, 0.)
        np.testing.assert_allclose(f_cov.p, f_inf.p, atol=1e-9)
        np.testing.assert_allclose(f_cov.cov, f_inf.cov, atol=1e-9)

        # Rank-1 shoreline information: updates only X, preserves Y prior variance.
        f_sh = RobustFilter(Fix(0., np.zeros(3), np.eye(3)), np.zeros(3))
        y_var_before = float(f_sh.cov[1, 1])
        info_x = np.zeros((6, 6))
        info_x[0, 0] = 1.0  # sigma_x = 1 m, Y/Z/angles completely unobserved.
        ok, _, _, dof_sh = f_sh.correct_information(Fix(1., np.array([3., 999., 0.]), np.eye(3)),
                                                    info_x, min_dof=0.5)
        self.assertTrue(ok)
        self.assertLess(dof_sh, 1.1)
        self.assertAlmostEqual(float(f_sh.p[1]), 0.0, places=9)
        self.assertAlmostEqual(float(f_sh.cov[1, 1]), y_var_before, places=9)
        self.assertGreater(float(f_sh.p[0]), 2.0)

        # Lever-arm transform stays symmetric PSD.
        t_bc = np.eye(4); t_bc[:3, 3] = [0.2, -0.1, 0.3]
        ib = transform_camera_info_to_body(np.eye(6), np.eye(3), t_bc)
        self.assertGreaterEqual(float(np.min(np.linalg.eigvalsh(ib))), -1e-12)


if __name__ == "__main__":
    unittest.main()
