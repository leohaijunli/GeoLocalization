import unittest
from unittest.mock import patch
import numpy as np
from lab.ltc.ltc_shore_route import ShoreRoute, lm
from trailfix.core.types import Pose


class RouteTests(unittest.TestCase):
    def setUp(self):
        self.route = ShoreRoute(None, None, {}, None)
        self.row = dict(frame=1, timestamp_us=10, forest_fraction=0.)
        self.gray = np.zeros((100,100),np.uint8)

    def search(self):
        return self.route.search(self.row,self.gray,[],None,(0,0,100,100))

    def test_no_boundary(self):
        with patch.object(lm,"frame_candidates",side_effect=AssertionError):
            self.assertIsNone(self.search())
            self.gray[:] = np.random.default_rng(5).integers(0,255,self.gray.shape)
            self.assertIsNone(self.search())

    def test_verified_candidate_or_fallback(self):
        self.route.height = 0.
        pose = Pose(np.array([20.,20.,150.]),np.diag([1.,-1.,-1.]),30,.15,2.)
        choice = dict(pose=pose, geometry_ok=False, fusion_eligible=True,
                      landmark=dict(iou=.9),window=1,turns=2)
        with patch.object(self.route,"eligible",return_value=True), patch.object(
                lm,"frame_candidates",return_value=(None,[choice],{"pairs_considered":4})):
            result = self.search()
            self.assertEqual(result["boundary"]["reason"],"landmark")
            self.assertTrue(result["boundary"]["recovered"])
            self.assertEqual(result["camera_pose"]["enu_m"],[20.,20.,150.])
            self.assertFalse(result["candidates"])
            choice["landmark"]["iou"] = 0.
            self.assertIsNone(self.search())
            choice["fusion_eligible"] = False
            self.assertIsNone(self.search())
