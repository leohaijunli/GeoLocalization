import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
import numpy as np

from experiments.geofusion import camera_prior
from lab.ltc import ltc_forest_vision as fv
from trailfix.core.merge_gain import dominates, novel_pairs


class GainTests(unittest.TestCase):
    def test_shared_and_conflicting_bins(self):
        uv = [[0,0],[2,2],[2,2],[4,4],[4,4]]
        xy = [[5,5],[0,0],[10,10],[4,4],[6,6]]
        np.testing.assert_allclose(novel_pairs([[0,0]], [(uv,xy)]), [[4,4,5,5]])
        self.assertEqual(len(novel_pairs(uv, [(uv,xy)])),0)

    def test_directional_tradeoff(self):
        def pose(a,b):
            return NS(info_6x6=np.diag([1/a,1/b,1,1,1,1]))
        self.assertTrue(dominates(pose(10,2),pose(5,2)))
        self.assertFalse(dominates(pose(10,2),pose(5,3)))
        self.assertFalse(dominates(pose(10,2),pose(10,2)))

    def test_lever_arm(self):
        state = NS(r=np.eye(3),p=np.zeros(3),pose_cov_6x6=np.eye(6))
        ext = np.eye(4)
        ext[0,3] = 2
        prior = camera_prior(state, ext, np.zeros(3), True)
        np.testing.assert_allclose(prior.cov_3x3,np.diag([1,5,5]))
        self.assertEqual(prior.source,"eskf_wide")

    def test_auto_joint(self):
        detector = NS(features=lambda *a: 1, pairs=lambda *a: (np.zeros((90,2)),)*2)
        def pose(n,scale):
            return fv.Pose(np.array([0.,0.,10.]),np.eye(3),n,.5,1.,info_6x6=np.eye(6)*scale,
                           pixel_sigma=2.,pos_sigma_range_m=(1.,1.))
        attempt=NS(total=100,count=80)
        for improvement,scale,count in [(0.,2,2),(.2,.5,2),(.2,2,3)]:
            with patch.object(fv,"solve_pose_relaxed",return_value=(pose(80,1),attempt)), \
                 patch.object(fv,"solve_pose_joint",return_value=(pose(90,scale),attempt)) as joint, \
                 patch.object(fv,"predict_gain",return_value=dict(gain=improvement)), \
                 patch.object(fv,"_strict_attempt",return_value=True):
                poses,*_=fv._run_search(None,[1,2],detector,None,{},None,20,(0,),None,False,2,
                            adaptive=fv.AdaptiveAcceptance(enabled=True,auto_geometry=True),
                            merge_tile_correspondences=True)
                self.assertEqual(joint.call_count,int(improvement>0))
                self.assertEqual(len(poses),count)
