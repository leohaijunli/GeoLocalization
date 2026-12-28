import unittest
from dataclasses import replace
from unittest.mock import patch
from types import SimpleNamespace
from lab.ltc import ltc_forest_vision as fv
import numpy as np
from affine import Affine
from lab.ltc.ltc_forest_vision import AdaptiveAcceptance
from lab.ltc.ltc_shore_update import ShoreUpdate, normal_update
from trailfix.core.types import Pose, PriorHint


class Flat:
    def heights(self,xy):
        return np.zeros(len(xy)),np.ones(len(xy),bool)


class ShoreTests(unittest.TestCase):
    def setUp(self):
        self.camera = dict(K=[[100.,0.,200.],[0.,100.,200.],[0.,0.,1.]],dist=[0.]*5)
        self.gray = np.full((400,400),120,np.uint8)
        self.gray[:,200:] = np.random.default_rng(2).integers(0,255,(400,200),dtype=np.uint8)
        self.shore = ShoreUpdate(self.gray,Affine(1,0,0,0,-1,400),self.camera,Flat())
        self.pose = Pose(np.array([206.,200.,100.]),np.diag([1.,-1.,-1.]),28,.15,6.,
                         info_6x6=np.diag([.01,1.,1.,100.,100.,100.]),
                         geometry_ok=False,acceptance_mode="relaxed_prior",pos_sigma_range_m=(1.,10.))
        self.prior = PriorHint(np.array([200.,200.,100.]),self.pose.r_world_camera,
                               cov_3x3=np.eye(3)*100)
        self.cfg = AdaptiveAcceptance(enabled=True,auto_geometry=True,prior_chi2=9.21)
        xy = np.random.default_rng(1).uniform([230,50],[350,350],(35,2))
        self.support = (np.c_[xy,np.zeros(len(xy))], np.c_[xy[:,0],400-xy[:,1]])

    def run_update(self):
        return self.shore.refine(self.gray,self.pose,self.support,self.prior,self.cfg,(0,0,400,400))

    def test_normal_only(self):
        p = normal_update(self.pose,np.array([1.,0.]),6.,100.)
        np.testing.assert_allclose(p.easting_northing_height,[203,200,100])
        np.testing.assert_allclose(p.info_6x6-self.pose.info_6x6,np.diag([.01,0,0,0,0,0]))
        self.assertIsNone(normal_update(self.pose,np.array([0.,1.]),6.,100.))

    def test_flat_shore(self):
        proposal,log = self.run_update()
        self.assertEqual(log["reason"],"accepted",log)
        self.assertLess(log["after_m"],log["before_m"])
        self.assertLess(proposal.easting_northing_height[0],206.)
        self.assertEqual(log["base"]["enu_m"],[206.,200.,100.])
        self.assertEqual(self.pose.easting_northing_height[0],206.)

    def test_conflicting_points(self):
        self.support[1][:,0] -= 6.
        p,log = self.run_update()
        self.assertIsNone(p)
        self.assertEqual(log["reason"],"point_validation")

    def test_no_edge(self):
        self.gray = np.zeros_like(self.gray)
        self.assertEqual(self.run_update()[1]["reason"],"no_edge")
        self.assertIsNone(self.shore.features)

    def test_wrong_prior(self):
        self.prior.position_m[0] += 300
        self.assertEqual(self.run_update()[1]["reason"],"prior")

    def simulate(self, poses, boundary, soft=False):
        records = []
        if soft:
            a = SimpleNamespace(support=self.support, count=28, total=40, physical_ok=True,
                                median_px=6., hull_fraction=.15, grid_cells=4, centre_in=False)
            records = [dict(pose=poses[0], attempt=a, tile=0)]
        response = ([] if soft else poses, 40, 28, 1, records)
        with patch.object(fv, "_run_search", return_value=response):
            return fv.visual_row(dict(frame=1,timestamp_us=0,forest_fraction=0.),
                                 self.gray,[],object(),Flat(),self.camera,(0,0,400,400),
                                 prior=self.prior,adaptive=replace(self.cfg,require_centre_in=False),
                                 boundary=boundary)

    def test_protected_outputs(self):
        strict = replace(self.pose,geometry_ok=True,acceptance_mode="strict")
        for group in ([],[strict],[strict,replace(strict,easting_northing_height=np.array([300.,200.,100.]))]):
            a = self.simulate(group,None)
            b = self.simulate(group,self.shore)
            self.assertEqual(b["boundary"]["reason"],"protected")
            self.assertEqual(a["candidates"],b["candidates"])
            self.assertEqual(a["camera_pose"],b["camera_pose"])

    def test_replay_input_and_rejection(self):
        self.pose.observability_rank = 3
        old = self.simulate([self.pose],None,True)
        new = self.simulate([self.pose],self.shore,True)
        self.assertEqual(new["boundary"]["reason"],"accepted")
        self.assertEqual(new["camera_pose"],new["candidates"][0])
        self.assertNotEqual(old["candidates"],new["candidates"])
        self.support[1][:,0] -= 6.
        rejected = self.simulate([self.pose],self.shore,True)
        self.assertEqual(rejected["boundary"]["reason"],"point_validation")
        self.assertEqual(old["candidates"],rejected["candidates"])
        self.assertEqual(old["camera_pose"],rejected["camera_pose"])
