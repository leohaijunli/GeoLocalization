import json
from types import SimpleNamespace
import unittest

import numpy as np

from experiments.geofusion import ROOT, replay
from trailfix.core.filter import IMU
from trailfix.core.multi_hypothesis import _gaussian_pose_loglik
from trailfix.core.online_refit import RefitOnlineConfig, VelocityRefitOnlineLocalizer


class ReplayTests(unittest.TestCase):
    def test_regularized_likelihood(self):
        p = np.diag([1, 2, 3, .1, .2, .3])
        state = SimpleNamespace(p=np.zeros(3), r=np.eye(3), pose_cov_6x6=p)
        fix = SimpleNamespace(p=np.ones(3), r=np.eye(3))
        floor = np.diag([.0001]*3 + [np.deg2rad(30)**-2]*3)
        for info in (np.eye(6), np.diag([1, 1, 1, 0, 0, 0])):
            ok, nis, score = _gaussian_pose_loglik(state, fix, None, info)
            s = p + np.linalg.inv(info + floor)
            r = np.r_[fix.p, np.zeros(3)]
            self.assertTrue(ok)
            self.assertAlmostEqual(nis, r @ np.linalg.solve(s, r))
            self.assertAlmostEqual(score, -.5*(np.linalg.slogdet(s)[1] + nis))

    def simulate(self, delay, horizon=40, missing=False, weak=False, **options):
        cfg = json.loads((ROOT / "configs/geofusion.json").read_bytes())["fusion"]
        cfg["max_horizon_s"] = horizon
        loc = VelocityRefitOnlineLocalizer(RefitOnlineConfig(**cfg))
        frames = [dict(frame=i, timestamp_us=i*1000000) for i in range(5)]
        imu = IMU(np.arange(6.), np.zeros((6, 6)))
        def match(row, prior):
            pose = dict(enu_m=[0, 0, 100], r_world_camera=np.eye(3).tolist(),
                        inliers=40, hull_fraction=.4, median_px=2, info_6x6=np.eye(6).tolist())
            if weak and row["frame"] == 1:
                pose["acceptance_mode"] = "relaxed_prior"
            return dict(camera_pose=None if missing else pose)
        return replay(frames, match, loc, imu, np.eye(15)*1e-6, np.eye(4), np.zeros(3), delay, **options)

    def test_feedback(self):
        jobs,_ = self.simulate(0, weak=True, adaptive_feedback=True)
        self.assertEqual(jobs[2]["prior_source"], "eskf_wide")
        jobs,_ = self.simulate(0, visual_prior=False)
        self.assertFalse(any(j["prior"] for j in jobs))

    def test_closed_loop(self):
        jobs, outputs = self.simulate(0)
        self.assertEqual([j["prior"] for j in jobs], [False, True, True, True, True])
        self.assertTrue(all(p is not None for p in outputs))

    def test_fifo(self):
        jobs, outputs = self.simulate(1.5)
        self.assertEqual(outputs[:2], [None, None])
        self.assertTrue(jobs[2]["prior"])
        self.assertEqual(jobs[1]["arrival"], 3)
        self.assertEqual(jobs[2]["result"], "pending")

    def test_expiry(self):
        jobs, outputs = self.simulate(2, 1)
        self.assertEqual(jobs[0]["result"], "expired")
        self.assertEqual(outputs, [None]*5)

    def test_no_fix(self):
        jobs, outputs = self.simulate(0, missing=True)
        self.assertEqual(outputs, [None]*5)
        self.assertTrue(all(j["result"] == "no_fix" for j in jobs))
