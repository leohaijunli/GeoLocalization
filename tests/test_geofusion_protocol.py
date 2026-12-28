import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np

from experiments.protocol import ROOT, freeze, groups, paired_ci, compare
from experiments.summary import summarize
from lab.ltc import ltc_forest_vision as fv


class ProtocolTests(unittest.TestCase):
    def test_transitive_groups(self):
        def clip(n, day, x, digest):
            return dict(name=n, day=day, bounds=(x,0,x+2,2), hashes={digest})
        g = groups([clip("a",1,0,1), clip("b",1,10,2), clip("c",2,11,3),
                    clip("d",3,20,3), clip("e",4,30,4)])
        self.assertEqual(len(set(g.values())), 2)
        self.assertEqual(g["a"], g["d"])
        from experiments.protocol import linked
        self.assertFalse(linked(clip("a",1,0,1), clip("b",1,10,2), True))
        self.assertTrue(linked(clip("a",1,0,1), clip("b",2,1,2), True))

    def test_equal_group_weights(self):
        self.assertAlmostEqual(paired_ci([("a",1),("a",1),("b",-1)])["delta_success10_pp"], 0)
        self.assertIsNone(paired_ci([("a",.1)])["ci95_pp"])

    def test_freeze_and_paired_report(self):
        from lab.ltc.io_utils import fingerprint
        with TemporaryDirectory() as directory:
            root = Path(directory)
            dev = json.loads((ROOT/"configs/development.json").read_bytes())
            for split, names in (("development",dev), ("calibration",["cal"]), ("test",["held"])):
                (root/(split+".json")).write_text(json.dumps(names))
            for i, name in enumerate(dev+["cal","held"]):
                (root/name).mkdir()
                doc = dict(campaign=f"2024-01-{i+1:02d}", map_bounds=[i,0,i+1,1],
                           camera={"frames":[{"sha256":name}]})
                (root/name/"inputs.json").write_text(json.dumps(doc))
            plan = root/"plan.json"
            freeze(root, root, plan)
            for name, score in (("left",1.),("right",0.)):
                (root/name).mkdir()
                row = dict(case="held",inputs={"inputs.json":fingerprint(root/"held/inputs.json")},
                           protocol_hash=fingerprint(plan), jobs=[{}], config={}, models={}, code={},
                           provider="cpu", runtime="test", reference_hash="r",delay_s=0,success10=score)
                (root/name/"held.json").write_text(json.dumps(row))
            self.assertEqual(compare(plan, root/"left",root/"right")["delta_success10_pp"],100)
            doc["camera"]["frames"][0]["sha256"]="cal"
            (root/"held/inputs.json").write_text(json.dumps(doc))
            with self.assertRaises(ValueError):
                freeze(root, root, root/"invalid.json")

    def test_paired_merge(self):
        detector = SimpleNamespace(features=lambda *a: 1, pairs=lambda *a: (np.zeros((90,2)),)*2)
        def pose(n):
            return fv.Pose(np.array([0.,0.,10.]), np.eye(3), n, .5, 1.,
                           geometry_ok=True, acceptance_mode="strict",
                           info_6x6=np.eye(6)/400, pos_sigma_range_m=(20.,20.))
        attempt = SimpleNamespace(total=100,count=80)
        audit = []
        with patch.object(fv,"solve_pose_relaxed",return_value=(pose(80),attempt)), \
             patch.object(fv,"solve_pose_joint",return_value=(pose(90),attempt)), \
             patch.object(fv,"_strict_attempt",return_value=True):
            fv._run_search(None,[1,2],detector,None,{},None,20,(0,),None,False,2,
                           adaptive=fv.AdaptiveAcceptance(enabled=True,merge_limit_m=10),
                           merge_tile_correspondences=True,merge_audit=audit)
        self.assertEqual(audit[0]["before"]["inliers"],80)
        self.assertEqual(audit[0]["after"]["inliers"],90)
        self.assertEqual(audit[0]["high_sigma_m"],[20.,20.])

    def test_failure_denominators(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            folder = root/"full"/"dsm-1.5"
            folder.mkdir(parents=True)
            job = dict(capture=0,arrival=1,measured_s=1,visual_error_m=None,
                       visual={"merge_audit":[dict(called=True,before_m=3,after_m=26)]})
            row = dict(case="test",config=dict(variant="full",vision=dict(dsm_sigma_m=1.5)),
                       provider="cpu",delay_s=None,jobs=[job],calibration=None,metrics=None,
                       success10=0,availability=0,counts={})
            (folder/"test.json").write_text(json.dumps(row))
            item = next(summarize(root))
            self.assertIsNone(item["raw_fa_rate"])
            self.assertEqual((item["lost10"],item["new_fa25"]),(1,1))
