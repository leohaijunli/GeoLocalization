import unittest
import numpy as np
from lab.ltc.ltc_forest_vision import protect_anchor
from trailfix.core.types import Pose


def pose(count, px, hull, joint=False, offset=0):
    p = Pose(np.array([float(offset),0.,100.]),np.eye(3),count,hull,px)
    p.joint = joint
    return p


class AnchorTests(unittest.TestCase):
    def test_stronger_count_alone_is_insufficient(self):
        tile = pose(70,1.5,.4)
        for joint in [pose(92,1.6,.5,True),pose(92,1.2,.35,True)]:
            candidates,mode = protect_anchor([tile,joint],60,"residual")
            self.assertEqual(mode,"single")
            self.assertIs(candidates[0],tile)
            self.assertEqual(len(candidates),1)

    def test_improved_joint(self):
        poses = [pose(70,1.5,.4),pose(92,1.2,.5,True)]
        self.assertIs(protect_anchor(poses,60,"residual")[0],poses)

    def test_no_override(self):
        for group in [[],[pose(39,1.5,.4)],[pose(88,1.5,.4,True)],
                      [pose(70,1.5,.4),pose(72,1.3,.4,True,100)]]:
            self.assertIs(protect_anchor(group,60,"residual")[0],group)
        soft = pose(90,1.5,.4)
        soft.acceptance_mode = "relaxed_prior"
        self.assertEqual(protect_anchor([soft],60,"single")[1],"no_strict_tile")
