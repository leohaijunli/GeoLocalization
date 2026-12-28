import unittest
import numpy as np
from experiments.rc9a51 import quality


class TestKeyframe(unittest.TestCase):
    def test_guard_and_decay(self):
        pts=np.arange(200).reshape(100,2)
        def at(i,e,k=2):
            return quality(i,30,k,100,dict(median_px=e),pts,3.5)
        self.assertAlmostEqual(at(0,1)['absolute'],5.5)
        self.assertIsNone(at(3,3.8)['reason'])
        self.assertEqual(at(15,3.8)['reason'],'absolute')
        self.assertIsNone(at(15,3.4)['reason'])
        self.assertEqual(at(85,3.4)['reason'],'relative')
        self.assertEqual(at(90,2)['reason'],'age')
        self.assertAlmostEqual(at(115,2)['relative'],2.7)

    def test_sparse(self):
        pts=np.arange(200).reshape(100,2)
        check=lambda xy,pose=dict(median_px=2):quality(30,30,3,100,pose,xy)['reason']
        self.assertEqual(check(pts,None),'lost')
        self.assertEqual(check(pts[:19]),'few')
        self.assertEqual(check(pts[:39]),'drop')
        self.assertEqual(check(pts*.1),'collapse')
        self.assertIsNone(check(pts[::2]))
