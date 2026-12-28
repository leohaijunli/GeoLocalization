import unittest
import numpy as np
from experiments.rc9d2 import recover_update
from trailfix.core.filter import Fix,RobustFilter


class Recovery(unittest.TestCase):
    def setUp(self):
        self.x=RobustFilter(Fix(0.,np.zeros(3),np.eye(3)),np.zeros(3))
        self.x.cov=np.eye(15)*.001
        self.x.t=3.

    def update(self,mode,shift,reason='geometry',axes=np.eye(3)[:2]):
        return recover_update(self.x,np.asarray(shift),np.eye(4),30,100.,axes,mode,reason)

    def test_weak_direction(self):
        before=self.x.clone()
        u=self.update('d2d',[1.,0.,8.])
        self.assertEqual(u['dimensions'],2)
        self.assertEqual(u['reason'],'accepted')
        self.assertEqual(self.x.p[2],0.)
        self.assertEqual(self.x.cov[2,2],before.cov[2,2])
        self.assertGreater(self.x.p[0],0.)
        self.assertGreater(np.linalg.eigvalsh(self.x.cov).min(),0.)
        self.assertEqual(self.x.last,0.)
        self.x=before
        self.update('d2c',[1.,0.,8.])
        self.assertGreater(self.x.p[2],0.)

    def test_modes(self):
        with self.assertRaises(ValueError):
            self.update('d2a',[0.,0.,0.],'median')
        with self.assertRaises(ValueError):
            self.update('d2b',[0.,0.,0.])
        with self.assertRaises(ValueError):
            self.update('d2d',[1.,0.,0.],axes=np.ones((2,3)))
        for key in ('geometry','median'):
            a=self.x.clone()
            self.update('d2a' if key=='geometry' else 'd2b',[1.,2.,3.],key)
            b=self.x.clone()
            self.x=a
            self.update('d2c',[1.,2.,3.],key)
            np.testing.assert_array_equal(self.x.p,b.p)
            np.testing.assert_array_equal(self.x.cov,b.cov)

    def test_rejected(self):
        old=self.x.clone()
        for val in [100.,np.nan]:
            self.assertEqual(self.update('d2d',[val,0.,0.])['reason'],'innovation')
            np.testing.assert_array_equal(self.x.cov,old.cov)
            np.testing.assert_array_equal(self.x.p,old.p)
