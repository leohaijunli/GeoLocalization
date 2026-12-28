"""Numerical checks and validation of RC9-A4 real-image trial artifacts."""
import unittest
import numpy as np
from trailfix.core.filter import Fix, RobustFilter
from experiments.rc9a4 import partial
from experiments.rc9a4_compare import read


class TestA4(unittest.TestCase):
    def test_projection(self):
        state=RobustFilter(Fix(0.,np.zeros(3),np.eye(3)),np.zeros(3))
        state.t=2.
        axes=np.eye(3)[:2]
        before=state.cov.copy()
        self.assertTrue(partial(state,np.array([2.,1.,8.]),axes,np.array([.8,.9]),250.,np.eye(4)))
        self.assertTrue(0<state.p[0]<2)
        self.assertEqual(state.p[2],0.)
        self.assertEqual(state.last,0.)
        self.assertEqual(state.cov[2,2],before[2,2])
        self.assertGreater(np.linalg.eigvalsh(state.cov).min(),0.)

    def test_reject(self):
        state=RobustFilter(Fix(0.,np.zeros(3),np.eye(3)),np.zeros(3))
        original=state.clone()
        self.assertFalse(partial(state,np.array([100.,0.,0.]),np.eye(3)[:2],
                                 np.ones(2),200.,np.eye(4)))
        np.testing.assert_array_equal(original.cov,state.cov)
        np.testing.assert_array_equal(original.p,state.p)

    def test_water(self):
        try:
            ref,shadow,fused=[read(k)['rows'] for k in ('a3','shadow4','fused4')]
        except FileNotFoundError:
            self.skipTest('Run water replays first')
        self.assertEqual(len(ref),931)
        for a,b,c in zip(ref,shadow,fused,strict=True):
            self.assertEqual(a['timestamp_us'],b['timestamp_us'])
            self.assertEqual(a['timestamp_us'],c['timestamp_us'])
            self.assertEqual(a['status'],b['status'])
            np.testing.assert_allclose(a['body'],b['body'],atol=1e-6,rtol=0)
            for r in (b,c):
                if 'constrained' in r:
                    self.assertNotIn('camera',r)
                    self.assertGreaterEqual(r['support'],20)
                    self.assertLessEqual(r['residual_px'],4.)
                    self.assertGreaterEqual(r['rank'],2)
            self.assertNotIn('partial',b)
            if c.get('partial'):
                self.assertIn('constrained',c)
                self.assertNotIn('map_result',c)
