import unittest
import numpy as np
from experiments.rc9d1 import START, weight_at
from experiments.rc9c import correct_position
from trailfix.core.filter import RobustFilter, Fix


class StartupTests(unittest.TestCase):
    def test_schedule(self):
        for name, start in START.items():
            self.assertEqual(weight_at(name, start, 4.), 0.)
            self.assertGreater(weight_at(name, start+.02, 4.), 0.)
            self.assertEqual(weight_at(name, 4.02, 4.), 1.)
        self.assertAlmostEqual(weight_at('d1d', 2.05, 4.), .5)
        self.assertEqual(weight_at('d1c', 2.05, 4.), 1.)

    def test_ramp_tempers_information_without_changing_gate(self):
        state = RobustFilter(Fix(0., np.zeros(3), np.eye(3)), np.zeros(3))
        state.cov = np.eye(15)
        for w in (.01,.5,1.):
            x = state.clone()
            u = correct_position(x,np.ones(3),np.eye(4),30,weight=w)
            self.assertAlmostEqual(u['nis'],.2+1/37)
            self.assertAlmostEqual(x.p[0],w/(w+810))
            self.assertGreater(np.linalg.eigvalsh(x.cov).min(),0.)
            self.assertEqual(correct_position(state.clone(),np.array([12.,0.,0.]),
                                              np.eye(4),30,weight=w)['reason'],'innovation')
        with self.assertRaises(ValueError):
            correct_position(state,np.zeros(3),np.eye(4),30,weight=0.)
