import unittest
from unittest.mock import patch
from experiments import rc9e as e
from experiments import rc9_long
from experiments.rc9a3 import sample


class FrozenLTC(unittest.TestCase):
    @unittest.skipUnless((e.src.ROOT/'runs/rc9d3/native/madgwick_ltc.dll').is_file(), 'requires original E1 DLL')
    def test_no_gain_changes(self):
        self.assertEqual(e.freeze(), e.src.fingerprint(e.src.ROOT/'configs/rc9e1.json'))
        with patch.object(e,'BETA',.033), self.assertRaises(ValueError):
            e.freeze()

    def test_grids(self):
        for case,n in [('water',31),('forest',65)]:
            clip=e.CASES[case]
            if not (e.src.HOME/clip.name/'inputs.json').exists():
                self.skipTest('LTC local data required')
            _,files,times,_=rc9_long.load_clip(clip.name)
            ids,t=sample(files,times,30)
            self.assertEqual(len(ids),30*n+1)
            self.assertEqual(list(ids[::30]),list(clip.frame_ids))
            self.assertEqual(list(t[::30]),list(times[::50]))
