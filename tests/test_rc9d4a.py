import unittest
import numpy as np
from experiments.rc9d4a import Startup,start_position,OUT,load
from experiments.rc9d3_capture import FILE
from experiments.rc9_multiscale import merge


class TestD4(unittest.TestCase):
    def test_default_no_reference(self):
        self.assertIsNone(Startup().start)
        self.assertEqual(Startup().fixes,[])

    @unittest.skipUnless((OUT/'correspondences.npz').exists(),'needs D3 capture')
    def test_merge_duplicates(self):
        with np.load(OUT/'correspondences.npz') as bank:
            a=bank['map_0']
        np.testing.assert_allclose(merge([a,a,a]),merge([a]))

    @unittest.skipUnless((OUT/'lk_huber'/FILE).exists(),'needs D3 trajectory')
    def test_only_first_position(self):
        row=load(OUT/'lk_huber'/FILE)['rows'][0]
        np.testing.assert_allclose(start_position(row['timestamp_us']),
            np.array(row['body'])-row['error_enu'],atol=1e-6,rtol=0)
