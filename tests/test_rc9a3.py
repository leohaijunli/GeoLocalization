"""RC9-A3 audit on actual LTC camera timestamps and completed trial logs."""
import unittest
import json
import numpy as np
from experiments.rc9a3 import OUT, CASE, sample, prepare, trigger


class TestA3(unittest.TestCase):
    def test_real_grid(self):
        try:
            files,ts=prepare(CASE,50)
        except FileNotFoundError as e:
            self.skipTest(str(e))
        keys=list(files)
        for hz in (10,25,30,50):
            ids,clock=sample(files,ts,hz)
            self.assertEqual(len(ids),31*hz+1)
            self.assertEqual(ids[::hz],keys[::50])
            np.testing.assert_array_equal(clock,ts[np.asarray(ids)-keys[0]])
            self.assertTrue((np.diff(clock)>0).all())
            if hz==30:
                self.assertEqual(set(np.diff(ids)),{1,2})
                print('30 Hz source steps',np.unique(np.diff(ids),return_counts=True))

    def test_policy(self):
        healthy=dict(median_px=1)
        self.assertIsNone(trigger(60,30,30,healthy,65,'adaptive'))
        self.assertEqual(trigger(60,30,30,None,0,'adaptive'),'lost')
        self.assertEqual(trigger(60,30,30,healthy,35,'adaptive'),'weak')
        self.assertEqual(trigger(120,30,30,healthy,65,'adaptive'),'age')
        self.assertEqual(trigger(60,30,30,healthy,65,'fixed'),'fixed')

    def test_results(self):
        path=OUT/'water_31s_30hz_adaptive.json'
        if not path.exists():
            self.skipTest('Run experiments.rc9a3 first')
        record=json.loads(path.read_text())
        rows=record['rows']
        s=record['summary']
        self.assertEqual(len(rows),931)
        self.assertTrue(all('tracking_ms' in r for r in rows[1:]))
        self.assertEqual([r['frame'] for r in rows[::30]],list(range(75100,76651,50)))
        self.assertTrue(all(i%30==0 for i,r in enumerate(rows) if r.get('trigger')))
        self.assertEqual(s['searches'],sum(bool(r.get('trigger')) for r in rows))
        self.assertEqual(s['track']['count'],sum('camera' in r for r in rows))
        self.assertAlmostEqual(s['nav']['rmse'],np.mean([np.dot(r['error_enu'],r['error_enu']) for r in rows])**.5)
        self.assertTrue(all(r['n']>=20 for r in rows if 'camera' in r))
        self.assertIn('initial_dv', rows[3])
