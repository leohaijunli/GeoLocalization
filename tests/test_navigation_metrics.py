import unittest

from paper_draft.navigation_metrics import metrics


def sample(case, second, x=None, z=0., elapsed=.25):
    return dict(case=case, timestamp_us=second*1000000, step_m=10. if second else 0.,
                east_error_m=x, north_error_m=0. if x is not None else None,
                up_error_m=z if x is not None else None,
                horizontal_m=abs(x) if x is not None else None,
                spatial_m=(x*x+z*z)**.5 if x is not None else None, compute_s=elapsed)


class NavigationMetrics(unittest.TestCase):
    def test_thresholds_and_denominators(self):
        result = metrics([sample("A",0,3.,4.), sample("A",1,-10.), sample("A",2,25.), sample("A",3)])
        self.assertEqual([result[f"hits_3d_{k}m"] for k in (5,10,25)], [1,2,3])
        self.assertEqual(result["cep50_m"], 10.)
        self.assertAlmostEqual(result["cep95_m"], 23.5)
        self.assertEqual(result["availability"], .75)
        self.assertEqual(result["rate_3d_10m"], .5)
        self.assertEqual(result["wall_nav_hz"], 3.)
        self.assertEqual(result["latency_mean_ms"], 250.)
        self.assertAlmostEqual(result["rmse_3d_m"]**2, 250.)

    def test_no_bridging_of_gaps_and_no_pooled_time_for_partial_sample(self):
        seq = [sample("A",0,1.), sample("A",1), sample("A",2,1.),
               sample("B",0,2.), sample("B",1,6.,elapsed=None)]
        result = metrics(seq)
        self.assertEqual(result["sampled_distance_m"], 30.)
        self.assertEqual(result["longest_gnss_free_m"], 20.)
        self.assertEqual(result["longest_valid_run_m"], 10.)
        self.assertIsNone(result["wall_nav_hz"])
        self.assertIsNone(result["latency_p95_ms"])

    def test_no_fix_is_a_failure(self):
        result = metrics([sample("A",0), sample("A",1)])
        self.assertIsNone(result["rmse_3d_m"])
        self.assertIsNone(result["cep95_m"])
        self.assertEqual(result["wall_nav_hz"], 0.)
        self.assertEqual(result["rate_3d_25m"], 0.)

    def test_malformed_or_duplicate_rows(self):
        r = sample("A",0,3.,4.)
        with self.assertRaises(ValueError):
            metrics([r, r])
        with self.assertRaises(ValueError):
            metrics([dict(r, spatial_m=3.)])

    def test_hardware_and_replay_clocks_are_separate(self):
        seq = [sample("A",i,1.) for i in range(2)]
        self.assertIsNone(metrics(seq)["live_publish_hz"])
        for i,r in enumerate(seq):
            r.update(capture_wall_us=i*500000, publish_wall_us=i*500000+75000)
        measured = metrics(seq)
        self.assertEqual(measured["live_publish_hz"], 2.)
        self.assertEqual(measured["wall_nav_hz"], 4.)
        self.assertEqual(measured["capture_to_publish_p95_ms"], 75.)
        seq[1]["publish_wall_us"] = 400000
        with self.assertRaises(ValueError):
            metrics(seq)
