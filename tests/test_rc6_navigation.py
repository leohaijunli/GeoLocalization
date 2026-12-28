import json
import unittest
from experiments import rc6_navigation as nav


class NavigationTests(unittest.TestCase):
    def test_only_shoreline_paths_disabled(self):
        baseline = json.loads((nav.g.ROOT / "configs/geofusion.json").read_bytes())
        rc5 = baseline.pop("variants")["subspace"]
        for k, v in rc5.items():
            baseline[k].update(v)
        self.assertTrue(baseline["structure"]["route"])
        self.assertTrue(baseline["structure"]["shoreline"])
        baseline.update(threads=1, scale=1., variant="rc6_no_shore")
        baseline["structure"].update(route=False, shoreline=False, revision="1.1-rc6")
        self.assertEqual(nav.config(), baseline)

    def test_candidate_limits(self):
        from experiments.check_rc6 import compare
        spec = nav.baseline()
        self.assertEqual(len(spec["cases"]), 3)
        for case, ref in spec["cases"].items():
            result = {k: spec[k] for k in ("delay_s", "provider", "models")}
            result.update(case=case, inputs=ref["inputs"], reference_hash=ref["reference_hash"],
                          jobs=[dict(visual=dict(frame=f, timestamp_us=t)) for f,t,_ in ref["frames"]],
                          errors_m=[row[2] for row in ref["frames"]])
            self.assertEqual(compare(case, result, spec), case != "water_long_31s")
            result["errors_m"] = [v * .99 for v in result["errors_m"]]
            self.assertTrue(compare(case, result, spec))
            result["errors_m"][0] = ref["metrics"]["max_m"] + .00001
            self.assertFalse(compare(case, result, spec))
            result["errors_m"][0] = None
            with self.assertRaises(ValueError):
                compare(case, result, spec)
            result["jobs"].reverse()
            with self.assertRaisesRegex(ValueError, "sequence"):
                compare(case, result, spec)
