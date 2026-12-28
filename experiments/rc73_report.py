"""Verify all RC7.3 results against frozen inputs and compare search workload."""
from experiments.rc73 import ROOT, CASES, compare, baseline
import json
import math


def report():
    for mode in ('rc72_warm','rc73_init','rc73_radius','rc73_both','rc73_fast'):
        errors = []
        pairs = 0
        passed = True
        for case in CASES:
            r = json.loads((ROOT/mode/(case+'.json')).read_bytes())
            passed &= compare(case,r,baseline())
            if case.startswith('water'):
                water = r['errors_m']
            errors.extend(r['errors_m'])
            for job in r['jobs']:
                v = job['visual']
                assert v['pairs_evaluated'] == v['extra_view']['unique_pairs']
                pairs += v['pairs_evaluated']
        rms = lambda a: math.sqrt(math.fsum(x*x for x in a)/len(a))
        print(mode,round(rms(errors),5),pairs,'water<=10m',sum(x<=10 for x in water),
              'target',passed and pairs<3500 and rms(water)<4 and max(water)<8)


if __name__=='__main__':
    report()
