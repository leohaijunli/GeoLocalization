"""Summarize RC7.2 including full-heading scans outside global fallback."""
import json
import math
from experiments.rc72 import ROOT, CASES, baseline, compare


def report():
    for mode in ['rc7_shift_v1/s375','rc72','rc72_heading','rc72_warm']:
        errors = []
        pairs = full = heading = shifted = 0
        for case in CASES:
            r = json.loads((ROOT/mode/(case+'.json')).read_bytes())
            compare(case,r,baseline())
            errors.extend(r['errors_m'])
            for j in r['jobs']:
                v = j['visual']
                audit = v['extra_view']
                pairs += v['pairs_evaluated']
                full += 'global' in v['search_mode']
                heading += audit.get('heading_scan',False) and v['search_mode']=='prior_local'
                shifted += 'crop_px' in audit
            print('within10',sum(e<=10 for e in r['errors_m']))
        print(mode, 'RMSE',round(math.sqrt(sum(e*e for e in errors)/len(errors)),4),
              'pairs',pairs,'full',full,'heading_only',heading,'shifted',shifted)


if __name__=='__main__':
    report()
