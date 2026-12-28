"""Compare logged RC9-A camera tracking trials. No INS feedback or interpolation."""
import csv
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / 'runs' / 'rc9a'


def compare(case):
    trials = {}
    for hz in (1, 5, 10, 25, 50):
        data = json.loads((ROOT/f'{case}_{hz}hz.json').read_bytes())
        rows = data['rows']
        if data['summary']['hz'] != hz or data['summary']['case'] != case:
            raise ValueError('Trial mismatch')
        if len(rows)%hz or any((r['reason']=='ok') != ('error_m' in r) for r in rows):
            raise ValueError('Invalid rows')
        trials[hz] = rows
    def key(r):
        return r['frame'],r['timestamp_us']
    def matches(rows):
        return {key(r) for r in rows if r['reason']=='ok'}
    def rmse(e):
        return float(np.sqrt(np.mean(np.square(e)))) if e else None
    common = set.intersection(*(matches(rows) for hz,rows in trials.items() if hz>1))
    output = []
    for hz,rows in trials.items():
        if list(map(key,rows)) != list(map(key,trials[50][50//hz-1::50//hz])):
            raise ValueError('Unaligned timestamps')
        errors = [r['error_m'] for r in rows if r['reason']=='ok']
        starts = sum(r['reason']=='no_anchor' for r in rows[::hz])
        wait = sum(r['reason']=='no_anchor' for r in rows)-starts*hz
        failures = [r for r in rows if r['reason'] not in ('ok','no_anchor')]
        if len(errors)+len(failures)+wait+starts*hz != len(rows) or wait<0:
            raise ValueError('Invalid failure breakdown')
        overlap = [r['error_m'] for r in rows if key(r) in common]
        attempted = [r['tracking_ms'] for r in rows if r['reason']!='no_anchor']
        output.append(dict(hz=hz,steps=len(rows),valid=len(errors),coverage_pct=100*len(errors)/len(rows),
            camera_rmse_m=rmse(errors),camera_p95_m=float(np.percentile(errors,95)) if errors else None,
            camera_max_m=max(errors,default=None),within_10m=sum(e<=10 for e in errors),
            no_anchor_at_start_steps=starts*hz,failed_steps=len(failures),waiting_steps=wait,
            common_5_10_25_50_count=len(overlap),common_camera_rmse_m=rmse(overlap),
            attempted_tracking_p95_ms=float(np.percentile(attempted,95)) if attempted else None))
    path = ROOT/f'{case}_frequency.csv'
    with path.open('w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=output[0])
        writer.writeheader()
        writer.writerows(output)
    print(path.read_text())


if __name__=='__main__':
    compare('water_long_31s')
