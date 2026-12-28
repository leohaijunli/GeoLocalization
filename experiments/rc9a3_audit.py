"""Count scheduled steps separately from attempted LK, PnP and accepted poses."""
import json
from collections import Counter
from pathlib import Path
import numpy as np


def audit(path):
    data=json.loads(path.read_text())
    rows=data['rows']
    s=data['summary']
    dt=(rows[-1]['timestamp_us']-rows[0]['timestamp_us'])*1e-6
    intervals=rows[1:]
    lk=[r for r in intervals if r['status'] not in ('empty','outside')]
    pnp=[r for r in lk if r['status']!='few']
    ok=[r for r in pnp if 'camera' in r]
    groups={'scheduled':intervals,'lk':lk,'pnp':pnp,'accepted_pnp':ok}
    results=dict(count={k:len(v) for k,v in groups.items()},
                 rate_hz={k:len(v)/dt for k,v in groups.items()},
                 status=Counter(r['status'] for r in intervals),
                 map_trigger=Counter(r['trigger'] or 'skipped' for r in rows if 'trigger' in r),
                 tracking_ms_p50_p95=np.percentile([r['tracking_ms'] for r in lk],[50,95]).tolist() if lk else None,
                 cached_replay_fps=len(rows)/s['wall_s'])
    assert sum(r.get('input_points',0)>0 for r in intervals)>=len(lk)
    d=np.linalg.norm([r['error_enu'] for r in rows],axis=1)
    results['nav_peak_frame']=rows[np.argmax(d)]['frame']
    results['post_first_second_rmse_m']=float(np.mean(d[s['hz']:]**2)**.5)
    return results


if __name__=='__main__':
    root=Path(__file__).resolve().parents[1]/'runs'/'rc9a3'
    for p in root.glob('water_*hz_*.json'):
        if p.stem.endswith('_audit'):
            continue
        a=audit(p)
        p.with_name(p.stem+'_audit.json').write_text(json.dumps(a,indent=2))
        print(p.name,a)
