"""Paired evaluation on 30 Hz LTC water data; no extrapolation of GPU performance."""
import csv
from collections import Counter
from pathlib import Path
import json
import numpy as np

ROOT=Path(__file__).resolve().parents[1]/'runs'
DIR=ROOT/'rc9a51'
STEM='water_31s_30hz_adaptive_'
FILES={'A4':ROOT/'rc9a4'/(STEM+'fused4.json'),
       'A5.1-3.5px':DIR/(STEM+'margin51.json'),
       'A5.1-3.5px-guard':DIR/(STEM+'guard35.json'),
       'A5.1-4px-guard':DIR/(STEM+'guard51.json'),
       'A5.1-4px':DIR/(STEM+'dual51.json')}


def compare():
    trials={name:json.loads(path.read_bytes()) for name,path in FILES.items()}
    ref=trials['A4']['rows']
    assert len(ref)==931
    results=[]
    for name,run in trials.items():
        rows=run['rows']
        assert all(a['frame']==b['frame'] and a['timestamp_us']==b['timestamp_us']
                   for a,b in zip(ref,rows,strict=True))
        errors=np.array([r['error_enu'] for r in rows])
        assert np.isfinite(errors).all()
        xyz=np.linalg.norm(errors,axis=1)
        xy=np.linalg.norm(errors[:,:2],axis=1)
        truth=np.array([r['body'] for r in rows])-errors
        np.testing.assert_allclose(truth,np.array([np.subtract(r['body'],r['error_enu']) for r in ref]),rtol=0,atol=1e-6)
        key=rows[::30]
        skip=[i for i,r in enumerate(key) if not r['trigger']]
        assert all(not key[i]['pairs'] and key[i]['map_result']=='skipped' for i in skip)
        if name.endswith('guard'):
            assert all(r['trigger']=='startup' for r in key[:5])
            np.testing.assert_allclose(errors[:121],[r['error_enu'] for r in ref[:121]],atol=1e-6,rtol=0)
        if name!='A4':
            assert all('quality' in r for r in rows[1:])
            assert all(r['trigger']==r['quality']['reason'] for r in key[5 if name.endswith('guard') else 2:])
        pairs=sum(r['pairs'] for r in key)
        searches=len(key)-len(skip)
        assert pairs==run['summary']['pairs'] and searches==run['summary']['searches']
        vis=[r.get('conditional_error_m',r.get('camera_error_m')) for r in rows[1:]]
        valid=np.array([e for e in vis if e is not None])
        item=dict(version=name,searches=searches,pairs=pairs,global_cost_queries=sum(r['pairs']>=100 for r in key),
                  anchors=run['summary']['anchors'],direction_updates=run['summary']['partial'],
                  visual_count=len(valid),visual_hz=len(valid)/31,visual_rmse_m=np.mean(valid**2)**.5,
                  nav_outputs=len(xyz),rmse_3d_m=np.mean(xyz**2)**.5,max_m=max(xyz),
                  p95_m=np.percentile(xyz,95),cep50_m=np.median(xy),cep95_m=np.percentile(xy,95),
                  peak_frame=rows[int(np.argmax(xyz))]['frame'],after_4s_rmse_m=np.mean(xyz[121:]**2)**.5,
                  cached_wall_s=run['summary']['wall_s'])
        item.update(zip(('rmse_e_m','rmse_n_m','rmse_u_m'),np.mean(errors**2,axis=0)**.5))
        for limit in (5,10,25):
            item[f'hits_{limit}m']=int(sum(xyz<=limit))
            item[f'rate_{limit}m']=float(np.mean(xyz<=limit))
        item.update(peak_time_s=(rows[np.argmax(xyz)]['timestamp_us']-rows[0]['timestamp_us'])/1e6,
                    skipped_seconds=' '.join(map(str,skip)),pairs_reduction=1-pairs/results[0]['pairs'] if results else 0.,
                    searches_reduction=1-searches/len(key),max_first5s_m=max(xyz[:150]),
                    rmse_from5s_m=np.mean(xyz[150:]**2)**.5,
                    peak_from5s_m=max(xyz[150:]),raw_1hz_rmse_m=np.mean(xyz[::30]**2)**.5)
        results.append(item)
        print(name,'skip',skip,Counter(r['trigger'] for r in key))
    path=DIR/'keyframe_comparison.csv'
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=results[0])
        w.writeheader()
        w.writerows(results)
    for r in results:
        print(r['version'],*[round(r[k],4) for k in ('searches','pairs','visual_hz','rmse_3d_m','max_m','p95_m','rate_5m','rate_10m','rmse_from5s_m','peak_from5s_m')])


if __name__=='__main__':
    compare()
