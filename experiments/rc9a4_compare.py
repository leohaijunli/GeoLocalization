"""Generate paired results for RC9-A3 and A4 on the same 931 timestamps."""
import csv
import json
from pathlib import Path
from collections import Counter
import numpy as np

RUNS=Path(__file__).resolve().parents[1]/'runs'
OUT=RUNS/'rc9a4'
STEM='water_31s_30hz_adaptive'


def read(variant):
    file=RUNS/'rc9a3'/(STEM+'.json') if variant=='a3' else OUT/(STEM+'_'+variant+'.json')
    return json.loads(file.read_bytes())


def compare(variants):
    records={v:read(v) for v in variants}
    baseline=records['a3']['rows']
    keys=lambda rows:[(r['frame'],r['timestamp_us']) for r in rows]
    assert len(baseline)==931
    values={}
    for v,d in records.items():
        rows=d['rows']
        assert keys(rows)==keys(baseline)
        if v=='shadow4':
            np.testing.assert_allclose([r['body'] for r in rows],[r['body'] for r in baseline],atol=1e-6,rtol=0)
            assert [r['status'] for r in rows]==[r['status'] for r in baseline]
        errors=np.array([r['error_enu'] for r in rows])
        assert np.isfinite(errors).all()
        nav=np.linalg.norm(errors,axis=1)
        h=np.linalg.norm(errors[:,:2],axis=1)
        np.testing.assert_allclose([d['summary']['nav']['rmse'],d['summary']['nav']['peak']],
                                   [np.mean(nav**2)**.5,max(nav)])
        vis=np.array([r.get('camera_error_m',r.get('conditional_error_m',np.nan)) for r in rows])
        extra=np.array(['constrained' in r for r in rows])
        assert not any('constrained' in r and 'camera' in r for r in rows)
        for r in rows:
            if 'partial' in r:
                assert r['rank']>=2 and r['support']>=20 and r['residual_px']<=4
        valid=np.isfinite(vis)
        values[v]=dict(variant=v,scheduled=len(rows)-1,pnp=sum('camera' in r for r in rows),
            constrained=int(extra.sum()),valid=int(valid.sum()),visual_hz=valid.sum()/31,
            visual_rmse_m=np.nanmean(vis**2)**.5,visual_max_m=np.nanmax(vis),
            extra_rmse_m=np.mean(vis[extra]**2)**.5 if extra.any() else '',
            extra_max_m=np.max(vis[extra]) if extra.any() else '',
            visual_hits10=int((vis<=10).sum()),map_queries=d['summary']['searches'],
            pairs=d['summary']['pairs'],updates=sum(bool(r.get('partial')) for r in rows),
            nav_count=len(nav),rmse_m=np.mean(nav**2)**.5,max_m=max(nav),p95_m=np.percentile(nav,95),
            peak_frame=rows[np.argmax(nav)]['frame'],cep50_m=np.median(h),cep95_m=np.percentile(h,95),
            after4s_rmse_m=np.mean(nav[121:]**2)**.5)
        values[v].update(zip(('rmse_e_m','rmse_n_m','rmse_u_m'),np.mean(errors**2,axis=0)**.5))
        for limit in (5,10,25):
            values[v][f'hits_{limit}m']=int(sum(nav<=limit))
            values[v][f'rate_{limit}m']=np.mean(nav<=limit)
        print(v,Counter(r['status'] for r in rows if 'constrained' in r),
              'partial frames',[r['frame'] for r in rows if r.get('partial')])
    with (OUT/'water_30hz_compare.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=values['a3'])
        w.writeheader()
        w.writerows(values.values())
    print((OUT/'water_30hz_compare.csv').read_text())


if __name__=='__main__':
    compare(['a3','shadow4']+(['adaptive4'] if (OUT/(STEM+'_adaptive4.json')).exists() else [])+['fused4'])
