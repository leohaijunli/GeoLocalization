"""Collect attitude and navigation results without mixing timestamp grids."""
import csv
import numpy as np
from experiments.rc9d5d import OUT,CASE,name,save


def read(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def report():
    rows = []
    for b in (.033,.01,.005,.002,.001):
        mode = name('madgwick',b)+'_ground'
        stats = read(OUT/mode/'attitude_stats.csv')
        row = dict(beta=b)
        for s in stats:
            for key in ('rmse_deg','p95_deg','max_deg','end_deg'):
                row[s['axis']+'_'+key] = float(s[key])
        row['tilt_rss_deg'] = (row['roll_rmse_deg']**2+row['pitch_rmse_deg']**2)**.5
        rows.append(row)
    save('madgwick_gain.csv', rows, OUT)
    engines = ['d5d2_ground','d5d_madgwick_0p033_ground','d5d_madgwick_0p005_ground','d5d_johnson_0p005_ground']
    frames = {m:read(OUT/(m+'_fixed_frames.csv')) for m in engines}
    common_stats = []
    for kind in ['map','lk']:
        paired = []
        for aligned in zip(*frames.values(),strict=True):
            a=aligned[0]
            if any(r['key']!=a['key'] or r['d5c']!=a['d5c'] for r in aligned):
                raise ValueError('Inconsistent fixed PnP frame or reference')
            if a['kind']==kind:
                paired.append([a['d5c']]+[r[m] for m,r in zip(engines,aligned)])
        errors = np.array([[float(x) if x else np.nan for x in row] for row in paired])
        valid = np.isfinite(errors)
        for i,m in enumerate(['d5c']+engines):
            e = errors[valid.all(axis=1),i]
            common_stats.append(dict(kind=kind,method=m,total=len(errors),valid=valid[:,i].sum(),
                                     common=len(e),rmse_m=np.sqrt(np.mean(e*e)),peak_m=e.max(),
                                     p95_m=np.percentile(e,95)))
    save('madgwick_fixed_common.csv',common_stats,OUT)
    metrics=[]
    for mode in ('d4a_cov','d5c',*engines):
        for r in read(OUT/mode/f'{CASE}_metrics.csv'):
            assert int(r['count']) == {30:1951,200:13001}[int(r['grid_hz'])]
            assert abs(float(r['flight_s'])-65)<.001
            metrics.append(dict(mode=mode,**r))
            print(mode,*(r[k] for k in ('grid_hz','rmse_m','peak_m','p95_m','pair_misses')))
    save('madgwick_navigation.csv',metrics,OUT)


if __name__=='__main__':
    report()
