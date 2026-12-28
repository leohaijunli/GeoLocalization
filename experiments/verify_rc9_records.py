"""Verify archived LTC results without camera files, ONNX, DLLs or third-party packages."""
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'records/rc9e'

def read(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def verify():
    for path,digest in json.loads((DATA/'sha256.json').read_text()).items():
        if hashlib.sha256((DATA/path).read_bytes()).hexdigest()!=digest:
            raise ValueError(path)
    for case,count in [('forest_winter_65s',1951),('water_long_31s',931)]:
        folder=DATA/case
        grids=read(folder/'e4_metrics.csv')
        time=None
        for label in ('E3-B','E4-A','E4-B'):
            sub=folder/label
            rows=read(sub/(case+'_trajectory.csv'))
            stamps=[(int(r['frame']),int(r['timestamp_us'])) for r in rows]
            if time is None:
                time=stamps
            if len(rows)!=count or stamps!=time or any(b[1]<=a[1] for a,b in zip(time,time[1:])):
                raise ValueError('Frame alignment '+label)
            errors=[math.hypot(*(float(r['err_'+k]) for k in 'enu')) for r in rows]
            m,=[r for r in grids if r['method']==label and r['grid_hz']=='30']
            for k,v in [('rmse_m',math.sqrt(sum(d*d for d in errors)/count)),('peak_m',max(errors)),
                        ('p95_m',(sorted(errors)[math.floor((count-1)*.95)]+sorted(errors)[math.ceil((count-1)*.95)])/2),
                        ('hits_10m',sum(d<=10 for d in errors)),
                        ('pair_misses',sum(int(a['missing_pairs']) for a in read(sub/'attitude_audit.csv')))]:
                if not math.isclose(v,float(m[k]),abs_tol=1e-8):
                    raise ValueError(f'{case} {label} {k}')
            print(case,label,count,'RMSE',round(float(m['rmse_m']),3),'peak',round(max(errors),3))

if __name__=='__main__':
    verify()

