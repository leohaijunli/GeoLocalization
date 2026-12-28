"""Continuous LTC replay with explicit camera loss after the frozen RC8 clip."""
import csv,json,sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
from lab.ltc.ltc_forest_inputs import IMU_AXES
from experiments.rc73 import Adaptive,g,ROOT,QueryCache

cache=Path.home()/'AppData/Local/Temp/opencode/trailfix-ltc'
source=Path.home()/'Downloads/imu.csv'
out=ROOT/'rc8_ltc_90s_outage'
out.mkdir(exist_ok=True)
scene=sys.argv[1]
case=scene+'_long_31s'
plan=scene+'_winter_90s'
rows=list(csv.DictReader((g.ROOT/'runs/extended'/(plan+'.csv')).open()))
ts=[int(x['timestamp_us']) for x in rows]
assert len(ts)==91 and min(np.diff(ts))>990000 and max(np.diff(ts))<1010000
imu_path=out/(scene+'_imu.csv')
with source.open() as f,imu_path.open('w',newline='') as w:
    h=f.readline().strip().split(',')
    keys=['timestamp',*IMU_AXES]
    ids=[h.index(k) for k in keys]
    ok=[h.index('imu_status.'+k) for k in ('imu_status','imu_accels_in_range','imu_gyros_in_range')]
    writer=csv.writer(w,lineterminator='\n')
    writer.writerow(keys)
    for line in f:
        stamp=int(line.split(',',2)[1])
        if stamp<ts[0]-15000:continue
        if stamp>ts[-1]+15000:break
        vals=line.strip().split(',')
        if all(vals[i]=='True' for i in ok):
            writer.writerow([vals[i] for i in ids])
long=g.load_imu(imu_path,ts[0])
old=g.load_imu(cache/case/'imu.csv',ts[0])
np.testing.assert_array_equal(long.axes[:len(old.axes)],old.axes)
np.testing.assert_array_equal(long.t[:len(old.t)],old.t)
assert long.t[-1]>=(ts[-1]-ts[0])*1e-6
print(scene,'verified IMU',len(long.t),long.t[-1],flush=True)
base=json.loads((ROOT/'rc73_fast'/(case+'.json')).read_bytes())
replay=g.replay
tail=[]
def extend(frames,match,loc,imu,noise,ext,origin,*args,**kw):
    assert [f['timestamp_us'] for f in frames]==ts[:32]
    jobs,pos=replay(frames,match,loc,imu,noise,ext,origin,*args,**kw)
    for i in range(32,len(ts)):
        t=(ts[i]-ts[0])*1e-6
        guide=loc.step_fast(int(rows[i]['frame']),ts[i],t,long,noise)
        tail.append(dict(frame=int(rows[i]['frame']),timestamp_us=ts[i],xy=(loc.state.p+origin)[:2].tolist(),
                         sigma_xy_m=float(np.sqrt(np.linalg.eigvalsh(loc.state.cov[:2,:2])[-1])),
                         health=str(guide.health),visual_age_s=guide.visual_age_s))
    return jobs,pos
model=QueryCache(g.RaCoAlikedLightGlueMatcher(cache,1,device='cpu'),ROOT/'pairs'/case)
with patch.object(g,'replay',extend):
    run=Adaptive(model,'fast').evaluate(cache,case,'rc73_fast')
assert run['config']==base['config']
np.testing.assert_allclose(run['positions'],base['positions'],rtol=0,atol=1e-6)
r=dict(scene=scene,campaign='2022-02-23-11-45-35',span_s=(ts[-1]-ts[0])*1e-6,
       camera_end_s=(ts[31]-ts[0])*1e-6,imu_samples=len(long.t),imu_sha256=g.fingerprint(imu_path),
       times=ts,positions=run['positions']+[item['xy'] for item in tail],imu_only=tail,
       errors_m=run['errors_m']+[None]*len(tail))
(out/(scene+'.json')).write_text(json.dumps(r,allow_nan=False))
print('DONE',scene,r['span_s'],len(r['positions']),tail[-1],flush=True)
