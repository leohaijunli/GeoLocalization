"""Replay fixed observations to separate matching and fusion effects."""
import sys
import json
from pathlib import Path
import numpy as np
from experiments import geofusion as g
from experiments.report_real import out, summarize, save

def read(p):
    return json.loads(p.read_bytes())

def compare(cache):
    assets = g.ROOT/'lab/ltc/stage11_assets'
    table=[]
    for case, file in [('urban01','urban01-visual'),('suburb01','suburb01-visual'),
                       ('forest-repeat','base_visual_cached'),('forest02','forest02-visual'),
                       ('random-water01','water_landmark_visual'),('random-water01','water_base_visual')]:
        data=cache/case
        r=read(out/'shore/dsm-1.5'/f'{case}.json')
        ext=np.array(read(data/'extrinsics.json')['T_bc'],float)
        origin=np.array([*read(data/'map.json')['bounds_m'][:2],0.])
        new=[j['visual'] for j in r['jobs']]
        old=read(assets/(file+'.json'))['rows']
        ts=np.array([x['timestamp_us'] for x in new])
        assert list(ts)==[x['timestamp_us'] for x in old]
        ref=assets/('ins-slice.csv' if case=='forest-repeat' else f'ins-slice-{case}.csv')
        truth,_=g.parse_reference(ref.read_text('ascii'),ts)
        imu=g.load_imu(data/'imu.csv',ts[0])
        noise=g.imu_noise(read(data/'imu_noise.json'))
        for key,rows in [('original',old),('new',new),('new_single',[dict(x,candidates=[]) for x in new])]:
            loc=g.VelocityRefitOnlineLocalizer(g.RefitOnlineConfig(**r['config']['fusion']))
            _,pos=g.replay(rows,lambda x,p:x,loc,imu,noise,ext,origin,0,visual_prior=False)
            e=[None if p is None else float(np.linalg.norm(p-y[:2])) for p,y in zip(pos,truth,strict=True)]
            if key=='new':
                assert all(a==b or abs(a-b)<1e-5 for a,b in zip(e,r['errors_m']))
            s=summarize(file+'_'+key,e)
            print(s['case'],s['outputs'],s['rmse_m'],s['within10'])
            table.append(s)
    save('fixed_observations.csv',table)

if __name__=='__main__':
    compare(Path(sys.argv[1]))
