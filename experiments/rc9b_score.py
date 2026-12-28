"""Post-replay scoring. INS positions and velocities are never used by the estimator."""
from collections import Counter
from pathlib import Path
import numpy as np
import csv
import json
from pyproj import Geod
from experiments.rc9a2 import CASE,CACHE,OLD,GEOID_NAME,height_transform,ins_at_camera_times

OUT=Path(__file__).resolve().parents[1]/'runs/rc9b'


def references(stamps, *, cache=CACHE, case=CASE):
    text=(cache/'long_assets'/f'ins-slice-{case}.csv').read_text('ascii')
    transform=height_transform(OLD/GEOID_NAME)
    lon,lat,_,height,_=ins_at_camera_times(text,stamps)
    xyz=np.column_stack(transform.transform(lon,lat,height,errcheck=True))
    ins=list(csv.DictReader(text.splitlines()))
    t=np.array([int(r['timestamp']) for r in ins])
    north,east,down=[np.interp(stamps-t[0],t-t[0],[float(r['velocity.'+k]) for r in ins]) for k in 'xyz']
    # Rotate true north/east to projected map grid with a small geodesic step.
    az=np.degrees(np.arctan2(east,north))
    lon1,lat1,_=Geod(ellps='GRS80').fwd(lon,lat,az,np.hypot(east,north)*.01)
    moved=np.column_stack(transform.transform(lon1,lat1,height-down*.01,errcheck=True))
    return xyz,(moved-xyz)/.01


def summarize(group,rate,stream,ref,vel):
    pos=stream[:,1:4]-ref
    v=stream[:,4:7]-vel
    d=np.linalg.norm(pos,axis=1)
    h=np.linalg.norm(pos[:,:2],axis=1)
    t=(stream[:,0]-stream[0,0])/1e6
    rms=lambda a:float(np.sqrt(np.mean(np.sum(a*a,axis=1))))
    stats=dict(group=group,grid_hz=rate,count=len(d),availability=1.,flight_s=t[-1],
               distance_m=np.linalg.norm(np.diff(ref[:,:2],axis=0),axis=1).sum(),
               rmse_m=rms(pos),peak_m=d.max(),peak_s=t[d.argmax()],p95_m=np.percentile(d,95),
               cep50_m=np.median(h),cep95_m=np.percentile(h,95),
               velocity_rmse_mps=rms(v),velocity_xy_rmse_mps=rms(v[:,:2]),
               velocity_after_boot_mps=rms(v[t>=.1]),velocity_after4s_mps=rms(v[t>=4]),
               position_after4s_m=rms(pos[t>=4]))
    for i,k in enumerate('enu'):
        stats['rmse_'+k+'_m']=np.sqrt(np.mean(pos[:,i]**2))
        stats['vel_'+k+'_mps']=np.sqrt(np.mean(v[:,i]**2))
    for limit in (5,10,25):
        stats[f'hits_{limit}m']=int(sum(d<=limit))
        stats[f'rate_{limit}m']=np.mean(d<=limit)
    return stats


def main():
    trials={}
    for name in ('bcontrol','bvelocity','bonly'):
        path=OUT/f'water_31s_30hz_fixed_{name}.json'
        data=json.loads(path.read_text())
        rows=data['rows']
        assert data['summary']['searches']==32 and len(rows)==931
        assert all(r.get('trigger') for r in rows[::30])
        camera=np.array([[r['timestamp_us'],*r['body'],*r['velocity']] for r in rows],float)
        dense=np.load(path.with_suffix('.npy'))
        assert np.all(np.diff(dense[:,0])==5000) and 6200<=len(dense)<=6201
        assert np.isfinite(camera).all() and np.isfinite(dense).all()
        on_grid=np.intersect1d(camera[:,0],dense[:,0],return_indices=True)
        np.testing.assert_allclose(camera[on_grid[1]],dense[on_grid[2]],atol=1e-7,rtol=0)
        trials[name]=({30:camera,200:dense},data)
        print(name,data['summary']['flow'])
    results=[]
    intervals=[]
    for rate in (30,200):
        a=trials['bcontrol'][0][rate]
        ref,vel=references(a[:,0].astype('int64'))
        print('Velocity cross-check, mean difference vs reference displacement',
              np.mean(vel,axis=0)-(ref[-1]-ref[0])*1e6/(a[-1,0]-a[0,0]))
        for name,(streams,data) in trials.items():
            b=streams[rate]
            np.testing.assert_array_equal(a[:,0],b[:,0])
            np.testing.assert_allclose(a[:4],b[:4],atol=1e-7,rtol=0)
            stats=summarize(name,rate,b,ref,vel)
            updates=data['summary']['flow'].get('accepted',0)
            bclock=streams[30][:,0]
            stats.update(flow_updates=updates,flow_update_hz=updates/((bclock[-1]-bclock[0])*1e-6),
                         map_accepted=sum(r.get('map_result')=='accepted' for r in data['rows']),
                         pair_count=data['summary']['pairs'],cached_runtime_s=data['summary']['wall_s'])
            if rate==30:
                np.testing.assert_allclose(stats['rmse_m'],data['summary']['nav']['rmse'],rtol=0,atol=1e-7)
            results.append(stats)
            if rate==30:
                err=b[:,1:4]-ref
                ve=b[:,4:]-vel
                for sec in range(31):
                    ix=np.arange(30*sec+1,30*sec+31)
                    window=[data['rows'][j] for j in ix]
                    counts=Counter(r['flow_update']['reason'] for r in window)
                    intervals.append(dict(group=name,end_s=sec+1,
                        map_result=window[-1]['map_result'],anchor=int(window[-1].get('anchor',False)),
                        position_rmse_m=np.sqrt(np.mean(np.sum(err[ix]**2,axis=1))),
                        velocity_rmse_mps=np.sqrt(np.mean(np.sum(ve[ix]**2,axis=1))),
                        tracked_after_lk=window[-1]['n'],accepted=counts['accepted'],few=counts['few'],
                        innovation=counts['innovation'],candidate=counts['candidate'],
                        initialization=counts['initialization'],other=30-sum(counts[k] for k in
                            ('accepted','few','innovation','candidate','initialization'))))
            print(name,rate,*(round(stats[k],4) for k in
                  ('rmse_m','peak_m','p95_m','velocity_rmse_mps','velocity_after4s_mps','rate_5m','rate_10m','flow_update_hz','map_accepted')))
    with (OUT/'intervals.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=intervals[0])
        w.writeheader()
        w.writerows(intervals)
    with (OUT/'comparison.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=results[0])
        w.writeheader()
        w.writerows(results)


if __name__=='__main__':
    main()
