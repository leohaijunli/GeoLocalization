"""D5C comparison with explicit attitude source and cache coverage flags."""
import csv
import numpy as np
from experiments.rc9d3 import OUT,FILE,save,load
from experiments.rc9d5c import SIGMA_DEG


def report():
    data=[]
    reference={}
    for name,source in [('d4a_cov','none'),('d4c4','filter'),('d4c_ins0','reference_first'),
                        ('d5c','reference_continuous')]:
        folder=OUT/name
        with (folder/'navigation_comparison.csv').open() as f:
            stats={int(r['grid_hz']):r for r in csv.DictReader(f) if r['method']==name}
        run=load(folder/FILE)
        rows=run['rows']
        assert not run['summary']['known_start'] and run['summary']['delay_s']==0
        stamps=np.array([r['timestamp_us'] for r in rows])
        if name=='d5c':
            with (folder/'attitude_audit.csv').open() as f:
                audit=list(csv.DictReader(f))
            for stage,ts in [('map',stamps[::30]),('lk',stamps[1:])]:
                events=[r for r in audit if r['stage']==stage]
                np.testing.assert_array_equal([int(r['timestamp_us']) for r in events],ts)
                print(stage,len(events),{k:sum(int(r[k]) for r in events) for k in ('attempts','converged','pose','missing_pairs')})
            missing=[(round((int(r['timestamp_us'])-stamps[0])/1e6),int(r['missing_pairs'])) for r in audit if int(r['missing_pairs'])]
            assert sum(n for _,n in missing)==run['summary']['pair_misses']
            print('Missing',missing)
        for hz in (30,200):
            timeline=stamps if hz==30 else np.load((folder/FILE).with_suffix('.npy'))[:,0]
            np.testing.assert_array_equal(timeline,reference.setdefault(hz,timeline))
            r=stats[hz]
            err=np.linalg.norm([row['error_enu'] for row in rows],axis=1)
            if hz==30:
                np.testing.assert_allclose(np.sqrt(np.mean(err**2)),float(r['rmse_m']))
            r.update(attitude_source=source,sigmas_deg=str(SIGMA_DEG) if name=='d5c' else '',
                     unavailable_cache_pairs=sum(n for _,n in missing) if name=='d5c' else '',
                     camera_grid_0s=err[0],camera_grid_1s=err[30],camera_grid_5s=err[150],
                     handoff='handoff_std' in rows[150])
            print(name,hz,*[round(float(r[k]),4) for k in
                          'rmse_m peak_m peak_s p95_m rate_5m rate_10m rate_25m first20_rmse_m later_rmse_m end_m camera_grid_0s camera_grid_1s camera_grid_5s pnp_update_hz'.split()])
            data.append(r)
    save('d5c_comparison.csv',data,OUT)


if __name__=='__main__':
    report()
