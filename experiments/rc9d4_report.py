"""Check and score D3 vs D4-A and ideal starting position."""
import csv
import numpy as np
from experiments.rc9d3 import OUT,FILE,load,save,HOME,CASE
from experiments.rc9b_score import references


def report(multiscale=False,d4c=False):
    results=[]
    startup=[]
    timeline={}
    modes=('lk_huber','d4a','d4a_cov','d4b','d4b_cov') if multiscale else ('lk_huber','d4a','d4a_known')
    if d4c:
        from experiments.rc9d4c import MODES
        modes=('d4a_cov',*MODES)
    for mode in modes:
        folder=OUT/mode
        data=load(folder/FILE)
        rows=data['rows']
        known=mode=='d4a_known'
        if mode!='lk_huber':
            assert data['summary']['known_start']==known
            assert all(i<=150 for i,r in enumerate(rows) if 'window' in r)
            print(mode,'window frames',[i for i,r in enumerate(rows) if 'window' in r])
        if known:
            assert np.linalg.norm(rows[0]['error_enu'])<1e-5
        if multiscale and mode in ('d4a','d4b'):
            prefix=np.array([r['body']+r['velocity'] for r in rows[:151]])
            assert rows[0]['anchor']
        if mode.endswith('_cov') and not d4c:
            assert [i for i,r in enumerate(rows) if 'handoff_std' in r]==[150]
            if mode=='d4b_cov':
                assert rows[0]['first_search']['method']=='merged'
            np.testing.assert_allclose(prefix,[r['body']+r['velocity'] for r in rows[:151]],atol=1e-6,rtol=0)
        if d4c:
            assert data['summary']['experiment']==mode and not known
            assert data['summary']['delay_s']==0
            assert rows[0]['anchor']
            if mode=='d4a_cov':
                first=rows[0]['body']
            else:
                with (folder/'actions.csv').open() as f:
                    actions=list(csv.DictReader(f))
                if mode=='d4c_ins0':
                    assert len(actions)==1 and int(actions[0]['frame'])==rows[0]['frame']
                    assert actions[0]['action']=='fixed_rotation'
                if mode=='d4c4':
                    np.testing.assert_allclose(rows[0]['body'],first,rtol=0,atol=1e-6)
                    assert all(int(a['frame'])>rows[0]['frame'] for a in actions)
                if mode in ('d4c1','d4c2'):
                    n=1 if mode=='d4c1' else 6
                    assert [int(a['frame']) for a in actions]==[r['frame'] for r in rows[:30*n:30]]
                    if n==1:
                        high=rows[0]['body']
                    else:
                        np.testing.assert_allclose(rows[0]['body'],high,rtol=0,atol=1e-6)
        with (folder/'navigation_comparison.csv').open() as f:
            metrics={int(r['grid_hz']):r for r in csv.DictReader(f) if r['method']==mode}
        for hz,stream in [(30,np.array([[r['timestamp_us'],*r['body'],*r['velocity']] for r in rows])),
                          (200,np.load((folder/FILE).with_suffix('.npy')))]:
            ts=stream[:,0].astype(np.int64)
            np.testing.assert_array_equal(timeline.setdefault(hz,ts),ts)
            ref,vel=references(ts,cache=HOME,case=CASE)
            err=np.linalg.norm(stream[:,1:4]-ref,axis=1)
            v=np.linalg.norm(stream[:,4:7]-vel,axis=1)
            stats=metrics[hz]
            if d4c:
                stats['reference_attitude_at_start']=mode=='d4c_ins0'
                stats['handoff_at_5s']='handoff_std' in rows[150]
                stats['at_1s_m']=err[hz]
                stats['at_2s_m']=err[2*hz]
                stats['at_20s_m']=err[20*hz]
                if hz==30:
                    for i in range(30,151,30):
                        r=rows[i]
                        w=r.get('window')
                        startup.append(dict(method=mode,frame=r['frame'],
                            seconds=(ts[i]-ts[0])/1e6,previous_frame_m=err[i-1],
                            map_result=r.get('map_result'),refits=r.get('refits'),
                            after_map_before_window_m=np.linalg.norm(w['pre_position']-ref[i]) if w else None,
                            after_window_m=err[i],velocity_change_mps=w['delta_v'] if w else None))
            if multiscale or d4c:
                stats['first_error_m']=err[0]
                stats['at_5s_m']=err[5*hz]
                stats['at_10s_m']=err[10*hz]
                for a,b in ((0,5),(5,10),(10,15),(15,20),(20,65)):
                    segment=err[a*hz:b*hz if b<65 else None]
                    stats[f'over10m_{a}_{b}']=int((segment>10).sum())
                    stats[f'rmse_{a}_{b}_m']=np.sqrt(np.mean(segment**2))
                bad=np.flatnonzero(err>10)
                groups=np.split(bad,np.flatnonzero(np.diff(bad)>1)+1)
                worst=max(groups,key=len)
                stats['longest_over10_samples']=len(worst)
                stats['over10_start_s']=(ts[worst[0]]-ts[0])/1e6 if len(worst) else None
                stats['over10_last_s']=(ts[worst[-1]]-ts[0])/1e6 if len(worst) else None
            for name,a,b in [('start',0,5),('next',5,20),('second',1,2)]:
                block=slice(a*hz,b*hz)
                stats[name+'_rmse_m']=np.sqrt(np.mean(err[block]**2))
                stats[name+'_peak_m']=err[block].max()
                stats[name+'_velocity_rmse_mps']=np.sqrt(np.mean(v[block]**2))
            results.append(stats)
            print(mode,hz,*[round(float(stats[k]),4) for k in
                'rmse_m peak_m peak_s p95_m first20_rmse_m later_rmse_m start_rmse_m second_velocity_rmse_mps rate_5m rate_10m end_m pnp_updates'.split()])
    name='d4c' if d4c else ('d4b' if multiscale else 'd4a')
    save(name+'_comparison.csv',results,OUT)
    if d4c:
        save('d4c_startup.csv',startup,OUT)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--multiscale',action='store_true')
    group.add_argument('--d4c',action='store_true')
    report(**vars(parser.parse_args()))
