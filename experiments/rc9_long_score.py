"""Offline comparison on the camera and 200 Hz grids. INS is for scoring only."""
import argparse
import numpy as np
from experiments.ltc_long_download import CASES, HOME, ROOT, load
from experiments.rc9b_score import references, summarize
from experiments.rc9d1_score import camera,save

OUT=ROOT/'runs/rc9_long'


def score(case, folder=None):
    target=OUT if folder is None else folder
    seconds=len(case.frame_ids)-1
    path=target/f'{case.name}_30hz_fixed_d1c.json'
    run=load(path)
    rows,s=run['rows'],run['summary']
    assert s['case']==case.name and s['variant']=='d1c' and s['searches']==seconds+1
    assert len(rows)==seconds*30+1 and rows[0]['frame']==case.first and rows[-1]['frame']==case.last
    cam=camera(rows)
    dense=np.load(path.with_suffix('.npy'))
    assert len(dense) in (seconds*200,seconds*200+1) and np.all(np.diff(dense[:,0])==5000)
    assert 0<=cam[-1,0]-dense[-1,0]<5000
    _,i,j=np.intersect1d(cam[:,0],dense[:,0],return_indices=True)
    np.testing.assert_allclose(cam[i],dense[j],atol=1e-7,rtol=0)
    t=(cam[:,0]-cam[0,0])/1e6
    pnp=np.array([r.get('position_update',{}).get('reason')=='accepted' for r in rows])
    maps=np.array([r.get('map_result')=='accepted' for r in rows])
    partial=np.array([r.get('map_result')=='partial' for r in rows])
    visual=maps|pnp|partial
    key_ms=np.array([r['map_ms'] for r in rows[::30]])
    track_ms=np.array([r['tracking_ms'] for r in rows[1:]])
    assert int(pnp.sum())==s['position'].get('accepted',0)
    results=[]
    for hz,stream in ((30,cam),(200,dense)):
        assert np.isfinite(stream).all()
        ref,vel=references(stream[:,0].astype(np.int64),cache=HOME,case=case.name)
        stats=summarize(case.name,hz,stream,ref,vel)
        err=stream[:,1:4]-ref
        d=np.linalg.norm(err,axis=1)
        bounds=np.r_[0,t[visual],t[-1]]
        gaps=np.diff(bounds)
        k=gaps.argmax()
        stats.update(map_accepted=int(maps.sum()),map_partial=int(partial.sum()),pnp_updates=int(pnp.sum()),
                     pnp_update_hz=pnp.sum()/t[-1],longest_visual_gap_s=gaps.max(),
                     gap_from_s=bounds[k],gap_to_s=bounds[k+1],
                     map_median_ms=np.median(key_ms),map_p95_ms=np.percentile(key_ms,95),
                     tracking_median_ms=np.median(track_ms),tracking_p95_ms=np.percentile(track_ms,95),
                     replay_wall_s=s['wall_s'],processing_fps=len(rows)/s['wall_s'],
                     pair_hits=s['pair_hits'],pair_misses=s['pair_misses'])
        results.append(stats)
        print(hz,stats)
        if hz==30:
            np.testing.assert_allclose(err,[r['error_enu'] for r in rows],atol=1e-6)
            np.testing.assert_allclose(stats['rmse_m'],s['nav']['rmse'])
            distance=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(ref[:,:2],axis=0),axis=1))]
            cum=np.sqrt(np.cumsum(d*d)/np.arange(1,len(d)+1))
            segments=[]
            for a,b in [(0,4),(4,seconds)]+[(i,min(i+10,seconds)) for i in range(0,seconds,10)]:
                block=slice(a*30,b*30+int(b==seconds))
                e=d[block]
                segments.append(dict(start_s=a,stop_s=b,frames=len(e),distance_m=distance[b*30]-distance[a*30],
                    rmse_m=np.sqrt(np.mean(e*e)),max_m=e.max(),p95_m=np.percentile(e,95),
                    pnp=int(pnp[block].sum()),accepted_maps=int(maps[block].sum()),
                    share_forest_at_anchors=np.mean([r['forest_fraction'] for r in
                        load(HOME/case.name/'inputs.json')['camera']['frames'][a:b]])))
            save(case.name+'_segments.csv',segments,target)
            save(case.name+'_trajectory.csv',[dict(frame=r['frame'],timestamp_us=r['timestamp_us'],
                 seconds=t[k],distance_m=distance[k],east_m=cam[k,1],north_m=cam[k,2],height_m=cam[k,3],
                 err_e=err[k,0],err_n=err[k,1],err_u=err[k,2],error_m=d[k],
                 cumulative_rmse_m=cum[k],map_result=r.get('map_result',''),pnp_accepted=int(pnp[k]))
                 for k,r in enumerate(rows)],target)
    save(case.name+'_metrics.csv',results,target)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--case',choices=CASES,default='forest')
    score(CASES[parser.parse_args().case])
