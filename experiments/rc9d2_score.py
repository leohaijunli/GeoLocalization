"""Score D2 after the replay, including paired comparisons on recovered frames."""
import json
from collections import Counter
import numpy as np
from experiments.rc9b_score import references,summarize
from experiments.rc9d1_score import OUT as D1,STEM,camera,save
from experiments.rc9d2 import MODES

OUT = D1.parent/'rc9d2'


def rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


def main():
    stats,events,windows = [],[],[]
    control,refs = {},{}
    for name in ('d1c',*MODES):
        path = (D1 if name=='d1c' else OUT)/(STEM+name+'.json')
        data = json.loads(path.read_text())
        rows,s = data['rows'],data['summary']
        assert len(rows)==931 and s['searches']==32 and s['variant']==name
        assert s['start_s']==.1 and s['refit_window_s']==4
        cam = camera(rows)
        t=(cam[:,0]-cam[0,0])*1e-6
        dense=np.load(path.with_suffix('.npy'))
        assert len(dense)==6200 and np.all(np.diff(dense[:,0])==5000)
        _,i,j=np.intersect1d(cam[:,0],dense[:,0],return_indices=True)
        np.testing.assert_allclose(cam[i],dense[j],atol=1e-7,rtol=0)
        ids=[r['frame'] for r in rows]
        if name=='d1c':
            old_ids=ids
        assert ids==old_ids
        strict,extra=[],[]
        for k,r in enumerate(rows):
            u=r.get('position_update',{})
            assert 'flow_update' not in r
            if 'recovered_from' in u:
                assert u['recovered_from']==r['status'] and r['status'] in MODES[name]
                assert 'constrained' in r and 'camera' not in r and k%30 and t[k]>.1
                assert u['dimensions']==(r['rank'] if name=='d2d' else 3)
            if u.get('reason')=='accepted':
                if 'recovered_from' in u:
                    extra.append(k)
                else:
                    assert r['status']=='ok' and k%30 and 'camera' in r
                    strict.append(k)
        counts=Counter(rows[k]['status'] for k in extra)
        assert dict(counts)==s.get('recovered',{})
        updates=len(strict)+len(extra)
        assert updates==s['position']['accepted']
        for rate,x in ((30,cam),(200,dense)):
            if name=='d1c':
                control[rate]=x
                refs[rate]=references(x[:,0].astype(np.int64))
            base=control[rate]
            assert np.isfinite(x).all()
            np.testing.assert_array_equal(x[:,0],base[:,0])
            pre=x[:,0]<cam[extra[0],0] if extra else np.ones(len(x),bool)
            np.testing.assert_allclose(x[pre],base[pre],atol=1e-7,rtol=0)
            truth,v=refs[rate]
            err=np.linalg.norm(x[:,1:4]-truth,axis=1)
            orig=np.linalg.norm(base[:,1:4]-truth,axis=1)
            early=x[:,0]-x[0,0]<4e6
            m=summarize(name,rate,x,truth,v)
            m.update(early_rmse_m=rms(err[early]),late_peak_m=err[~early].max(),
                strict_updates=len(strict),geometry_updates=counts['geometry'],
                median_updates=counts['median'],total_updates=updates,updates_hz=updates/t[-1],
                map_accepted=sum(r.get('map_result')=='accepted' for r in rows),
                refits=s['refits'],cached_replay_s=s['wall_s'])
            stats.append(m)
            print(name,rate,*(round(m[k],5) for k in ('early_rmse_m','rmse_m','position_after4s_m',
                'peak_m','late_peak_m','p95_m','hits_5m','hits_10m','updates_hz')))
            if rate!=30:
                continue
            np.testing.assert_allclose(m['rmse_m'],s['nav']['rmse'],atol=1e-7)
            for k in extra:
                u=rows[k]['position_update']
                events.append(dict(group=name,frame=ids[k],time_s=t[k],reason=rows[k]['status'],
                    dimensions=u['dimensions'],rank=rows[k]['rank'],nis=u['nis'],
                    correction_m=u['dp_m'],camera_candidate_m=rows[k]['conditional_error_m'],
                    body_error_m=err[k],d1c_body_error_m=orig[k]))
            for sec in range(31):
                # Nominal frame blocks avoid timestamp jitter at second boundaries.
                block=slice(30*sec,30*(sec+1) if sec<30 else None)
                windows.append(dict(group=name,start_s=sec,rmse_m=rms(err[block]),
                    d1c_rmse_m=rms(orig[block]),peak_m=err[block].max(),
                    recovered=sum(k//30==sec for k in extra)))
    save('comparison.csv',stats,OUT)
    save('recovered_frames.csv',events,OUT)
    save('intervals.csv',windows,OUT)


if __name__=='__main__':
    main()
