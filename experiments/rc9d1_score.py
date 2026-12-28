"""Audit D1 against the frozen C trajectory at both observation and IMU clocks."""
import csv
import json
import numpy as np
from experiments.rc9b_score import OUT as BASE, references, summarize
from experiments.rc9d1 import START, weight_at

OUT = BASE.parent / 'rc9d1'
STEM = 'water_31s_30hz_fixed_'


def save(filename, records, folder=OUT):
    with (folder / filename).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def camera(rows):
    return np.array([[r['timestamp_us'], *r['body'], *r['velocity']] for r in rows])


def main(refit=False):
    folder = BASE.parent/'rc9d11' if refit else OUT
    groups = ('d11a','d11b','d11c','d11d') if refit else ('c0','d1a','d1b','d1c','d1d')
    frozen = OUT/(STEM+'d1c.json') if refit else BASE.parent/'rc9c'/(STEM+'cposition.json')
    old = json.loads(frozen.read_text())['rows']
    control = {30:camera(old), 200:np.load(frozen.with_suffix('.npy'))}
    refs = {rate: references(a[:,0].astype('int64')) for rate,a in control.items()}
    results, events, intervals = [], [], []
    audits = []
    for group in groups:
        schedule = 'd1c' if refit else group
        path = folder / (STEM+group+'.json')
        data = json.loads(path.read_text())
        s, rows = data['summary'], data['rows']
        assert len(rows)==931 and s['searches']==32 and s['refit_window_s']==4
        assert s['start_s']==START[schedule] and s['variant']==group
        if refit:
            assert s['refit_enabled']==(group!='d11b')
            if group=='d11b':
                assert s['refits']==0
            if group in ('d11c','d11d'):
                assert sum(e['selected'] for e in s['refit_events'])==s['refits']
            for event in s['refit_events']:
                if group=='d11c' and not event.get('seed_failed'):
                    num = sum(r.get('position_update',{}).get('reason')=='accepted'
                              for r in rows if (r['timestamp_us']-rows[0]['timestamp_us'])*1e-6 < event['t'])
                    assert event['replayed']+event['rejected']==num
                audits.append(dict(group=group,**{key:event.get(key,'') for key in
                    ('t','method','selected','replayed','rejected','dv_mps','normal_failed','seed_failed')}))
        assert [r['frame'] for r in rows]==[r['frame'] for r in old]
        cam = camera(rows)
        dense = np.load(path.with_suffix('.npy'))
        assert np.all(np.diff(dense[:,0])==5000)
        _,i,j = np.intersect1d(cam[:,0],dense[:,0],return_indices=True)
        np.testing.assert_allclose(cam[i],dense[j],atol=1e-7,rtol=0)
        t = (cam[:,0]-cam[0,0])*1e-6
        accepted = np.zeros(len(t),bool)
        for k,r in enumerate(rows):
            assert 'flow_update' not in r
            u = r.get('position_update',{})
            accepted[k] = u.get('reason')=='accepted'
            if accepted[k]:
                assert k%30 and r['status']=='ok' and t[k]>START[schedule]
                np.testing.assert_allclose(u['weight'],weight_at(schedule,t[k],4.))
            if t[k]<4.05:
                events.append(dict(group=group,frame=r['frame'],time_s=t[k],
                    map_result=r.get('map_result',''),refits_so_far=r.get('refits',''),
                    rejected_refits=r.get('rejected_refits',''),tracking=r['status'],
                    reason=u.get('reason',''),weight=u.get('weight',''),nis=u.get('nis',''),
                    correction_m=u.get('dp_m',''),error_m=np.linalg.norm(r['error_enu']),
                    pnp_camera_error_m=r.get('camera_error_m','')))
        assert int(accepted.sum())==s['position']['accepted']
        first = np.flatnonzero(accepted)[0]
        for rate,stream in ((30,cam),(200,dense)):
            assert np.isfinite(stream).all()
            np.testing.assert_array_equal(stream[:,0],control[rate][:,0])
            before = (stream[:,0]<cam[30 if refit else first,0]) | (group==groups[0])
            np.testing.assert_allclose(stream[before],control[rate][before],atol=1e-7,rtol=0)
            ref,vel = refs[rate]
            m = summarize(group,rate,stream,ref,vel)
            e = np.linalg.norm(stream[:,1:4]-ref, axis=1)
            early = stream[:,0]-stream[0,0]<4000000
            m.update(start_s=START[schedule], first_update_s=t[first],
                     early_rmse_m=np.sqrt(np.mean(e[early]**2)),late_peak_m=e[~early].max(),
                     early_updates=accepted[t<4].sum(),updates=accepted.sum(),
                     update_hz=accepted.sum()/t[-1],refits=s['refits'],
                     map_accepts=sum(r.get('map_result')=='accepted' for r in rows),
                     cached_replay_s=s['wall_s'])
            if refit:
                for label, mask in [('early',t<4),('late',t>=4)]:
                    idx=np.flatnonzero(mask & accepted)
                    errors=[rows[k]['camera_error_m'] for k in idx]
                    m[label+'_accepted_pnp_camera_rmse_m']=np.sqrt(np.mean(np.square(errors)))
            results.append(m)
            if rate==30:
                np.testing.assert_allclose(m['rmse_m'],s['nav']['rmse'],atol=1e-7)
                for second in range(4):
                    ix=(t>=second)&(t<second+1)
                    intervals.append(dict(group=group,start_s=second,frames=ix.sum(),
                        updates=accepted[ix].sum(),rmse_m=np.sqrt(np.mean(e[ix]**2)),
                        peak_m=e[ix].max(),velocity_rmse_mps=np.sqrt(np.mean(
                            np.sum((stream[ix,4:]-vel[ix])**2,axis=1)))))
            print(group,rate,*(round(m[k],4) for k in ('early_rmse_m','rmse_m',
                'position_after4s_m','peak_m','p95_m','rate_5m','rate_10m','early_updates','refits')))
    save('comparison.csv',results,folder)
    save('startup_frames.csv',events,folder)
    save('startup_intervals.csv',intervals,folder)
    if audits:
        save('refit_events.csv',audits,folder)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--refit',action='store_true',help='score D1.1 against D1-C')
    main(parser.parse_args().refit)
