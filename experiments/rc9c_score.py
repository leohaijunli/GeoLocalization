"""Compare three closed-loop LTC water replays on identical clocks."""
import csv
import json
import numpy as np
from experiments.rc9b_score import OUT as BASE, references, summarize

OUT = BASE.parent / 'rc9c'


def save(name, rows):
    with (OUT / name).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    stats, intervals = [], []
    clocks = {}
    for name in ('bcontrol', 'bvelocity', 'cposition'):
        folder = OUT if name == 'cposition' else BASE
        path = folder / f'water_31s_30hz_fixed_{name}.json'
        data = json.loads(path.read_text())
        rows = data['rows']
        summary = data['summary']
        assert len(rows) == 931 and summary['searches'] == 32
        assert all(r.get('trigger') for r in rows[::30])
        camera = np.array([[r['timestamp_us'], *r['body'], *r['velocity']] for r in rows])
        dense = np.load(path.with_suffix('.npy'))
        assert len(dense) in (6200,6201) and np.all(np.diff(dense[:,0]) == 5000)
        _, i, j = np.intersect1d(camera[:,0], dense[:,0], return_indices=True)
        np.testing.assert_allclose(camera[i], dense[j], atol=1e-7, rtol=0)
        if name == 'bcontrol':
            control = camera
        if name == 'cposition':
            assert not any('flow_update' in r for r in rows)
            first = next(k for k,r in enumerate(rows)
                         if r.get('position_update',{}).get('reason') == 'accepted')
            np.testing.assert_allclose(camera[:first], control[:first], atol=1e-7, rtol=0)
        for rate, stream in ((30,camera), (200,dense)):
            assert np.isfinite(stream).all()
            if rate not in clocks:
                clocks[rate] = (stream[:,0], *references(stream[:,0].astype(np.int64)))
            stamps, truth, vel = clocks[rate]
            np.testing.assert_array_equal(stream[:,0], stamps)
            s = summarize(name,rate,stream,truth,vel)
            count = summary.get('position',summary.get('flow',{})).get('accepted',0)
            s.update(track_updates=count, track_update_hz=count/s['flight_s'],
                     map_accepted=sum(r.get('map_result')=='accepted' for r in rows),
                     cached_replay_s=summary['wall_s'])
            stats.append(s)
            if rate == 30:
                np.testing.assert_allclose(s['rmse_m'], summary['nav']['rmse'], atol=1e-7)
                for sec in range(31):
                    ix = slice(30*sec+1,30*sec+31)
                    def rms(a):
                        return np.sqrt(np.mean(np.sum(a[ix]**2, axis=1)))
                    intervals.append(dict(group=name,end_s=sec+1,
                        map_result=rows[ix][-1]['map_result'],
                        updates=sum(r.get('position_update', r.get('flow_update',{})).get('reason')
                                    == 'accepted' for r in rows[ix]),
                        position_rmse_m=rms(camera[:,1:4]-truth),
                        velocity_rmse_mps=rms(camera[:,4:]-vel)))
    save('comparison.csv', stats)
    save('intervals.csv', intervals)


if __name__ == '__main__':
    main()
