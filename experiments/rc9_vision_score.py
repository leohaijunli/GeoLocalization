"""Compare time-aligned body positions. Missing solutions fail each distance test."""
import csv
import json
import numpy as np
from experiments.rc9b_score import references, OUT as BASE

OUT = BASE.parent / 'rc9vision'


def save(name, rows):
    with (OUT / name).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    vision = json.loads((OUT / 'vision.json').read_text())
    stamps = np.array([r['timestamp_us'] for r in vision], np.int64)
    assert len(stamps) == 931 and np.all(np.diff(stamps) > 0)
    truth, _ = references(stamps)
    errors = {}
    for name in ('vision', 'bcontrol', 'bvelocity'):
        rows = vision if name == 'vision' else json.loads(
            (BASE / f'water_31s_30hz_fixed_{name}.json').read_text())['rows']
        for a, b in zip(rows, vision, strict=True):
            assert a['frame'] == b['frame'] and a['timestamp_us'] == b['timestamp_us']
        errors[name] = np.array([r.get('body', [np.nan]*3) for r in rows]) - truth
        if name != 'vision':
            np.testing.assert_allclose(errors[name], [r['error_enu'] for r in rows], atol=1e-5)
            assert np.isfinite(errors[name]).all()
    dist = {k: np.linalg.norm(e, axis=1) for k, e in errors.items()}
    common = np.isfinite(dist['vision'])
    t = (stamps - stamps[0]) / 1e6
    idx = np.flatnonzero(common)
    print('max interval between fixes', np.diff(t[idx]).max(), 'first/last', t[idx[[0,-1]]])
    stats = []
    for grid, mask in [('all', np.ones(len(t), bool)), ('common', common)]:
        for k, e in errors.items():
            valid = mask & np.isfinite(dist[k])
            d = dist[k][valid]
            h = np.linalg.norm(e[valid,:2], axis=1)
            row = dict(grid=grid, method=k, total=mask.sum(), valid=len(d),
                       availability=len(d)/mask.sum(), rmse_m=np.sqrt(np.mean(d*d)),
                       peak_m=d.max(), p95_m=np.percentile(d,95),
                       cep50_m=np.median(h), cep95_m=np.percentile(h,95))
            for limit in (5,10,25):
                row[f'within_{limit}m'] = (d <= limit).sum()/mask.sum()
            for axis, v in zip('enu', np.sqrt(np.mean(e[valid]**2, axis=0))):
                row[f'rmse_{axis}_m'] = v
            stats.append(row)
    save('comparison.csv', stats)
    save('frames.csv', [dict(frame=r['frame'], timestamp_us=r['timestamp_us'], seconds=t[i],
        source=r['source'], flow=r.get('flow',''), map_result=r.get('map_result',''),
        **{k+'_3d_m': v[i] if np.isfinite(v[i]) else '' for k,v in dist.items()})
        for i,r in enumerate(vision)])


if __name__ == '__main__':
    main()
