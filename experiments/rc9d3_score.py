"""Compare D1-C and D3 on identical timestamps without rewriting the baseline."""
import argparse
import csv
from unittest.mock import patch
import numpy as np
from experiments import rc9_long_score as scoring
from experiments.rc9d3_capture import BASE, CASE, FILE, OUT
from experiments.ltc_long_download import CASES, HOME, load
from experiments.rc9d1_score import camera, save
from experiments.rc9b_score import references


def compare(mode):
    candidate=OUT/mode
    with patch.object(scoring,'OUT',candidate):
        scoring.score(CASES['forest'])
    result=[]
    times={}
    for label,path in [('d1c',BASE),(mode,candidate/FILE)]:
        rows=load(path)['rows']
        with (path.parent/f'{CASE}_metrics.csv').open(encoding='utf-8-sig') as f:
            metrics={int(r['grid_hz']):r for r in csv.DictReader(f)}
        for hz,stream in [(30,camera(rows)),(200,np.load(path.with_suffix('.npy')))]:
            stamps=stream[:,0].astype(np.int64)
            np.testing.assert_array_equal(stamps,times.setdefault(hz,stamps))
            ref,_=references(stamps,cache=HOME,case=CASE)
            d=np.linalg.norm(stream[:,1:4]-ref,axis=1)
            early=stamps-stamps[0]<20_000_000
            stats=dict(method=label,**metrics[hz],end_m=d[-1])
            np.testing.assert_allclose(np.sqrt(np.mean(d*d)),float(stats['rmse_m']))
            for prefix,mask in [('first20',early),('later',~early)]:
                stats[prefix+'_count']=mask.sum()
                stats[prefix+'_rmse_m']=np.sqrt(np.mean(d[mask]**2))
                stats[prefix+'_peak_m']=d[mask].max()
                stats[prefix+'_sse_fraction']=np.sum(d[mask]**2)/np.sum(d*d)
            result.append(stats)
            print(label,hz,stats['first20_rmse_m'],stats['later_rmse_m'],stats['end_m'])
    save('navigation_comparison.csv',result,candidate)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--mode',default='lk_huber',choices=['lk_huber','sqpnp','huber','weighted','ap3p',
                                                            'd4a','d4a_known','d4a_cov','d4b','d4b_cov'])
    compare(parser.parse_args().mode)
