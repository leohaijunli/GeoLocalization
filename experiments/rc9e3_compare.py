"""Water holdout comparisons. Fixed timestamps, position frames and IMU grids."""
import numpy as np
from experiments.rc9e2 import CASE,ROOT,FILE,validate,e,read
from experiments.rc9d1_score import save


def rms(a):
    return float(np.sqrt(np.mean(np.square(a))))


def main():
    baseline=validate()
    frames=[]
    full=[]
    stats=[]
    for label in ('cache','E3-A','E3-B','E3-C'):
        folder=ROOT/label
        protocol=e.src.load(folder/'protocol.json')
        assert protocol['baseline']==baseline['baseline'] and protocol['files']==baseline['files']
        data=e.src.load(folder/FILE)
        rows=data['rows']
        summary=data['summary']
        assert not summary['known_start'] and summary['experiment']==('rc9e1' if label=='cache' else label)
        assert len(rows)==931 and summary['searches']==32
        name='E2' if label=='cache' else label
        ts=np.array([r['timestamp_us'] for r in rows])
        if not frames:
            frames=[dict(frame=r['frame'],timestamp_us=r['timestamp_us'],seconds=(r['timestamp_us']-ts[0])*1e-6) for r in rows]
        np.testing.assert_array_equal(ts,[r['timestamp_us'] for r in frames])
        np.testing.assert_array_equal(np.load((folder/FILE).with_suffix('.npy'))[:,0],np.arange(ts[0],ts[-1],5000))
        err=np.array([r['error_enu'] for r in rows])
        d=np.linalg.norm(err,axis=1)
        for f,r,dist in zip(frames,rows,d,strict=True):
            assert r['frame']==f['frame']
            f[name+'_error_m']=dist
            f[name+'_map']=r.get('map_result','')
        for m in read(folder/(CASE.name+'_metrics.csv')):
            if int(m['grid_hz'])==30:
                np.testing.assert_allclose(float(m['rmse_m']),rms(d))
                assert int(m['pair_misses'])==sum(int(r['missing_pairs']) for r in read(folder/'attitude_audit.csv'))
            full.append(dict(method=name,**m))
        lk=[r['camera_error_m'] for r in rows if 'camera_error_m' in r]
        stats.append(dict(method=name,first5_m=rms(d[:150]),later_m=rms(d[150:]),end_m=d[-1],
            bias_e=err[:,0].mean(),bias_n=err[:,1].mean(),bias_u=err[:,2].mean(),
            key_xy_rmse=rms(np.linalg.norm(err[::30,:2],axis=1)),key_3d_rmse=rms(d[::30]),
            key_3d_peak=max(d[::30]),lk_count=len(lk),lk_camera_rmse=rms(lk) if lk else None))
    save('e3_navigation.csv',full,ROOT)
    save('e3_diagnostics.csv',stats,ROOT)
    save('e3_frames.csv',frames,ROOT)
    gravity=read(ROOT/'E3-C'/'gravity.csv')
    np.testing.assert_allclose([float(r['time']) for r in gravity],np.arange(.25,31,.25))
    print('Gravity accepted',sum(int(r['accepted']) for r in gravity),'of',len(gravity))
    for label in ('E3-B','E3-C'):
        a=np.loadtxt(ROOT/label/'attitude_errors.csv',delimiter=',',skiprows=1)
        np.testing.assert_array_equal(a[:,0],ts)
        print(label,'attitude RMSE',np.sqrt(np.mean(a[:,1:]**2,axis=0)))

if __name__=='__main__':
    main()
