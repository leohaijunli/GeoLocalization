"""Compare RC9-E2 against the frozen water run on identical time grids."""
import numpy as np
from experiments.rc9e2 import e, CASE, ROOT, BASE, FILE, validate, read
from experiments.rc9d1_score import save

def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))

def report():
    manifest=validate()
    controls=e.src.load(BASE/FILE)['rows']
    times=[r['timestamp_us'] for r in controls]
    output=[]
    diagnostics=[]
    frames=[dict(frame=r['frame'],timestamp_us=t,seconds=(t-times[0])/1e6)
            for r,t in zip(controls,times,strict=True)]
    for label in ['cache','E2-A','E2-B','E2-D']:
        folder=ROOT/label
        protocol=e.src.load(folder/'protocol.json')
        assert protocol['baseline']==manifest['baseline'] and protocol['files']==manifest['files']
        data=e.src.load(folder/FILE)
        rows=data['rows']
        assert times==[r['timestamp_us'] for r in rows]
        assert [r['frame'] for r in controls]==[r['frame'] for r in rows]
        assert data['summary']['known_start'] is False
        assert data['summary']['experiment']==('rc9e1' if label=='cache' else label)
        dense=np.load((folder/FILE).with_suffix('.npy'))
        np.testing.assert_array_equal(dense[:,0],np.arange(times[0],times[-1],5000))
        audit=read(folder/'attitude_audit.csv')
        assert sum(int(r['missing_pairs']) for r in audit)==data['summary']['pair_misses']
        errors=np.array([r['error_enu'] for r in rows])
        d=np.linalg.norm(errors,axis=1)
        group='E2' if label=='cache' else label
        for row,v in zip(frames,d,strict=True):
            row[group+'_3d_m']=v
        for m in read(folder/(CASE.name+'_metrics.csv')):
            if int(m['grid_hz'])==30:
                np.testing.assert_allclose(float(m['rmse_m']),rms(d))
            output.append(dict(method=group,**m))
        lk=[r for r in rows if 'camera_error_m' in r]
        updates=[r['position_update'] for r in rows if 'position_update' in r]
        disabled=sum(r['reason']=='disabled' for r in updates)
        if label=='E2-D':
            assert disabled>0 and all(r['reason']!='accepted' for r in updates)
        else:
            assert disabled==0
        bias=errors.mean(0)
        diagnostics.append(dict(method=group,anchors=len(rows[::30]),
            horizontal_rmse_1hz_m=rms(np.linalg.norm(errors[::30,:2],axis=1)),
            rmse_1hz_m=rms(d[::30]),peak_1hz_m=max(d[::30]),
            first_m=d[0],end_m=d[-1],first5_rmse_m=rms(d[:150]),later_rmse_m=rms(d[150:]),
            bias_e_m=bias[0],bias_n_m=bias[1],bias_u_m=bias[2],
            mean_error_vector_m=np.linalg.norm(bias),centered_rmse_m=rms(np.linalg.norm(errors-bias,axis=1)),
            lk_valid=len(lk),lk_camera_rmse_m=rms([r['camera_error_m'] for r in lk]),
            lk_disabled=disabled))
    save('ablation_metrics.csv',output,ROOT)
    save('ablation_diagnostics.csv',diagnostics,ROOT)
    save('ablation_frames.csv',frames,ROOT)

if __name__=='__main__':
    report()
