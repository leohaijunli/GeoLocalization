"""Paired 65 s forest regression. Compare both grids and actual LTC land cover."""
import numpy as np
from experiments.rc9e3_forest import CASE, ROOT, NEW, OLD, FILE, WATER, src, read, save, validate
from experiments.rc9b_score import references
from experiments.rc9d1_score import camera

def report():
    check=validate()
    water=src.load(WATER)
    forest=src.load(NEW/'protocol.json')
    assert all(forest[k]==water[k] for k in water if k not in ('case','files'))
    assert forest['files']==check['files']
    frames=[]
    results=[]
    grids={}
    truth={}
    missing={}
    for label,folder in [('E2',OLD),('E3-B',NEW)]:
        run=src.load(folder/FILE)
        rows=run['rows']
        assert run['summary']['case']==CASE.name and not run['summary']['known_start']
        assert len(rows)==1951 and [r['frame'] for r in rows[::30]]==list(CASE.frame_ids)
        if not frames:
            sem=src.read_rows(src.RAW/'semantic_coverage.csv','image_index',{r['frame'] for r in rows})
            for r in rows:
                share=sum(int(sem[r['frame']][k]) for k in src.FOREST_CODES)/src.PIXELS
                frames.append(dict(frame=r['frame'],timestamp_us=r['timestamp_us'],
                    seconds=(r['timestamp_us']-rows[0]['timestamp_us'])*1e-6,forest_fraction=share))
        metrics={int(m['grid_hz']):m for m in read(folder/(CASE.name+'_metrics.csv'))}
        for hz,stream in [(30,camera(rows)),(200,np.load((folder/FILE).with_suffix('.npy')))]:
            stamps=stream[:,0].astype(np.int64)
            np.testing.assert_array_equal(stamps,grids.setdefault(hz,stamps))
            assert len(stamps)==65*hz+1 and np.isfinite(stream).all()
            if hz not in truth:
                truth[hz]=references(stamps,cache=src.HOME,case=CASE.name)[0]
            error=np.linalg.norm(stream[:,1:4]-truth[hz],axis=1)
            m=metrics[hz]
            np.testing.assert_allclose([np.sqrt(np.mean(error**2)),error.max(),np.percentile(error,95)],
                 [float(m[k]) for k in ('rmse_m','peak_m','p95_m')],rtol=1e-8)
            results.append(dict(method=label,**m,end_m=error[-1]))
            if hz==30:
                for f,row,x in zip(frames,rows,error,strict=True):
                    assert f['frame']==row['frame'] and f['timestamp_us']==row['timestamp_us']
                    f[label+'_error_m']=x
                    f[label+'_map']=row.get('map_result','')
        audit=[r for r in read(folder/'attitude_audit.csv') if r['stage']=='map']
        assert len(audit)==66
        missing[label]=np.array([int(r['missing_pairs']) for r in audit])
        assert missing[label].sum()==int(metrics[30]['pair_misses'])
        for f,r in zip(frames[::30],audit,strict=True):
            assert f['timestamp_us']==int(r['timestamp_us'])
            f[label+'_missing_pairs']=r['missing_pairs']
    masks={}
    fraction=np.array([r['forest_fraction'] for r in frames])
    idx=np.arange(len(frames))
    masks['forest_ge_95pct']=fraction>=.95
    masks['forest_lt_95pct']=fraction<.95
    masks['first_5s']=idx<150
    masks['after_5s']=idx>=150
    masks['anchors']=idx%30==0
    masks['anchors_both_cache_complete']=masks['anchors'] & ((missing['E2']+missing['E3-B'])[idx//30]==0)
    for a in range(0,65,10):
        b=min(a+10,65)
        masks[f'{a}-{b}s']=(idx>=a*30)&(idx<b*30+int(b==65))
    segments=[]
    for group,mask in masks.items():
        if not mask.any():
            continue
        for label in missing:
            d=np.array([f[label+'_error_m'] for f in frames])[mask]
            segments.append(dict(group=group,method=label,n=len(d),rmse_m=np.sqrt(np.mean(d*d)),
                peak_m=max(d),p95_m=np.percentile(d,95),rate_5m=np.mean(d<=5),rate_10m=np.mean(d<=10)))
    save('regression_metrics.csv',results,ROOT)
    save('regression_segments.csv',segments,ROOT)
    save('regression_frames.csv',frames,ROOT)
    for name,counts in missing.items():
        print(name,'missing',[(i,int(v)) for i,v in enumerate(counts) if v])

if __name__=='__main__':
    report()
