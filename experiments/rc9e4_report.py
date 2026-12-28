"""Paired water and forest checks on original E3-B timestamps."""
import argparse
import numpy as np
from experiments.rc9e4 import CASES,OUT,src,save
from experiments.rc9e_report import read
from experiments.rc9d1_score import camera
from experiments.rc9b_score import references

def rms(a):
    return float(np.sqrt(np.mean(a*a)))

def report(key):
    case=CASES[key]
    root=OUT/case.name
    stem=case.name+'_30hz_fixed_d1c'
    seconds=len(case.frame_ids)-1
    grids={}
    truth={}
    metrics=[]
    segments=[]
    frames=[]
    missing={}
    values={}
    protocol=src.load(root/'E3-B'/'protocol.json')
    labels=['E3-B','E4-A','E4-B']
    for label in labels:
        folder=root/label
        p=src.load(folder/'protocol.json')
        assert all(p[k]==protocol[k] for k in ['baseline','files','case','preflight_bias_rad_s'])
        if label!='E3-B':
            assert p['parent']==protocol['runner'] and p['runner']==src.fingerprint(src.ROOT/'experiments/rc9e4.py')
            log=read(folder/'startup_prior.csv')
            assert len(log)==seconds*31+1
            assert all(int(r['active'])==(float(r['seconds'])<p['end_s']+(.001 if label=='E4-A' else -.001)) for r in log)
        data=src.load(folder/(stem+'.json'))
        s=data['summary']
        rows=data['rows']
        assert not s['known_start'] and s['experiment']==label and s['searches']==seconds+1
        if not frames:
            sem=src.read_rows(src.RAW/'semantic_coverage.csv','image_index',{r['frame'] for r in rows})
            for r in rows:
                share=sum(int(sem[r['frame']][k]) for k in src.FOREST_CODES)/src.PIXELS
                frames.append(dict(frame=r['frame'],timestamp_us=r['timestamp_us'],
                    seconds=(r['timestamp_us']-rows[0]['timestamp_us'])*1e-6,forest_fraction=share))
        m={int(r['grid_hz']):r for r in read(folder/(case.name+'_metrics.csv'))}
        for hz,stream in [(30,camera(rows)),(200,np.load(folder/(stem+'.npy')))]:
            ts=stream[:,0].astype(np.int64)
            np.testing.assert_array_equal(ts,grids.setdefault(hz,ts))
            if hz not in truth:
                truth[hz]=references(ts,cache=src.HOME,case=case.name)[0]
            d=np.linalg.norm(stream[:,1:4]-truth[hz],axis=1)
            np.testing.assert_allclose([rms(d),max(d),np.percentile(d,95)],
                [float(m[hz][k]) for k in ['rmse_m','peak_m','p95_m']])
            metrics.append(dict(method=label,**m[hz],end_m=d[-1]))
            if hz==30:
                values[label]=d
                for f,r,x in zip(frames,rows,d,strict=True):
                    assert f['frame']==r['frame']
                    f[label+'_error_m']=x
                    f[label+'_map']=r.get('map_result','')
        audit=[r for r in read(folder/'attitude_audit.csv') if r['stage']=='map']
        missing[label]=np.array([int(r['missing_pairs']) for r in audit])
        assert missing[label].sum()==s['pair_misses']
        for f,r in zip(frames[::30],audit,strict=True):
            assert f['timestamp_us']==int(r['timestamp_us'])
            f[label+'_missing_pairs']=int(r['missing_pairs'])
        print(label,'misses',[(i,int(v)) for i,v in enumerate(missing[label]) if v])
    idx=np.arange(len(frames))
    complete=(sum(missing.values())==0)
    masks={'0-5s':idx<150,'5-10s':(idx>=150)&(idx<300),'6-8s':(idx>=180)&(idx<240),
           '10s-end':idx>=300,'1Hz':idx%30==0,'1Hz-complete':(idx%30==0)&complete[idx//30]}
    if key=='forest':
        masks['forest95']=np.array([f['forest_fraction']>=.95 for f in frames])
    for group,mask in masks.items():
        for label,d in values.items():
            a=d[mask]
            segments.append(dict(group=group,method=label,n=len(a),rmse_m=rms(a),peak_m=max(a),
                p95_m=np.percentile(a,95),hits_5m=sum(a<=5),hits_10m=sum(a<=10)))
    save('e4_metrics.csv',metrics,root)
    save('e4_segments.csv',segments,root)
    save('e4_frames.csv',frames,root)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('case',choices=CASES)
    report(parser.parse_args().case)
