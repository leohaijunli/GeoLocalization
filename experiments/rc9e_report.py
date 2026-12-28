"""Paired water metrics at historical 1 Hz and original camera/IMU clocks."""
import argparse
import csv
import numpy as np
from experiments.rc9e import OUT,src,freeze
from experiments.rc9d1_score import save
from lab.ltc.ltc_forest_score import parse_reference,error_stats

def read(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def report(mode='cache'):
    case=src.WATER_LONG.name
    folder=OUT/case/mode
    protocol=src.load(folder/'protocol.json')
    assert protocol['baseline']==freeze()
    data=src.load(folder/f'{case}_30hz_fixed_d1c.json')
    assert data['summary']['experiment']=='rc9e1' and not data['summary']['known_start']
    rows=data['rows'][::30]
    prior=[r for r in read(src.ROOT/'runs/rc8_3d/frames_3d.csv') if r['case']==case]
    stamps=np.array([r['timestamp_us'] for r in rows])
    assert len(rows)==len(prior)==32
    assert all(r['frame']==int(p['frame']) and r['timestamp_us']==int(p['timestamp_us'])
               for r,p in zip(rows,prior))
    ins=src.HOME/'long_assets'/f'ins-slice-{case}.csv'
    coords,_=parse_reference(ins.read_text('ascii'),stamps)
    archive=src.load(src.ROOT/'runs/real/ablation_rc5_v1/stage13'/f'{case}.json')
    assert archive['archive_match'] and archive['frames']==archive['outputs']==32
    result=[dict(method='Stage 13.3 archive',dimension='XY',count=32,
                 **{k:archive[k] for k in ('median_m','rmse_m','p95_m','max_m')},hits_5_10_25=archive['within'])]
    for label,errors in [('RC8',np.array([[float(r[k+'_error_m']) for k in ('east','north','up')] for r in prior])),
                         ('RC9-E2',np.array([r['error_enu'] for r in rows]))]:
        for axes,n in [('XY',2),('3D',3)]:
            err=np.linalg.norm(errors[:,:n],axis=1)
            if axes=='XY':
                if label=='RC9-E2':
                    err=np.linalg.norm(np.array([r['body'][:2] for r in rows])-coords,axis=1)
                err=np.array([round(float(v),2) for v in err])
            result.append(dict(method=label,dimension=axes,count=len(err),**error_stats(err),
                               hits_5_10_25='/'.join(str(sum(err<=k)) for k in (5,10,25))))
    save('paired_1hz.csv',result,folder)
    audit=read(folder/'attitude_audit.csv')
    sem=src.read_rows(src.RAW/'semantic_coverage.csv','image_index',set(src.WATER_LONG.frame_ids))
    water={k:(int(r['511'])+int(r['512']))/src.PIXELS for k,r in sem.items()}
    maps=[r for r in audit if r['stage']=='map']
    assert len(maps)==32 and sum(int(r['missing_pairs']) for r in maps)==data['summary']['pair_misses']
    save('anchor_audit.csv',[dict(frame=r['frame'],timestamp_us=r['timestamp_us'],
        water_fraction=water[r['frame']],
        missing_pairs=a['missing_pairs'],map_pose=a['pose'],result=r['map_result'],
        rc8_3d_m=p['spatial_m'],rc9e2_3d_m=np.linalg.norm(r['error_enu']))
        for r,p,a in zip(rows,prior,maps,strict=True)],folder)
    print(result)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--live',action='store_true')
    report('live' if parser.parse_args().live else 'cache')
