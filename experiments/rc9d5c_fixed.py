"""Compare frozen D3 map and LK observations using identical inputs and gates."""
from unittest.mock import patch
import csv
import cv2
import numpy as np
from experiments.rc9d3 import HOME,CASE,OUT,BASE,tr,matcher,load,save,solver
from experiments.rc9d5c import Attitude,refine


def main(engine=None,beta=.033):
    cv2.setNumThreads(1)
    data=HOME/CASE
    cfg=load(data/'map.json')
    bounds=tuple(cfg['bounds_m'])
    cam=load(data/'camera.json')
    surface=tr.g.MapStore(data/'ortho.tif',data/'dsm.tif',expected_crs=tr.g.MAP_CRS,
        expected_bounds=bounds,expected_ortho_sha256=cfg['ortho']['sha256'],
        expected_dsm_sha256=cfg['dsm']['sha256']).load_surface()
    stamps=np.array([r['timestamp_us'] for r in load(BASE)['rows']])
    ext=load(data/'extrinsics.json')
    path=HOME/'long_assets'/f'ins-slice-{CASE}.csv'
    mode='d5c'
    if engine:
        from experiments.rc9d5d import ImuAttitude,name
        att=ImuAttitude(engine,beta=beta)
        mode=name(engine,beta)+'_ground'
    else:
        att=Attitude(path,ext)
    obs=load(OUT/'observations.json')
    with (OUT/'pnp_frames.csv').open() as f:
        baseline={r['key']:r for r in csv.DictReader(f)}
    estimates=[]
    with np.load(OUT/'correspondences.npz') as bank:
        for r in obs:
            a=bank[r['key']]
            lk=r['kind']=='lk'
            body=att.body(stamps[r['index']])
            def lm(*args):
                return refine(*args,body,att.bc,lk)[:2]
            with solver('sqpnp' if lk else 'ap3p'),patch.object(cv2,'solvePnPRefineLM',lm):
                fit=matcher._solve_pnp_attempt(a[:,:2],a[:,2:],surface,cam,bounds,*r['args'],**r['kw'])
            pose=fit.pose
            if lk and pose is not None and not tr.agrees(tr.g.fv._pose_dict(pose),
                    {k:np.asarray(v) for k,v in r['prediction'].items()}):
                pose=None
            estimates.append(None if pose is None else pose.easting_northing_height)
    truth=tr.reference_at_keyframes(path.read_text('ascii'),stamps,np.array(ext['T_bc']),
        tr.height_transform(tr.OLD/tr.GEOID_NAME))[0]
    records=[]
    for r,p in zip(obs,estimates,strict=True):
        s=baseline[r['key']]['huber' if r['kind']=='lk' else 'ap3p']
        row=dict(key=r['key'],kind=r['kind'],baseline=float(s) if s else None)
        row[mode]=np.linalg.norm(p-truth[r['index']]) if p is not None else None
        records.append(row)
    methods=['baseline',mode]
    if engine:
        with (OUT/'d5c_fixed_frames.csv').open() as f:
            for r,c in zip(records,csv.DictReader(f),strict=True):
                if r['key']!=c['key']:
                    raise ValueError('D5-C frame mismatch')
                r['d5c']=float(c['d5c']) if c['d5c'] else None
        methods.append('d5c')
    save(mode+'_fixed_frames.csv',records,OUT)
    stats=[]
    for kind in ('map','lk'):
        rows=[r for r in records if r['kind']==kind]
        common=[r for r in rows if all(r[m] is not None for m in methods)]
        for m in methods:
            e=np.array([r[m] for r in common])
            stats.append(dict(kind=kind,mode=m,total=len(rows),valid=sum(r[m] is not None for r in rows),
                common=len(e),rmse=np.sqrt(np.mean(e**2)),median=np.median(e),p95=np.percentile(e,95),peak=e.max()))
            print(stats[-1])
    save(mode+'_fixed.csv',stats,OUT)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--engine',choices=['eskf','vqf','madgwick','johnson'])
    parser.add_argument('--beta',type=float,default=.005)
    args=parser.parse_args()
    main(args.engine,args.beta)
