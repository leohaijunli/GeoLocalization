"""D3 diagnostic. Keep raw RANSAC masks fixed while varying pose initialization."""
import csv
import cv2
import numpy as np
from experiments.rc9d3 import OUT, BASE, CASE, HOME, load, tr, save, refine, LM, RANSAC


def four(u):
    # AP3P takes exactly four points. Spread them without looking at ground truth.
    chosen=[]
    d=np.linalg.norm(u-u.mean(0),axis=1)
    for _ in range(4):
        chosen.append(d.argmax())
        dist=np.linalg.norm(u-u[chosen[-1]],axis=1)
        d=dist if len(chosen)==1 else np.minimum(d,dist)
    return chosen


def main():
    cv2.setNumThreads(1)
    data=HOME/CASE
    cfg=load(data/'map.json')
    bounds=tuple(cfg['bounds_m'])
    cam=load(data/'camera.json')
    surface=tr.g.MapStore(data/'ortho.tif',data/'dsm.tif',expected_crs=tr.g.MAP_CRS,
        expected_bounds=bounds,expected_ortho_sha256=cfg['ortho']['sha256'],
        expected_dsm_sha256=cfg['dsm']['sha256']).load_surface()
    rows=load(BASE)['rows']
    stamps=np.array([r['timestamp_us'] for r in rows])
    ins=(HOME/'long_assets'/f'ins-slice-{CASE}.csv').read_text('ascii')
    ext=np.array(load(data/'extrinsics.json')['T_bc'])
    truth=tr.reference_at_keyframes(ins,stamps,ext,tr.height_transform(tr.OLD/tr.GEOID_NAME))[0]
    origin=np.array([*bounds[:2],0.])
    k,dist=np.array(cam['K']),np.array(cam['dist'])
    size=np.array([cam['width'],cam['height']])
    with (OUT/'pnp_frames.csv').open() as f:
        old={r['key']:r for r in csv.DictReader(f)}
    geo,results,points=[],[],[]
    with np.load(OUT/'correspondences.npz') as bank:
        for obs in load(OUT/'observations.json'):
            if obs['kind']!='map':
                continue
            key,i=obs['key'],obs['index']
            a=bank[key]
            z,valid=surface.heights(a[:,2:])
            x=np.column_stack((a[valid,2:],z))-origin
            u=np.ascontiguousarray(a[valid,:2],dtype=float)
            gate=obs['kw']['max_reproject_px']
            masks={}
            final={}
            for mode,flag in [('ap3p',cv2.SOLVEPNP_AP3P),('sqpnp',cv2.SOLVEPNP_SQPNP)]:
                ok,r,t,idx=RANSAC(x,u,k,dist,iterationsCount=2500,reprojectionError=gate,
                                  confidence=.999,flags=flag)
                assert ok
                masks[mode]=idx.ravel(),r,t
            ia,ib=[set(m[0]) for m in masks.values()]
            for mode,(idx,r,t) in masks.items():
                X,U=x[idx],u[idx]
                hull=cv2.convexHull(np.float32(U))
                sv=np.linalg.svd(X-X.mean(0),compute_uv=False)
                info=dict(key=key,frame=rows[i]['frame'],mask=mode,n=len(x),raw=len(idx),
                    common=len(ia&ib),jaccard=len(ia&ib)/len(ia|ib),
                    hull=cv2.contourArea(hull)/np.prod(size),
                    cells=len(np.unique(np.clip(np.floor(U*3/size),0,2),axis=0)),
                    centre=cv2.pointPolygonTest(hull,k[:2,2].tolist(),False)>=0,
                    dz_m=np.ptp(X[:,2]),std_z_m=X[:,2].std(),xyz_cond=sv[0]/sv[-1])
                def measure(label,rv,tv):
                    pred,j=cv2.projectPoints(x,rv,tv,k,dist)
                    e=np.linalg.norm(pred.reshape(-1,2)-u,axis=1)
                    centre=origin-cv2.Rodrigues(rv)[0].T@tv.ravel()
                    err=np.linalg.norm(centre-truth[i])
                    results.append(dict(key=key,frame=rows[i]['frame'],mask=mode,method=label,
                        error_m=err,median_raw_px=np.median(e[idx]),rms_raw_px=np.sqrt(np.mean(e[idx]**2)),
                        final_count=(e<=gate).sum(),median_final_px=np.median(e[e<=gate]) if (e<=gate).any() else ''))
                    if label in ('lm','huber','weighted'):
                        col=mode if label=='lm' else label
                        if old[key][col]:
                            np.testing.assert_allclose(err,float(old[key][col]),atol=1e-5,rtol=0)
                        final[col]=e
                    if label=='lm':
                        # Position Jacobian with rotation directions projected out.
                        local=X@cv2.Rodrigues(rv)[0].T+tv.ravel()
                        J=cv2.projectPoints(local,np.zeros(3),np.zeros(3),k,dist)[1][:,:6]
                        A,B=J[:,:3],J[:,3:]
                        S=np.linalg.svd(B-A@np.linalg.lstsq(A,B,rcond=None)[0],compute_uv=False)
                        info.update(pos_cond=S[0]/S[-1],weak_m_per_px=1/S[-1])
                    return centre
                measure('ransac',r,t)
                measure('lm',*LM(X,U,k,dist,r.copy(),t.copy()))
                if mode=='sqpnp':
                    for label in ('huber','weighted'):
                        measure(label,*refine(X,U,k,dist,r.copy(),t.copy(),label=='weighted'))
                geo.append(info)
                picks=four(U)
                for label,flag in [('ap3p4',cv2.SOLVEPNP_AP3P),('epnp',cv2.SOLVEPNP_EPNP),
                                   ('sqpnp',cv2.SOLVEPNP_SQPNP)]:
                    xx,uu=(X[picks],U[picks]) if label=='ap3p4' else (X,U)
                    ok,rv,tv=cv2.solvePnP(xx,uu,k,dist,flags=flag)
                    if label=='ap3p4':
                        rng=np.random.default_rng(i)
                        retries=0
                        while not ok and retries<32:
                            subset=rng.choice(len(U),4,replace=False)
                            ok,rv,tv=cv2.solvePnP(X[subset],U[subset],k,dist,flags=flag)
                            retries+=1
                        info['ap3p_retries']=retries
                    if not ok:
                        print('Unsolved',key,mode,label)
                        continue
                    measure(label,rv,tv)
                    measure(label+'_lm',*LM(X,U,k,dist,rv.copy(),tv.copy()))
                    measure(label+'_long',*LM(X,U,k,dist,rv,tv,
                            criteria=(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,300,1e-12)))
            for n,p in enumerate(u):
                points.append(dict(key=key,index=np.flatnonzero(valid)[n],u=p[0],v=p[1],height_m=z[n],
                    raw_ap3p=int(n in ia),raw_sqpnp=int(n in ib),**{m+'_px':e[n] for m,e in final.items()}))
    for name,records in [('mask_geometry',geo),('fixed_inlier_poses',results),('mask_points',points)]:
        save(name+'.csv',records,OUT)
    print('Verified',len(geo)//2,'map epochs')
    for r in geo+results:
        if r['key'] in ('map_1830','map_1860'):
            print(*[round(float(v),4) if isinstance(v,(float,np.floating)) else v for v in r.values()])


if __name__=='__main__':
    main()
