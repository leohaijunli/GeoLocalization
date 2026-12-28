"""D3 PnP trials on fixed matches and optional live D1-C feedback."""
import argparse
from contextlib import contextmanager
from unittest.mock import patch
import cv2
import numpy as np
from experiments.rc9d3_capture import OUT,BASE,CASE,FILE
from experiments import rc9a2 as tr,rc9a3 as replay
from experiments.ltc_long_download import HOME,load
from experiments.rc9d1_score import save
from trailfix.core import matcher

MODES=('ap3p','sqpnp','huber','weighted')
RANSAC=cv2.solvePnPRansac
LM=cv2.solvePnPRefineLM


def refine(xyz,uv,k,dist,rvec,tvec,weighted):
    """Huber IRLS on LM inliers, optionally whitened by projected point covariance."""
    rv,tv=LM(xyz,uv,k,dist,rvec,tvec)
    # Translate world coordinates near the points to improve the normal equations.
    centre=xyz.mean(axis=0)
    x=xyz-centre
    p=np.r_[rv.ravel(),tv.ravel()+cv2.Rodrigues(rv)[0]@centre]
    def linearize(v):
        y,j=cv2.projectPoints(x,v[:3],v[3:],k,dist)
        return y.reshape(-1,2)-uv.reshape(-1,2),j[:,:6].reshape(-1,2,6)
    for _ in range(8):
        e,j=linearize(p)
        # 2 px image sigma and 4 px robust transition in the unweighted branch.
        W=np.broadcast_to(np.eye(2)/4,(len(x),2,2)).copy()
        if weighted:
            # Working uncertainty assumptions, not a survey accuracy claim.
            # DSM sigma follows the value used for the D1-C information matrix.
            a=(j[:,:,3:]@cv2.Rodrigues(p[:3])[0])*np.array([.5,.5,1.5])
            W=np.linalg.inv(4*np.eye(2)+a@a.transpose(0,2,1))
        def measure(res):
            d=np.sqrt(np.maximum(0,np.einsum('ni,nij,nj->n',res,W,res)))
            return np.where(d<=2,.5*d*d,2*d-2).sum(),d
        cost,d=measure(e)
        w=W*np.minimum(1,2/np.maximum(d,1e-8))[:,None,None]
        jw=j.transpose(0,2,1)@w
        h=(jw@j).sum(axis=0)
        b=np.einsum('nki,ni->k',jw,e)
        step=np.linalg.solve(h+1e-7*np.diag(np.maximum(1,np.diag(h))),b)
        if not np.isfinite(step).all() or np.linalg.norm(step)<1e-8:
            break
        for scale in (1.,.5,.25,.125):
            trial=p-scale*step
            if measure(linearize(trial)[0])[0]<cost:
                p=trial
                break
        else:
            break
    return p[:3].copy().reshape(3,1),(p[3:]-cv2.Rodrigues(p[:3])[0]@centre).reshape(3,1)


@contextmanager
def solver(mode):
    if mode=='lk_huber':
        original=tr._solve_pnp_attempt
        def tracked(*args,**kw):
            with solver('huber'):
                return original(*args,**kw)
        with patch.object(tr,'_solve_pnp_attempt',tracked):
            yield
        return
    if mode not in MODES:
        raise ValueError(mode)
    def ransac(*args,**kw):
        if mode!='ap3p':
            kw['flags']=cv2.SOLVEPNP_SQPNP
        return RANSAC(*args,**kw)
    def lm(*args):
        return refine(*args,weighted=mode=='weighted') if mode in ('weighted','huber') else LM(*args)
    with patch.object(cv2,'solvePnPRansac',ransac),patch.object(cv2,'solvePnPRefineLM',lm):
        yield


def frozen():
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
    observations=load(OUT/'observations.json')
    with np.load(OUT/'correspondences.npz') as bank:
        points={r['key']:bank[r['key']] for r in observations}
    poses={}
    for mode in MODES:
        with solver(mode):
            arr=np.full((len(observations),3),np.nan)
            for i,r in enumerate(observations):
                a=points[r['key']]
                fit=matcher._solve_pnp_attempt(a[:,:2],a[:,2:],surface,cam,bounds,*r['args'],**r['kw'])
                if mode=='ap3p':
                    assert fit.reason==r['before'],r['key']
                    if r['xyz'] is not None:
                        np.testing.assert_allclose(fit.pose.easting_northing_height,r['xyz'],atol=1e-5,rtol=0)
                if fit.pose is None:
                    continue
                if r['kind']=='lk':
                    prior={k:np.asarray(v) for k,v in r['prediction'].items()}
                    if not tr.agrees(tr.g.fv._pose_dict(fit.pose),prior):
                        continue
                arr[i]=fit.pose.easting_northing_height
            poses[mode]=arr
            print(mode,'solved',np.isfinite(arr[:,0]).sum(),flush=True)
    # INS is evaluated only after all candidate estimates have been generated.
    ins=(HOME/'long_assets'/f'ins-slice-{CASE}.csv').read_text('ascii')
    ext=np.array(load(data/'extrinsics.json')['T_bc'])
    truth=tr.reference_at_keyframes(ins,stamps,ext,tr.height_transform(tr.OLD/tr.GEOID_NAME))[0]
    indices=np.array([r['index'] for r in observations])
    kind=np.array([r['kind'] for r in observations])
    errors={m:np.linalg.norm(p-truth[indices],axis=1) for m,p in poses.items()}
    common=np.all(np.isfinite(list(errors.values())),axis=0)
    stats=[]
    for group in ('map','lk'):
        for period,mask in [('all',indices>=0),('first20',indices<600),('later',indices>=600)]:
            mask=mask&(kind==group)
            if not (mask&common).any():
                continue
            for m,e in errors.items():
                d=e[mask&common]
                valid=e[mask&np.isfinite(e)]
                entry=dict(group=group,period=period,mode=m,attempts=mask.sum(),valid=len(valid),
                    common=len(d),common_rmse_m=np.sqrt(np.mean(d*d)),common_peak_m=d.max(),
                    common_p95_m=np.percentile(d,95),valid_rmse_m=np.sqrt(np.mean(valid**2)),
                    valid_peak_m=valid.max(),hits5=(valid<=5).sum(),hits10=(valid<=10).sum())
                stats.append(entry)
                print(group,period,m,len(valid),len(d),round(entry['common_rmse_m'],4),
                      round(entry['valid_peak_m'],3))
    save('pnp_comparison.csv',stats,OUT)
    save('pnp_frames.csv',[dict(key=r['key'],frame=rows[r['index']]['frame'],
        pairs=len(points[r['key']]),**{m:e[i] if np.isfinite(e[i]) else '' for m,e in errors.items()})
        for i,r in enumerate(observations)],OUT)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--live',choices=MODES+('lk_huber',))
    args=parser.parse_args()
    if args.live:
        with solver(args.live):
            replay.run(30,'fixed',65,'d1c',long_case=CASE,output_dir=OUT/args.live)
    else:
        frozen()
