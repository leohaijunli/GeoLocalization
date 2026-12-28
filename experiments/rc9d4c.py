"""D4C single-factor trials. All modes retain the D4A covariance handoff."""
import argparse
from unittest.mock import patch
import cv2
import numpy as np
from experiments.rc9d4a import Startup,compare,solver,replay,OUT,CASE,HOME,load
from experiments.rc9d3 import matcher,save
from experiments.geofusion import fv

MODES=('d4c1','d4c2','d4c4','d4c_ins0')


def refine_tile(search,gray,refs,model,surface,cam,bounds,kw,turns):
    eligible={id(r) for r in refs}
    best=None
    for query,ref,(src,dst) in search.pairs.data.values():
        if id(ref) not in eligible or id(query) not in turns or len(src)<12:
            continue
        _,mask=cv2.findHomography(src,dst-dst.mean(0),cv2.RANSAC,6.)
        if mask is None:
            continue
        n=int(mask.sum())
        if n>=max(12,.2*len(src)) and (best is None or n>best[0]):
            best=n,turns[id(query)],np.median(dst[mask.ravel()>0],axis=0)
    if best is None:
        return None,None,dict(action='no_coarse')
    count,turn,center=best
    aff=search.affine
    px,py=(~aff)*tuple(center)
    h,w=search.image.shape
    n=round(550/aff.a)
    u,v=int(np.clip(round(px-n/2),0,w-n)),int(np.clip(round(py-n/2),0,h-n))
    query=model.features(gray,672,turn)
    ref=model.features(search.image[v:v+n,u:u+n],960)
    ref.xy=np.column_stack(aff*(ref.xy[:,0]+.5+u,ref.xy[:,1]+.5+v))
    src,dst=model.pairs(query,ref)
    fit=matcher._solve_pnp_attempt(src,dst,surface,cam,bounds,kw['minimum_inliers'],
        min_inlier_ratio=.2,max_median_px=7.,min_hull=.06,min_cells=3,max_reproject_px=8.,
        allow_partial_geometry=True,enforce_geometry_gate=False,strict_partial_reference=True,
        min_pos_rank=kw['min_pos_rank'],max_obs_pos_sigma_m=50.,compute_info=True,dsm_sigma_m=kw['dsm_sigma_m'])
    ok=fit.pose is not None and fit.pose.geometry_ok
    log=dict(action='high' if ok else 'fallback',turn=turn,coarse=count,pairs=len(src),inliers=fit.count,
             hull=fit.hull_fraction,reason=fit.reason,center_e=center[0],center_n=center[1])
    return (fv._pose_dict(fit.pose) if ok else None),(src,dst),log


def run(mode):
    window=Startup()
    window.name=mode
    window.handoff=True
    original=replay.Capture.visual_row
    log=[]
    def visual(self,frame,gray,refs,model,surface,cam,bounds,**kw):
        index=self.count
        args=(self,frame,gray,refs,model,surface,cam,bounds)
        if mode in ('d4c4','d4c_ins0'):
            from experiments.rc9d4c_attitude import constrain
            return constrain(mode,original,args,kw,log)
        if index>(0 if mode=='d4c1' else 5):
            return original(*args,**kw)
        turns={}
        features=model.features
        def watch(image,edge,turn=0):
            f=features(image,edge,turn)
            if edge==fv.QUERY_MODEL_PX and image.shape==gray.shape:
                turns[id(f)]=turn
            return f
        with patch.object(model,'features',watch):
            row=original(*args,**kw)
        pose,pairs,info=refine_tile(self,gray,refs,model,surface,cam,bounds,kw,turns)
        if pairs is not None:
            row['pairs_evaluated']+=1
        if pose is not None:
            self.seeds[frame['frame']]=pairs
            row.update(camera_pose=pose,status='visual_fix',candidates=[],max_pnp_inliers=pose['inliers'])
        log.append(dict(frame=frame['frame'],**info))
        print(mode,log[-1],flush=True)
        return row
    with solver('lk_huber'),patch.object(replay.Capture,'visual_row',visual):
        replay.run(30,'fixed',65,'d1c',long_case=CASE,output_dir=OUT/mode,window=window)
    keys=dict.fromkeys(k for row in log for k in row)
    save('actions.csv',[{**keys,**r} for r in log],OUT/mode)
    compare(mode)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=MODES)
    run(parser.parse_args().mode)
