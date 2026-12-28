"""Purely visual LTC water comparison. No IMU, logged poses, or filter feedback."""
from pathlib import Path
import json
from unittest.mock import patch
from collections import Counter
import numpy as np
import cv2
from experiments.rc9a3 import sample,prepare,CASE,CACHE,ROOT,Capture,QueryCache,g,read,EMPTY,replenish
from experiments.rc9a2 import scores
from experiments.rc9_tracking import MIN_INLIERS,_solve_pnp_attempt

OUT=g.ROOT/'runs/rc9vision'


def track(old,gray,tracks,surface,cam,bounds,t):
    tracks=tracks[t-tracks[:,4]<=3.001]
    if len(tracks)<MIN_INLIERS:
        return tracks,None,'few'
    a=np.ascontiguousarray(tracks[:,:2],np.float32)
    kw=dict(winSize=(31,31),maxLevel=4)
    b,f,_=cv2.calcOpticalFlowPyrLK(old,gray,a,None,**kw)
    back,r,_=cv2.calcOpticalFlowPyrLK(gray,old,b,None,**kw)
    good=(f.ravel()&r.ravel()).astype(bool)
    good &= np.linalg.norm(back-a,axis=1)<=1.
    good &= ((b>=0)&(b<gray.shape[::-1])).all(axis=1)
    kept=np.column_stack((b[good],tracks[good,2:]))
    if len(kept)<MIN_INLIERS:
        return kept,None,'few'
    fit=_solve_pnp_attempt(kept[:,:2],kept[:,2:4],surface,cam,bounds,compute_info=True,dsm_sigma_m=1.5)
    if fit.pose is None:
        return kept,None,fit.reason
    from experiments.rc9a2 import project
    pose=g.fv._pose_dict(fit.pose)
    z,valid=surface.heights(kept[:,2:4])
    kept=kept[valid]
    uv=project(np.column_stack((kept[:,2:4],z)),pose,cam)
    return kept[np.linalg.norm(uv-kept[:,:2],axis=1)<=8],pose,'ok'


def run():
    cv2.setNumThreads(1)
    files,ts=prepare(CASE,50)
    ids,ts=sample(files,ts,30)
    data=CACHE/CASE
    cfg=read(g.ROOT/'configs/rc8_navigation.json')['config']
    info=read(data/'map.json')
    bounds=tuple(info['bounds_m'])
    cam=read(data/'camera.json')
    ext=np.array(read(data/'extrinsics.json')['T_bc'])
    store=g.MapStore(data/'ortho.tif',data/'dsm.tif',expected_crs=g.MAP_CRS,
        expected_bounds=bounds,expected_ortho_sha256=info['ortho']['sha256'],
        expected_dsm_sha256=info['dsm']['sha256'],cache_dir=ROOT/'tiles'/CASE)
    surface=store.load_surface()
    model=QueryCache(g.RaCoAlikedLightGlueMatcher(CACHE,1,device='cpu'),ROOT/'pairs'/CASE)
    search=Capture(model,'fast')
    search.seeds={}
    search.image,search.affine=store.load_ortho()
    refs,_=store.load_or_extract_tiles(search.image,search.affine,model,
        g.fv.TILE_METERS,g.fv.STRIDE_METERS,g.fv.TILE_MODEL_PX)
    boxes=g.tile_bounds(search.image.shape,search.affine,g.fv.TILE_METERS,g.fv.STRIDE_METERS)
    adaptive=g.fv.AdaptiveAcceptance(**cfg['acceptance'])
    rows=[]
    tracks=EMPTY
    old=None
    last=None
    with patch.object(g.fv,'_run_search',search.search_extra):
        for j,(i,stamp) in enumerate(zip(ids,ts,strict=True)):
            gray=cv2.imdecode(np.frombuffer(files[i].read_bytes(),np.uint8),0)
            if gray is None or gray.shape!=(cam['height'],cam['width']):
                raise ValueError(i)
            t=float(stamp-ts[0])*1.e-6
            row=dict(frame=i,timestamp_us=int(stamp),source='missing')
            pose=None
            if j:
                tracks,pose,row['flow']=track(old,gray,tracks,surface,cam,bounds,t)
                if pose:
                    row['source']='track'
            if j%30==0:
                hint=(t,pose) if pose else last
                prior=None
                if hint and t-hint[0]<=2.001:
                    dt=t-hint[0]
                    prior=g.PriorHint(hint[1]['enu_m'],hint[1]['r_world_camera'],
                         sigma_m=15.+50.*dt,heading_sigma_deg=8.+dt*5.,source='vision')
                query=dict(frame=i,timestamp_us=int(stamp),forest_fraction=0.)
                result=search.visual_row(query,gray,refs,model,surface,cam,bounds,
                    prior=prior,tile_boxes=boxes if prior else None,adaptive=adaptive,
                    merge_audit=[],**cfg['vision'])
                row.update(map_result=result['status'],pairs=result['pairs_evaluated'])
                points=search.seeds.pop(i,None)
                if result.get('camera_pose') is not None:
                    pose=result['camera_pose']
                    row['source']='map'
                    if points is not None:
                        tracks=replenish(tracks,np.column_stack(points),pose,surface,cam,t)
                print(j//30,row['source'],result['status'],len(tracks),model.misses,flush=True)
            if pose:
                last=(t,pose)
                row['body']=g.body_fix(pose,t,ext,np.zeros(3)).p.tolist()
            old=gray
            rows.append(row)
    OUT.mkdir(exist_ok=True)
    (OUT/'vision.json').write_text(json.dumps(rows,allow_nan=False,indent=2))
    return rows


if __name__=='__main__':
    print(Counter(r['source'] for r in run()))
