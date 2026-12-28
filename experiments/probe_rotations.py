"""Geometric cross-rotation diagnostic using locally cached CPU pairs."""
from experiments.pair_cache import PairCache
from experiments import geofusion as g
from trailfix.core.matcher import merge_correspondences, solve_pose_relaxed
from pathlib import Path
import numpy as np, json, sys, cv2

def probe(cache,name,limit):
    cv2.setNumThreads(1)
    folder=cache/name
    out=Path('runs/real')
    meta=json.loads((folder/'map.json').read_bytes())
    bounds=tuple(map(int,meta['bounds_m']))
    camera=json.loads((folder/'camera.json').read_bytes())
    store=g.MapStore(folder/'ortho.tif',folder/'dsm.tif',expected_crs=g.MAP_CRS,
        expected_bounds=bounds,expected_ortho_sha256=meta['ortho']['sha256'],
        expected_dsm_sha256=meta['dsm']['sha256'],cache_dir=out/'tiles'/name)
    model=g.RaCoAlikedLightGlueMatcher(cache,4,device='cpu')
    refs,_=store.load_or_extract_tiles(*store.load_ortho(),model,g.fv.TILE_METERS,g.fv.STRIDE_METERS,g.fv.TILE_MODEL_PX)
    surf=store.load_surface()
    detector=PairCache(model,out/'pairs'/name)
    for row in json.loads((folder/'inputs.json').read_bytes())['camera']['frames'][:limit]:
        img=cv2.imdecode(np.frombuffer((folder/f"{row['frame']}.png").read_bytes(),np.uint8),0)
        qs=[model.features(img,g.fv.QUERY_MODEL_PX,t) for t in g.fv.ROTATIONS]
        tiles=[[detector.pairs(q,ref) for q in qs] for ref in refs]
        yield row,tiles,surf,camera,bounds

if __name__=='__main__':
 for row,tiles,surf,cam,bounds in probe(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3])):
    stats=[]
    for pairs in tiles+[sum(tiles,[])]:
        src,dst=merge_correspondences(pairs,px_bin=6)
        if len(src)<8:continue
        A,idx=cv2.estimateAffinePartial2D((dst-dst.mean(0))*[1,-1],src,ransacReprojThreshold=20,maxIters=5000)
        if A is None:continue
        mask=idx.ravel().astype(bool)
        pose,a=solve_pose_relaxed(src[mask],dst[mask],surf,cam,bounds,minimum_inliers=6,min_inlier_ratio=0,min_hull=0,min_cells=1,max_median_px=8,enforce_geometry_gate=False)
        stats.append((int(mask.sum()),a.count,a.reason,len(src),round(a.hull_fraction,2)))
    print(row['frame'],sorted(stats,reverse=True)[:4],flush=True)
