"""First-frame multiscale pilot using the original D3 camera, DSM and PnP gates."""
import cv2
import numpy as np
from experiments.rc9d3 import OUT,CASE,HOME,load,save,matcher,tr,BASE
from experiments.rc9a3 import CACHE,ROOT,g,QueryCache


def merge(batches):
    # Collapse repeated query features, preserve median map location.
    bins={}
    for a in batches:
        for row in a:
            bins.setdefault(tuple(row[:2]),[]).append(row[2:])
    return np.array([[*uv,*np.median(xy,axis=0)] for uv,xy in bins.items()]).reshape(-1,4)


def native_crop(aff,u,v,n):
    import rasterio
    from lab.ltc.ltc_forest_map import snapped_window
    from experiments.ltc_long_download import OLD
    x,y=aff*(u,v)
    X,Y=aff*(u+n,v+n)
    east,north=int(x//1000),int(Y//1000)
    file=f'dop10rgbi_32_{east}_{north}_1_nw_2023.jp2'
    item=next(f for f in load(HOME/CASE/'map.json')['ortho']['source'] if f['file']==file)
    if g.fingerprint(OLD/file)!=item['sha256']:
        raise ValueError('Source JP2 changed')
    with rasterio.open(OLD/file) as src:
        win=snapped_window((x,Y,X,y),src.transform)
        transform=src.window_transform(win)
        assert src.res==(.1,.1) and win.width==win.height==5500
        assert win.col_off+win.width<=src.width and win.row_off+win.height<=src.height
        tile=np.empty((5500,5500),np.uint16)
        for channel,weight in [(1,77),(2,150),(3,29)]:
            band=src.read(channel,window=win).astype(np.uint16)
            if channel==1:
                tile.fill(128)
            tile+=band*weight
        return (tile>>8).astype(np.uint8),transform


def multiscale(gray,image,aff,model,get_tiles,expand=False,paired=False,native=False):
    queries={t:model.features(gray,g.fv.QUERY_MODEL_PX,t) for t in g.fv.ROTATIONS}
    def features(tile,edge,u=0,v=0):
        f=model.features(tile,edge)
        f.xy=np.column_stack(aff*(f.xy[:,0]+.5+u,f.xy[:,1]+.5+v))
        return f
    def coarse(tiles):
        best=None
        for t,q in queries.items():
            for tile in tiles:
                src,dst=model.pairs(q,tile)
                if len(src)<12:
                    continue
                origin=dst.mean(0)
                _,mask=cv2.findHomography(src,dst-origin,cv2.RANSAC,6.)
                if mask is None:
                    continue
                n=int(mask.sum())
                if best is None or n>best[0]:
                    best=n,t,np.median(dst[mask.ravel()>0],axis=0),len(src)
        return best
    first=coarse([features(image,1280)])
    print('full',first,flush=True)
    def valid(b):
        return b is not None and b[0]>=12 and b[0]>=.2*b[3]
    if not valid(first):
        tiles=get_tiles()
        first=coarse(tiles)
        print('tiles',first,flush=True)
    if not valid(first):
        return []
    _,turns,center,_=first
    px,py=(~aff)*tuple(center)
    h,w=image.shape
    trials=[]
    for side in (400,550,700):
        n=round(side/aff.a)
        u,v=int(np.clip(round(px-n/2),0,w-n)),int(np.clip(round(py-n/2),0,h-n))
        ref=features(image[v:v+n,u:u+n],g.fv.TILE_MODEL_PX,u,v)
        pairs=np.column_stack(model.pairs(queries[turns],ref))
        trials.append((str(side),pairs))
        print(side,len(pairs),flush=True)
    trials.append(('merged',merge([a for _,a in trials])))
    if native:
        n=round(550/aff.a)
        u,v=int(np.clip(round(px-n/2),0,w-n)),int(np.clip(round(py-n/2),0,h-n))
        crop,trans=native_crop(aff,u,v,n)
        ref=model.features(crop,640)
        ref.xy=np.column_stack(trans*(ref.xy[:,0]+.5,ref.xy[:,1]+.5))
        pairs=np.column_stack(model.pairs(queries[turns],ref))
        trials.append(('550m_native_10cm',pairs))
        print('native',len(pairs),flush=True)
    if paired:
        n=round(550/aff.a)
        u,v=int(np.clip(round(px-n/2),0,w-n)),int(np.clip(round(py-n/2),0,h-n))
        for qedge,redge in [(672,960),(896,1280)]:
            query=model.features(gray,qedge,turns)
            ref=features(image[v:v+n,u:u+n],redge,u,v)
            pairs=np.column_stack(model.pairs(query,ref))
            trials.append((f'550m_q{qedge}_r{redge}',pairs))
            print(qedge,redge,len(pairs),flush=True)
    if expand:
        for side,edge in [(850,640),(1000,640),(1200,640),(850,992),(1000,1152),
                          (1200,1408),(550,960),(550,1280)]:
            n=round(side/aff.a)
            u,v=int(np.clip(round(px-n/2),0,w-n)),int(np.clip(round(py-n/2),0,h-n))
            ref=features(image[v:v+n,u:u+n],edge,u,v)
            pairs=np.column_stack(model.pairs(queries[turns],ref))
            trials.append((f'{side}m_{edge}px',pairs))
            print(side,edge,len(pairs),flush=True)
    return trials


def main(expand=False,paired=False,native=False):
    cv2.setNumThreads(1)
    data=HOME/CASE
    info=load(data/'map.json')
    bounds=tuple(info['bounds_m'])
    cam=load(data/'camera.json')
    store=g.MapStore(data/'ortho.tif',data/'dsm.tif',expected_crs=g.MAP_CRS,
        expected_bounds=bounds,expected_ortho_sha256=info['ortho']['sha256'],
        expected_dsm_sha256=info['dsm']['sha256'],cache_dir=ROOT/'tiles'/CASE)
    surface=store.load_surface()
    image,aff=store.load_ortho()
    model=QueryCache(g.RaCoAlikedLightGlueMatcher(CACHE,1,device='cpu'),ROOT/'pairs'/CASE)
    frame=load(data/'inputs.json')['camera']['frames'][0]
    gray=cv2.imdecode(np.frombuffer((data/frame['file']).read_bytes(),np.uint8),0)
    obs=next(r for r in load(OUT/'observations.json') if r['key']=='map_0')
    def solve(a):
        return matcher._solve_pnp_attempt(a[:,:2],a[:,2:],surface,cam,bounds,*obs['args'],**obs['kw'])
    trials=[]
    with np.load(OUT/'correspondences.npz') as bank:
        trials.append(('D3',bank['map_0']))
    def tiles():
        return store.load_or_extract_tiles(image,aff,model,g.fv.TILE_METERS,g.fv.STRIDE_METERS,g.fv.TILE_MODEL_PX)[0]
    trials.extend(multiscale(gray,image,aff,model,tiles,expand,paired,native))
    estimates=[(name,len(a),solve(a)) for name,a in trials]
    # Correspondence order changes RANSAC samples, keeping the image fixed.
    repeats=[]
    for name,a in trials:
        for seed in range(30):
            rng=np.random.default_rng(seed)
            repeats.append((name,seed,solve(a[rng.permutation(len(a))])))
    stamps=np.array([r['timestamp_us'] for r in load(BASE)['rows']])
    ins=(HOME/'long_assets'/f'ins-slice-{CASE}.csv').read_text('ascii')
    ext=np.array(load(data/'extrinsics.json')['T_bc'])
    truth=tr.reference_at_keyframes(ins,stamps,ext,tr.height_transform(tr.OLD/tr.GEOID_NAME))[0][0]
    stats=[]
    for name,n,fit in estimates:
        err=np.linalg.norm(fit.pose.easting_northing_height-truth) if fit.pose is not None else None
        row=dict(method=name,pairs=n,inliers=fit.count,hull=fit.hull_fraction,cells=fit.grid_cells,
                 median_px=fit.median_px,reason=fit.reason,camera_error_m=err)
        stats.append(row)
        print(row)
    prefix='native' if native else ('paired' if paired else ('expanded' if expand else 'multiscale'))
    save(prefix+'_first.csv',stats,OUT)
    audit=[]
    for name,seed,fit in repeats:
        err=np.linalg.norm(fit.pose.easting_northing_height-truth) if fit.pose is not None else None
        audit.append(dict(method=name,seed=seed,reason=fit.reason,camera_error_m=err))
    save(prefix+'_order.csv',audit,OUT)
    for name,_ in trials:
        e=[r['camera_error_m'] for r in audit if r['method']==name and r['camera_error_m'] is not None]
        print(name,len(e),np.percentile(e,[50,95,100]) if e else None)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--expand',action='store_true')
    group.add_argument('--paired',action='store_true')
    group.add_argument('--native',action='store_true')
    main(**vars(parser.parse_args()))
