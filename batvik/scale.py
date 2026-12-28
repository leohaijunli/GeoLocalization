"""Batvik cold starts at four tile sizes. Run scoring separately."""
import json
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch
import cv2
import numpy as np
from batvik import rc8 as b
from trailfix.core.matcher import tile_starts

ROOT = b.g.ROOT/'runs/batvik'
OUT = ROOT/'scale_v1'
FLIGHT = ROOT/'Early Spring'
SIZES = (550,400,300,200)


class OrderedCPU:
    """Compute independent ONNX calls concurrently, consume in original order."""
    def __init__(self,model,pool):
        self.model,self.pool = model,pool
        self.query = None
        self.pending = {}

    def __getattr__(self,key):
        return getattr(self.model,key)

    def tiles(self,image,affine,model,side,stride,edge):
        n,s = round(side/affine.a),round(stride/affine.a)
        boxes = [(x,y) for y in tile_starts(image.shape[0],n,s)
                 for x in tile_starts(image.shape[1],n,s)]
        def one(box):
            x,y=box
            tile=self.model.features(image[y:y+n,x:x+n],edge)
            a,c=affine*(tile.xy[:,0]+x+.5,tile.xy[:,1]+y+.5)
            tile.xy=np.column_stack((a,c))
            return tile
        print('tiles',side,len(boxes),flush=True)
        self.refs=list(self.pool.map(one,boxes))
        self.query=None
        return self.refs

    def pairs(self,q,r):
        if q is not self.query:
            self.query=q
            self.pending={id(f):self.pool.submit(self.cached_pair,q,f) for f in self.refs}
        future=self.pending.pop(id(r),None)
        if future is None:
            return self.model.pairs(q,r)
        result=future.result()
        if len(self.pending)==0:
            print('rotation complete',len(self.refs),flush=True)
        return result

    def cached_pair(self,q,r):
        key=hashlib.sha256(json.dumps([self.model.model_sha256,self.model.runtime],sort_keys=True).encode())
        for f in (q,r):
            for v in (f.xy,f.normalized,f.desc):
                key.update(str((v.shape,v.dtype)).encode())
                key.update(v.tobytes())
        file=OUT/'pairs'/(key.hexdigest()+'.npz')
        if file.exists():
            with np.load(file,allow_pickle=False) as cache:
                return cache['src'],cache['dst']
        src,dst=self.model.pairs(q,r)
        import tempfile
        with tempfile.NamedTemporaryFile(dir=file.parent,delete=False) as tmp:
            np.savez(tmp,src=src,dst=dst)
        Path(tmp.name).replace(file)
        return src,dst


def checked(pred,control):
    for key in ('timeline_sha256','ortho_sha256','dem_sha256','models','bounds','config_sha256','mode'):
        if pred[key]!=control[key]:
            raise ValueError(key)
    for a,c in zip(pred['rows'],control['rows'],strict=True):
        for k in ('frame','timestamp_us','image_sha256'):
            if a[k]!=c[k]:
                raise ValueError(k)


def save(path,data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf8')
    tmp.replace(path)


def run():
    (OUT/'pairs').mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    control=json.loads((ROOT/'early_visual.json').read_bytes())
    seq=b.Batvik(FLIGHT,ROOT/'maps/K4224H.jp2',ROOT/'maps/K4224H.tif')
    maps=b.load_maps(seq,control['bounds'])
    indices=[r['frame'] for r in control['rows']]
    model=b.g.RaCoAlikedLightGlueMatcher(Path.home()/'AppData/Local/Temp/opencode/trailfix-ltc',1,device='cpu')
    with ThreadPoolExecutor(max_workers=5) as pool:
        cpu=OrderedCPU(model,pool)
        for side in SIZES:
            path=OUT/f'{side}.json'
            if path.exists():
                checked(json.loads(path.read_bytes()),control)
                continue
            with patch.object(b.g.fv,'TILE_METERS',side),patch.object(b.g.fv,'STRIDE_METERS',side//2),patch.object(b,'extract_reference_tiles',cpu.tiles):
                pred=b.visual_probe(seq,indices,maps,cpu)
            checked(pred,control)
            if side==550 and json.loads(json.dumps(pred['rows']))!=control['rows']:
                raise ValueError('550 m control mismatch')
            pred.update(tile_m=side,max_stride_m=side//2,tiles=len(cpu.refs))
            save(path,pred)
            print('DONE',side,flush=True)


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    run()
