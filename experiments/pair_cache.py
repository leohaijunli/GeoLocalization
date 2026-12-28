"""Cache deterministic image pair matches for zero-delay CPU ablations only."""
import hashlib
import json
import sys
from pathlib import Path
import cv2
import numpy as np
from experiments import geofusion as g


class PairCache:
    def __init__(self, model, root):
        self.model = model
        self.root = root
        root.mkdir(exist_ok=True, parents=True)
        self.prefix = json.dumps([model.model_sha256,model.provider,model.runtime,
                                  g.fingerprint(g.ROOT/'trailfix/core/matcher.py')],sort_keys=True).encode()
        self.hits = self.misses = 0

    def __getattr__(self, key):
        return getattr(self.model,key)

    def pairs(self,query,ref):
        h = hashlib.sha256(self.prefix)
        for features in (query,ref):
            for key,val in sorted(vars(features).items()):
                a = np.asarray(val)
                h.update(str((key,a.shape,a.dtype)).encode())
                h.update(a.tobytes())
        p = self.root / (h.hexdigest()+'.npz')
        if p.exists():
            self.hits += 1
            with np.load(p,allow_pickle=False) as z:
                return z['src'],z['dst']
        src,dst = self.model.pairs(query,ref)
        self.misses += 1
        tmp = p.with_suffix('.tmp')
        with tmp.open('wb') as f:
            np.savez(f,src=src,dst=dst)
        tmp.replace(p)
        return src,dst


def prepare(cache,name):
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    folder = cache/name
    out = Path('runs/real')
    meta = json.loads((folder/'map.json').read_bytes())
    store = g.MapStore(folder/'ortho.tif', folder/'dsm.tif',expected_crs=g.MAP_CRS,
                       expected_bounds=tuple(map(int,meta['bounds_m'])),
                       expected_ortho_sha256=meta['ortho']['sha256'],
                       expected_dsm_sha256=meta['dsm']['sha256'],cache_dir=out/'tiles'/name)
    model = g.RaCoAlikedLightGlueMatcher(cache,4,device='cpu')
    refs,_ = store.load_or_extract_tiles(*store.load_ortho(),model,g.fv.TILE_METERS,
                                           g.fv.STRIDE_METERS,g.fv.TILE_MODEL_PX)
    detector = PairCache(model,out/'pairs'/name)
    for row in json.loads((folder/'inputs.json').read_bytes())['camera']['frames']:
        path = folder/f"{row['frame']}.png"
        if g.fingerprint(path)!=row['sha256']:
            raise ValueError(path)
        img = cv2.imdecode(np.frombuffer(path.read_bytes(),np.uint8),0)
        for t in g.fv.ROTATIONS:
            q = model.features(img,g.fv.QUERY_MODEL_PX,t)
            for ref in refs:
                detector.pairs(q,ref)
        print(name,row['frame'],detector.hits,detector.misses,flush=True)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]),sys.argv[2])
