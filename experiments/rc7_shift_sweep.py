"""Closed-loop single-factor shift trials. Each case owns its pair cache."""
import sys
import json
import cv2
import numpy as np
from pathlib import Path
from experiments.rc7_tiles import Views, tile_starts, g, ROOT, QueryCache, CASES, compare, baseline

MODES = dict(s125=.125,s375=.375,s500=.5,direction=.25,gate=.25,multi=.25,
             gate375=.375,s350=.35,s400=.4,s325=.325,s425=.425,s300=.30,s450=.45,s250=.25)


def geometry(model,q,r,shape):
    src,dst = model.pairs(q,r)
    if len(src)<6:
        return 0,0.,None
    origin = dst.mean(axis=0)
    H,mask = cv2.findHomography(src,dst-origin,cv2.RANSAC,5.)
    if H is None or mask.sum()<6:
        return 0,0.,None
    keep = mask.ravel().astype(bool)
    area = cv2.contourArea(cv2.convexHull(src[keep].astype(np.float32)))
    center = H @ [shape[1]/2,shape[0]/2,1]
    delta = None if abs(center[2])<1e-8 else center[:2]/center[2]+origin-dst[keep].mean(axis=0)
    return int(keep.sum()),float(area/(shape[0]*shape[1])),delta


class Sweep(Views):
    def __init__(self,mode,model):
        super().__init__(mode,model)
        self.settings = dict(shift_fraction=MODES[mode],extra_pairs=4 if mode=='multi' else 1)
        self.count = 0

    def visual_row(self,*a,**kw):
        row = super().visual_row(*a,**kw)
        self.count += 1
        if self.count%4==0:
            print(self.mode,self.count,flush=True)
        return row

    def select(self,i,q,r,shape):
        h,w = self.image.shape
        px = self.affine.a
        n = round(g.fv.TILE_METERS/px)
        stride = round(g.fv.STRIDE_METERS/px)
        u,v = [(x,y) for y in tile_starts(h,n,stride) for x in tile_starts(w,n,stride)][i]
        d = round(n*MODES[self.mode])
        dx,dy = (d if 2*u+n<w else -d),(d if 2*v+n<h else -d)
        self.audit.update(origin_px=[u,v],step_px=d)
        if self.mode in ('direction','gate','gate375'):
            count,hull,delta = geometry(self.model,q,r,shape)
            self.audit.update(inliers=count,hull=hull)
            if self.mode in ('gate','gate375') and count>=50 and hull>=.25:
                return None
            if self.mode=='direction' and delta is not None:
                sx,sy = (d if delta[0]>0 else -d),(d if delta[1]<0 else -d)
                if 0<=u+sx<=w-n:
                    dx=sx
                if 0<=v+sy<=h-n:
                    dy=sy
        boxes = [(max(0,min(w-n,u+dx)),max(0,min(h-n,v+dy)),n)]
        if self.mode=='multi':
            for a,b in [(dx,-dy),(-dx,dy),(-dx,-dy)]:
                if 0<=u+a<=w-n and 0<=v+b<=h-n:
                    boxes.append((u+a,v+b,n))
            scores=[]
            for box in boxes:
                count,hull,_ = geometry(self.model,q,self.at(box)[0],shape)
                scores.append(hull*np.log1p(count))
            self.audit.update(boxes=boxes,scores=scores)
            return self.at(boxes[int(np.argmax(scores))])
        return self.at(boxes[0])


def main():
    cache = Path.home()/'AppData/Local/Temp/opencode/trailfix-ltc'
    case = CASES[int(sys.argv[1])]
    model = QueryCache(g.RaCoAlikedLightGlueMatcher(cache,1,device='cpu'),ROOT/'pairs'/case)
    for mode in sys.argv[2:] or list(MODES)[:-1]:
        path = ROOT/'rc7_shift_v1'/mode/(case+'.json')
        path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists():
            compare(case,json.loads(path.read_text(encoding='utf8')),baseline())
            continue
        print('BEGIN',case,mode,flush=True)
        run = Sweep(mode,model).evaluate(cache,case,mode)
        compare(case,run,baseline())
        tmp = path.with_suffix('.tmp')
        tmp.write_text(json.dumps(run,allow_nan=False),encoding='utf8')
        tmp.rename(path)


if __name__=='__main__':
    main()
