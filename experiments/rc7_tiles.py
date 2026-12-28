"""Single-query RC6 with one additional map view. Original tiles never change."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
from experiments.rc7_cache import ROOT, CASES, QueryCache, args_for, config, baseline, g
from experiments.check_rc6 import compare
from trailfix.core.matcher import tile_starts
from trailfix.core.types import Features


def crop(shape, pixel, tile, mode):
    h, w = shape
    side = round(g.fv.TILE_METERS / pixel)
    stride = round(g.fv.STRIDE_METERS / pixel)
    boxes = [(u,v) for v in tile_starts(h,side,stride) for u in tile_starts(w,side,stride)]
    u,v = boxes[tile]
    if mode == "shift":
        step = round(side/4)
        x = u + (step if 2*u+side < w else -step)
        y = v + (step if 2*v+side < h else -step)
        n = side
    elif mode == "zoom":
        n = round(.75*side)
        x,y = u+(side-n)//2,v+(side-n)//2
    else:
        raise ValueError(mode)
    return max(0,min(w-n,x)),max(0,min(h-n,y)),n


class Views:
    def __init__(self, mode, model):
        self.mode, self.model = mode, model
        self.features = {}
        self.load = g.MapStore.load_ortho
        self.search = g.fv._run_search
        self.row = g.fv.visual_row

    def reference(self, i):
        return self.at(crop(self.image.shape,self.affine.a,i,self.mode))

    def select(self,i,query,ref,shape):
        return self.reference(i)

    def at(self,box):
        x,y,n = box
        if (x,y,n) not in self.features:
            f = self.model.features(self.image[y:y+n,x:x+n],g.fv.TILE_MODEL_PX)
            east,north = self.affine * (f.xy[:,0]+x+.5,f.xy[:,1]+y+.5)
            self.features[x,y,n] = Features(np.column_stack((east,north)),f.normalized,f.desc)
        return self.features[x,y,n], (x,y,n)

    def visual_row(self,*args,**kw):
        self.audit = {}
        row = self.row(*args,**kw)
        row["extra_view"] = self.audit
        return row

    def search_extra(self,gray,refs,detector,surface,camera,bounds,minimum,rotations,
                     tile_indices,*args,**kw):
        original = (gray,refs,detector,surface,camera,bounds,minimum,rotations,tile_indices)
        if self.audit:
            return self.search(*original,*args,**kw)
        indices = list(range(len(refs)) if tile_indices is None else tile_indices)
        queries = kw["query_cache"]
        tried = kw["tried"]
        for turn in rotations:
            if turn not in queries:
                queries[turn] = detector.features(gray,g.fv.QUERY_MODEL_PX,turn)
        rank = g.fv._rank_global_pairs(queries,refs,rotations,indices,tried)
        if not rank:
            return self.search(*original,*args,**kw)
        turn,i = rank[0]
        self.audit = dict(anchor=int(i),rotation=int(turn))
        selected = self.select(i,queries[turn],refs[i],gray.shape)
        if selected is None:
            return self.search(*original,*args,**kw)
        extra,box = selected
        self.audit.update(crop_px=box,side_m=box[2]*self.affine.a)
        # Add one tile only to the selected quarter turn and let RC6 run
        # its normal single-tile and cross-tile geometric verification.
        excluded = {(t,len(refs)) for t in rotations if t != turn}
        tried.update(excluded)
        try:
            return self.search(gray,list(refs)+[extra],detector,surface,camera,bounds,minimum,
                               rotations,indices+[len(refs)],*args,**kw)
        finally:
            tried.difference_update(excluded)

    def evaluate(self,cache,case,mode):
        def load(store):
            self.image,self.affine = self.load(store)
            return self.image,self.affine
        cfg = config()
        cfg.update(variant="rc7_tile_"+mode,map_view=dict(mode=mode,ratio=.75 if mode=="zoom" else 1.,
                   shift_fraction=.25 if mode=="shift" else 0.,extra_pairs=1))
        cfg["map_view"].update(getattr(self,"settings",{}))
        with patch.object(g.MapStore,"load_ortho",load),patch.object(g.fv,"visual_row",self.visual_row),patch.object(g.fv,"_run_search",self.search_extra):
            return g.run(args_for(cache),cfg,case,self.model)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache",type=Path)
    parser.add_argument("mode",choices=["shift","zoom"])
    parser.add_argument("--case",choices=CASES,default=CASES[0])
    a = parser.parse_args()
    folder = ROOT/"rc7_tiles"/a.mode
    folder.mkdir(parents=True,exist_ok=True)
    p = folder/(a.case+".json")
    if p.exists():
        raise FileExistsError(p)
    matcher = QueryCache(g.RaCoAlikedLightGlueMatcher(a.cache,1,device="cpu"), ROOT/"pairs"/a.case)
    print("BEGIN",a.mode,a.case,flush=True)
    run = Views(a.mode,matcher).evaluate(a.cache,a.case,a.mode)
    run["pair_cache"] = dict(hits=matcher.hits,misses=matcher.misses)
    temp = p.with_suffix(".tmp")
    temp.write_text(json.dumps(run,allow_nan=False),encoding="utf8")
    temp.rename(p)
    compare(a.case,run,baseline())
    print("SCORE",a.mode,run["metrics"],run["counts"],flush=True)


if __name__=="__main__":
    main()
