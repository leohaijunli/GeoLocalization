"""Zero-delay causal CPU validation on precomputed descriptor matches."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import json
import hashlib
import sys
from experiments import geofusion as g
from experiments.pair_cache import PairCache


class ReplayCache(PairCache):
    """Bounded in-memory reuse of feature arrays across ablations."""
    def __init__(self, model, root):
        super().__init__(model,root)
        self.queries = {}

    def features(self,gray,long_edge,turns=0):
        key = (gray.shape,gray.dtype.str,hashlib.sha256(gray.tobytes()).digest(),long_edge,turns)
        if key not in self.queries:
            self.queries[key] = self.model.features(gray,long_edge,turns)
        return self.queries[key]


def run(cache,case,variants):
    out=Path("runs/real")
    cfg=json.loads((g.ROOT/"configs/geofusion.json").read_bytes())
    settings=cfg.pop("variants")
    args=SimpleNamespace(out=out,cache=cache,limit=12,assets=cache/"long_assets",delay=0.,device="cpu")
    detector=ReplayCache(g.RaCoAlikedLightGlueMatcher(cache,4,device="cpu"),out/"pairs"/case)
    for choice in variants:
        name="anchor" if choice.isdigit() else choice
        conf=deepcopy(cfg)
        conf.update(variant=name,scale=1.)
        for k,v in settings[name].items():
            conf[k].update(v)
        if choice.isdigit():
            conf["vision"]["minimum_inliers"]=int(choice)
        group="rc5_eval" if conf["structure"].get("window") else "rc4_eval"
        target=out/group/choice
        target.mkdir(exist_ok=True,parents=True)
        h,m=detector.hits,detector.misses
        result=g.run(args,conf,case,detector)
        result["pair_cache"]=dict(hits=detector.hits-h,misses=detector.misses-m)
        g.write_json(target/(case+".json"),result)
        print("SCORE",choice,case,result["metrics"],result["availability"],result["success10"],flush=True)


if __name__=="__main__":
    run(Path(sys.argv[1]),sys.argv[2],sys.argv[3:] or ["20","14","10","6","temporal","recovery","memory"])
