"""Recompute paired RC5/RC4 closed-loop outputs on local LTC sequences."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from time import perf_counter
import json
import sys
from experiments import geofusion as g
from experiments.compare_rc4 import ReplayCache


def evaluate(cache, names, threads=1):
    out = Path("runs/real")
    cfg = json.loads((g.ROOT/"configs/geofusion.json").read_bytes())
    settings = cfg.pop("variants")
    model = g.RaCoAlikedLightGlueMatcher(cache,threads,device="cpu")
    for case in names:
        assets = cache/"long_assets" if "_" in case else g.ROOT/"lab/ltc/stage11_assets"
        args = SimpleNamespace(out=out,cache=cache,limit=None,assets=assets,delay=0.,device="cpu")
        detector = ReplayCache(model,out/"pairs"/case)
        for name in ["subspace"]:
            target = out/"full_validation"/name/(case+".json")
            if target.exists():
                continue
            target.parent.mkdir(parents=True,exist_ok=True)
            conf = deepcopy(cfg)
            conf.update(variant=name,scale=1.,threads=threads)
            for k,v in settings[name].items():
                conf[k].update(v)
            h,m=detector.hits,detector.misses
            start=perf_counter()
            r=g.run(args,conf,case,detector)
            r["pair_cache"]=dict(hits=detector.hits-h,misses=detector.misses-m)
            tmp=target.with_suffix(".tmp")
            tmp.write_text(json.dumps(r,allow_nan=False),encoding="utf8")
            tmp.replace(target)
            print("SCORE",case,name,r["metrics"],r["counts"],r["pair_cache"],round(perf_counter()-start),flush=True)


if __name__=="__main__":
    evaluate(Path(sys.argv[1]),sys.argv[2:])

