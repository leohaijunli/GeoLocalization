"""Re-solve PnP and replay the ESKF using identical CPU network matches."""
import sys
from collections import Counter
from types import SimpleNamespace
from copy import deepcopy
import json
from pathlib import Path
from experiments import geofusion as g
from experiments.pair_cache import PairCache


def compare(cache, case, policies):
    out = Path("runs/real")
    cfg = json.loads((g.ROOT/"configs/geofusion.json").read_bytes())
    variants = cfg.pop("variants")
    cfg.update(scale=1.,variant="anchor")
    for k,v in variants["anchor"].items():
        cfg[k].update(v)
    args = SimpleNamespace(out=out,cache=cache,limit=14,assets=g.ROOT/"lab/ltc/stage11_assets",
                           delay=0.,device="cpu")
    detector = PairCache(g.RaCoAlikedLightGlueMatcher(cache,4,device="cpu"),out/"pairs"/case)
    for policy in policies:
        target = out/"rc3_eval"/policy
        target.mkdir(parents=True,exist_ok=True)
        conf = deepcopy(cfg)
        conf["acceptance"]["anchor_policy"] = policy
        hits,misses = detector.hits,detector.misses
        result = g.run(args,conf,case,detector)
        result["pair_cache"] = dict(hits=detector.hits-hits,misses=detector.misses-misses)
        result["anchor_counts"] = dict(Counter(j["visual"].get("anchor","other") for j in result["jobs"]))
        g.write_json(target/f"{case}.json",result)
        print(policy,case,result["metrics"],result["success10"],result["anchor_counts"],result["pair_cache"],flush=True)


if __name__ == "__main__":
    compare(Path(sys.argv[1]),sys.argv[2],sys.argv[3:] or ["off","single","tiles","residual"])
