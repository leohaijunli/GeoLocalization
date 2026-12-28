"""Cache exact detector outputs only. Each trial still recomputes its causal search."""
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import os
import cv2
import numpy as np
from experiments import geofusion as g
from experiments.pair_cache import PairCache
from experiments.rc6_navigation import config, baseline
from trailfix.core.types import Features

ROOT = g.ROOT / "runs/real"
CASES = ("water_long_31s", "forest_long_31s", "suburb_long_31s")


class QueryCache(PairCache):
    def features(self, gray, long_edge, turns=0):
        key = hashlib.sha256(self.prefix + repr((gray.shape, gray.dtype.str, long_edge, turns, cv2.__version__)).encode())
        key.update(gray.tobytes())
        folder = ROOT / "rc7_queries"
        folder.mkdir(exist_ok=True)
        path = folder / (key.hexdigest()+".npz")
        if path.exists():
            with np.load(path, allow_pickle=False) as z:
                return Features(z["xy"], z["normalized"], z["desc"])
        f = self.model.features(gray, long_edge, turns)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        with tmp.open("wb") as fp:
            np.savez(fp, xy=f.xy, normalized=f.normalized, desc=f.desc)
        tmp.replace(path)
        return f


def args_for(cache):
    return SimpleNamespace(out=ROOT, cache=cache, assets=cache/"long_assets",
                           limit=None, delay=0., device="cpu")


def verify(cache):
    args = args_for(cache)
    model = g.RaCoAlikedLightGlueMatcher(cache,1,device="cpu")
    for case in CASES:
        matcher = QueryCache(model, ROOT/"pairs"/case)
        run = g.run(args,config(),case,matcher)
        ref = baseline()["cases"][case]
        np.testing.assert_allclose(run["errors_m"],[p[2] for p in ref["frames"]],rtol=0,atol=1e-6)
        print("RC6 reproduced",case,run["metrics"],flush=True)


if __name__ == "__main__":
    import sys
    verify(Path(sys.argv[1]))
