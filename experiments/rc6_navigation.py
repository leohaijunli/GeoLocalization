"""RC6 closed-loop LTC evaluation, separate from the single-frame rc6 adapter."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

from experiments import geofusion as g
from experiments.compare_rc4 import ReplayCache


def baseline():
    return json.loads((g.ROOT / "configs/rc6_navigation.json").read_bytes())


def config():
    return baseline()["config"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("cases", nargs="*", default=[
        "water_long_31s", "forest_long_31s", "suburb_long_31s"])
    args = parser.parse_args()
    out = g.ROOT / "runs/real"
    cfg = config()
    model = g.RaCoAlikedLightGlueMatcher(args.cache, cfg["threads"], device="cpu")
    for case in args.cases:
        if not case or Path(case).name != case or case == "..":
            parser.error("Expected an LTC case name")
        target = out / "full_validation" / cfg["variant"] / (case + ".json")
        if target.exists():
            raise FileExistsError(target)
        assets = args.cache / "long_assets" if "_" in case else g.ROOT / "lab/ltc/stage11_assets"
        run_args = SimpleNamespace(out=out, cache=args.cache, assets=assets,
                                   limit=None, delay=0., device="cpu")
        matcher = ReplayCache(model, out / "pairs" / case)
        result = g.run(run_args, deepcopy(cfg), case, matcher)
        if any(j["visual"].get("boundary") or j["visual"].get("search_mode") == "shore_global"
               for j in result["jobs"]):
            raise RuntimeError("Shoreline path unexpectedly active")
        result["pair_cache"] = dict(hits=matcher.hits, misses=matcher.misses)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, allow_nan=False), encoding="utf8")
        tmp.rename(target)
        print("SCORE", case, result["metrics"], result["counts"], flush=True)


if __name__ == "__main__":
    main()
