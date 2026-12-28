"""RC7 causal two-frame trials; run from project root with -m experiments.rc7."""
import argparse
import csv
from collections import Counter
import json
from pathlib import Path

from experiments.rc7_cache import CASES, ROOT, QueryCache, args_for
from experiments.rc6_navigation import config, baseline
from experiments.check_rc6 import compare
from experiments import geofusion as g

DEST = ROOT / "rc7_v1"


def settings(mode):
    if mode not in ("A","B","C","D"):
        raise ValueError(mode)
    cfg = config()
    cfg.update(variant="rc7_"+mode, two_frame=dict(mode=mode, water=.60, inliers=50,
               hull=.25, min_cells=4, max_dt_s=1.1, max_step_m=5.))
    cfg["structure"]["revision"] = "1.1-rc7"
    return cfg


def summary(run, spec):
    case = run["case"]
    ok = compare(case, run, spec)
    audit = [j["visual"]["pair_audit"] for j in run["jobs"]]
    assert all(j["result"]=="partial" for j,a in zip(run["jobs"],audit) if a["reason"]=="applied")
    errors = run["errors_m"]
    return dict(case=case, mode=run["config"]["two_frame"]["mode"],
                **run["metrics"], within10=sum(e<=10 for e in errors),
                triggers=sum(a["trigger"] for a in audit),
                pairs=sum(a["reason"]=="applied" for a in audit), rc6_gate=ok,
                reasons=json.dumps(Counter(a["reason"] for a in audit),sort_keys=True))


def run(cache, cases, modes):
    args = args_for(cache)
    spec = baseline()
    DEST.mkdir(parents=True, exist_ok=True)
    model = g.RaCoAlikedLightGlueMatcher(cache,1,device="cpu")
    for case in cases:
        matcher = QueryCache(model, ROOT/"pairs"/case)
        for mode in modes:
            cfg = settings(mode)
            path = DEST/mode/(case+".json")
            if path.exists():
                result = json.loads(path.read_bytes())
                if result["config"]!=cfg or any(g.fingerprint(g.ROOT/name)!=digest
                     for name,digest in result["code"].items()):
                    raise ValueError(f"Stale run: {path}")
            else:
                print("BEGIN",case,mode,flush=True)
                h,m = matcher.hits,matcher.misses
                result = g.run(args,cfg,case,matcher)
                result["pair_cache"] = dict(hits=matcher.hits-h, misses=matcher.misses-m)
                path.parent.mkdir(exist_ok=True)
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(result,allow_nan=False),encoding="utf8")
                tmp.rename(path)
            print("SCORE",summary(result,spec),flush=True)
            report()


def report():
    rows = [summary(json.loads(p.read_bytes()),baseline()) for p in sorted(DEST.glob("?/*.json"))]
    if rows:
        with (DEST/"scores.csv").open("w", newline="",encoding="utf8") as fp:
            w = csv.DictWriter(fp,fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache",type=Path)
    parser.add_argument("--case",choices=CASES,action="append")
    parser.add_argument("--mode",choices=list("ABCD"),action="append")
    a = parser.parse_args()
    run(a.cache, a.case or CASES, a.mode or "DCBA")
