"""Report the two summer clips separately, including the weak update counts."""
import json
from experiments.report_real import out, save, summarize


def report():
    rows,frames=[],[]
    for case in ("forest_summer_11s","suburb_summer_11s"):
        reference = None
        for variant in ("memory","window","subspace"):
            path = out/("rc4_eval" if variant=="memory" else "rc5_eval")/variant/(case+".json")
            r = json.loads(path.read_bytes())
            if reference is None:
                reference = r
            for k in ("reference_hash","inputs","models","provider","delay_s"):
                if reference[k]!=r[k]:
                    raise ValueError(f"Mismatch for {case} {k}")
            if len(r["jobs"])!=12 or r["delay_s"]!=0:
                raise ValueError(path)
            scores = summarize(case,r["errors_m"])
            rows.append(dict(variant=variant,**scores,fixes=r["counts"]["accepted"],
                             partial=r["counts"].get("partial",0),cache_hits=r["pair_cache"]["hits"]))
            for j,e in zip(r["jobs"],r["errors_m"],strict=True):
                w=j["visual"].get("window",{})
                frames.append(dict(variant=variant,case=case,frame=j["visual"]["frame"],
                                   time_s=j["capture"],status=j["result"],error_m=e,
                                   points=w.get("points"),reason=w.get("reason"),window_s=w.get("times")))
    save("rc5_comparison.csv",rows)
    save("rc5_frames.csv",frames)


if __name__=="__main__":
    report()
