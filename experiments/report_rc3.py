"""Build a paired comparison, distinguishing measured and carried-over runs."""
import csv
import json
from experiments.report_real import out, summarize, save


def report():
    rows, traces, groups = [], [], {}
    with (out/"rc2_comparison.csv").open(encoding="utf-8-sig") as f:
        inputs = list(csv.DictReader(f))
    for row in inputs:
        case = row["case"]
        old = "shore_route" if row["source"]=="rc2_live" else "shore"
        base = json.loads((out/old/"dsm-1.5"/(case+".json")).read_bytes())
        if case in {"forest02","urban01","suburb01"}:
            src = "recomputed_from_pairs"
            path = out/"rc3_eval/residual"/(case+".json")
        elif case in {"suburb_long_31s","suburb_winter_11s"}:
            src = "full_run"
            path = out/"anchor/dsm-1.5"/(case+".json")
        else:
            src = "rc2_carried_forward"
            path = None
            for j in base["jobs"]:
                v = j["visual"]
                if any(a["high_count"] for a in v["merge_audit"]):
                    raise ValueError(f"Needs fresh run: {case}")
        r = json.loads(path.read_bytes()) if path else base
        if path:
            assert r["config"]["acceptance"]["anchor_policy"]=="residual"
            for k in ("inputs","models","reference_hash","delay_s","provider"):
                assert r[k]==base[k],(case,k)
        e = r["errors_m"]
        rows.append(dict(**summarize(case,e),source=src,rc2_rmse_m=row["rmse_m"],
                         stage13_rmse_m=row["stage13_rmse_m"],rc2_within10=row["within10"]))
        for j,x,y in zip(r["jobs"],base["errors_m"],e,strict=True):
            v = j["visual"]
            traces.append(dict(case=case,frame=v["frame"],source=src,t_s=j["capture"],
                               action=v.get("anchor"),fix=j["result"],rc2_m=x,rc3_m=y))
        groups.setdefault(len(e),[]).extend(e)
    for n,errors in groups.items():
        rows.append(summarize(f"pooled_{n}_frames",errors))
    save("rc3_comparison.csv",rows)
    save("rc3_frames.csv",traces)


if __name__ == "__main__":
    report()
