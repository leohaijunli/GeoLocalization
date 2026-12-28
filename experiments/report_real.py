"""Summarize offline shore runs and compare matching short clips."""
import csv
import json
import sys
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parents[1] / "runs"
out = root / "real"
def stage13(cache):
    source = cache / "stage13_3_verify/stage13_3_verify_summary.json"
    old = {}
    for row in json.loads(source.read_bytes())["speed_gate"]["cases"]:
        if row["fusion"] != "info" or row["case"] == "water_landmark":
            continue
        m = row["evals"]["70"].copy()
        if m["frames"] == 32:
            continue
        m["within10"] = int(m["within"].split("/")[1])
        m["source"] = "stage13_3_info70"
        old["random-water01" if row["case"] == "water_base" else row["case"]] = m
    for name in ["forest_long_31s", "suburb_long_31s"]:
        p = cache / "stage13_cross_season_eval" / (name+"__stage13__info.json")
        r = json.loads(p.read_bytes())
        m = r["metrics"].copy()
        m.update(frames=12, within10=sum(e is not None and e<=10 for e in r["errors_m"]),
                 source="stage13_cross_season_info_first12")
        old[name] = m
    return old


def save(name, rows):
    with (out / name).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def summarize(name, values):
    v = np.array([x for x in values if x is not None])
    return dict(case=name, frames=len(values), outputs=len(v), within10=int(sum(v <= 10)),
                over25=int(sum(v > 25)), rmse_m=np.sqrt(np.mean(v*v)) if len(v) else None,
                p95_m=np.percentile(v, 95) if len(v) else None,
                max_m=max(v, default=None))


if __name__ == "__main__":
    old = stage13(Path(sys.argv[1]))
    rows, traces, groups = [], [], {}
    for path in sorted((out / "shore/dsm-1.5").glob("*.json")):
        r = json.loads(path.read_bytes())
        assert r["delay_s"] == 0 and r["config"]["structure"]["shoreline"]
        name = "forest01" if path.stem == "forest-repeat" else path.stem
        e = r["errors_m"]
        assert len(e) == old[name]["frames"]
        groups.setdefault(len(e), []).extend(e)
        b = old.get(name, {})
        jobs = r["jobs"]
        reasons = [(j["visual"].get("boundary") or {}).get("reason") for j in jobs]
        rows.append(dict(**summarize(name, e), fixes=r["counts"]["accepted"],
                         priors=sum(j["prior"] for j in jobs), shore=reasons.count("accepted"),
                         old_rmse_m=b.get("rmse_m"), old_outputs=b["outputs"],
                         old_within10=b["within10"], old_p95_m=b.get("p95_m"), source=b["source"]))
        for j, err, reason in zip(jobs, e, reasons, strict=True):
            traces.append(dict(case=name, t_s=j["capture"], prior=j["prior_source"],
                               fix=j["result"], shoreline=reason, error_m=err,
                               visual_m=j["visual_error_m"], cpu_wall_s=j["measured_s"]))
    for n, values in groups.items():
        rows.append(summarize(f"pooled_{n}_frames", values))
    if rows:
        save("accuracy.csv", rows)
        save("frames.csv", traces)
