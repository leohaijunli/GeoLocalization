"""Aggregate completed runs without pooling correlated frame observations."""
import csv
import json
import sys
from pathlib import Path
import numpy as np


def summarize(root):
    for path in sorted(root.glob("*/*/*.json")):
        if path.relative_to(root).parts[0] in {"tiles", "landmarks", "rc3_eval", "rc4_eval","rc5_eval"}:
            continue
        row = json.loads(path.read_bytes())
        jobs = row["jobs"]
        t = np.array([j["arrival"]-j["capture"] for j in jobs])
        raw = [j["visual_error_m"] for j in jobs if j.get("visual_error_m") is not None]
        audit = [e for j in jobs for e in j["visual"].get("merge_audit", [])]
        pairs = [e for e in audit if "before_m" in e]
        gains = [e["gain_audit"] for e in audit if e.get("gain_audit")]
        def good(x):
            return x is not None and x <= 10
        def bad(x):
            return x is not None and x > 25
        shore = [j for j in jobs if "boundary" in j["visual"]]
        checked = [j for j in shore if j["visual"]["boundary"]["reason"] != "protected"]
        landmarks = [j for j in checked if j["visual"]["boundary"]["reason"] == "landmark"]
        accepted = [j for j in checked if j["visual"]["boundary"]["reason"] == "accepted"]
        changes = [j["visual_error_m"] - j["visual"]["boundary"]["base_error_m"] for j in accepted]
        cal = row["calibration"] or {}
        m = row["metrics"] or {}
        yield dict(case=row["case"], variant=row["config"]["variant"],
                   dsm=row["config"]["vision"]["dsm_sigma_m"],
                   provider=row["provider"], delay=row["delay_s"], frames=len(jobs),
                   availability=row["availability"], success10=row["success10"],
                   wide_prior=sum(j.get("prior_source")=="eskf_wide" for j in jobs),
                   shore_checked=len(checked), shore_accepted=len(accepted)+len(landmarks),
                   shore_landmarks=len(landmarks),
                   shore_rejected=len(checked)-len(accepted)-len(landmarks),
                   shore_improved=sum(v < 0 for v in changes), shore_worse=sum(v > 0 for v in changes),
                   shore_delta_m=np.mean(changes) if changes else None,
                   raw_outputs=len(raw), raw_fa25=sum(map(bad, raw)),
                   raw_fa_rate=sum(map(bad, raw))/len(raw) if raw else None,
                   merge_calls=sum(e["called"] for e in audit), high_weak_pairs=len(pairs),
                   predicted_checks=sum("gain" in g for g in gains),
                   avoided_joint=sum(g.get("reason")=="low_predicted_gain" for g in gains),
                   rejected_joint=sum(g.get("reason")=="low_realized_gain" for g in gains),
                   gained10=sum(good(e["after_m"]) and not good(e["before_m"]) for e in pairs),
                   lost10=sum(good(e["before_m"]) and not good(e["after_m"]) for e in pairs),
                   new_fa25=sum(bad(e["after_m"]) and not bad(e["before_m"]) for e in pairs),
                   rmse=m.get("rmse_m"), p95=m.get("p95_m"), max_m=m.get("max_m"),
                   service_ms=None if "pair_cache" in row or any(j["visual"].get("resumed") for j in jobs)
                   else np.mean([j["measured_s"] for j in jobs])*1000,
                   arrival_p95_s=np.percentile(t,95), **{"stale_init":0,"partial":0, **row["counts"]},
                   nll=cal.get("nll"), coverage95=cal.get("coverage95"))


if __name__ == "__main__":
    root = Path(sys.argv[1])
    rows = list(summarize(root))
    if not rows:
        raise SystemExit("No completed runs")
    with (root / "summary.csv").open("x", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
