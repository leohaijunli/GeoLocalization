"""Single-variable SE2-LoFTR ablation comparator on the frozen 56-frame LTC set."""

from argparse import ArgumentParser
import json
from pathlib import Path

CONTROLLED = ("reference_windows", "tile_m", "max_stride_m", "query_long_edge_px",
              "tile_edge_px", "inliers_min", "inlier_ratio_min", "hull_min",
              "ransac_reprojection_px", "median_reprojection_px")


def verify_single_variable(base_visual: dict, cand_visual: dict) -> None:
    for k in ("campaign", "horizontal_crs", "inputs_sha256", "map_sha256"):
        if base_visual.get(k) != cand_visual.get(k):
            raise ValueError(f"Single-variable violation on {k}")
    if ([(r["frame"], r["timestamp_us"]) for r in base_visual["rows"]]
            != [(r["frame"], r["timestamp_us"]) for r in cand_visual["rows"]]):
        raise ValueError("Single-variable violation: query timeline differs")
    bm, cm = base_visual["method"], cand_visual["method"]
    for k in CONTROLLED:
        if bm.get(k) != cm.get(k):
            raise ValueError(f"Single-variable violation on method.{k}")


def compare_reports(base_recall: dict, cand_recall: dict) -> dict:
    cases = {}
    for terrain in sorted(set(base_recall["cases"]) | set(cand_recall["cases"])):
        b, c = base_recall["cases"][terrain], cand_recall["cases"][terrain]
        if b["queries"] != c["queries"] or b["reference_sha256"] != c["reference_sha256"]:
            raise ValueError(f"Mismatched frozen reference for '{terrain}'")
        cases[terrain] = {
            "case": b["case"], "queries": b["queries"],
            "baseline_r5_5": b["r5_5"], "candidate_r5_5": c["r5_5"], "delta_r5_5": c["r5_5"] - b["r5_5"],
            "baseline_far_on_outputs": b["far_on_outputs"], "candidate_far_on_outputs": c["far_on_outputs"],
            "baseline_far_over_25m": b["far_over_25m"], "candidate_far_over_25m": c["far_over_25m"],
            "baseline_latency_ms_p50": b.get("latency_ms_p50"), "candidate_latency_ms_p50": c.get("latency_ms_p50"),
            "baseline_latency_ms_p95": b.get("latency_ms_p95"), "candidate_latency_ms_p95": c.get("latency_ms_p95"),
        }
    bt, ct = base_recall["totals"], cand_recall["totals"]
    return {
        "schema": "ltc-ablation-se2-v1", "total_queries": bt["queries"], "cases": cases,
        "totals": {
            "baseline_r5_5": bt["r5_5"], "candidate_r5_5": ct["r5_5"], "delta_r5_5": ct["r5_5"] - bt["r5_5"],
            "baseline_far_on_outputs": bt["far_on_outputs"], "candidate_far_on_outputs": ct["far_on_outputs"],
            "baseline_far_over_25m": bt["far_over_25m"], "candidate_far_over_25m": ct["far_over_25m"],
            "baseline_latency_ms_p50": bt.get("latency_ms_p50"), "candidate_latency_ms_p50": ct.get("latency_ms_p50"),
            "baseline_latency_ms_p95": bt.get("latency_ms_p95"), "candidate_latency_ms_p95": ct.get("latency_ms_p95"),
        },
    }


def main() -> None:
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--baseline-recall", type=Path, required=True)
    ap.add_argument("--candidate-recall", type=Path, required=True)
    ap.add_argument("--baseline-visual", type=Path)
    ap.add_argument("--candidate-visual", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-far", type=float)
    ap.add_argument("--min-recall-delta", type=float)
    a = ap.parse_args()
    if a.baseline_visual and a.candidate_visual:
        verify_single_variable(json.loads(a.baseline_visual.read_text("utf-8")),
                               json.loads(a.candidate_visual.read_text("utf-8")))
    summary = compare_reports(json.loads(a.baseline_recall.read_text("utf-8")),
                              json.loads(a.candidate_recall.read_text("utf-8")))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", "utf-8")
    t = summary["totals"]
    if a.max_far is not None and t["candidate_far_on_outputs"] > a.max_far:
        raise SystemExit(f"FAR gate failed: {t['candidate_far_on_outputs']:.3f} > {a.max_far:.3f}")
    if a.min_recall_delta is not None and t["delta_r5_5"] < a.min_recall_delta:
        raise SystemExit(f"Recall gate failed: {t['delta_r5_5']:.3f} < {a.min_recall_delta:.3f}")


if __name__ == "__main__":
    main()
