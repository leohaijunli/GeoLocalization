"""Compare 10- and 20-inlier LTC PnP runs on identical frozen inputs."""

from argparse import ArgumentParser
from pathlib import Path

from . import RESULTS_DIR
from .ltc_forest_cases import CASES, MAP_CRS, case_for
from .ltc_forest_score import METHODS, error_stats, frozen_rows, immutable_json, summarize, timeline
from .ltc_forest_summary import case_files
from lab.uav_visloc_check import fingerprint, write_json


def variant_files(folder, case):
    base = case_files(folder, case)
    return tuple(path.with_name(path.name.replace(f"-{stage}.json", f"-pnp10-{stage}.json"))
                 for path, stage in zip(base, ("visual", "trajectories", "scores"), strict=True))


def load_run(case, paths):
    visual, track, scores = paths
    digest = fingerprint(scores)
    data = immutable_json(scores, digest)
    checked, observations, replay, _ = frozen_rows(visual, track, data["frozen_trajectories_sha256"])
    rows = data["natural"]["rows"]
    if ((data["schema"], data["horizontal_crs"]) != ("ltc-forest-scores-v1", MAP_CRS)
            or checked != case or case_for(data) != case or data["frozen_visual"] != replay["frozen_visual"]
            or timeline(rows) != timeline(replay["natural"])):
        raise ValueError(f"Inconsistent score provenance for {case.name}: {scores}")
    for row, estimate, observation in zip(rows, replay["natural"], observations["rows"], strict=True):
        if row["map_match_status"] != observation["status"] or estimate["map_match_status"] != observation["status"]:
            raise ValueError(f"Score status differs from the frozen observations: {scores}")
        if any((row["errors_m"][name] is None) != (estimate[name] is None) for name in METHODS):
            raise ValueError(f"Score availability differs from the frozen estimates: {scores}")
    return observations, replay, data, digest


def compare_method(base, trial):
    shared = [(b, a) for b, a in zip(base, trial, strict=True) if b is not None and a is not None]
    added = [a for b, a in zip(base, trial, strict=True) if b is None and a is not None]
    return {"pnp20": summarize(base), "pnp10": summarize(trial),
            "shared_outputs": {"samples": len(shared), "pnp20": error_stats([b for b, _ in shared]),
                               "pnp10": error_stats([a for _, a in shared])},
            "new_outputs_at_10": summarize(added) if added else None,
            "new_outputs_over_25m": sum(a > 25 for a in added),
            "lost_outputs_at_10": sum(b is not None and a is None for b, a in zip(base, trial, strict=True))}


def visual_changes(before, after, baseline_scores, trial_scores):
    def entry(observation, scored):
        pose = observation["camera_pose"]
        return {"status": observation["status"], "accepted_inliers": None if pose is None else pose["inliers"],
                "horizontal_error_m": scored["errors_m"][METHODS[0]]}

    return [{"frame": b["frame"], "timestamp_us": b["timestamp_us"],
             "pnp20": entry(b, bs), "pnp10": entry(a, ts)}
            for b, a, bs, ts in zip(before, after, baseline_scores, trial_scores, strict=True)
            if b["status"] != a["status"]]


def compare_case(folder, case):
    baseline_paths = case_files(folder, case)
    trial_paths = variant_files(folder, case)
    b, bt, bs, bhash = load_run(case, baseline_paths)
    a, at, ts, ahash = load_run(case, trial_paths)
    keys = ("inputs_sha256", "map_sha256", "model_sha256")
    bm, am = (dict(o["method"]) for o in (b, a))
    b_min, a_min = bm.pop("inliers_min"), am.pop("inliers_min")
    if ((b_min, a_min) != (20, 10) or bm != am or any(b[k] != a[k] for k in keys)
            or timeline(b["rows"]) != timeline(a["rows"])
            or any(bt[key] != at[key] for key in ("parameters", "imu_sha256"))
            or bs["reference"]["normalized_slice_sha256"] != ts["reference"]["normalized_slice_sha256"]):
        raise ValueError(f"Expected the same frames, map, reference and settings except the PnP count: {case.name}")
    base, trial = (d["natural"]["rows"] for d in (bs, ts))
    return {"terrain": case.terrain.name, "campaign": case.campaign, "files": {
                "pnp20": {"scores": baseline_paths[-1].name, "sha256": bhash},
                "pnp10": {"scores": trial_paths[-1].name, "sha256": ahash}},
            "status_counts": {"pnp20": bs["map_match_status_counts"], "pnp10": ts["map_match_status_counts"]},
            "visual_status_changes": visual_changes(b["rows"], a["rows"], base, trial),
            "methods": {m: compare_method([r["errors_m"][m] for r in base],
                                          [r["errors_m"][m] for r in trial]) for m in METHODS}}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=RESULTS_DIR)
    parser.add_argument("--case", nargs="+", choices=CASES, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = {name: compare_case(args.folder, CASES[name]) for name in args.case}
    write_json(args.out, {"schema": "ltc-pnp-inlier-comparison-v1", "cases": result})
