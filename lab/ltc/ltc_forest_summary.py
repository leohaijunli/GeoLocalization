"""Summarize complete, hash-linked LTC score files without reading INS again."""

from argparse import ArgumentParser
from itertools import groupby
from pathlib import Path

from . import RESULTS_DIR
from .ltc_forest_cases import CASES, FOREST, LONG_CASE_NAMES, ORIGINAL, case_for
from .ltc_forest_score import METHODS, error_stats, frozen_rows, immutable_json, summarize, timeline
from .io_utils import fingerprint, write_json


def case_group(case):
    # Long validation cases intentionally overlap the short frozen clips, so
    # they form their own group and never enter the terrain/forest summaries.
    if case.name in LONG_CASE_NAMES:
        return "long"
    # Compare by terrain class name rather than object identity: relaxed long
    # cases such as forest_long_31s use a distinct Terrain instance with a
    # lower minimum share but still belong to the forest group.
    if case.terrain.name == FOREST.name:
        return "forest"
    return "random-terrain" if case.name.startswith("random-") else "terrain"


def case_files(folder, case):
    if case == ORIGINAL:
        stem = "ltc-forest"
    else:
        kind = "forest" if case_group(case) == "forest" else "terrain"
        stem = f"ltc-{kind}-{case.name}"
    return tuple(folder / f"{stem}-{stage}.json" for stage in ("visual", "trajectories", "scores"))


def join_scores(rows):
    def errors(method):
        return [row["errors_m"][method] for row in rows]

    def paired(methods, eligible):
        common = [r["errors_m"] for r in rows if eligible(r) and all(r["errors_m"][m] is not None for m in methods)]
        return {"samples": len(common), **{m: error_stats([r[m] for r in common]) for m in methods}}

    return {"summary": {m: summarize(errors(m)) for m in METHODS},
            "on_shared_visual_timestamps": paired((METHODS[0], METHODS[2]), lambda _: True),
            "imu_only_vs_constant_velocity": paired(METHODS[1:], lambda r: r["fusion_status"] == "imu_only"),
            "natural_missing_vision_paired": paired(METHODS[1:], lambda r: r["fusion_status"] == "imu_only"
                                                    and r["map_match_status"] != "visual_fix")}


def controlled_comparison(natural, control):
    withheld = [c for n, c in zip(natural, control, strict=True)
                if c["visual_withheld"] and n["map_match_status"] == "visual_fix"]
    paired = [r for r in withheld if r["fusion_status"] == "imu_only"
              and all(r["errors_m"][m] is not None for m in METHODS[1:])]
    return {"withheld_usable_visual_fixes": len(withheld), "paired_extrapolation_samples": len(paired),
            **{m: error_stats([r["errors_m"][m] for r in paired]) for m in METHODS[1:]}}


def continuity(rows, method):
    t = [r["t_s"] for r in rows if r["errors_m"][method] is not None]
    spans = [list(group) for present, group in groupby(rows, lambda r: r["errors_m"][method] is not None) if present]
    return {"longest_interval_between_outputs_s": max((b - a for a, b in zip(t, t[1:])), default=None),
            "longest_consecutive_output_samples": max(map(len, spans), default=0)}


def scan_case(folder, case):
    visual, track, scores = case_files(folder, case)
    score_hash = fingerprint(scores)
    score = immutable_json(scores, score_hash)
    checked, _, replay, _ = frozen_rows(visual, track, score["frozen_trajectories_sha256"])
    if (score["schema"] != "ltc-forest-scores-v1" or checked != case or case_for(score) != case
            or score["frozen_visual"]["sha256"] != fingerprint(visual)):
        raise ValueError(f"Score file is not linked to the frozen trajectory for {case.name}")
    natural, control = (score[key] for key in ("natural", "controlled_blackout"))
    for name, branch in (("natural", natural), ("controlled_blackout", control)):
        if timeline(branch["rows"]) != timeline(replay[name]):
            raise ValueError(f"Score timeline differs from frozen {name} trajectory for {case.name}")
    return natural["rows"], {
        "campaign": case.campaign, "terrain": case.terrain.name, "score_sha256": score_hash, "score_file": scores.name,
        "reference_sampled_path_length_m": score["reference"]["reference_sampled_path_length_m"],
        "map_match_status_counts": score["map_match_status_counts"],
        "fusion_status_counts": natural["fusion_status_counts"],
        "continuity_at_1hz": {m: continuity(natural["rows"], m) for m in METHODS},
        "largest_imu_only_age_s": natural["largest_imu_only_age_s"],
        "controlled_blackout": controlled_comparison(natural["rows"], control["rows"]),
        **join_scores(natural["rows"]),
    }


def report(folder, out, group="forest"):
    results = {case.name: scan_case(folder, case) for case in CASES.values()
               if case_group(case) == group}
    if not results:
        raise ValueError(f"No LTC cases in group {group}")
    payload = {"schema": f"ltc-{group}-multicase-summary-v1",
               "scope": "Natural results at 1 Hz; no artificial dropouts pooled",
               "cases": {case: entry for case, (_, entry) in results.items()}}
    if group == "forest":
        payload["pooled_new_clips"] = join_scores([row for case, (rows, _) in results.items()
                                                  if case != ORIGINAL.name for row in rows])
        payload["pooled_all_clips"] = join_scores([row for rows, _ in results.values() for row in rows])
    write_json(out, payload)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=RESULTS_DIR)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--group", choices=("forest", "terrain", "random-terrain"), default="forest")
    args = parser.parse_args()
    report(args.folder, args.out, args.group)
