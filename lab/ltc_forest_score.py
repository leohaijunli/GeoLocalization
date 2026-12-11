"""Score an LTC forest replay only after the visual and fused outputs are frozen."""

from argparse import ArgumentParser
from collections import Counter
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path

import numpy as np
from pyproj import Transformer

from lab.ltc_forest_cases import MAP_CRS, ORIGINAL, case_for
from lab.ltc_forest_inputs import Ranges, csv_window
from lab.uav_visloc_check import fingerprint, write_json


BRANCHES = ("natural", "controlled_blackout")
METHODS = ("visual_en_m", "constant_velocity_en_m", "vision_imu_en_m")
LIMITS_M = (5, 10, 25)


def immutable_json(path, digest):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest.lower():
        raise ValueError(f"Incorrect freeze record: {path}")
    return json.loads(raw)


def timeline(rows):
    return [(r["frame"], r["timestamp_us"]) for r in rows]


def frozen_rows(visual, trajectories, digest):
    result = immutable_json(trajectories, digest)
    if (result.get("schema"), result.get("horizontal_crs")) != ("ltc-forest-trajectories-v1", MAP_CRS):
        raise ValueError("Not a frozen LTC forest comparison")
    case = case_for(result)
    reference = result["frozen_visual"]
    originals = immutable_json(visual, reference["sha256"])
    if ((originals.get("schema"), originals.get("horizontal_crs")) != ("ltc-forest-visual-v1", MAP_CRS)
            or case_for(originals) != case):
        raise ValueError("Not the corresponding visual observations")
    case.validate_timeline(originals["rows"])
    times = timeline(originals["rows"])
    if any(timeline(result[key]) != times for key in BRANCHES):
        raise ValueError("The estimates are not on the same timestamps")
    return case, originals, result, np.array([t for _, t in times], dtype=np.int64)


def parse_reference(text, stamps):
    """Convert ETRS89 horizontal INS coordinates and interpolate to camera times."""
    table = list(csv.DictReader(StringIO(text)))
    times = np.array([int(r["timestamp"]) for r in table], dtype=np.int64)
    lo, hi = times[0], times[-1]
    steps = np.diff(times)
    if not lo <= stamps[0] < stamps[-1] <= hi or (steps <= 0).any() or steps.max() > 10_001:
        raise ValueError("Reference does not bracket the full camera timeline without gaps")
    ll = np.array([(float(r["longitude"]), float(r["latitude"])) for r in table])
    if not np.isfinite(ll).all():
        raise ValueError("Non-finite position in the reference window")
    project = Transformer.from_crs("EPSG:4258", MAP_CRS, always_xy=True)
    e, n = project.transform(*ll.T, errcheck=True)
    out = np.stack([np.interp(stamps-lo, times-lo, a) for a in (e, n)], axis=1)
    ix = times.searchsorted(stamps).clip(1, len(times)-1)
    near = np.where(stamps-times[ix-1] <= times[ix]-stamps, ix-1, ix)
    status = Counter(table[i]["status.type"] for i in near)
    accuracy = np.array([[float(table[i][f"position_accuracy.{axis}"]) for axis in "xy"] for i in near])
    qa = {"source_rows_with_margins": len(table), "stated_status_type_at_camera_times": dict(status),
          "max_reference_step_us": int(steps.max()),
          "max_camera_to_nearest_reference_us": int(np.max(np.abs(stamps-times[near]))),
          "median_stated_horizontal_axis_std_m": np.median(accuracy, axis=0).tolist(),
          "reference_sampled_path_length_m": float(np.linalg.norm(np.diff(out, axis=0), axis=1).sum())}
    return out, qa


def error_stats(values):
    if not len(values):
        return None
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite score")
    return {"median_m": float(np.median(values)), "rmse_m": float(np.sqrt(np.mean(values**2))),
            "p95_m": float(np.percentile(values, 95)), "max_m": float(values.max())}


def summarize(errors):
    valid = np.array([v for v in errors if v is not None])
    return {
        "outputs": len(valid), "samples": len(errors), "output_fraction": len(valid) / len(errors),
        "horizontal_error_on_outputs": error_stats(valid),
        "within_m_all_samples": {str(m): int((valid <= m).sum()) for m in LIMITS_M},
    }


def compare(rows, reference):
    scored = []
    for row, truth in zip(rows, reference, strict=True):
        errors = {}
        for name in METHODS:
            value = row[name]
            if value is not None and np.shape(value) != (2,):
                raise ValueError("Expected an east/north position")
            errors[name] = float(np.linalg.norm(np.asarray(value) - truth)) if value is not None else None
        scored.append({"frame": row["frame"], "timestamp_us": row["timestamp_us"], "t_s": row["t_s"],
                       "fusion_status": row["fusion_status"], "visual_withheld": row["visual_withheld"],
                       "map_match_status": row["map_match_status"], "imu_age_s": row["imu_age_s"], "errors_m": errors})

    def paired(names, filt):
        overlap = [r for r in scored if filt(r) and all(r["errors_m"][k] is not None for k in names)]
        return {"samples": len(overlap), **{k: error_stats([r["errors_m"][k] for r in overlap]) for k in names}}

    return {
        "summary": {k: summarize([r["errors_m"][k] for r in scored]) for k in METHODS},
        "fusion_status_counts": dict(Counter(row["fusion_status"] for row in rows)),
        "on_shared_visual_timestamps": paired((METHODS[0], METHODS[2]), lambda r: True),
        "imu_only_vs_constant_velocity": paired(METHODS[1:], lambda r: r["fusion_status"] == "imu_only"),
        "imu_only_errors": error_stats([r["errors_m"][METHODS[2]] for r in scored if r["fusion_status"] == "imu_only"]),
        "largest_imu_only_age_s": max((r["imu_age_s"] for r in scored if r["fusion_status"] == "imu_only"), default=None),
        "rows": scored,
    }


def score(visual, trajectories, digest, out, reference_cache=None):
    if out.exists():
        raise FileExistsError(out)
    case, obs, replay, stamps = frozen_rows(visual, trajectories, digest)
    url = case.base + "ins.csv"
    if reference_cache is None:
        import requests

        with requests.Session() as session:
            source = Ranges(url, session)
            text = csv_window(source, int(stamps[0]), int(stamps[-1]))
        identity = {"url": url, "source_bytes": source.size, "etag": source.etag}
    else:
        text = reference_cache.read_text(encoding="ascii")
        identity = {"url": url}
    identity["normalized_slice_sha256"] = sha256(text.replace("\r\n", "\n").encode("ascii")).hexdigest()
    coords, ref_stats = parse_reference(text, stamps)
    result = {"schema": "ltc-forest-scores-v1", "campaign": case.campaign, "horizontal_crs": MAP_CRS,
              **({} if case == ORIGINAL else {"case": case.name}),
              "horizontal_target": "body position, compared to the publisher's RTK-GNSS/INS reference",
              "frozen_visual": replay["frozen_visual"], "frozen_trajectories_sha256": digest.lower(),
              "code_sha256": fingerprint(Path(__file__)), "reference": {**identity, **ref_stats},
              "window_coverage_is_counted_for_all_frames": True,
              "map_match_status_counts": dict(Counter(r["status"] for r in obs["rows"]))}
    for key in BRANCHES:
        result[key] = compare(replay[key], coords)
        print(key, json.dumps(result[key]["summary"], allow_nan=False), flush=True)
        print("On IMU-only timestamps:", result[key]["imu_only_vs_constant_velocity"], flush=True)
    write_json(out, result)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--visual", type=Path, required=True)
    p.add_argument("--trajectories", type=Path, required=True)
    p.add_argument("--expected-sha256", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--reference-cache", type=Path, help="Optional pre-cut INS CSV for offline scoring")
    a = p.parse_args()
    score(a.visual, a.trajectories, a.expected_sha256, a.out, a.reference_cache)
