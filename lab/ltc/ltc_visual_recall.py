"""Score frozen visual camera poses at the LTC paper's joint 5 m / 5° threshold."""

from argparse import ArgumentParser
import csv
from hashlib import sha256
from io import StringIO
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from lab.uav_visloc_check import write_json

from . import RESULTS_DIR
from .ltc_demo_video import DEFAULT, load_continuous_run
from .ltc_flight_overview import GEOID_SHA256, height_transform
from .ltc_forest_cases import CASES, RANDOM_WATER
from .ltc_forest_score import immutable_json
from .ltc_forest_summary import case_files
from .ltc_pnp_compare import load_run


NED_TO_ENU = np.array([[0., 1., 0.], [1., 0., 0.], [0., 0., -1.]])
MAX_POSITION_M = 5.
MAX_ROTATION_DEG = 5.


def reference_at_keyframes(text, stamps, t_bc, transform):
    rows = list(csv.DictReader(StringIO(text)))
    times = np.array([int(row["timestamp"]) for row in rows], dtype=np.int64)
    steps = np.diff(times)
    if (not len(steps) or len(stamps) < 2 or (steps <= 0).any() or steps.max() > 10_001
            or not times[0] <= stamps[0] < stamps[-1] <= times[-1] or (np.diff(stamps) <= 0).any()):
        raise ValueError("INS must bracket the camera timestamps without gaps")
    right = times.searchsorted(stamps).clip(1, len(times) - 1)
    nearest = np.where(stamps - times[right - 1] <= times[right] - stamps, right - 1, right)
    fields = ("longitude", "latitude", "altitude", "undulation", "quat.x", "quat.y", "quat.z", "quat.w")
    values = np.array([[float(rows[i][field]) for field in fields] for i in nearest])
    if not np.isfinite(values).all():
        raise ValueError("Non-finite INS position or attitude")
    lon, lat, msl, undulation = values[:, :4].T
    east, north, nhn = transform.transform(lon, lat, msl + undulation, errcheck=True)
    # Match pygeon's default INS orientation convention used with the published T_bc.
    # Applying grid convergence on top of those refined extrinsics changes the convention.
    body = NED_TO_ENU @ Rotation.from_quat(values[:, 4:]).as_matrix()
    lever = body @ t_bc[:3, 3]
    return (np.column_stack((east, north, nhn)) + lever,
            np.column_stack((east, north, msl)) + lever,
            body @ t_bc[:3, :3], int(np.max(np.abs(times[nearest] - stamps))))


FAR_CATASTROPHIC_M = 25.


def latency_stats(rows):
    vals = [float(r["latency_ms"]) for r in rows if r.get("latency_ms") is not None]
    if not vals:
        return {"latency_ms_p50": None, "latency_ms_p95": None, "latency_ms_mean": None}
    arr = np.asarray(vals, dtype=float)
    return {"latency_ms_p50": float(np.percentile(arr, 50)),
            "latency_ms_p95": float(np.percentile(arr, 95)),
            "latency_ms_mean": float(np.mean(arr))}


def score_rows(rows, ref_nhn, ref_msl, ref_rotation):
    scored = []
    for row, nhn, msl, ref in zip(rows, ref_nhn, ref_msl, ref_rotation, strict=True):
        pose = row["camera_pose"]
        error = angular = msl_error = None
        if pose is not None:
            position = np.asarray(pose["enu_m"])
            error = float(np.linalg.norm(position - nhn))
            msl_error = float(np.linalg.norm(position - msl))
            relative = ref.T @ np.asarray(pose["r_world_camera"])
            angular = float(np.degrees(Rotation.from_matrix(relative).magnitude()))
        scored.append({"frame": row["frame"], "status": row["status"], "position_error_3d_m": error,
                       "rotation_error_deg": angular, "position_error_if_using_msl_m": msl_error,
                       "latency_ms": row.get("latency_ms")})
    available = [row for row in scored if row["position_error_3d_m"] is not None]
    hits = sum(row["position_error_3d_m"] <= MAX_POSITION_M and row["rotation_error_deg"] <= MAX_ROTATION_DEG
               for row in available)
    fa = len(available) - hits
    return {"queries": len(scored), "visual_poses": len(available), "hits_5m_5deg": hits,
            "r5_5": hits / len(scored), "false_accepts": fa,
            "far_on_outputs": (fa / len(available)) if available else 0.0,
            "far_all_queries": fa / len(scored),
            "far_over_25m": sum(row["position_error_3d_m"] > FAR_CATASTROPHIC_M for row in available),
            **latency_stats(scored),
            "hits_5m_5deg_if_using_msl": sum(row["position_error_if_using_msl_m"] <= MAX_POSITION_M
                                             and row["rotation_error_deg"] <= MAX_ROTATION_DEG for row in available),
            "poses_with_rotation_within_5deg": sum(row["rotation_error_deg"] <= MAX_ROTATION_DEG for row in available),
            "rows": scored}


def compare(folder, cache, grid, out):
    if out.exists():
        raise FileExistsError(out)
    transform = height_transform(grid)
    report = {"schema": "ltc-visual-recall-v1", "scope": "Frozen visual-only poses in the four demo windows",
              "position_threshold_m": MAX_POSITION_M, "rotation_threshold_deg": MAX_ROTATION_DEG,
              "reference": "Nearest INS sample composed with the released T_bc, following pygeon's default rotation convention; "
                           "height converted to the DHHN2016 map datum. Raw MSL is reported as a sensitivity check.",
              "vertical_grid_sha256": GEOID_SHA256, "cases": {}}
    for terrain, name in DEFAULT:
        case = CASES[name]
        baseline, track, scores, _ = load_run(case, case_files(folder, case))
        selected, selected_run, _, _, _ = load_continuous_run(folder, case, baseline, track, scores)
        data = cache / name
        text = (data / "ins-slice.csv").read_text(encoding="ascii")
        digest = scores["reference"]["normalized_slice_sha256"]
        if sha256(text.encode("ascii")).hexdigest() != digest:
            raise ValueError(f"INS slice differs from the scored reference: {name}")
        inputs = immutable_json(data / "inputs.json", baseline["inputs_sha256"])
        extrinsics_hash = inputs["calibrations"]["extrinsics.json"]["sha256"]
        t_bc = np.array(immutable_json(data / "extrinsics.json", extrinsics_hash)["T_bc"])
        stamps = np.array([row["timestamp_us"] for row in baseline["rows"]], dtype=np.int64)
        nhn, msl, rotation, dt = reference_at_keyframes(text, stamps, t_bc, transform)
        if dt != scores["reference"]["max_camera_to_nearest_reference_us"]:
            raise ValueError(f"INS sample times differ from the frozen score: {name}")
        result = {"case": name, "reference_sha256": digest, "extrinsics_sha256": extrinsics_hash,
                  "max_camera_to_ins_us": dt, "visual": selected_run["frozen_visual"],
                  **score_rows(selected["rows"], nhn, msl, rotation)}
        if case == RANDOM_WATER:
            result["without_shoreline"] = {"visual": track["frozen_visual"],
                                           **score_rows(baseline["rows"], nhn, msl, rotation)}
        report["cases"][terrain] = result
    cs = list(report["cases"].values())
    tq, tp, th = sum(c["queries"] for c in cs), sum(c["visual_poses"] for c in cs), sum(c["hits_5m_5deg"] for c in cs)
    tfa, t25 = sum(c["false_accepts"] for c in cs), sum(c["far_over_25m"] for c in cs)
    report["totals"] = {"queries": tq, "visual_poses": tp, "hits_5m_5deg": th,
                        "r5_5": th / tq if tq else 0.0, "false_accepts": tfa,
                        "far_on_outputs": tfa / tp if tp else 0.0,
                        "far_all_queries": tfa / tq if tq else 0.0, "far_over_25m": t25,
                        **latency_stats([r for c in cs for r in c["rows"]])}
    write_json(out, report)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=RESULTS_DIR)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--geoid-grid", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    opts = parser.parse_args()
    compare(opts.folder, opts.cache, opts.geoid_grid, opts.out)
