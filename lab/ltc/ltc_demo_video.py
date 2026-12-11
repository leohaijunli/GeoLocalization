"""Render a vision+IMU LTC replay with the RTK trajectory and per-frame deviation."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from math import floor, log10
from pathlib import Path
import shutil
import subprocess

import cv2
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import from_bounds
from PIL import Image, ImageDraw, ImageFont

from . import RESULTS_DIR
from .ltc_forest_cases import CASES, MAP_CRS, RANDOM_WATER, case_for
from .ltc_forest_inputs import Ranges, csv_window
from .ltc_forest_score import error_stats, immutable_json, parse_reference, summarize, timeline
from .ltc_forest_summary import case_files
from .ltc_pnp_compare import load_run
from lab.uav_visloc_check import fingerprint, write_json


SIZE = (1920, 1080)
PANEL_X = (56, 666, 1276)
PANEL_W, TILE = 588, 528
TOP = 314
FPS, HOLD_FRAMES, FINAL_EXTRA = 24, 24, 36
CAMERA_W, CAMERA_H = TILE, 363
QUERY_W, QUERY_H = 1600, 1100
CHART_H = 270
TRACK_PX_PER_M, ARROW_PX = .50, 44
DEFAULT = (("forest", "forest02"), ("suburb", "suburb01"), ("urban", "urban01"), ("water", "random-water01"))
TERRAIN_NAMES = {"forest": "Forest", "suburb": "Suburban", "urban": "Urban", "water": "Water"}
SAMPLE_GROUP = {"forest02": "summer follow-up", "suburb01": "initial control", "urban01": "initial control",
                "random-water01": "random sample"}

GOLD = (105, 210, 249)        # BGR for the vision + IMU track
INERTIAL = (246, 170, 211)    # BGR for frames without a visual update in the water replay
INERTIAL_TEXT = "#d3aaf6"
CYAN = (243, 224, 107)        # BGR for the direction of travel on the camera image
MINT = (193, 219, 157)        # BGR for the RTK reference
INK = (238, 244, 233)
SHADE = (29, 34, 19)
DIM = (120, 132, 124)
BAR = (178, 196, 186)
KEYS = (128, 196, 118)        # BGR for every ALIKED keypoint
GLUE = (238, 176, 72)         # BGR for the query endpoint of a LightGlue pair
REJECT = (78, 118, 255)       # BGR for RANSAC points that failed the geometry gate
OVERLAY = ("camera-aligned track and travel arrow at the optical-centre cross, purple IMU-only dashes and navigation "
           "health; water shows Plan A candidate diagnostics, other clips show ALIKED, LightGlue and PnP evidence")
ROBUST_METHOD = "robust vision/IMU fusion of frozen 20-inlier fixes, with continuous IMU fallback and navigation health"
WATER_METHOD = "Plan A shoreline verification + robust vision/IMU fusion (primary candidate only)"
REPLAY_METHOD = ("Robust fusion with continuous IMU fallback and navigation health for all four cases; "
                 "Plan A shoreline verification for water only; RTK is display and scoring only")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def font(size, bold=False):
    for family in (("segoeuib.ttf", "DejaVuSans-Bold.ttf") if bold else ("segoeui.ttf", "DejaVuSans.ttf")):
        try:
            return ImageFont.truetype(family, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def fit_extent(east, north, pad_fraction=.12, minimum_pad=20.):
    """Square, padded (east0, north0, east1, north1) window around both tracks."""
    east, north = np.asarray(east, dtype=float), np.asarray(north, dtype=float)
    require(east.size and north.size and np.isfinite(east).all() and np.isfinite(north).all(),
            "Track coordinates must be finite")
    span = max(float(np.ptp(east)), float(np.ptp(north)))
    pad = max(minimum_pad, pad_fraction * span)
    east_c, north_c = (east.min() + east.max()) / 2, (north.min() + north.max()) / 2
    half = span / 2 + pad
    return east_c - half, north_c - half, east_c + half, north_c + half


def nice_length(raw):
    """Largest 1/2/5 x 10^k value not exceeding raw, for grid spacing and scale bars."""
    require(raw > 0, "Length must be positive")
    base = 10 ** floor(log10(raw))
    return max(multiplier * base for multiplier in (1, 2, 5, 10) if multiplier * base <= raw)


def error_rgb(value):
    if value is None:
        return "#39524a"
    if value <= 5:
        return "#9ddbc1"
    if value <= 10:
        return "#f9d269"
    if value <= 25:
        return "#f2a45c"
    return "#ff7a6b"


def reference_text(case, cache, stamps, record):
    """Reuse the frozen INS slice; never substitute a freshly downloaded reference silently."""
    path = cache / case.name / "ins-slice.csv"
    if path.exists():
        text = path.read_text(encoding="ascii")
    else:
        import requests

        with requests.Session() as session:
            source = Ranges(case.base + "ins.csv", session)
            text = csv_window(source, int(stamps[0]), int(stamps[-1]))
        require((source.size, source.etag) == (record["source_bytes"], record["etag"]),
                f"INS source changed for {case.name}")
        with path.open("x", encoding="ascii", newline="") as f:
            f.write(text)
    digest = sha256(text.replace("\r\n", "\n").encode("ascii")).hexdigest()
    require(digest == record["normalized_slice_sha256"], f"INS slice differs from the scored reference: {case.name}")
    return text


def load_evidence(folder, case, visual_path, observations):
    """Display-only ALIKED/LightGlue/PnP evidence; never feeds the scored positions."""
    path = folder / f"ltc-match-evidence-{case.name}.json"
    require(path.exists(), f"Missing match evidence for {case.name}: run lab.ltc.ltc_match_evidence")
    evidence = json.loads(path.read_bytes())
    require(evidence["schema"] == "ltc-match-evidence-v1" and evidence["case"] == case.name,
            f"Unexpected match-evidence file: {path.name}")
    require(evidence["visual_sha256"] == fingerprint(visual_path),
            f"Match evidence was not derived from the frozen visual file: {case.name}")
    require(evidence["method"]["inliers_min"] == 20,
            f"Match evidence must use the 20-inlier baseline: {case.name}")
    rows = observations["rows"]
    by_frame = {item["frame"]: item for item in evidence["frames"]}
    require(len(evidence["frames"]) == len(by_frame) == len(rows)
            and all(by_frame.get(row["frame"], {}).get("status") == row["status"] for row in rows),
            f"Match evidence covers different frames or match statuses: {case.name}")
    require(all(by_frame[row["frame"]].get("exact") is True for row in rows if row["status"] == "visual_fix"),
            f"Match evidence did not reproduce an accepted pose: {case.name}")
    return by_frame


def load_onboard(data, inputs, observations, run):
    """Load frozen camera pixels and recover camera axes for display only."""
    from .ltc_forest_fusion import imu_noise, load_imu, replay

    replay_options = {}
    if run["schema"] == "ltc-robust-trajectories-v1":
        from .ltc_fusion_robust import replay

        replay_options["continuous_imu"] = run["parameters"]["max_coast_s"] is None
    rows = observations["rows"]
    images = {row["frame"]: row["sha256"] for row in inputs["camera"]["frames"]}
    query_paths = []
    for row in rows:
        path = data / f"{row['frame']}.png"
        require(fingerprint(path) == images[row["frame"]], f"Query image differs from the frozen inputs: {path.name}")
        query_paths.append(path)

    def calibration(name):
        return immutable_json(data / name, inputs["calibrations"][name]["sha256"])

    camera = calibration("camera.json")
    intrinsics = np.asarray(camera["K"], dtype=float)
    require((camera["width"], camera["height"]) == (QUERY_W, QUERY_H) and intrinsics.shape == (3, 3)
            and np.isfinite(intrinsics).all() and (intrinsics[:2, 2] >= 0).all()
            and (intrinsics[:2, 2] < [QUERY_W, QUERY_H]).all(), "Unexpected replay camera calibration")
    centre = tuple(round(v) for v in scaled(intrinsics[:2, 2])[0])

    imu_path = data / "imu.csv"
    require(fingerprint(imu_path) == inputs["imu"]["sha256"] == run["imu_sha256"],
            "IMU samples differ from the frozen replay")
    imu = load_imu(imu_path, rows[0]["timestamp_us"])
    t_bc = np.asarray(calibration("extrinsics.json")["T_bc"], dtype=float)
    noise = imu_noise(calibration("imu_noise.json"))
    rotations = []
    reproduced = replay(rows, imu, noise, t_bc, origin=np.array([*inputs["map_bounds"][:2], 0.]),
                         camera_rotations=rotations, **replay_options)
    for actual, frozen in zip(reproduced, run["natural"], strict=True):
        a, b = actual["vision_imu_en_m"], frozen["vision_imu_en_m"]
        require(actual["fusion_status"] == frozen["fusion_status"] and (a is None) == (b is None)
                 and (a is None or np.allclose(a, b, atol=1e-6, rtol=0)),
                 f"Camera orientation replay does not reproduce the frozen result for frame {frozen['frame']}")
        if replay_options.get("continuous_imu"):
            health, recorded = (row["navigation_health"] for row in (actual, frozen))
            sigma, expected = (row["horizontal_sigma_m"] for row in (health, recorded))
            require(health["status"] == recorded["status"] and health["visual_age_s"] == recorded["visual_age_s"]
                    and (sigma is None) == (expected is None)
                    and (sigma is None or abs(sigma - expected) < 1e-6),
                    f"Navigation health differs from the frozen result for frame {frozen['frame']}")
    return {"query_paths": query_paths, "camera_centre": centre, "camera_rotations": rotations}


def load_continuous_run(folder, case, baseline_observations, baseline, baseline_scores):
    """Load the frozen continuous replay; only water uses shoreline-verified poses."""
    plan_a = case == RANDOM_WATER
    stem = "ltc-landmark-primary-continuous" if plan_a else f"ltc-robust-{case.name}-continuous"
    track_path = folder / f"{stem}-trajectories.json"
    score_path = folder / f"{stem}-scores.json"
    digest = fingerprint(score_path)
    scores = immutable_json(score_path, digest)
    run = immutable_json(track_path, scores["frozen_trajectories_sha256"])
    require((run["schema"], scores["schema"]) == ("ltc-robust-trajectories-v1", "ltc-robust-scores-v1")
            and run["horizontal_crs"] == scores["horizontal_crs"] == MAP_CRS
            and case_for(run) == case_for(scores) == case, f"Wrong robust replay for {case.name}")
    require(run["frozen_visual"] == scores["frozen_visual"], f"Visual provenance differs in the {case.name} score")
    observations = baseline_observations
    if plan_a:
        path = folder / f"ltc-landmark-{case.name}-visual.json"
        require(run["frozen_visual"]["file"] == path.name, "Expected the Plan A visual observations for water")
        observations = immutable_json(path, run["frozen_visual"]["sha256"])
        require((observations["schema"], observations["horizontal_crs"]) == ("ltc-landmark-visual-v1", MAP_CRS)
                and case_for(observations) == case and observations["source_visual"] == baseline["frozen_visual"]
                and all(observations[key] == baseline_observations[key] for key in ("inputs_sha256", "map_sha256"))
                and observations["method"]["inliers_min"] == 20
                and timeline(observations["rows"]) == timeline(baseline_observations["rows"]),
                "Plan A does not use the frozen water images, map or timeline")
    else:
        require(run["frozen_visual"] == baseline["frozen_visual"],
                f"Continuous fusion must reuse the frozen visual fixes for {case.name}")
    params = run["parameters"]
    require(run["imu_sha256"] == baseline["imu_sha256"]
            and params["unreliable_after_visual_s"] == baseline["parameters"]["max_coast_s"]
            and params["reference_ins_or_gnss_input"] is False
            and scores["reference"]["normalized_slice_sha256"] == baseline_scores["reference"]["normalized_slice_sha256"],
            f"Continuous replay differs in IMU, health threshold or scoring reference for {case.name}")
    require(params["primary_candidate_only"] is True and params["max_coast_s"] is None
            and all(row["hypotheses"] <= 1 and "visual_candidates" not in row and "navigation_health" in row
                    for row in run["natural"]), "Expected primary-only replay with continuous IMU and health")
    rows = [{k: v for k, v in row.items() if k != "candidates"} for row in observations["rows"]]
    return dict(observations, rows=rows), run, scores, digest, track_path


def shared_comparison(baseline_scores, robust_scores):
    before, after = (s["natural"]["rows"] for s in (baseline_scores, robust_scores))
    require(timeline(before) == timeline(after), "Cannot compare different scoring timelines")
    key = "vision_imu_en_m"
    pairs = [(a["errors_m"][key], b["errors_m"][key]) for a, b in zip(before, after, strict=True)
             if a["errors_m"][key] is not None and b["errors_m"][key] is not None]
    require(pairs, "No shared positions for the fusion comparison")
    old, new = zip(*pairs)
    return {"shared_outputs": len(pairs), "baseline_rmse_m": error_stats(old)["rmse_m"],
            "robust_rmse_m": error_stats(new)["rmse_m"]}


def load_case(folder, cache, case):
    paths = case_files(folder, case)
    observations, baseline, baseline_scores, _ = load_run(case, paths)
    if observations["method"]["inliers_min"] != 20:
        raise ValueError(f"Expected the 20-inlier baseline: {case.name}")
    # The baseline score pins the byte range and source identity for the INS download.
    reference_record = baseline_scores["reference"]
    plan_a = case == RANDOM_WATER
    observations, run, scores, digest, track_path = load_continuous_run(folder, case, observations, baseline,
                                                                       baseline_scores)
    comparison = shared_comparison(baseline_scores, scores)

    data = cache / case.name
    inputs = json.loads((data / "inputs.json").read_bytes())
    map_info = json.loads((data / "map.json").read_bytes())
    require((observations["inputs_sha256"], observations["map_sha256"])
            == (fingerprint(data / "inputs.json"), fingerprint(data / "map.json")),
            f"Visual provenance differs from the local inputs: {case.name}")
    require(map_info["horizontal_crs"] == MAP_CRS and fingerprint(data / "ortho.tif") == map_info["ortho"]["sha256"],
            f"Orthophoto differs from the frozen map: {case.name}")

    onboard = load_onboard(data, inputs, observations, run)

    stamps = np.array([row["timestamp_us"] for row in observations["rows"]], dtype=np.int64)
    reference, quality = parse_reference(reference_text(case, cache, stamps, reference_record), stamps)
    require(quality["source_rows_with_margins"] == scores["reference"]["source_rows_with_margins"]
            and quality["max_reference_step_us"] == scores["reference"]["max_reference_step_us"]
            and quality["max_camera_to_nearest_reference_us"] == scores["reference"]["max_camera_to_nearest_reference_us"]
            and quality["stated_status_type_at_camera_times"] == scores["reference"]["stated_status_type_at_camera_times"]
            and np.allclose(quality["median_stated_horizontal_axis_std_m"],
                            scores["reference"]["median_stated_horizontal_axis_std_m"], rtol=0, atol=1e-12),
            f"INS interpolation differs from the scored reference: {case.name}")

    estimates = run["natural"]
    scored = scores["natural"]["rows"]
    require(len(estimates) == len(scored) == len(onboard["query_paths"]) == 14, f"Expected 14 frames: {case.name}")
    errors = []
    for k, (obs, estimate, score) in enumerate(zip(observations["rows"], estimates, scored, strict=True)):
        require((estimate["frame"], estimate["timestamp_us"]) == (obs["frame"], obs["timestamp_us"])
                and (score["frame"], score["timestamp_us"]) == (obs["frame"], obs["timestamp_us"]),
                f"Timelines differ at frame {obs['frame']}: {case.name}")
        require(estimate["map_match_status"] == score["map_match_status"] == obs["status"],
                f"Match status differs at frame {obs['frame']}: {case.name}")
        position = estimate["vision_imu_en_m"]
        value = None if position is None else float(np.linalg.norm(np.asarray(position) - reference[k]))
        reported = score["errors_m"]["vision_imu_en_m"]
        require((value is None) == (reported is None)
                and (value is None or abs(value - reported) < 1e-6),
                f"Recomputed RTK error differs from the frozen score: {case.name}")
        errors.append(value)
    summary = summarize(errors)
    require(summary == scores["natural"]["summary"]["vision_imu_en_m"],
             f"Video statistics would not reproduce the frozen score: {case.name}")
    fusion_counts = dict(Counter(row["fusion_status"] for row in estimates))
    require(fusion_counts == scores["natural"]["fusion_status_counts"], f"Fusion statuses differ from score: {case.name}")
    return {**onboard, "case": case, "plan_a": plan_a, "map_info": map_info, "observations": observations,
            "estimates": estimates, "positions": [row["vision_imu_en_m"] for row in estimates],
            "errors": errors, "reference": reference, "summary": summary, "trajectory_sha256": fingerprint(track_path),
            "scores_sha256": digest, "comparison": comparison,
            "imu_only": [row["fusion_status"] == "imu_only" for row in estimates],
            "unreliable_after_visual_s": run["parameters"]["unreliable_after_visual_s"],
            "visual_sha256": run["frozen_visual"]["sha256"],
            "evidence": {} if plan_a else load_evidence(folder, case, paths[0], observations),
            "evidence_sha256": None if plan_a else fingerprint(folder / f"ltc-match-evidence-{case.name}.json"),
            "ortho_path": data / "ortho.tif",
            "ins_slice_sha256": scores["reference"]["normalized_slice_sha256"],
            "status_counts": dict(sorted(Counter(row["status"] for row in observations["rows"]).items())),
            "fusion_status_counts": dict(sorted(fusion_counts.items()))}


def dashed_polyline(image, points, color, thickness, dash=10, gap=7):
    for a, b in zip(points, points[1:]):
        a, b = np.asarray(a, float), np.asarray(b, float)
        length = float(np.linalg.norm(b - a))
        if length == 0:
            continue
        unit, offset = (b - a) / length, 0.
        while offset < length:
            stop = min(offset + dash, length)
            start = tuple(np.rint(a + unit * offset).astype(int))
            end = tuple(np.rint(a + unit * stop).astype(int))
            cv2.line(image, start, end, color, thickness, cv2.LINE_AA)
            offset = stop + gap


def dashed_line(draw, x0, x1, y, color, dash=6, gap=5):
    x = x0
    while x < x1:
        draw.line((x, y, min(x + dash, x1), y), fill=color, width=1)
        x += dash + gap


def track_segment(image, a, b, inertial):
    if inertial:
        dashed_polyline(image, (a, b), SHADE, 7, dash=8, gap=6)
        dashed_polyline(image, (a, b), INERTIAL, 4, dash=8, gap=6)
    else:
        cv2.line(image, a, b, SHADE, 7, cv2.LINE_AA)
        cv2.line(image, a, b, GOLD, 4, cv2.LINE_AA)


def ortho_panel(path, extent):
    with rasterio.open(path) as source:
        require(source.crs is not None and source.crs.to_string() == MAP_CRS and source.count == 1,
                "The orthophoto must be the fixed single-band MAP_CRS crop")
        bounds = source.bounds
        require(bounds.left <= extent[0] and extent[2] <= bounds.right
                and bounds.bottom <= extent[1] and extent[3] <= bounds.top,
                "Tracks leave the fixed orthophoto")
        window = from_bounds(*extent, transform=source.transform)
        gray = source.read(1, window=window, out_shape=(TILE, TILE), resampling=Resampling.average)
    panel = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR).astype(np.float32) * np.array([.82, .90, .86])
    return np.clip(panel, 0, 255).astype(np.uint8)


def map_panel(panel, extent, reference, estimates, index, imu_only=None):
    east0, north0, east1, north1 = extent

    def pixel(xy):
        return (int(round((xy[0] - east0) / (east1 - east0) * (TILE - 1))),
                int(round((north1 - xy[1]) / (north1 - north0) * (TILE - 1))))

    step = nice_length((east1 - east0) / 5)
    grid = panel.copy()
    for east in np.arange(np.ceil(east0 / step) * step, east1, step):
        cv2.line(grid, pixel((east, north0)), pixel((east, north1)), (52, 70, 60), 1, cv2.LINE_AA)
    for north in np.arange(np.ceil(north0 / step) * step, north1, step):
        cv2.line(grid, pixel((east0, north)), pixel((east1, north)), (52, 70, 60), 1, cv2.LINE_AA)
    panel = cv2.addWeighted(panel, .80, grid, .20, 0)

    for k in range(index + 1):
        if estimates[k] is None:
            continue
        cv2.line(panel, pixel(estimates[k]), pixel(reference[k]), (72, 82, 150), 1, cv2.LINE_AA)
    if estimates[index] is not None:
        cv2.line(panel, pixel(estimates[index]), pixel(reference[index]), SHADE, 6, cv2.LINE_AA)
        cv2.line(panel, pixel(estimates[index]), pixel(reference[index]), (94, 110, 255), 3, cv2.LINE_AA)

    dashed_polyline(panel, [pixel(xy) for xy in reference], MINT, 2, dash=9, gap=7)

    previous = None
    for k in range(index + 1):
        current = estimates[k]
        if current is None:
            previous = None
            continue
        here = pixel(current)
        inertial = imu_only is not None and imu_only[k]
        if previous is not None:
            track_segment(panel, previous, here, inertial)
        cv2.circle(panel, here, 3, INERTIAL if inertial else GOLD, -1, cv2.LINE_AA)
        previous = here

    cv2.circle(panel, pixel(reference[index]), 7, SHADE, 2, cv2.LINE_AA)
    cv2.circle(panel, pixel(reference[index]), 7, MINT, 2, cv2.LINE_AA)
    if estimates[index] is not None:
        cv2.circle(panel, pixel(estimates[index]), 9, SHADE, -1, cv2.LINE_AA)
        colour = INERTIAL if imu_only is not None and imu_only[index] else GOLD
        cv2.circle(panel, pixel(estimates[index]), 8, colour, 2, cv2.LINE_AA)

    length = nice_length((east1 - east0) / 6)
    scale_px = round(length / (east1 - east0) * (TILE - 1))
    cv2.rectangle(panel, (14, TILE - 50), (30 + scale_px, TILE - 12), SHADE, -1)
    cv2.line(panel, (22, TILE - 28), (22 + scale_px, TILE - 28), INK, 2, cv2.LINE_AA)
    cv2.putText(panel, f"{length:.0f} m", (22, TILE - 33), cv2.FONT_HERSHEY_SIMPLEX, .5, INK, 1, cv2.LINE_AA)
    cv2.circle(panel, (TILE - 34, 36), 22, SHADE, -1, cv2.LINE_AA)
    cv2.arrowedLine(panel, (TILE - 34, 52), (TILE - 34, 31), INK, 2, cv2.LINE_AA, tipLength=.35)
    cv2.putText(panel, "N", (TILE - 40, 24), cv2.FONT_HERSHEY_SIMPLEX, .5, INK, 1, cv2.LINE_AA)
    return panel


def scaled(points, limit=None):
    """Map onboard pixel centres (1600 x 1100) to the 528 x 363 camera panel."""
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    if limit is not None:
        points = points[:limit]
    return points * [CAMERA_W / QUERY_W, CAMERA_H / QUERY_H]


def draw_evidence(image, evidence, status):
    """Show what the matcher actually used on the onboard image."""
    if not evidence:
        return
    keys = scaled(evidence.get("query_keypoints") or [])
    for x, y in np.rint(keys).astype(int):
        cv2.circle(image, (int(x), int(y)), 1, KEYS, -1, cv2.LINE_AA)
    raw = np.asarray(evidence.get("raw_pairs") or [], dtype=float).reshape(-1, 4)
    if len(raw):
        for x, y in np.rint(scaled(raw[:, :2])).astype(int):
            cv2.circle(image, (int(x), int(y)), 2, GLUE, 1, cv2.LINE_AA)
    inliers = np.asarray(evidence.get("inlier_pairs") or [], dtype=float)
    if not len(inliers):
        return
    points = scaled(inliers[:, :2])
    accepted = status == "visual_fix"
    colour = GOLD if accepted else REJECT
    if len(points) >= 3:
        hull = cv2.convexHull(np.float32(points))
        cv2.polylines(image, [np.rint(hull).astype(np.int32)], True, colour, 2, cv2.LINE_AA)
    for x, y in np.rint(points).astype(int):
        cv2.circle(image, (int(x), int(y)), 3 if accepted else 2, colour, -1, cv2.LINE_AA)


def motion(positions, index):
    """East/north displacement since the previous frame, without bridging a gap."""
    if index == 0 or positions[index] is None or positions[index - 1] is None:
        return None
    east, north = np.asarray(positions[index]) - np.asarray(positions[index - 1])
    return (float(east), float(north)) if np.hypot(east, north) > 0 else None


def bearing(east, north):
    """Compass bearing in degrees and an eight-point name, north up."""
    angle = float((np.degrees(np.arctan2(east, north)) + 360) % 360)
    return angle, ("N", "NE", "E", "SE", "S", "SW", "W", "NW")[int((angle + 22.5) // 45) % 8]


def draw_camera_track(image, estimates, index, centre, rotation, imu_only=None):
    """Draw the latest uninterrupted trail in camera axes, not a terrain registration."""
    if estimates[index] is None or rotation is None:
        return
    start = index
    while start > 0 and estimates[start - 1] is not None:
        start -= 1
    if start == index:
        return

    offsets = np.asarray(estimates[start:index + 1]) - estimates[index]
    # R_world_camera columns are image-right, image-down and forward in world ENU.
    screen = offsets @ rotation[:2, :2]
    path = np.rint(screen * TRACK_PX_PER_M + centre).astype(np.int32)
    if imu_only is not None and any(imu_only[start + 1:index + 1]):
        for k, (a, b) in enumerate(zip(path, path[1:]), start + 1):
            track_segment(image, a, b, imu_only[k])
    else:
        cv2.polylines(image, [path], False, SHADE, 7, cv2.LINE_AA)
        cv2.polylines(image, [path], False, GOLD, 4, cv2.LINE_AA)

    movement = -screen[-2]
    length = np.linalg.norm(movement)
    if length > 1e-9:
        tip = tuple(round(v) for v in movement * (ARROW_PX / length) + centre)
        cv2.arrowedLine(image, centre, tip, SHADE, 7, cv2.LINE_AA, tipLength=.30)
        cv2.arrowedLine(image, centre, tip, CYAN, 3, cv2.LINE_AA, tipLength=.30)


def camera_panel(query, observation, evidence, estimates, index, centre, rotation, imu_only=None):
    image = cv2.resize(query, (CAMERA_W, CAMERA_H), interpolation=cv2.INTER_AREA)
    draw_evidence(image, evidence, observation["status"])
    draw_camera_track(image, estimates, index, centre, rotation, imu_only)
    pose = observation["camera_pose"]
    if observation["status"] == "visual_fix":
        label, color = "VISUAL FIX", MINT
    elif observation["status"] == "landmark_recovery":
        label, color = "SHORELINE RECOVERY", GOLD
    elif observation["status"] == "ambiguous":
        label, color = "AMBIGUOUS", GOLD
    else:
        label, color = "NO VISUAL FIX", DIM
    if pose is not None:
        label += f"  |  {pose['inliers']} INLIERS"
    (width, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, .62, 2)
    cv2.rectangle(image, (12, 12), (32 + width, 48), SHADE, -1)
    cv2.putText(image, label, (22, 38), cv2.FONT_HERSHEY_SIMPLEX, .62, color, 2, cv2.LINE_AA)
    cv2.drawMarker(image, centre, SHADE, cv2.MARKER_CROSS, 20, 4, cv2.LINE_AA)
    cv2.drawMarker(image, centre, INK, cv2.MARKER_CROSS, 20, 1, cv2.LINE_AA)
    return image


def camera_keyframe(item, query, step):
    observation = item["observations"]["rows"][step]
    return camera_panel(query, observation, item["evidence"].get(observation["frame"]), item["positions"],
                        step, item["camera_centre"], item["camera_rotations"][step], item["imu_only"])


def camera_labels(draw, item, step, t_rel):
    def text(y, words, size, color="#e9f4ee", bold=False):
        draw.text((PANEL_X[0] + 30, y), words, fill=color, font=font(size, bold), anchor="lt")

    observation = item["observations"]["rows"][step]
    estimate = item["estimates"][step]
    fusion = estimate["fusion_status"]
    imu_only = item["imu_only"]
    state = {"visual_seed": "VISUAL SEED", "initialized": "INITIALIZED", "vision_imu": "VISION + IMU",
             "imu_only": "IMU ONLY", "no_position": "NO POSITION"}[fusion]
    state_color = {"no_position": "#a8c8bb", "imu_only": "#f9d269"}.get(fusion, "#9ddbc1")
    if imu_only[step]:
        state_color = INERTIAL_TEXT
    text(700, state, 22, state_color, True)
    age = f"  /  {estimate['imu_age_s']:.1f} s since visual" if imu_only[step] else ""
    text(732, f"frame {observation['frame']}  /  t = {t_rel:.1f} s" + age, 18)
    pose = observation["camera_pose"]
    evidence = item["evidence"].get(observation["frame"])
    if item["plan_a"]:
        landmark = observation["landmark"]
        if pose is None:
            text(758, "No Plan A visual fix; IMU propagates the last state", 15, "#bed4ca")
        else:
            text(758, f"Primary pose: {pose['inliers']} PnP inliers  /  median {pose['median_px']:.1f} px", 15, "#f9d269")
            text(784, f"Water/land agreement {landmark['agreement']:.0%}  /  shoreline median {landmark['shore_median_m']:.1f} m",
                 15, "#bed4ca")
        text(814, "Plan A: shoreline screening; no alternate poses enter fusion", 13, "#9fb8ad")
    elif evidence:
        keys = len(evidence.get("query_keypoints") or [])
        text(758, f"ALIKED {keys} keys  /  LightGlue {evidence.get('pairs', 0)} pairs", 15, "#bed4ca")
        if pose is not None:
            text(784, f"PnP {pose['inliers']} inliers  /  hull {pose['hull_fraction']:.0%}"
                      f"  /  median {pose['median_px']:.1f} px", 15, "#f9d269")
        elif observation["status"] == "ambiguous":
            text(784, f"{evidence.get('count') or 0} PnP points, ambiguous across windows", 15, "#f9d269")
        elif evidence.get("count"):
            text(784, f"{evidence['count']} PnP points in a rejected candidate", 15, "#ffb08a")
        else:
            text(784, "No pose passed the geometric gate", 15, "#bed4ca")
    else:
        text(758, "Match overlay unavailable for this frame", 15, "#bed4ca")
    if not item["plan_a"]:
        text(814, "Overlay: green ALIKED keys | blue LightGlue pairs", 13, "#9fb8ad")
        text(836, "Gold hull: PnP inliers | red: rejected points", 13, "#9fb8ad")
    text(856, "Gold: fused | purple dashes: IMU only | cyan: travel", 13, "#bed4ca")
    movement = motion(item["positions"], step)
    if movement is None:
        text(876, "Grid course (not heading)  --", 14, "#9fb8ad")
    else:
        angle, name = bearing(*movement)
        text(876, f"Grid course (not heading)  {round(angle) % 360:03d}\u00b0 {name}", 14, "#6be0f3")


def chart(draw, index, errors, summary, max_error, imu_only=None):
    x0 = PANEL_X[2] + 30
    left, right = x0 + 42, x0 + TILE
    top, bottom = TOP, TOP + CHART_H
    draw.text((x0, top - 2), "m", fill="#7f9a8c", font=font(12))
    ceiling = max(12., max_error * 1.18)
    limits = sorted(((limit, round(bottom - limit / ceiling * (CHART_H - 12)))
                     for limit in (5, 10, 25) if limit < ceiling), key=lambda pair: pair[1])
    last_label = None
    for limit, y in limits:
        dashed_line(draw, left, right, y, "#466459")
        if last_label is None or y - last_label >= 13:
            draw.text((x0, y - 8), str(limit), fill="#7f9a8c", font=font(11))
            last_label = y
    slot = (right - left) / 14
    bar = 20
    for k, value in enumerate(errors):
        x = left + round(k * slot + (slot - bar) / 2)
        if k > index:
            draw.line((x, bottom - 3, x + bar, bottom - 3), fill="#2b433c", width=2)
            continue
        if value is None:
            draw.line((x, bottom - 3, x + bar, bottom - 3), fill="#39524a", width=2)
            continue
        height = max(2, round(value / ceiling * (CHART_H - 12)))
        box = (x, bottom - height, x + bar, bottom)
        if imu_only is not None and imu_only[k]:
            draw.rectangle(box, outline=INERTIAL_TEXT, width=2)
        else:
            draw.rectangle(box, fill=error_rgb(value))
        if k == index:
            draw.rectangle((x - 2, bottom - height - 2, x + bar + 2, bottom + 2), outline="#e9f4ee", width=1)
    draw.text((left, bottom + 3), "0 s", fill="#7f9a8c", font=font(11))
    draw.text((right - 24, bottom + 3), "13 s", fill="#7f9a8c", font=font(11))
    return summary


def story(t, final, summary, imu_only_count, inertial_now, plan_a):
    if final:
        stats = summary["horizontal_error_on_outputs"]
        caption = (f"{summary['outputs'] - imu_only_count} visually aided estimates + {imu_only_count} IMU-only estimates. "
                   "Navigation health uses the filter model, not the RTK reference.")
        if stats is None:
            return "0 OF 14 POSITIONS  /  NO ACCEPTED FIX", caption
        return f"{summary['outputs']} OF 14 POSITIONS  /  {stats['rmse_m']:.2f} m HORIZONTAL RMS", caption
    if inertial_now:
        return ("NO ACCEPTED VISUAL UPDATE  /  IMU KEEPS PROPAGATING",
                "Purple marks inertial-only estimates. Visual age and model uncertainty show degraded navigation, not a new visual fix.")
    if t < 4:
        if plan_a:
            return ("PLAN A  /  PRIMARY CANDIDATE ONLY",
                    "Water/land agreement and shoreline distance verify the selected pose. Robust fusion uses no alternate candidate.")
        return ("ROBUST FUSION  /  CONTINUOUS IMU FALLBACK",
                "The same map matches feed robust fusion. After initialization, visual loss changes health, not estimate availability.")
    if t < 9:
        return ("EACH CONNECTOR IS THE NAVIGATION DEVIATION",
                 "A line runs from the fused position to RTK at the same camera time. Frames with no position stay empty.")
    return ("THE MAP IS NORTH-UP, IN METRES",
            "The estimated track grows only with positions already output; mint shows the full RTK reference.")


def render(item, extent, ortho, query, step):
    case, errors, reference, estimates = item["case"], item["errors"], item["reference"], item["positions"]
    summary = item["summary"]
    flags = item["imu_only"]
    plan_a = item["plan_a"]
    inertial_now, imu_only_count = flags[step], sum(flags)
    health = item["estimates"][step]["navigation_health"]
    current = errors[step]
    t = item["observations"]["rows"][step]["timestamp_us"]
    t_rel = (t - item["observations"]["rows"][0]["timestamp_us"]) / 1e6
    final = step == 13
    board = Image.new("RGB", SIZE, "#102120")
    draw = ImageDraw.Draw(board)

    def text(x, y, words, size, color="#e9f4ee", bold=False):
        draw.text((x, y), words, fill=color, font=font(size, bold), anchor="lt")

    text(56, 38, "TRAILFIX  /  FIELD LAB  /  LTC REAL FLIGHT REPLAY", 21, "#9ddbc1", True)
    title = "Plan A + robust fusion" if plan_a else "Robust visual + IMU localization"
    text(54, 72, title, 57, bold=True)
    sample = SAMPLE_GROUP[case.name] + ("  /  primary candidate only" if plan_a else "  /  continuous IMU")
    text(58, 147, f"{TERRAIN_NAMES[case.terrain.name]} segment  /  {case.campaign}  /  images {case.first}-{case.last}"
                   f"  /  {sample}", 23, "#acc5ba")
    draw.rounded_rectangle((1612, 43, 1864, 154), 15, fill="#1d3430", outline="#39524a", width=2)
    text(1638, 61, "REPLAY TIME" if not final else "END OF SEGMENT", 16, "#a5cabe", True)
    text(1637, 87, f"00:{t_rel:05.2f}", 40, bold=True)
    draw.rounded_rectangle((56, 191, 1864, 198), 3, fill="#39524a")
    end = 56 + round(1808 * np.clip((step + 1) / 14, 0, 1))
    draw.rounded_rectangle((56, 191, end, 198), 3, fill="#9ddbc1")

    panels = (("01 / CAMERA", "Onboard image"), ("02 / MAP", "North-up orthophoto"),
              ("03 / DEVIATION", "Vision + IMU vs RTK"))
    for x, (kicker, title) in zip(PANEL_X, panels, strict=True):
        draw.rounded_rectangle((x, 218, x + PANEL_W, 897), 16, fill="#1b302d", outline="#37534a", width=2)
        text(x + 30, 241, kicker, 16, "#a5cabe", True)
        text(x + 30, 271, title, 30, bold=True)

    x1, x2, x3 = (x + 30 for x in PANEL_X)
    camera_labels(draw, item, step, t_rel)

    text(x2, 852, "Gold: robust fusion", 16, "#f9d269", True)
    text(x2 + 175, 852, "Purple dashed: IMU only", 15, INERTIAL_TEXT, True)
    text(x2 + 409, 852, "Mint dashed: RTK", 14, "#9ddbc1", True)
    text(x2, 874, "Connector: deviation at this same camera time", 14, "#bed4ca")

    text(x3, CHART_H + TOP + 16, "CURRENT DEVIATION", 14, "#9ddbc1", True)
    deviation_color = INERTIAL_TEXT if inertial_now else "#f9d269" if current is not None else "#a8c8bb"
    text(x3, CHART_H + TOP + 34, "--" if current is None else f"{current:.2f} m", 46,
         deviation_color, True)
    text(x3 + 270, CHART_H + TOP + 16, "RMS TO DATE", 12, "#9ddbc1", True)
    past = [v for v in errors[:step + 1] if v is not None]
    text(x3 + 268, CHART_H + TOP + 36, f"{np.sqrt(np.mean(np.square(past))):.2f} m" if past else "--", 30, bold=True)
    text(x3 + 270, CHART_H + TOP + 74, f"{len(past)} / {step + 1} frames with estimates", 13, "#bed4ca")
    draw.line((x3 + 250, CHART_H + TOP + 14, x3 + 250, CHART_H + TOP + 86), fill="#39524a", width=1)

    stats = summary
    errors_on_outputs = stats["horizontal_error_on_outputs"]
    totals_title = f"SEGMENT TOTAL · 14 FRAMES · {stats['outputs'] - imu_only_count} VISUAL / {imu_only_count} IMU ONLY"
    text(x3, CHART_H + TOP + 112, totals_title, 13, "#9ddbc1", True)
    text(x3, CHART_H + TOP + 133,
         f"outputs {stats['outputs']}/14   median {errors_on_outputs['median_m']:.2f} m   "
         f"RMSE {errors_on_outputs['rmse_m']:.2f} m" if errors_on_outputs else "outputs 0/14", 15)
    if errors_on_outputs:
        text(x3, CHART_H + TOP + 154,
             f"P95 {errors_on_outputs['p95_m']:.2f} m   max {errors_on_outputs['max_m']:.2f} m", 15)
        text(x3, CHART_H + TOP + 175,
             f"within 5 m {stats['within_m_all_samples']['5']}/14   "
             f"within 10 m {stats['within_m_all_samples']['10']}/14   "
              f"within 25 m {stats['within_m_all_samples']['25']}/14", 15)
    state = health["status"].replace("_", "-").upper()
    age, sigma = health["visual_age_s"], health["horizontal_sigma_m"]
    age_label = "--" if age is None else f"{age:.1f} s"
    sigma_label = "--" if sigma is None else f"{sigma:.2f} m"
    colour = {"degraded": INERTIAL_TEXT, "unreliable": "#ff9d86", "unavailable": "#a8c8bb",
              "initializing": "#f9d269"}.get(health["status"], "#9ddbc1")
    text(x3, 798, f"NAVIGATION HEALTH  /  {state}", 16, colour, True)
    text(x3, 826, f"Visual age {age_label}  |  Model horizontal sigma {sigma_label}", 15, "#bed4ca")
    text(x3, 850, "Model uncertainty is not the measured RTK deviation.", 13, "#9fb8ad")

    title, caption = story(t_rel, final, stats, imu_only_count, inertial_now, plan_a)
    draw.rounded_rectangle((56, 917, 1864, 1018), 13, fill="#203631", outline="#466459", width=2)
    text(80, 937, title, 25, "#f9d269", True)
    text(80, 973, caption, 19)
    footer = ("Offline replay: Plan A primary pose only, with continuous IMU and navigation health." if plan_a
              else "Offline replay: robust fusion, continuous IMU and navigation health.")
    text(57, 1040, "LTC: © 2026 Fraunhofer FKIE (CC BY 4.0)  /  DOP10 + bDOM50: © Geobasis NRW (dl-de/zero-2.0)  /  "
                    + footer, 16, "#a5bcb2")

    chart(draw, step, errors, stats, max((v for v in errors if v is not None), default=1.), flags)
    image = cv2.cvtColor(np.asarray(board), cv2.COLOR_RGB2BGR)

    image[TOP:TOP + CAMERA_H, x1:x1 + CAMERA_W] = camera_keyframe(item, query, step)
    image[TOP:TOP + TILE, x2:x2 + TILE] = map_panel(ortho, extent, reference, estimates, step, flags)
    return image


def verify_video(path, frames):
    video = cv2.VideoCapture(str(path))
    try:
        codec = round(video.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, "little").decode("ascii").lower()
        require(video.isOpened() and codec in ("avc1", "h264") and video.get(cv2.CAP_PROP_FPS) == FPS,
                f"Expected H.264 at 24 fps: {path}")
        require(round(video.get(cv2.CAP_PROP_FRAME_COUNT)) == frames, f"Unexpected frame count: {path}")
        seen = 0
        while True:
            ok, frame = video.read()
            if not ok:
                break
            require(frame.shape[:2] == (SIZE[1], SIZE[0]), f"Unexpected frame size: {path}")
            if seen in (0, frames // 2, frames - 1):
                for x in PANEL_X[:2]:
                    require(frame[TOP + 40:TOP + 240:12, x + 65:x + 450:12].std() > 6, f"Empty panel at frame {seen}")
                # Near-zero errors can leave almost the whole chart empty; verify the health readout instead.
                x = PANEL_X[2] + 30
                require(np.count_nonzero(frame[798:864, x:x + TILE].max(axis=2) > 110) > 140,
                        f"Missing navigation health at frame {seen}")
            seen += 1
        require(seen == frames, f"Decoded {seen} of {frames} frames: {path}")
    finally:
        video.release()


def read_query(path):
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    require(image is not None and image.shape == (QUERY_H, QUERY_W, 3), f"Unexpected camera image: {path.name}")
    return image


def encode_keyframes(path, ffmpeg, keyframes):
    require(not path.exists(), f"Choose a new video path: {path}")
    args = [str(ffmpeg), "-hide_banner", "-loglevel", "error", "-n", "-f", "rawvideo", "-pixel_format", "bgr24",
            "-video_size", f"{SIZE[0]}x{SIZE[1]}", "-framerate", str(FPS), "-i", "pipe:0", "-an", "-c:v", "libx264",
            "-threads", "4", "-preset", "fast", "-crf", "19", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
    encoder = subprocess.Popen(args, stdin=subprocess.PIPE)
    frames = 0
    try:
        for step, image in enumerate(keyframes):
            data = image.tobytes()
            count = HOLD_FRAMES + FINAL_EXTRA if step == 13 else HOLD_FRAMES
            for _ in range(count):
                encoder.stdin.write(data)
                frames += 1
        encoder.stdin.close()
        if encoder.wait(timeout=120):
            raise RuntimeError(f"FFmpeg could not encode {path.name}")
    finally:
        if encoder.poll() is None:
            encoder.kill()
            encoder.wait()
    verify_video(path, frames)
    return frames


def encode(item, out_dir, ffmpeg):
    case = item["case"]
    name = f"ltc-{case.terrain.name}-vision-imu.en.mp4"
    path = out_dir / name
    east = [xy[0] for xy in item["reference"]] + [
        xy[0] for xy in item["positions"] if xy is not None]
    north = [xy[1] for xy in item["reference"]] + [
        xy[1] for xy in item["positions"] if xy is not None]
    extent = fit_extent(east, north)
    ortho = ortho_panel(item["ortho_path"], extent)
    keyframes = (render(item, extent, ortho, read_query(query_path), step)
                 for step, query_path in enumerate(item["query_paths"]))
    frames = encode_keyframes(path, ffmpeg, keyframes)
    imu_only = item["imu_only"]
    return {"file": name, "terrain": case.terrain.name, "case": case.name, "campaign": case.campaign,
            "sample_group": SAMPLE_GROUP[case.name], "size": list(SIZE), "fps": FPS, "frames": frames,
            "duration_s": frames / FPS, "method": WATER_METHOD if item["plan_a"] else ROBUST_METHOD,
            "shared_frames_comparison": item["comparison"], "visual_sha256": item["visual_sha256"],
            "imu_only_frames": [r["frame"] for r, marked in zip(item["estimates"], imu_only, strict=True) if marked],
            "unreliable_after_visual_s": item["unreliable_after_visual_s"],
            "query_frames": [observation["frame"] for observation in item["observations"]["rows"]],
            "status_counts": item["status_counts"], "fusion_status_counts": item["fusion_status_counts"],
            "summary": item["summary"], "sha256": fingerprint(path),
            "trajectory_sha256": item["trajectory_sha256"], "scores_sha256": item["scores_sha256"],
            **({"match_evidence_sha256": item["evidence_sha256"]} if item["evidence_sha256"] is not None else {}),
            "map_sha256": item["map_info"]["ortho"]["sha256"],
            "ins_slice_sha256": item["ins_slice_sha256"]}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=RESULTS_DIR)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ffmpeg", type=Path)
    parser.add_argument("--terrain", nargs="+", choices=tuple(TERRAIN_NAMES), default=[name for name, _ in DEFAULT])
    opts = parser.parse_args()
    ffmpeg = (opts.ffmpeg or shutil.which("ffmpeg"))
    require(ffmpeg is not None and Path(ffmpeg).is_file(), "FFmpeg is required")
    selected = [(terrain, name) for terrain, name in DEFAULT if terrain in opts.terrain]
    require(len(selected) == len(set(opts.terrain)), "Unknown terrain selection")
    opts.out.mkdir(parents=True, exist_ok=True)
    manifest = opts.out / "ltc-vision-imu-replay.json"
    require(not manifest.exists(), f"Choose a new manifest path: {manifest}")
    report = {"schema": "ltc-vision-imu-replay-v2", "fps": FPS, "size": list(SIZE), "method": REPLAY_METHOD,
              "overlay": OVERLAY, "cases": {}}
    for terrain, name in selected:
        item = load_case(opts.folder, opts.cache, CASES[name])
        print(f"Rendering {terrain}: {name}", flush=True)
        report["cases"][terrain] = encode(item, opts.out, Path(ffmpeg))
    write_json(manifest, report)
    print(json.dumps(report, indent=2))
