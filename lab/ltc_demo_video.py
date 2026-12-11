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

from lab.ltc_forest_cases import CASES, MAP_CRS
from lab.ltc_forest_inputs import Ranges, csv_window
from lab.ltc_forest_score import parse_reference, summarize
from lab.ltc_forest_summary import case_files
from lab.ltc_pnp_compare import load_run
from lab.uav_visloc_check import fingerprint, write_json


SIZE = (1920, 1080)
PANEL_X = (56, 666, 1276)
PANEL_W, TILE = 588, 528
TOP = 314
FPS, HOLD_FRAMES, FINAL_EXTRA = 24, 24, 36
CAMERA_W, CAMERA_H = TILE, 363
CHART_H = 270
INSET_W, INSET_H, INSET_MARGIN = 150, 128, 10
DEFAULT = (("forest", "forest02"), ("suburb", "suburb01"), ("urban", "urban01"), ("water", "random-water01"))
TERRAIN_NAMES = {"forest": "Forest", "suburb": "Suburban", "urban": "Urban", "water": "Water"}
SAMPLE_GROUP = {"forest02": "summer follow-up", "suburb01": "initial control", "urban01": "initial control",
                "random-water01": "random sample"}

GOLD = (105, 210, 249)        # BGR for the vision + IMU track
MINT = (193, 219, 157)        # BGR for the RTK reference
INK = (238, 244, 233)
SHADE = (29, 34, 19)
DIM = (120, 132, 124)
BAR = (178, 196, 186)
KEYS = (128, 196, 118)        # BGR for every ALIKED keypoint
GLUE = (238, 176, 72)         # BGR for the query endpoint of a LightGlue pair
REJECT = (78, 118, 255)       # BGR for RANSAC points that failed the geometry gate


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
    require(path.exists(), f"Missing match evidence for {case.name}: run lab.ltc_match_evidence")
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


def load_case(folder, cache, case):
    paths = case_files(folder, case)
    observations, replay, scores, digest = load_run(case, paths)
    if observations["method"]["inliers_min"] != 20:
        raise ValueError(f"Expected the 20-inlier baseline: {case.name}")
    data = cache / case.name
    inputs = json.loads((data / "inputs.json").read_bytes())
    map_info = json.loads((data / "map.json").read_bytes())
    require((observations["inputs_sha256"], observations["map_sha256"])
            == (fingerprint(data / "inputs.json"), fingerprint(data / "map.json")),
            f"Visual provenance differs from the local inputs: {case.name}")
    require(map_info["horizontal_crs"] == MAP_CRS and fingerprint(data / "ortho.tif") == map_info["ortho"]["sha256"],
            f"Orthophoto differs from the frozen map: {case.name}")

    images = {row["frame"]: row["sha256"] for row in inputs["camera"]["frames"]}
    query_paths = []
    for row in observations["rows"]:
        path = data / f"{row['frame']}.png"
        require(fingerprint(path) == images[row["frame"]], f"Query image differs from the frozen inputs: {path.name}")
        query_paths.append(path)

    stamps = np.array([row["timestamp_us"] for row in observations["rows"]], dtype=np.int64)
    reference, quality = parse_reference(reference_text(case, cache, stamps, scores["reference"]), stamps)
    require(quality["source_rows_with_margins"] == scores["reference"]["source_rows_with_margins"]
            and quality["max_reference_step_us"] == scores["reference"]["max_reference_step_us"]
            and quality["max_camera_to_nearest_reference_us"] == scores["reference"]["max_camera_to_nearest_reference_us"]
            and quality["stated_status_type_at_camera_times"] == scores["reference"]["stated_status_type_at_camera_times"]
            and np.allclose(quality["median_stated_horizontal_axis_std_m"],
                            scores["reference"]["median_stated_horizontal_axis_std_m"], rtol=0, atol=1e-12),
            f"INS interpolation differs from the scored reference: {case.name}")

    estimates = replay["natural"]
    scored = scores["natural"]["rows"]
    require(len(estimates) == len(scored) == len(query_paths) == 14, f"Expected 14 fixes: {case.name}")
    errors = []
    for k, (obs, estimate, score) in enumerate(zip(observations["rows"], estimates, scored, strict=True)):
        require((estimate["frame"], estimate["timestamp_us"]) == (obs["frame"], obs["timestamp_us"])
                and (score["frame"], score["timestamp_us"]) == (obs["frame"], obs["timestamp_us"]),
                f"Timelines differ at frame {obs['frame']}: {case.name}")
        position = estimate["vision_imu_en_m"]
        value = None if position is None else float(np.linalg.norm(np.asarray(position) - reference[k]))
        reported = score["errors_m"]["vision_imu_en_m"]
        require((value is None) == (reported is None)
                and (value is None or abs(value - reported) < 1e-6),
                f"Recomputed RTK error differs from the frozen score: {case.name}")
        errors.append(value)
    require(summarize(errors) == scores["natural"]["summary"]["vision_imu_en_m"],
            f"Video statistics would not reproduce the frozen score: {case.name}")
    require(len(set(images) & {row["frame"] for row in observations["rows"]}) == 14,
            f"Missing query images: {case.name}")
    return {"case": case, "inputs": inputs, "map_info": map_info, "observations": observations,
            "estimates": estimates, "positions": [row["vision_imu_en_m"] for row in estimates],
            "errors": errors, "reference": reference,
            "quality": quality, "summary": summarize(errors), "trajectory_sha256": fingerprint(paths[1]),
            "scores_sha256": digest, "query_paths": query_paths,
            "evidence": load_evidence(folder, case, paths[0], observations),
            "evidence_sha256": fingerprint(folder / f"ltc-match-evidence-{case.name}.json"),
            "ortho_path": data / "ortho.tif",
            "ins_slice_sha256": scores["reference"]["normalized_slice_sha256"],
            "status_counts": dict(sorted(Counter(row["status"] for row in observations["rows"]).items()))}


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


def map_panel(panel, extent, reference, estimates, index):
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
        if previous is not None:
            cv2.line(panel, previous, here, SHADE, 7, cv2.LINE_AA)
            cv2.line(panel, previous, here, GOLD, 4, cv2.LINE_AA)
        cv2.circle(panel, here, 3, GOLD, -1, cv2.LINE_AA)
        previous = here

    cv2.circle(panel, pixel(reference[index]), 7, SHADE, 2, cv2.LINE_AA)
    cv2.circle(panel, pixel(reference[index]), 7, MINT, 2, cv2.LINE_AA)
    if estimates[index] is not None:
        cv2.circle(panel, pixel(estimates[index]), 9, SHADE, -1, cv2.LINE_AA)
        cv2.circle(panel, pixel(estimates[index]), 8, GOLD, 2, cv2.LINE_AA)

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
    return np.column_stack((points[:, 0] * CAMERA_W / 1600, points[:, 1] * CAMERA_H / 1100))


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


def track_inset(panel, reference, estimates, index, movement):
    """Draw the ground track and its direction of motion inside the camera image."""
    x0, y0 = CAMERA_W - INSET_W - INSET_MARGIN, CAMERA_H - INSET_H - INSET_MARGIN
    sub = panel[y0:y0 + INSET_H, x0:x0 + INSET_W].copy()
    shade = np.full_like(sub, SHADE)
    sub = cv2.addWeighted(shade, .86, sub, .14, 0)
    cv2.rectangle(sub, (0, 0), (INSET_W - 1, INSET_H - 1), (74, 96, 86), 1, cv2.LINE_AA)

    left, top = 18, 26
    side = INSET_H - top - 18
    east0, north0, east1, north1 = fit_extent(
        [xy[0] for xy in reference] + [xy[0] for xy in estimates if xy is not None],
        [xy[1] for xy in reference] + [xy[1] for xy in estimates if xy is not None],
        pad_fraction=.10, minimum_pad=10.)

    def pixel(xy):
        return (int(round(left + (xy[0] - east0) / (east1 - east0) * (side - 1))),
                int(round(top + (north1 - xy[1]) / (north1 - north0) * (side - 1))))

    dashed_polyline(sub, [pixel(xy) for xy in reference], MINT, 1, dash=5, gap=4)
    previous = None
    for k in range(index + 1):
        current = estimates[k]
        if current is None:
            previous = None
            continue
        here = pixel(current)
        if previous is not None:
            cv2.line(sub, previous, here, SHADE, 4, cv2.LINE_AA)
            cv2.line(sub, previous, here, GOLD, 2, cv2.LINE_AA)
        previous = here
    if estimates[index] is not None:
        here = pixel(estimates[index])
        cv2.circle(sub, here, 5, SHADE, -1, cv2.LINE_AA)
        cv2.circle(sub, here, 4, GOLD, -1, cv2.LINE_AA)
        if movement is not None:
            unit = np.array([movement[0], -movement[1]], dtype=float)
            unit /= np.linalg.norm(unit)
            tip = (int(round(here[0] + unit[0] * 17)), int(round(here[1] + unit[1] * 17)))
            cv2.arrowedLine(sub, here, tip, SHADE, 5, cv2.LINE_AA, tipLength=.42)
            cv2.arrowedLine(sub, here, tip, GOLD, 3, cv2.LINE_AA, tipLength=.42)

    cv2.putText(sub, "GROUND TRACK", (9, 15), cv2.FONT_HERSHEY_SIMPLEX, .38, INK, 1, cv2.LINE_AA)
    cv2.arrowedLine(sub, (INSET_W - 16, 34), (INSET_W - 16, 16), INK, 1, cv2.LINE_AA, tipLength=.5)
    cv2.putText(sub, "N", (INSET_W - 20, 15), cv2.FONT_HERSHEY_SIMPLEX, .30, INK, 1, cv2.LINE_AA)
    panel[y0:y0 + INSET_H, x0:x0 + INSET_W] = sub
    return panel


def camera_panel(query, observation, evidence, reference, estimates, index, movement):
    image = cv2.resize(query, (CAMERA_W, CAMERA_H), interpolation=cv2.INTER_AREA)
    draw_evidence(image, evidence, observation["status"])
    track_inset(image, reference, estimates, index, movement)
    pose = observation["camera_pose"]
    if observation["status"] == "visual_fix":
        label, color = "VISUAL FIX", MINT
    elif observation["status"] == "ambiguous":
        label, color = "AMBIGUOUS", GOLD
    else:
        label, color = "NO VISUAL FIX", DIM
    if pose is not None:
        label += f"  |  {pose['inliers']} INLIERS"
    (width, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, .62, 2)
    cv2.rectangle(image, (12, 12), (32 + width, 48), SHADE, -1)
    cv2.putText(image, label, (22, 38), cv2.FONT_HERSHEY_SIMPLEX, .62, color, 2, cv2.LINE_AA)
    centre = CAMERA_W // 2, CAMERA_H // 2
    cv2.drawMarker(image, centre, SHADE, cv2.MARKER_CROSS, 20, 4, cv2.LINE_AA)
    cv2.drawMarker(image, centre, INK, cv2.MARKER_CROSS, 20, 1, cv2.LINE_AA)
    return image


def chart(draw, index, errors, summary, max_error):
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
        draw.rectangle((x, bottom - height, x + bar, bottom), fill=error_rgb(value))
        if k == index:
            draw.rectangle((x - 2, bottom - height - 2, x + bar + 2, bottom + 2), outline="#e9f4ee", width=1)
    draw.text((left, bottom + 3), "0 s", fill="#7f9a8c", font=font(11))
    draw.text((right - 24, bottom + 3), "13 s", fill="#7f9a8c", font=font(11))
    return summary


def story(t, final, summary):
    if final:
        stats = summary["horizontal_error_on_outputs"]
        if stats is None:
            return ("0 OF 14 POSITIONS  /  NO ACCEPTED FIX",
                    "Frozen estimates scored only after freezing. RTK is the score, not a per-frame input. Short segment, not a terrain-wide claim.")
        return (f"{summary['outputs']} OF 14 POSITIONS  /  {stats['rmse_m']:.2f} m HORIZONTAL RMS",
                "Frozen estimates scored only after freezing. RTK is the score, not a per-frame input. Short segment, not a terrain-wide claim.")
    if t < 4:
        return ("VISION + IMU ON A REAL LTC SEGMENT",
                 "Gold is the fused ground track; mint dashed is the publisher's RTK/INS reference. One image per second.")
    if t < 9:
        return ("EACH CONNECTOR IS THE NAVIGATION DEVIATION",
                 "A line runs from the fused position to RTK at the same camera time. Frames with no position stay empty.")
    return ("THE MAP IS NORTH-UP, IN METRES",
            "The orthophoto crop follows both tracks. Gold grows only with positions already output; mint shows the whole reference.")


def render(item, extent, ortho, query, step):
    case, errors, reference, estimates = item["case"], item["errors"], item["reference"], item["positions"]
    observation = item["observations"]["rows"][step]
    summary = item["summary"]
    current = errors[step]
    movement = motion(estimates, step)
    t = item["observations"]["rows"][step]["timestamp_us"]
    t_rel = (t - item["observations"]["rows"][0]["timestamp_us"]) / 1e6
    final = step == 13
    board = Image.new("RGB", SIZE, "#102120")
    draw = ImageDraw.Draw(board)

    def text(x, y, words, size, color="#e9f4ee", bold=False):
        draw.text((x, y), words, fill=color, font=font(size, bold), anchor="lt")

    text(56, 38, "TRAILFIX  /  FIELD LAB  /  LTC REAL FLIGHT REPLAY", 21, "#9ddbc1", True)
    text(54, 72, "Visual + IMU localization", 57, bold=True)
    text(58, 147, f"{TERRAIN_NAMES[case.terrain.name]} segment  /  {case.campaign}  /  images {case.first}-{case.last}"
                  f"  /  {SAMPLE_GROUP[case.name]}", 23, "#acc5ba")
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
    fusion = item["estimates"][step]["fusion_status"]
    state = {"visual_seed": "VISUAL SEED", "initialized": "INITIALIZED", "vision_imu": "VISION + IMU",
             "imu_only": "IMU ONLY", "no_position": "NO POSITION"}[fusion]
    state_color = {"no_position": "#a8c8bb", "imu_only": "#f9d269"}.get(fusion, "#9ddbc1")
    text(x1, 700, state, 22, state_color, True)
    text(x1, 732, f"frame {observation['frame']}  /  t = {t_rel:.1f} s", 18)
    pose = observation["camera_pose"]
    evidence = item["evidence"].get(observation["frame"])
    if evidence:
        keys = len(evidence.get("query_keypoints") or [])
        text(x1, 758, f"ALIKED {keys} keys  /  LightGlue {evidence.get('pairs', 0)} pairs",
             15, "#bed4ca")
        if pose is not None:
            text(x1, 784, f"PnP {pose['inliers']} inliers  /  hull {pose['hull_fraction']:.0%}"
                          f"  /  median {pose['median_px']:.1f} px", 15, "#f9d269")
        elif observation["status"] == "ambiguous":
            text(x1, 784, f"{evidence.get('count') or 0} PnP points, ambiguous across windows", 15, "#f9d269")
        elif evidence.get("count"):
            text(x1, 784, f"{evidence['count']} PnP points in a rejected candidate", 15, "#ffb08a")
        else:
            text(x1, 784, "No pose passed the geometric gate", 15, "#bed4ca")
    else:
        text(x1, 758, "Match overlay unavailable for this frame", 15, "#bed4ca")
    text(x1, 814, "Overlay: green ALIKED keys | blue LightGlue pairs", 13, "#9fb8ad")
    text(x1, 836, "Gold: PnP inliers + hull | red: rejected points", 13, "#9fb8ad")
    if movement is None:
        text(x1, 860, "Estimated direction  --", 15, "#9fb8ad")
    else:
        angle, name = bearing(*movement)
        text(x1, 860, f"Estimated direction  {round(angle) % 360:03d}\u00b0 {name}", 15, "#f9d269")

    text(x2, 852, "Gold: vision + IMU", 16, "#f9d269", True)
    text(x2 + 190, 852, "Mint dashed: RTK", 16, "#9ddbc1", True)
    text(x2, 874, "Connector: deviation at this same camera time", 14, "#bed4ca")

    text(x3, CHART_H + TOP + 16, "CURRENT DEVIATION", 14, "#9ddbc1", True)
    text(x3, CHART_H + TOP + 34, "--" if current is None else f"{current:.2f}", 46,
         "#f9d269" if current is not None else "#a8c8bb", True)
    if current is not None:
        text(x3 + 118, CHART_H + TOP + 62, "m", 20, "#bed4ca")
    text(x3 + 270, CHART_H + TOP + 16, "RMS TO DATE", 12, "#9ddbc1", True)
    past = [v for v in errors[:step + 1] if v is not None]
    text(x3 + 268, CHART_H + TOP + 36, f"{np.sqrt(np.mean(np.square(past))):.2f} m" if past else "--", 30, bold=True)
    text(x3 + 270, CHART_H + TOP + 74, f"{len(past)} / {step + 1} frames observed", 13, "#bed4ca")
    draw.line((x3 + 250, CHART_H + TOP + 14, x3 + 250, CHART_H + TOP + 86), fill="#39524a", width=1)

    stats = summary
    errors_on_outputs = stats["horizontal_error_on_outputs"]
    text(x3, CHART_H + TOP + 112, "SEGMENT TOTAL · 14 FRAMES", 13, "#9ddbc1", True)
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

    title, caption = story(t_rel, final, stats)
    draw.rounded_rectangle((56, 917, 1864, 1018), 13, fill="#203631", outline="#466459", width=2)
    text(80, 937, title, 25, "#f9d269", True)
    text(80, 973, caption, 19)
    text(57, 1040, "Data: Leaving the City (TUM CVG) / NRW DOP10 + bDOM50 / CC BY-NC-SA 4.0. "
                   "Offline replay of frozen 20-inlier estimates.", 16, "#a5bcb2")

    chart(draw, step, errors, stats, max(v for v in errors if v is not None) if any(
        v is not None for v in errors) else 1.)
    image = cv2.cvtColor(np.asarray(board), cv2.COLOR_RGB2BGR)

    camera = camera_panel(query, observation, evidence, reference, estimates, step, movement)
    image[TOP:TOP + CAMERA_H, x1:x1 + CAMERA_W] = camera
    image[TOP:TOP + TILE, x2:x2 + TILE] = map_panel(ortho, extent, reference, estimates, step)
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
                for x in PANEL_X:
                    require(frame[TOP + 40:TOP + 240:12, x + 65:x + 450:12].std() > 6, f"Empty panel at frame {seen}")
            seen += 1
        require(seen == frames, f"Decoded {seen} of {frames} frames: {path}")
    finally:
        video.release()


def encode(item, out_dir, ffmpeg):
    case = item["case"]
    name = f"ltc-{case.terrain.name}-vision-imu.en.mp4"
    path = out_dir / name
    require(not path.exists(), f"Choose a new video path: {path}")
    east = [xy[0] for xy in item["reference"]] + [
        xy[0] for xy in item["positions"] if xy is not None]
    north = [xy[1] for xy in item["reference"]] + [
        xy[1] for xy in item["positions"] if xy is not None]
    extent = fit_extent(east, north)
    ortho = ortho_panel(item["ortho_path"], extent)
    queries = []
    for query_path in item["query_paths"]:
        image = cv2.imdecode(np.frombuffer(query_path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        require(image is not None and image.shape == (1100, 1600, 3), f"Unexpected camera image: {query_path.name}")
        queries.append(image)

    args = [str(ffmpeg), "-hide_banner", "-loglevel", "error", "-n", "-f", "rawvideo", "-pixel_format", "bgr24",
            "-video_size", f"{SIZE[0]}x{SIZE[1]}", "-framerate", str(FPS), "-i", "pipe:0", "-an", "-c:v", "libx264",
            "-threads", "4", "-preset", "fast", "-crf", "19", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
    encoder = subprocess.Popen(args, stdin=subprocess.PIPE)
    frames = 0
    try:
        for step, query in enumerate(queries):
            data = render(item, extent, ortho, query, step).tobytes()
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
    return {"file": name, "terrain": case.terrain.name, "case": case.name, "campaign": case.campaign,
            "sample_group": SAMPLE_GROUP[case.name], "size": list(SIZE), "fps": FPS, "frames": frames,
            "duration_s": frames / FPS, "method": "vision + IMU (fused 20-inlier baseline)",
            "query_frames": [observation["frame"] for observation in item["observations"]["rows"]],
            "status_counts": item["status_counts"],
            "summary": item["summary"], "sha256": fingerprint(path),
            "trajectory_sha256": item["trajectory_sha256"], "scores_sha256": item["scores_sha256"],
            "match_evidence_sha256": item["evidence_sha256"],
            "map_sha256": item["map_info"]["ortho"]["sha256"],
            "ins_slice_sha256": item["ins_slice_sha256"]}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("lab"))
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
    report = {"schema": "ltc-vision-imu-replay-v2", "fps": FPS, "size": list(SIZE),
              "method": "vision + IMU fused positions; 20-inlier visual baseline; RTK is scoring only",
              "overlay": "onboard panel shows ALIKED keypoints, LightGlue query pairs, the PnP inlier hull, "
                         "and a track inset with the motion arrow and bearing",
              "cases": {}}
    for terrain, name in selected:
        item = load_case(opts.folder, opts.cache, CASES[name])
        print(f"Rendering {terrain}: {name}", flush=True)
        report["cases"][terrain] = encode(item, opts.out, Path(ffmpeg))
    write_json(manifest, report)
    print(json.dumps(report, indent=2))
