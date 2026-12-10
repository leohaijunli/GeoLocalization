"""Recover camera centers in the fixed synthetic Guide fixture, offline only."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

from lab.sim_assets import REF
from lab.video_check import VIDEO_NAMES
from trailfix.geo import load_reference
from trailfix.guide import MATCH_PAIRS_SCHEMA, MAX_DISPLAY_PAIRS
from trailfix.replay import read_mp4


SCHEMA = "trailfix-guide-synthetic-v1"


def prepare(folder):
    ref = load_reference(REF.read_bytes(), "Hakai Botanical Beach texture, CC BY 4.0")
    # Same 90 m window for the entire experiment; the crop does not use camera truth.
    x, y, size = 130, 60, 900
    rgb = ref.rgb[y:y + size, x:x + size]
    valid = ref.valid[y:y + size, x:x + size]
    if rgb.shape != (size, size, 3):
        raise ValueError("Unexpected previously verified BC texture size")
    folder.mkdir(parents=True, exist_ok=False)
    Image.fromarray(rgb).save(folder / "ground.png")
    Image.fromarray(valid.astype(np.uint8) * 255).save(folder / "valid.png")
    e, n = np.meshgrid(np.linspace(-45, 45, 73), np.linspace(45, -45, 73))
    heights = (.95 * np.sin(e / 9) + .72 * np.cos(n / 8)
               + 2.1 * np.exp(-((e - 4) ** 2 + (n + 7) ** 2) / 170)
               - 1.1 * np.exp(-((e + 12) ** 2 + (n - 10) ** 2) / 160))
    (folder / "terrain.json").write_text(json.dumps(heights.round(6).tolist()) + "\n", encoding="utf8")
    meta = {"schema": SCHEMA, "coordinate_frame": "synthetic-local-only", "extent_m": [90, 90],
            "frame_size": [896, 672], "lens_mm": 25.7, "sensor_width_mm": 36, "sample_interval_s": 1,
            "texture_attribution": "Hakai Institute / Hakai Geospatial, DOI 10.21966/mc7v-dx06, CC BY 4.0; cropped",
            "terrain_source": "Synthetic relief; not georeferenced", "imu_stream": None}
    (folder / "fixture.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8")


def lift_reference_pixels(xy, shape, extent, heights):
    h, w = shape
    width, height = extent
    px = (xy[:, 0] + .5) / w
    py = (xy[:, 1] + .5) / h
    e, n = width * (px - .5), height * (.5 - py)
    # Raster interpolation of the synthetic mesh grid, not a separate feature matcher.
    z = cv2.remap(heights, (px * (heights.shape[1] - 1)).astype(np.float32).reshape(-1, 1),
                  (py * (heights.shape[0] - 1)).astype(np.float32).reshape(-1, 1), cv2.INTER_LINEAR).ravel()
    return np.column_stack((e, n, z))


def preview_inliers(image_xy, ground_xyz, residual, frame_shape):
    """Choose spaced, legible markers from the accepted inliers, not new matches."""
    xy = image_xy / np.array(frame_shape[:2][::-1])
    # Leave room for video controls as well as the numbered badges.
    margin = (xy[:, 0] >= .055) & (xy[:, 0] <= .945) & (xy[:, 1] >= .07) & (xy[:, 1] <= .86)
    indices = np.flatnonzero(margin)
    if not len(indices):
        return []
    points = xy[indices]
    pick = int(np.argmin(np.sum((points - [.5, .46]) ** 2, axis=1)))
    separation = np.full(len(indices), np.inf)
    result = []
    for _ in range(MAX_DISPLAY_PAIRS):
        index = indices[pick]
        result.append({"frame_xy_px": image_xy[index].astype(float).round(3).tolist(),
                       "map_en_m": ground_xyz[index, :2].round(4).tolist(),
                       "reprojection_error_px": round(float(residual[index]), 3)})
        separation = np.minimum(separation, np.sum((points - points[pick]) ** 2, axis=1))
        pick = int(np.argmax(separation))
        if separation[pick] < .10 ** 2:
            break
    return result


def observation(frame, ref, extent, heights, calibration, matcher, *, display_pairs=None):
    contrast = cv2.meanStdDev(cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY))[1].item()
    if contrast < 1:
        return {"status": "no_observation", "reason": "blank_or_blocked", "camera_center_local_m": None}
    image, texture = matcher.pairs(frame, ref)
    metrics = {"correspondences": len(image)}
    if len(image) < 20:
        return {**metrics, "status": "no_observation", "reason": "insufficient_correspondences", "camera_center_local_m": None}
    ground = lift_reference_pixels(texture, ref.valid.shape, extent, heights)
    good, rvec, tvec, used = cv2.solvePnPRansac(ground, np.ascontiguousarray(image), calibration, None,
                                               reprojectionError=3.0, iterationsCount=1000, confidence=.999)
    if not good or used is None:
        return {**metrics, "status": "no_observation", "reason": "geometry_not_supported", "camera_center_local_m": None}
    ids = used.ravel()
    support = cv2.contourArea(cv2.convexHull(image[ids])) / (frame.shape[0] * frame.shape[1])
    projected, _ = cv2.projectPoints(ground[ids], rvec, tvec, calibration, None)
    residual = np.linalg.norm(projected.reshape(-1, 2) - image[ids], axis=1)
    rotation, _ = cv2.Rodrigues(rvec)
    center = -(rotation.T @ tvec).ravel()
    metrics.update(inliers=len(ids), image_support=round(support, 4), pixel_rms=round(float(np.sqrt(np.mean(residual**2))), 3))
    if (len(ids) < 20 or len(ids) < .30 * len(image) or support < .10 or np.median(residual) > 2.5
            or not np.isfinite(center).all() or center[2] <= float(heights.max())):
        return {**metrics, "status": "no_observation", "reason": "quality_gate", "camera_center_local_m": None}
    if display_pairs is not None:
        display_pairs.extend(preview_inliers(image[ids], ground[ids], residual, frame.shape))
    return {**metrics, "status": "visual_observation", "reason": None, "camera_center_local_m": center.tolist(),
            "image_right_grid_from_east_deg": float(np.degrees(np.arctan2(rotation[0, 1], rotation[0, 0])))}


def fixture_samples(folder):
    timing_file = folder / "timing.json"
    if not timing_file.is_file():
        data = (folder / "camera-fixture.mp4").read_bytes()
        return read_mp4(data).samples, sha256(data).hexdigest()
    timing = json.loads(timing_file.read_text(encoding="utf8"))
    if (timing["video"] not in VIDEO_NAMES
            or (timing["fps"], timing["duration_s"], timing["rendered_frame_count"], timing["guide_sample_period_s"]) != (24, 30, 720, 1)):
        raise ValueError("Expected the fixed Morice Blender clip")
    path = folder / timing["video"]
    digest = sha256(path.read_bytes()).hexdigest()
    capture = cv2.VideoCapture(str(path))
    try:
        if (not capture.isOpened() or round(capture.get(cv2.CAP_PROP_FPS), 3) != 24
                or round(capture.get(cv2.CAP_PROP_FRAME_COUNT)) != 720):
            raise ValueError("The MP4 does not match the rendered fixture timing")
        selected = []
        for second in range(timing["duration_s"]):
            index = second * 24
            if not capture.set(cv2.CAP_PROP_POS_FRAMES, index):
                raise ValueError(f"Could not seek to fixture frame {index}")
            ok, bgr = capture.read()
            if not ok or abs(capture.get(cv2.CAP_PROP_POS_FRAMES) - (index + 1)) > .5:
                raise ValueError(f"Could not decode the scheduled fixture frame {index}")
            selected.append(SimpleNamespace(time_s=float(second), frame_index=index, rgb=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
    finally:
        capture.release()
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("The source video changed during decoding")
    return selected, digest


def replay(folder, cache, report, *, pairs_out=None):
    import torch
    from lab.benchmark import LightGlueBackend
    from lab.upstreams import LIGHTGLUE, verify_local

    if report.exists():
        raise FileExistsError(report)
    if pairs_out is not None and (pairs_out.exists() or pairs_out.resolve() == report.resolve()):
        raise FileExistsError(pairs_out)
    meta = json.loads((folder / "fixture.json").read_text(encoding="utf8"))
    if meta["schema"] != SCHEMA or meta["coordinate_frame"] != "synthetic-local-only":
        raise ValueError("This experiment accepts only the synthetic local fixture")
    # Open the held-out trajectory only after observations have been generated.
    width, height = meta["frame_size"]
    f = width * meta["lens_mm"] / meta["sensor_width_mm"]
    calibration = np.float64([[f, 0, width/2 - .5], [0, f, height/2 - .5], [0, 0, 1]])
    map_path = folder / "ground.png"
    map_digest = sha256(map_path.read_bytes()).hexdigest() if pairs_out is not None else None
    with Image.open(map_path) as im:
        rgb = np.array(im.convert("RGB"))
    with Image.open(folder / "valid.png") as im:
        valid = np.array(im.convert("L")) > 0
    ref = SimpleNamespace(rgb=rgb, valid=valid)
    heights = np.float32(json.loads((folder / "terrain.json").read_text(encoding="utf8")))
    samples, video_digest = fixture_samples(folder)
    verify_local(cache)
    sys.path.insert(0, str(cache / "lightglue"))
    cv2.setNumThreads(2)
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    rows, markers = [], []
    with patch.object(torch.hub, "load_state_dict_from_url", side_effect=RuntimeError("Network weight fetching disabled")), torch.inference_mode():
        matcher = LightGlueBackend()
        for sample in samples:
            pairs = [] if pairs_out is not None else None
            if sample.rgb is None or sample.rgb.shape[:2] != (height, width):
                obs = {"status": "no_observation", "reason": "decode_or_calibration_size", "camera_center_local_m": None}
            else:
                try:
                    obs = observation(sample.rgb, ref, meta["extent_m"], heights, calibration, matcher, display_pairs=pairs)
                except (cv2.error, ValueError, RuntimeError) as exc:
                    obs = {"status": "no_observation", "reason": "backend_error", "error_type": type(exc).__name__,
                           "camera_center_local_m": None}
            rows.append({"time_s": sample.time_s, "frame_index": sample.frame_index, **obs})
            if pairs is not None:
                markers.append({"time_s": sample.time_s, "frame_index": sample.frame_index,
                                "pairs": pairs if obs["status"] == "visual_observation" else []})

    truth = {item.get("frame_index", i): item for i, item in enumerate(json.loads((folder / "truth.json").read_text(encoding="utf8")))}
    errors = []
    for row in rows:
        known = truth[row["frame_index"]]
        if known["sample_time_s"] != row["time_s"]:
            raise ValueError("Unexpected fixture time alignment")
        row["deliberately_blocked"] = known["blocked"]
        center = row["camera_center_local_m"]
        if center is not None:
            diff = np.asarray(center) - known["camera_center_local_m"]
            row["synthetic_3d_error_m"] = round(float(np.linalg.norm(diff)), 4)
            if not known["blocked"]:
                errors.append(np.linalg.norm(diff))
    accepted_blocked = sum(row["deliberately_blocked"] and row["camera_center_local_m"] is not None for row in rows)
    info = {"scenario": SCHEMA, "scope": "synthetic local coordinates, no live or flight-control interface",
            "terrain_source": meta.get("terrain_source"),
            "source_video_sha256": video_digest,
            "scheduled_sample_hz": 1, "sampled_frames": len(rows),
            "successful_visual_observations": len(errors), "blocked_frames": sum(r["deliberately_blocked"] for r in rows),
            "false_accept_on_blocked_frame": accepted_blocked, "fused_state_available": False,
            "fused_state_reason": "No inertial logs or vendor fusion interface in this fixture",
            "rms_camera_error_m_on_accepted_synthetic_frames": round(float(np.sqrt(np.mean(np.square(errors)))), 4) if errors else None,
            "p95_camera_error_m_on_accepted_synthetic_frames": round(float(np.percentile(errors, 95)), 4) if errors else None,
            "lightglue_commit": LIGHTGLUE, "opencv": cv2.__version__}
    with report.open("x", encoding="utf8") as out:
        json.dump({**info, "observations": rows}, out, ensure_ascii=False, indent=2)
        out.write("\n")
    if pairs_out is not None:
        if sha256(map_path.read_bytes()).hexdigest() != map_digest:
            raise ValueError("The reference image changed during matching")
        with pairs_out.open("x", encoding="utf8") as out:
            json.dump({"schema": MATCH_PAIRS_SCHEMA, "source_video_sha256": video_digest,
                       "reference_image_sha256": map_digest, "observations_sha256": sha256(report.read_bytes()).hexdigest(),
                       "samples": markers}, out, ensure_ascii=False, separators=(",", ":"))
            out.write("\n")
    print(json.dumps(info, indent=2))
    return not errors or accepted_blocked != 0


def main():
    p = ArgumentParser(description=__doc__)
    modes = p.add_subparsers(dest="action", required=True)
    modes.add_parser("prepare").add_argument("folder", type=Path)
    run = modes.add_parser("replay")
    run.add_argument("folder", type=Path)
    run.add_argument("--cache", type=Path, required=True)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--pairs-out", type=Path, help="Save numbered display pairs from the same accepted inliers")
    args = p.parse_args()
    if args.action == "prepare":
        prepare(args.folder)
        return 0
    return int(replay(args.folder, args.cache, args.out, pairs_out=args.pairs_out))


if __name__ == "__main__":
    raise SystemExit(main())
