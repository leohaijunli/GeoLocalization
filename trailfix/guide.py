"""Read the two bundled Guide replays without loading the lab matcher or weights."""

import csv
from dataclasses import dataclass
from hashlib import sha256
from io import StringIO
import json
from math import dist, isfinite, sqrt
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class GuideClip:
    folder: str
    video: str
    crossings: tuple[int, ...] = ()

    @property
    def overlay_video(self):
        return self.video.removesuffix("-30s.mp4") + "-map-overlay-30s.mp4"


CLIPS = {
    "figure-eight": GuideClip("guide-morice-rigid-figure-eight", "morice-rigid-figure-eight-30s.mp4", (8, 23)),
    "linear": GuideClip("guide-morice-rigid-linear", "morice-rigid-linear-30s.mp4"),
}
MATCH_PAIRS_SCHEMA = "trailfix-guide-match-pairs-v1"
MATCH_TRACKS_SCHEMA = "trailfix-guide-match-tracks-v1"
HISTORY_SCHEMA = "trailfix-guide-image-history-v1"
MAP_OVERLAY_SCHEMA = "trailfix-guide-map-overlay-v1"
MAX_DISPLAY_PAIRS = 8


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def finite_number(value):
    return type(value) in (int, float) and isfinite(value)


def position(values):
    if not isinstance(values, list) or len(values) != 3 or not all(map(finite_number, values)):
        raise ValueError("Invalid local camera center")
    return values


def load_match_pairs(folder, video_digest, observations, fixture):
    """Optional display data must be from this video, basemap, and accepted pose report."""
    try:
        data = read_json(folder / "guide-match-pairs.json")
        if (data["schema"] != MATCH_PAIRS_SCHEMA or data["source_video_sha256"] != video_digest
                or data["reference_image_sha256"] != sha256((folder / "ground.png").read_bytes()).hexdigest()
                or data["observations_sha256"] != sha256((folder / "guide-observations.json").read_bytes()).hexdigest()):
            return {}
        width, height = fixture["frame_size"]
        east, north = (value / 2 for value in fixture["extent_m"])
        indexed = {}
        for row, obs in zip(data["samples"], observations, strict=True):
            if (row["time_s"], row["frame_index"]) != (obs["time_s"], obs["frame_index"]):
                return {}
            if obs["status"] != "visual_observation":
                continue
            pairs = row["pairs"]
            if not isinstance(pairs, list) or len(pairs) > min(MAX_DISPLAY_PAIRS, obs["inliers"]):
                return {}
            for pair in pairs:
                x, y = pair["frame_xy_px"]
                e, n = pair["map_en_m"]
                if (not all(map(finite_number, (x, y, e, n))) or not (0 <= x < width and 0 <= y < height)
                        or not (-east <= e <= east and -north <= n <= north)):
                    return {}
            indexed[row["frame_index"]] = pairs
        return indexed
    except (OSError, ValueError, TypeError, KeyError, OverflowError):
        return {}


def load_match_tracks(folder, video_digest, match_pairs, frame_size, fps, count):
    """Validate display-only tracks and associate them with a legitimate map match."""
    if not match_pairs:
        return []
    try:
        data = read_json(folder / "guide-match-tracks.json")
        if (data["schema"] != MATCH_TRACKS_SCHEMA or data["source_video_sha256"] != video_digest
                or data["match_pairs_sha256"] != sha256((folder / "guide-match-pairs.json").read_bytes()).hexdigest()
                or data["frame_size"] != frame_size or data["fps"] != fps or len(data["frames"]) != count):
            return []
        width, height = frame_size
        rows = []
        previous_ids = set()
        for frame, row in enumerate(data["frames"]):
            if frame % fps == 0:
                previous_ids = set(range(1, len(match_pairs.get(frame, [])) + 1))
                rows.append(None)  # Exact samples always use the canonical, direct matches instead.
                continue
            if not previous_ids or row is None:
                previous_ids.clear()
                rows.append(None)
                continue
            ids = set()
            turn, points = row["turn_deg"], row["points"]
            if not finite_number(turn) or not isinstance(points, list) or not 4 <= len(points) <= MAX_DISPLAY_PAIRS:
                return []
            for i, x, y in points:
                if (type(i) is not int or i not in previous_ids or i in ids or not finite_number(x) or not finite_number(y)
                        or not 0 <= x < width or not 0 <= y < height):
                    return []
                ids.add(i)
            previous_ids = ids
            rows.append(row)
        return rows
    except (OSError, ValueError, TypeError, KeyError, OverflowError):
        return []


def history_sources(folder, video_digest):
    names = ("fixture.json", "ground.png", "terrain.json", "guide-observations.json",
             "guide-match-pairs.json", "guide-match-tracks.json")
    return {"video": video_digest, **{name: sha256((folder / name).read_bytes()).hexdigest() for name in names}}


def load_history_overlay(folder, video_digest, observations, frame_size, fps, count):
    """Only replay paths projected from the active clip and its visual observations."""
    try:
        data = read_json(folder / "guide-history-overlay.json")
        frames = data["frames"]
        accepted = [row["frame_index"] for row in observations if row["status"] == "visual_observation"]
        if (data["schema"] != HISTORY_SCHEMA or data["sources"] != history_sources(folder, video_digest)
                or data["frame_size"] != frame_size or data["fps"] != fps or data["observed_source_frames"] != accepted
                or not isinstance(frames, list) or len(frames) != count):
            return []
        width, height = frame_size
        for i, paths in enumerate(frames):
            if paths is None:
                continue
            if not isinstance(paths, list) or (paths and (i < fps or i // fps * fps not in accepted)):
                return []
            if sum(len(line) for line in paths) > 600:
                return []
            for line in paths:
                if len(line) < 2:
                    return []
                for x, y in line:
                    if not (finite_number(x) and finite_number(y) and -.5 <= x <= width - .5 and -.5 <= y <= height - .5):
                        return []
        return frames
    except (OSError, ValueError, TypeError, KeyError, OverflowError):
        return []


def load_map_overlay(folder, clip, video_digest, fps, count):
    try:
        data = read_json(folder / "guide-map-overlay.json")
        gaps = data["gap_frames"]
        if (data["schema"] != MAP_OVERLAY_SCHEMA or data["file"] != clip.overlay_video
                or data["sources"] != history_sources(folder, video_digest)
                or data["fps"] != fps or data["frames"] != count or not isinstance(gaps, list)
                or any(type(i) is not int or not 0 <= i < count for i in gaps) or gaps != sorted(set(gaps))
                or data["registered_frames"] != count - len(gaps)
                or data["sha256"] != sha256((folder / clip.overlay_video).read_bytes()).hexdigest()):
            return None
        return {name: data[name] for name in ("file", "fps", "frames", "registered_frames", "gap_frames", "frame_size", "sha256")}
    except (OSError, ValueError, TypeError, KeyError, OverflowError):
        return None


def load_guide(root: Path, key: str) -> dict:
    """Join the observation and reference records by scheduled video frame, not by position."""
    clip = CLIPS[key]
    folder = root / clip.folder
    timing = read_json(folder / "timing.json")
    fixture = read_json(folder / "fixture.json")
    terrain = read_json(folder / "terrain-source.json")
    report = read_json(folder / "guide-observations.json")
    truth = read_json(folder / "truth.json")
    observations = report["observations"]
    fps, duration, period = 24, 30, 1
    if ((timing["video"], timing["fps"], timing["duration_s"], timing["rendered_frame_count"],
         timing["guide_sample_period_s"], timing["camera_mount"], timing["image_top"])
            != (clip.video, fps, duration, fps * duration, period, "rigid_downward", "airframe_forward")
            or tuple(timing.get("crossing_times_s", ())) != clip.crossings
            or report["scenario"] != fixture["schema"] or fixture["coordinate_frame"] != "synthetic-local-only"
            or report["scheduled_sample_hz"] != 1 or fixture["sample_interval_s"] != period
            or len(observations) != duration or len(truth) != duration):
        raise ValueError("Inconsistent Guide fixture timing or coordinate frame")
    video_digest = sha256((folder / clip.video).read_bytes()).hexdigest()
    if video_digest != report.get("source_video_sha256"):
        raise ValueError("Guide observations do not match the source video")
    match_pairs = load_match_pairs(folder, video_digest, observations, fixture)
    match_tracks = load_match_tracks(folder, video_digest, match_pairs, fixture["frame_size"], fps, fps * duration)
    history_overlay = load_history_overlay(folder, video_digest, observations, fixture["frame_size"], fps, fps * duration)
    map_overlay = load_map_overlay(folder, clip, video_digest, fps, fps * duration)

    samples, errors = [], []
    for second, (known, obs) in enumerate(zip(truth, observations, strict=True)):
        index = second * fps
        if ((known["frame_index"], obs["frame_index"], known["sample_time_s"], obs["time_s"])
                != (index, index, second, second)):
            raise ValueError("Inconsistent Guide sample alignment")
        reference = position(known["camera_center_local_m"])
        accepted = obs["status"] == "visual_observation"
        if not accepted and obs["status"] != "no_observation":
            raise ValueError("Unknown Guide observation status")
        visual = position(obs["camera_center_local_m"]) if accepted else None
        error = dist(reference, visual) if accepted else None
        if accepted:
            # This does not generate the observation; it catches a report paired with the wrong reference clip.
            recorded = obs["synthetic_3d_error_m"]
            if not finite_number(recorded) or abs(error - recorded) > .000051:
                raise ValueError("Guide report and reference do not agree on the recorded error")
            if not known["blocked"]:
                errors.append(error)
        yaw = known.get("camera_yaw_deg")
        heading = known.get("airframe_heading_grid_deg")
        screen_right = obs.get("image_right_grid_from_east_deg")
        samples.append({"time_s": second, "frame_index": index, "status": obs["status"],
                        "reason": obs["reason"], "reference_local_m": reference, "visual_local_m": visual,
                        "match_pairs": match_pairs.get(index, []),
                        "screen_right_grid_deg": screen_right if accepted and finite_number(screen_right) else None,
                        "reference_yaw_deg": yaw if finite_number(yaw) else None,
                        "reference_heading_grid_deg": heading if finite_number(heading) else None,
                        "synthetic_3d_error_m": round(error, 4) if accepted else None,
                        "quality": {name: obs[name] for name in ("correspondences", "inliers", "pixel_rms", "image_support")
                                    if finite_number(obs.get(name))}})

    west, south, east, north = terrain["source_bounds"]
    coordinate_frame = {"horizontal_crs": terrain["source_horizontal_crs"], "axis_order": ["E", "N", "local_Z"],
                        "units": "m", "horizontal_origin_grid_m": [round((west + east) / 2, 6), round((south + north) / 2, 6)],
                        "removed_elevation_offset_m": terrain["local_zero_removed_from_dtm_m"],
                        "vertical_reference": "unverified_relative_only", "position_target": "camera_center"}
    timebase = {"origin": "video_start", "fps": fps, "duration_s": duration, "sample_period_s": period}
    alignment = {"session_id": f"morice-{key}-rigid-g0", "video_sha256": video_digest,
                 "timebase": timebase, "coordinate_frame": coordinate_frame}
    count = sum(s["visual_local_m"] is not None for s in samples)
    rms = sqrt(sum(e**2 for e in errors) / len(errors)) if errors else None
    return {"scene": key, "video_filename": clip.video, "camera_mount": timing["camera_mount"],
            "alignment": alignment, "extent_m": fixture["extent_m"], "frame_size": fixture["frame_size"],
            "match_tracks": match_tracks, "history_overlay": history_overlay, "map_overlay": map_overlay,
            "crossing_times_s": list(clip.crossings), "samples": samples,
            "summary": {"accepted": count, "scheduled": duration, "rms_3d_m": round(rms, 4) if rms is not None else None,
                        "p95_3d_m": round(float(np.percentile(errors, 95)), 4) if errors else None},
            "source": {"site": terrain["site"], "credit": terrain["credit"], "acquisition": terrain["acquisition"]}}


def visual_csv(replay):
    """Export every scheduled time, leaving unmatched coordinates empty."""
    out = StringIO(newline="")
    writer = csv.writer(out)
    writer.writerow(["session_id", "time_s", "frame_index", "status", "reason", "visual_e_m", "visual_n_m", "visual_local_z_m",
                     "synthetic_3d_error_m", "inliers", "correspondences", "pixel_rms", "image_support"])
    for row in replay["samples"]:
        quality = row["quality"]
        writer.writerow([replay["alignment"]["session_id"], row["time_s"], row["frame_index"], row["status"], row["reason"],
                         *(row["visual_local_m"] or (None, None, None)), row["synthetic_3d_error_m"],
                         *(quality.get(key) for key in ("inliers", "correspondences", "pixel_rms", "image_support"))])
    return out.getvalue()
