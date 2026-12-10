"""Verify the continuous Morice lab video by decoding its frames."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from math import dist
from pathlib import Path

import cv2
import numpy as np


LEGACY_EIGHT = "morice-figure-eight-30s.mp4"
RIGID_LINEAR = "morice-rigid-linear-30s.mp4"
RIGID_EIGHT = "morice-rigid-figure-eight-30s.mp4"
VIDEO_NAMES = ("morice-continuous-30s.mp4", LEGACY_EIGHT, RIGID_LINEAR, RIGID_EIGHT)


def check(folder):
    timing = json.loads((folder / "timing.json").read_text(encoding="utf8"))
    meta = json.loads((folder / "fixture.json").read_text(encoding="utf8"))
    if timing["video"] not in VIDEO_NAMES:
        raise ValueError("Expected the fixed Morice render")
    video = folder / timing["video"]
    capture = cv2.VideoCapture(str(video))
    changes = []
    still_streak = max_still_streak = 0
    blanks = total = 0
    previous = None
    try:
        if not capture.isOpened():
            raise ValueError("Unable to decode the rendered video")
        fps = capture.get(cv2.CAP_PROP_FPS)
        codec = round(capture.get(cv2.CAP_PROP_FOURCC))
        codec_tag = "".join(chr((codec >> (8 * i)) & 255) for i in range(4))
        while True:
            ok, image = capture.read()
            if not ok:
                break
            if list(image.shape[:2][::-1]) != meta["frame_size"]:
                raise ValueError(f"Unexpected dimensions at frame {total}")
            small = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (224, 168), interpolation=cv2.INTER_AREA)
            blanks += cv2.meanStdDev(small)[1].item() < 1
            if previous is not None:
                delta = float(cv2.absdiff(small, previous).mean())
                changes.append(delta)
                still_streak = still_streak + 1 if delta == 0 else 0
                max_still_streak = max(max_still_streak, still_streak)
            previous = small
            total += 1
    finally:
        capture.release()
    if (round(fps, 3) != timing["fps"] or total != timing["rendered_frame_count"] or total / fps != timing["duration_s"] or blanks
            or max_still_streak >= fps or codec_tag.lower() not in ("avc1", "h264")):
        raise ValueError(f"Unexpected video timing, codec or missing imagery: {total} frames at {fps} fps, {codec_tag}, {blanks} blank")
    result = {"video": timing["video"], "codec_tag": codec_tag, "frame_size": meta["frame_size"],
              "fps": fps, "duration_s": total / fps, "decoded_frames": total, "blank_frames": blanks,
              "longest_exact_repeat_run": max_still_streak + 1,
              "median_adjacent_downsampled_pixel_change": round(float(np.median(changes)), 3)}
    if timing["video"] in (RIGID_LINEAR, RIGID_EIGHT):
        if (timing.get("camera_mount"), timing.get("image_top")) != ("rigid_downward", "airframe_forward"):
            raise ValueError("The rigid-camera clip must declare its fixed downward mount")
        result["video_sha256"] = sha256(video.read_bytes()).hexdigest()
    if timing["video"] in (LEGACY_EIGHT, RIGID_EIGHT):
        if timing["crossing_times_s"] != [8, 23]:
            raise ValueError("Unexpected times for the two figure-eight crossings")
        truth = {s["sample_time_s"]: s for s in json.loads((folder / "truth.json").read_text(encoding="utf8"))}
        a, b = (truth[second] for second in timing["crossing_times_s"])
        frames = [s["frame_index"] for s in (a, b)]
        separation = dist(a["camera_center_local_m"], b["camera_center_local_m"])
        turn = abs((a["camera_yaw_deg"] - b["camera_yaw_deg"] + 180) % 360 - 180)
        low, high = (75, 80) if timing["video"] == RIGID_EIGHT else (30, 38)
        if frames != [second * timing["fps"] for second in timing["crossing_times_s"]] or separation > 1e-6 or not low < turn < high:
            raise ValueError("Figure-eight crossings must occupy the same reference position with distinct headings")
        result.update(crossing_frames=frames, crossing_reference_gap_m=round(separation, 6), crossing_camera_yaw_delta_deg=round(turn, 1))
    return result


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    print(json.dumps(check(args.folder), indent=2))
