"""Verify motion from the encoded MP4, independent of Blender truth and LightGlue results."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from math import atan2, degrees, dist
from pathlib import Path

import cv2
import numpy as np

from lab.guide_replay import lift_reference_pixels
from lab.video_check import RIGID_EIGHT, RIGID_LINEAR


def heading_delta(a, b):
    return abs((a - b + 180) % 360 - 180)


def check(folder):
    timing = json.loads((folder / "timing.json").read_text(encoding="utf8"))
    meta = json.loads((folder / "fixture.json").read_text(encoding="utf8"))
    if timing["video"] not in (RIGID_LINEAR, RIGID_EIGHT):
        raise ValueError("Expected a rigid-camera Morice MP4")
    video = folder / timing["video"]
    ground = cv2.imread(str(folder / "ground.png"), cv2.IMREAD_GRAYSCALE)
    valid = cv2.imread(str(folder / "valid.png"), cv2.IMREAD_GRAYSCALE)
    heights = np.float32(json.loads((folder / "terrain.json").read_text(encoding="utf8")))
    width, height = meta["frame_size"]
    focal = width * meta["lens_mm"] / meta["sensor_width_mm"]
    calibration = np.float64([[focal, 0, (width - 1) / 2], [0, focal, (height - 1) / 2], [0, 0, 1]])
    sift = cv2.SIFT_create(nfeatures=3500, contrastThreshold=.012)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    cv2.setNumThreads(2)
    cv2.setRNGSeed(142)
    base_points, base_descriptors = sift.detectAndCompute(ground, valid)
    rows = []
    capture = cv2.VideoCapture(str(video))
    try:
        if not capture.isOpened() or capture.get(cv2.CAP_PROP_FRAME_COUNT) != 720 or capture.get(cv2.CAP_PROP_FPS) != 24:
            raise ValueError("The MP4 could not be decoded at its specified cadence")
        for index in (0, 192, 360, 552, 696, 719):
            if not capture.set(cv2.CAP_PROP_POS_FRAMES, index):
                raise ValueError(f"Cannot seek to video frame {index}")
            ok, frame = capture.read()
            if not ok or frame.shape[:2] != (height, width) or capture.get(cv2.CAP_PROP_POS_FRAMES) != index + 1:
                raise ValueError(f"Cannot decode video frame {index}")
            points, descriptors = sift.detectAndCompute(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), None)
            matches = [a for a, b in matcher.knnMatch(descriptors, base_descriptors, k=2) if a.distance < .77 * b.distance]
            xy = np.float64([points[m.queryIdx].pt for m in matches])
            base_xy = np.float64([base_points[m.trainIdx].pt for m in matches])
            if len(xy) < 24:
                raise ValueError(f"Not enough matches in video frame {index}")
            xyz = lift_reference_pixels(base_xy, ground.shape, meta["extent_m"], heights)
            ok, r, t, inliers = cv2.solvePnPRansac(xyz, xy, calibration, None, iterationsCount=4000,
                                                   reprojectionError=3., confidence=.999)
            if not ok or inliers is None or len(inliers) < 24:
                raise ValueError(f"No supported pose in video frame {index}")
            used = inliers.ravel()
            r, t = cv2.solvePnPRefineLM(xyz[used], xy[used], calibration, None, r, t)
            rotation = cv2.Rodrigues(r)[0]
            center = (-rotation.T @ t).ravel()
            screen_right = degrees(atan2(rotation[0, 1], rotation[0, 0]))
            residual = cv2.projectPoints(xyz[used], r, t, calibration, None)[0].reshape(-1, 2) - xy[used]
            pixel_rms = float(np.sqrt(np.mean(np.sum(residual**2, axis=1))))
            if not np.isfinite(center).all() or pixel_rms > 2:
                raise ValueError(f"Insufficient geometric fit in video frame {index}")
            rows.append({"frame_index": index, "time_s": index / 24, "estimated_camera_local_m": center.round(5).tolist(),
                         "image_right_grid_from_east_deg": round(screen_right, 5), "inliers": len(inliers),
                         "reprojection_rms_px": round(pixel_rms, 3)})
    finally:
        capture.release()
    result = {"video": video.name, "video_sha256": sha256(video.read_bytes()).hexdigest(),
              "method": "OpenCV SIFT, ratio-test descriptor search, and PnP against the local DTM; no reference poses",
              "checked_decoded_frames": rows}
    if video.name == RIGID_LINEAR:
        points = [row["estimated_camera_local_m"] for row in rows]
        a, b = np.array(points[0][:2]), np.array(points[-1][:2])
        vector = b - a
        distance = float(np.linalg.norm(vector))
        cross_track = max(abs(vector[0] * (p[1] - a[1]) - vector[1] * (p[0] - a[0])) / distance for p in points) if distance else 0
        turns = [heading_delta(row["image_right_grid_from_east_deg"], rows[0]["image_right_grid_from_east_deg"]) for row in rows]
        if not 40 < distance < 42 or max(turns) > .5 or cross_track > .25:
            raise ValueError(f"Decoded straight clip did not translate as intended: {distance:.3f} m, {max(turns):.3f}° rotation, {cross_track:.3f} m cross-track")
        result.update(horizontal_end_to_end_m=round(distance, 3), max_cross_track_m=round(float(cross_track), 3),
                      max_apparent_screen_rotation_deg=round(max(turns), 3))
    else:
        a, b = rows[1], rows[3]
        gap = dist(a["estimated_camera_local_m"], b["estimated_camera_local_m"])
        turn = heading_delta(a["image_right_grid_from_east_deg"], b["image_right_grid_from_east_deg"])
        if gap > .25 or not 75 < turn < 80:
            raise ValueError(f"Decoded crossings did not return to the same location and turn with the body: {gap:.3f} m, {turn:.3f}°")
        result.update(crossing_position_gap_m=round(gap, 3), crossing_apparent_screen_rotation_deg=round(turn, 3))
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(check(parser.parse_args().folder), indent=2))
