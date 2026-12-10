"""Track verified map correspondences between the 1 Hz Guide samples for playback only."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from math import atan2, degrees
from pathlib import Path

import cv2
import numpy as np

from trailfix.guide import CLIPS, MATCH_TRACKS_SCHEMA, load_guide


def follow(previous, current, points, ids):
    """Require agreement in both flow directions and with the other moving landmarks."""
    if len(points) < 4:
        return None
    settings = {"winSize": (25, 25), "maxLevel": 3,
                "criteria": (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, .01)}
    forward, good, err = cv2.calcOpticalFlowPyrLK(previous, current, points, None, **settings)
    if forward is None or good is None:
        return None
    h, w = current.shape
    xy = forward.reshape(-1, 2)
    valid = ((good.ravel() == 1) & (err.ravel() < 24.) & np.isfinite(xy).all(axis=1)
             & (xy[:, 0] >= 12) & (xy[:, 0] < w - 12) & (xy[:, 1] >= 12) & (xy[:, 1] < h - 12))
    if np.count_nonzero(valid) < 4:
        return None
    src, dst, ids = points[valid], forward[valid], ids[valid]
    back, back_good, _ = cv2.calcOpticalFlowPyrLK(current, previous, dst, None, **settings)
    if back is None or back_good is None:
        return None
    consistent = (back_good.ravel() == 1) & (np.linalg.norm((back - src).reshape(-1, 2), axis=1) < .85)
    if np.count_nonzero(consistent) < 4:
        return None
    src, dst, ids = src[consistent], dst[consistent], ids[consistent]
    transform, inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=2.0)
    if transform is None or inliers is None or np.count_nonzero(inliers) < 4:
        return None
    angle = degrees(atan2(transform[1, 0], transform[0, 0]))
    if not np.isfinite(angle) or abs(angle) > 12:
        return None
    keep = inliers.ravel().astype(bool)
    return dst[keep], ids[keep], angle


def tracks(folder):
    key = next((key for key, clip in CLIPS.items() if folder.name == clip.folder), None)
    if key is None:
        raise ValueError("Expected one of the rigid Morice Guide fixture directories")
    run = load_guide(folder.parent, key)
    video = folder / run["video_filename"]
    video_digest = run["alignment"]["video_sha256"]
    pair_file = folder / "guide-match-pairs.json"
    pair_digest = sha256(pair_file.read_bytes()).hexdigest()
    fps = run["alignment"]["timebase"]["fps"]
    count = fps * run["alignment"]["timebase"]["duration_s"]
    width, height = run["frame_size"]
    cv2.setNumThreads(2)
    cv2.setRNGSeed(126)
    previous = live = None
    frames = []
    capture = cv2.VideoCapture(str(video))
    try:
        if not capture.isOpened() or capture.get(cv2.CAP_PROP_FPS) != fps:
            raise ValueError("Cannot decode the fixture video at the expected frame rate")
        for index in range(count):
            ok, bgr = capture.read()
            if not ok or bgr.shape[:2] != (height, width) or capture.get(cv2.CAP_PROP_POS_FRAMES) != index + 1:
                raise ValueError(f"Cannot decode the expected video frame {index}")
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            if index % fps == 0:
                seeds = run["samples"][index // fps]["match_pairs"]
                live = np.float32([p["frame_xy_px"] for p in seeds]).reshape(-1, 1, 2)
                ids = np.arange(1, len(seeds) + 1)
                rotation = 0.
            elif live is not None:
                tracked = follow(previous, gray, live, ids)
                if tracked is None:
                    live = None
                else:
                    live, ids, advance = tracked
                    rotation += advance
            previous = gray
            if live is None or not len(live):
                frames.append(None)
            else:
                points = [[int(i), round(float(x), 3), round(float(y), 3)]
                          for i, (x, y) in zip(ids, live.reshape(-1, 2), strict=True)]
                frames.append({"turn_deg": round(rotation, 4), "points": points})
        if capture.read()[0]:
            raise ValueError("The video has more frames than requested")
    finally:
        capture.release()
    if sha256(video.read_bytes()).hexdigest() != video_digest or sha256(pair_file.read_bytes()).hexdigest() != pair_digest:
        raise ValueError("Playback evidence changed during tracking")
    return {"schema": MATCH_TRACKS_SCHEMA, "source_video_sha256": video_digest, "match_pairs_sha256": pair_digest,
            "frame_size": [width, height], "fps": fps, "frames": frames}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    data = tracks(args.folder)
    with args.out.open("x", encoding="utf8") as file:
        json.dump(data, file, separators=(",", ":"))
        file.write("\n")
    frames = data["frames"]
    visible = [len(row["points"]) for row in frames if row is not None]
    print(json.dumps({"clip": args.folder.name, "frames": len(frames), "frames_with_pairs": len(visible),
                      "smallest_visible_pair_count": min(visible, default=0), "largest_visible_pair_count": max(visible, default=0)}))


if __name__ == "__main__":
    main()
