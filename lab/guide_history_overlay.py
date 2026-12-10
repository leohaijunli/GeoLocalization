"""Project the observed 1 Hz path onto the ground in the existing camera view."""

from argparse import ArgumentParser
import json
from math import atan2, ceil, degrees, dist
from pathlib import Path

import cv2
import numpy as np

from lab.guide_replay import lift_reference_pixels
from trailfix.guide import CLIPS, HISTORY_SCHEMA, history_sources, load_guide, read_json


def ground_points(en, extent, heights):
    # Express EN as pixel-centred coordinates for the same DTM sampling as Guide.
    xy = np.asarray(en, dtype=np.float64) / extent
    pixel = np.column_stack((xy[:, 0], -xy[:, 1]))
    return lift_reference_pixels(pixel, (1, 1), extent, heights)


def observed_ground_paths(samples, until, extent, heights):
    paths, segment = [], []
    for row in samples[:until + 1]:
        position = row["visual_local_m"]
        if position is None:
            if len(segment) > 1:
                paths.append(segment)
            segment = []
            continue
        target = position[:2]
        if segment:
            # Densify the drawing on the DTM, not the navigation measurements.
            steps = max(1, ceil(dist(segment[-1], target) / .65))
            segment.extend(np.linspace(segment[-1], target, steps + 1)[1:].tolist())
        else:
            segment.append(target)
    if len(segment) > 1:
        paths.append(segment)
    return [ground_points(path, extent, heights) for path in paths]


def angle_distance(a, b):
    return abs((a - b + 180) % 360 - 180)


def fit_pose(ground, pixels, camera, size, terrain_top, expected_heading, visual_center=None):
    if len(pixels) < 5 or expected_heading is None:
        return None
    ok, r, t, ids = cv2.solvePnPRansac(np.ascontiguousarray(ground), np.ascontiguousarray(pixels), camera, None,
                                        flags=cv2.SOLVEPNP_AP3P, iterationsCount=150, reprojectionError=3.5, confidence=.998)
    if not ok or ids is None or len(ids) < max(5, ceil(.7 * len(pixels))):
        return None
    ids = ids.ravel()
    support = cv2.contourArea(cv2.convexHull(pixels[ids].astype(np.float32))) / (size[0] * size[1])
    if support < .15:
        return None
    r, t = cv2.solvePnPRefineLM(ground[ids], pixels[ids], camera, None, r, t)
    rotation = cv2.Rodrigues(r)[0]
    centre = (-rotation.T @ t).ravel()
    heading = degrees(atan2(rotation[0, 1], rotation[0, 0]))
    residual = cv2.projectPoints(ground[ids], r, t, camera, None)[0].reshape(-1, 2) - pixels[ids]
    rms = float(np.sqrt(np.mean(np.sum(residual**2, axis=1))))
    if (not np.isfinite(centre).all() or not np.isfinite(rms) or rms > 2.3 or centre[2] <= terrain_top + 1
            or rotation[2, 2] > -.95 or angle_distance(heading, expected_heading) > 5
            or (visual_center is not None and dist(centre, visual_center) > 1.0)):
        return None
    return r, t, rms


def camera_matrix(meta):
    width, height = meta["frame_size"]
    focal = width * meta["lens_mm"] / meta["sensor_width_mm"]
    return np.float64([[focal, 0, (width - 1) / 2], [0, focal, (height - 1) / 2], [0, 0, 1]])


def frame_pose(sample, track, index, extent, heights, camera, size, terrain_top):
    """Fit a display pose to matches for this frame only, without a reference pose or a previous fit."""
    direct = index == sample["frame_index"]
    seeds = sample["match_pairs"]
    if not sample["visual_local_m"] or not seeds or (not direct and track is None):
        return None
    pairs = [(j + 1, *row["frame_xy_px"]) for j, row in enumerate(seeds)] if direct else track["points"]
    ground = ground_points([seeds[j - 1]["map_en_m"] for j, _, _ in pairs], extent, heights)
    pixels = np.float64([[x, y] for _, x, y in pairs])
    expected = sample["screen_right_grid_deg"]
    if expected is not None and not direct:
        expected += track["turn_deg"]
    return fit_pose(ground, pixels, camera, size, terrain_top, expected, sample["visual_local_m"] if direct else None)


def clip_path(points, size):
    # OpenCV clips in integer coordinates; retain sixteenth-pixel precision.
    scale = 16
    bounds = (0, 0, size[0] * scale, size[1] * scale)
    output, current = [], []
    quantized = [tuple(map(int, np.rint((xy + .5) * scale))) if np.isfinite(xy).all() else None for xy in points]
    for a, b in zip(quantized, quantized[1:]):
        if a is None or b is None:
            known = False
        else:
            known, start, end = cv2.clipLine(bounds, a, b)
        if not known:
            if len(current) > 1:
                output.append(current)
            current = []
        elif start != end:
            if current and current[-1] == start:
                current.append(end)
            else:
                if len(current) > 1:
                    output.append(current)
                current = [start, end]
    if len(current) > 1:
        output.append(current)
    return [[[round(x / scale - .5, 3), round(y / scale - .5, 3)] for x, y in path] for path in output]


def generate(folder):
    key = next((key for key, clip in CLIPS.items() if clip.folder == folder.name), None)
    if key is None:
        raise ValueError("Expected a bundled rigid-camera recording")
    run = load_guide(folder.parent, key)
    meta = read_json(folder / "fixture.json")
    heights = np.float32(read_json(folder / "terrain.json"))
    extent = meta["extent_m"]
    size = run["frame_size"]
    fps = run["alignment"]["timebase"]["fps"]
    tracks = run["match_tracks"]
    samples = run["samples"]
    if not tracks:
        raise ValueError("No supported image correspondences for this clip")
    sources = history_sources(folder, run["alignment"]["video_sha256"])
    camera = camera_matrix(meta)
    prefixes = [observed_ground_paths(samples, i, extent, heights) for i in range(len(samples))]
    terrain_top = float(heights.max())
    cv2.setNumThreads(2)
    cv2.setRNGSeed(1908)
    paths, residuals = [], []
    for i, track in enumerate(tracks):
        sample = samples[i // fps]
        prefix = prefixes[i // fps]
        if not prefix:
            paths.append([])
            continue
        fit = frame_pose(sample, track, i, extent, heights, camera, size, terrain_top)
        if fit is None:
            paths.append(None)
            continue
        r, t, residual = fit
        residuals.append(residual)
        frame_paths = []
        for world in prefix:
            xy = cv2.projectPoints(world, r, t, camera, None)[0].reshape(-1, 2)
            frame_paths.extend(clip_path(xy, size))
        paths.append(frame_paths)
    return {"schema": HISTORY_SCHEMA, "sources": sources, "frame_size": size, "fps": fps,
            "observed_source_frames": [row["frame_index"] for row in samples if row["visual_local_m"] is not None],
            "frames": paths, "projected_frames": len(residuals), "visible_frames": sum(bool(row) for row in paths),
            "reprojection_rms_max_px": round(max(residuals), 4) if residuals else None}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    data = generate(args.folder)
    with args.out.open("x", encoding="utf-8") as out:
        json.dump(data, out, separators=(",", ":"))
        out.write("\n")
    print(json.dumps({k: v for k, v in data.items() if k not in ("frames", "sources", "observed_source_frames")}))
