"""Render the bundled camera footage onto the north-up terrain as a separate MP4."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np

from lab.guide_history_overlay import camera_matrix, frame_pose
from trailfix.guide import CLIPS, MAP_OVERLAY_SCHEMA, history_sources, load_guide, read_json


SIZE = (896, 960)
TILE = 832
TOP, LEFT = 82, 32
GOLD, CYAN, TEXT = (88, 215, 255), (219, 241, 123), (226, 242, 236)


def map_grid(size, extent, heights):
    w, h = size
    u, v = np.meshgrid((np.arange(w, dtype=np.float32) + .5) / w, (np.arange(h, dtype=np.float32) + .5) / h)
    z = cv2.remap(heights, u * (heights.shape[1] - 1), v * (heights.shape[0] - 1), cv2.INTER_LINEAR)
    return np.stack(((u - .5) * extent[0], (.5 - v) * extent[1], z), axis=2)


def registered_pixels(frame, xyz, valid, camera, pose):
    r, t, _ = pose
    transform = np.column_stack((cv2.Rodrigues(r)[0], t)).astype(np.float32)
    cx, cy, z = cv2.split(cv2.transform(xyz, transform))
    positive = np.maximum(z, .01)
    u = np.float32(camera[0, 0] * cx / positive + camera[0, 2])
    v = np.float32(camera[1, 1] * cy / positive + camera[1, 2])
    h, w = frame.shape[:2]
    visible = valid & (z > 1) & (u >= 0) & (v >= 0) & (u < w - 1) & (v < h - 1)
    # Approximate visibility: where terrain samples collide in image space, use the nearer surface.
    columns = (w + 1) // 2
    cells = (v[visible] / 2).astype(np.int32) * columns + (u[visible] / 2).astype(np.int32)
    closest = np.full(((h + 1) // 2) * columns, np.inf, dtype=np.float32)
    np.minimum.at(closest, cells, z[visible])
    visible[visible] = z[visible] <= closest[cells] + .65
    return cv2.remap(frame, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT), visible


def compose_map(base, frame, xyz, valid, camera, pose):
    if pose is None:
        return base.copy(), 0.0
    warped, visible = registered_pixels(frame, xyz, valid, camera, pose)
    coverage = float(np.count_nonzero(visible) / np.count_nonzero(valid))
    if coverage < .07:
        return base.copy(), 0.0
    mask = visible.astype(np.uint8)
    alpha = (.94 * np.minimum(cv2.distanceTransform(mask, cv2.DIST_L2, 3) / 2.5, 1.))[:, :, None]
    image = np.uint8(np.rint(base * (1. - alpha) + warped * alpha))
    edges = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    cv2.drawContours(image, [c for c in edges if cv2.contourArea(c) > 100], -1, CYAN, 1, cv2.LINE_AA)
    return image, coverage


def put(img, words, pos, scale=.53, color=TEXT, width=1):
    cv2.putText(img, words, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, color, width, cv2.LINE_AA)


def background_card(scene):
    canvas = np.full((SIZE[1], SIZE[0], 3), (34, 47, 28), dtype=np.uint8)
    put(canvas, "MORICE RIVER / VIDEO ON MAP", (LEFT, 38), .88, width=2)
    label = "FIGURE EIGHT" if scene == "figure-eight" else "STRAIGHT FLIGHT"
    put(canvas, f"{label}  /  24 FPS  /  OFFLINE SIMULATION", (LEFT, 63), .48, (168, 199, 180))
    put(canvas, "CYAN: REGISTERED CAMERA VIEW", (LEFT, 943), .44, CYAN)
    put(canvas, "GOLD: VISUAL TRACK AT 1 HZ", (478, 943), .44, GOLD)
    return canvas


def display(map_image, template, extent, samples, i, fps, residual):
    canvas = template.copy()
    canvas[TOP:TOP + TILE, LEFT:LEFT + TILE] = cv2.resize(map_image, (TILE, TILE), interpolation=cv2.INTER_CUBIC)
    current = samples[:i // fps + 1]

    def pixel(p):
        return round(LEFT + (.5 + p[0] / extent[0]) * TILE), round(TOP + (.5 - p[1] / extent[1]) * TILE)

    previous = None
    for row in current:
        point = pixel(row["visual_local_m"]) if row["visual_local_m"] is not None else None
        if previous is not None and point is not None:
            cv2.line(canvas, previous, point, (24, 40, 31), 6, cv2.LINE_AA)
            cv2.line(canvas, previous, point, GOLD, 3, cv2.LINE_AA)
        previous = point
    if previous is not None:
        cv2.circle(canvas, previous, 9, (24, 40, 31), -1, cv2.LINE_AA)
        cv2.circle(canvas, previous, 7, GOLD, 2, cv2.LINE_AA)
    cv2.arrowedLine(canvas, (828, 163), (828, 115), TEXT, 2, cv2.LINE_AA, tipLength=.27)
    put(canvas, "N", (823, 105), .51)
    end = LEFT + 23 + round(5 / extent[0] * TILE)
    cv2.line(canvas, (LEFT + 23, 885), (end, 885), TEXT, 2, cv2.LINE_AA)
    put(canvas, "5 m", (LEFT + 23, 875), .44)
    put(canvas, f"{i / fps:06.3f} s", (707, 38), .73, width=2)
    put(canvas, "BASEMAP ONLY" if residual is None else f"FIT RMS {residual:.2f} px", (684, 63), .45,
        (116, 175, 247) if residual is None else CYAN)
    return canvas


def verify_encoded(video, fps, count):
    capture = cv2.VideoCapture(str(video))
    try:
        codec = int(capture.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, "little").decode("ascii").lower()
        if not capture.isOpened() or codec not in ("h264", "avc1") or capture.get(cv2.CAP_PROP_FPS) != fps:
            raise ValueError("Output must be H.264 at the original frame rate")
        read = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame.shape[:2] != SIZE[::-1] or frame[TOP + 20:TOP + TILE - 20, LEFT + 20:LEFT + TILE - 20:8].std() < 5:
                raise ValueError(f"Unexpected output frame at {read}")
            read += 1
        if read != count:
            raise ValueError(f"Expected {count} decoded output frames, got {read}")
        return codec
    finally:
        capture.release()


def generate(folder, output, ffmpeg):
    key = next((key for key, clip in CLIPS.items() if clip.folder == folder.name), None)
    if key is None:
        raise ValueError("Expected a bundled Morice scene")
    clip = CLIPS[key]
    video = output / clip.overlay_video
    manifest = output / "guide-map-overlay.json"
    if video.exists() or manifest.exists():
        raise FileExistsError("Use a new output directory for map overlays")
    output.mkdir(parents=True, exist_ok=True)
    run = load_guide(folder.parent, key)
    count = len(run["match_tracks"])
    timeline = run["alignment"]["timebase"]
    fps = timeline["fps"]
    if count != fps * timeline["duration_s"]:
        raise ValueError("Frame correspondences are unavailable")
    sample = run["samples"]
    extent, size = run["extent_m"], run["frame_size"]
    fingerprint = run["alignment"]["video_sha256"]
    sources = history_sources(folder, fingerprint)
    ortho = cv2.imread(str(folder / "ground.png"))
    valid = cv2.imread(str(folder / "valid.png"), cv2.IMREAD_GRAYSCALE) > 0
    heights = np.float32(read_json(folder / "terrain.json"))
    camera = camera_matrix(read_json(folder / "fixture.json"))
    xyz = map_grid(ortho.shape[1::-1], extent, heights)
    terrain_top = float(heights.max())
    base = cv2.addWeighted(ortho, .67, np.full_like(ortho, (29, 48, 30)), .33, 0)
    template = background_card(key)
    cv2.setNumThreads(2)
    cv2.setRNGSeed(1908)
    gaps, coverage, reprojection = [], [], []
    capture = cv2.VideoCapture(str(folder / clip.video))
    with (output / "encoder.log").open("xb") as log:
        arguments = [str(ffmpeg), "-hide_banner", "-loglevel", "error", "-n", "-f", "rawvideo", "-pixel_format", "bgr24",
                     "-video_size", f"{SIZE[0]}x{SIZE[1]}", "-framerate", str(fps), "-i", "pipe:0", "-an",
                     "-c:v", "libx264", "-threads", "2", "-preset", "fast", "-crf", "19", "-pix_fmt", "yuv420p",
                     "-movflags", "+faststart", str(video)]
        encoder = subprocess.Popen(arguments, stdin=subprocess.PIPE, stderr=log)
        try:
            if not capture.isOpened() or capture.get(cv2.CAP_PROP_FPS) != fps:
                raise ValueError("Cannot decode the source at its original rate")
            for i, track in enumerate(run["match_tracks"]):
                ok, frame = capture.read()
                if not ok or frame.shape[:2] != tuple(size[::-1]) or capture.get(cv2.CAP_PROP_POS_FRAMES) != i + 1:
                    raise ValueError(f"Cannot decode source frame {i}")
                pose = frame_pose(sample[i // fps], track, i, extent, heights, camera, size, terrain_top)
                fused, area = compose_map(base, frame, xyz, valid, camera, pose)
                residual = pose[2] if area else None
                if residual is None:
                    gaps.append(i)
                else:
                    coverage.append(area)
                    reprojection.append(residual)
                encoder.stdin.write(display(fused, template, extent, sample, i, fps, residual).tobytes())
            if capture.read()[0]:
                raise ValueError("Source has additional frames not represented by evidence")
            encoder.stdin.close()
            if encoder.wait(timeout=90):
                raise RuntimeError(f"FFmpeg did not complete; see {output / 'encoder.log'}")
        finally:
            capture.release()
            if encoder.poll() is None:
                encoder.kill()
                encoder.wait()
    codec = verify_encoded(video, fps, count)
    if not coverage or history_sources(folder, sha256((folder / clip.video).read_bytes()).hexdigest()) != sources:
        raise ValueError("No verified registration or replay inputs changed during render")
    data = {"schema": MAP_OVERLAY_SCHEMA, "file": video.name, "sha256": sha256(video.read_bytes()).hexdigest(),
            "sources": sources, "fps": fps, "frames": count, "frame_size": list(SIZE), "codec": codec,
            "registered_frames": len(coverage), "gap_frames": gaps,
            "median_map_area_pct": round(100 * float(np.median(coverage)), 2),
            "max_reprojection_rms_px": round(max(reprojection), 3),
            "method": "Matched/optical-flow landmarks + DTM + PnP + depth-screened camera texture; no reference pose"}
    manifest.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in data.items() if k != "sources"}, indent=2))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ffmpeg", type=Path, required=True)
    args = parser.parse_args()
    generate(args.folder, args.out, args.ffmpeg.resolve(strict=True))
