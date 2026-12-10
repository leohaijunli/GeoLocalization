"""Make the English three-view straight-flight demo from the offline Guide assets."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from math import cos, hypot, radians, sin
from pathlib import Path
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from lab.guide_map_overlay import LEFT as FUSED_LEFT, TILE as FUSED_TILE, TOP as FUSED_TOP
from trailfix.guide import CLIPS, load_guide


SIZE = (1920, 1080)
X = (56, 666, 1276)
TILE, TOP = 528, 314
CAMERA_TOP, CAMERA_HEIGHT = TOP + 66, 396
GOLD, CYAN, SHADOW = (105, 210, 249), (243, 224, 107), (22, 34, 29)
MATCH = [(252, 225, 124), (161, 225, 255), (238, 188, 253), (164, 239, 170)]
STORY = (
    (0, 5, "ONE FLIGHT, THREE SYNCHRONIZED VIEWS", "Read from left to right: onboard image, reference map, and the camera image placed on the map."),
    (5, 12, "MATCHED LANDMARKS ANCHOR THE TRACK", "Four pairs are highlighted. Visual positions are solved at 1 Hz; landmarks are tracked between samples."),
    (12, 20, "CAMERA PIXELS ARE REGISTERED TO THE TERRAIN", "The cyan outline in view 03 shows the image footprint. Both map views are north-up."),
    (20, 26, "THE PAST TRACK STAYS VISIBLE", "Gold traces show only positions already observed. The white cross marks the ground below the camera."),
    (26, 30, "30 OF 30 VISUAL FIXES IN THIS REPLAY", "The flight is simulated over real BC mapping data. This is not a real-flight accuracy result."),
)


def font(size, bold=False):
    for family in (("segoeuib.ttf", "DejaVuSans-Bold.ttf") if bold else ("segoeui.ttf", "DejaVuSans.ttf")):
        try:
            return ImageFont.truetype(family, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def board(caption):
    image = Image.new("RGB", SIZE, "#102120")
    d = ImageDraw.Draw(image)

    def text(x, y, sentence, size, ink="#e9f4ee", bold=False):
        d.text((x, y), sentence, fill=ink, font=font(size, bold), anchor="lt")

    text(56, 40, "TRAILFIX  /  FIELD LAB", 21, "#9ddbc1", True)
    text(54, 78, "Visual localization in flight", 57, bold=True)
    text(58, 151, "Straight flight  /  Morice River, British Columbia  /  Fixed downward camera", 23, "#acc5ba")
    d.rounded_rectangle((1612, 44, 1862, 154), 15, fill="#1d3430", outline="#39524a", width=2)
    text(1640, 69, "SHARED VIDEO CLOCK", 16, "#a5cabe", True)
    d.rounded_rectangle((56, 193, 1864, 199), 3, fill="#39524a")
    panels = (
        ("01 / CAMERA", "Onboard video", "Gold: past track  /  cyan: travel direction"),
        ("02 / BASEMAP", "North-up reference", "90 x 90 m orthophoto  /  one visual fix per second"),
        ("03 / OVERLAY", "Video on the map", "Camera pixels aligned to the terrain"),
    )
    for x, (kicker, title, label) in zip(X, panels, strict=True):
        d.rounded_rectangle((x, 219, x + 588, 892), 16, fill="#1b302d", outline="#37534a", width=2)
        text(x + 30, 242, kicker, 15, "#a5cabe", True)
        text(x + 30, 272, title, 28, bold=True)
        d.rectangle((x + 30, TOP, x + 30 + TILE - 1, TOP + TILE - 1), fill="#101f1e")
        text(x + 30, 858, label, 17, "#bed4ca")
    d.rounded_rectangle((56, 917, 1864, 1018), 13, fill="#203631", outline="#466459", width=2)
    text(80, 936, caption[2], 24, "#f9d269", True)
    text(80, 974, caption[3], 19)
    text(58, 1042, "Mapping and terrain: New Graph Environment and contributors (CC BY 4.0). Camera motion: Blender simulation.",
         16, "#a5bcb2")
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


def pixels(en, extent):
    return round((en[0] / extent[0] + .5) * TILE), round((.5 - en[1] / extent[1]) * TILE)


def map_layer(ortho):
    img = cv2.resize(ortho, (TILE, TILE), interpolation=cv2.INTER_CUBIC)
    img = cv2.addWeighted(img, .80, np.full_like(img, SHADOW), .20, 0)
    grid = img.copy()
    for at in range(TILE // 6, TILE, TILE // 6):
        cv2.line(grid, (at, 0), (at, TILE - 1), (165, 187, 175), 1, cv2.LINE_AA)
        cv2.line(grid, (0, at), (TILE - 1, at), (165, 187, 175), 1, cv2.LINE_AA)
    img = cv2.addWeighted(img, .82, grid, .18, 0)
    cv2.arrowedLine(img, (497, 64), (497, 28), (241, 246, 240), 2, cv2.LINE_AA, tipLength=.27)
    cv2.putText(img, "N", (491, 22), cv2.FONT_HERSHEY_SIMPLEX, .5, (241, 246, 240), 1, cv2.LINE_AA)
    cv2.line(img, (20, 508), (20 + round(TILE / 18), 508), (241, 246, 240), 2, cv2.LINE_AA)
    cv2.putText(img, "5 m", (20, 500), cv2.FONT_HERSHEY_SIMPLEX, .45, (241, 246, 240), 1, cv2.LINE_AA)
    return img


def label_point(image, point, label, colour):
    cv2.circle(image, point, 5, SHADOW, 3, cv2.LINE_AA)
    cv2.circle(image, point, 5, colour, 1, cv2.LINE_AA)
    tip = point[0] + 11, point[1] - 11
    cv2.circle(image, tip, 8, colour, -1, cv2.LINE_AA)
    cv2.putText(image, str(label), (tip[0] - 3, tip[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, .34, SHADOW, 1, cv2.LINE_AA)


def compose(background, original, registered, north_up, data, index, fps, show_matches, line_width=1):
    output = background.copy()
    scale = TILE / original.shape[1]

    def camera_point(xy):
        return round((xy[0] + .5) * scale), round((xy[1] + .5) * scale)

    camera = cv2.resize(original, (TILE, CAMERA_HEIGHT), interpolation=cv2.INTER_AREA)
    for path in data["history_overlay"][index] or ():
        line = np.int32([camera_point(point) for point in path])
        cv2.polylines(camera, [line], False, SHADOW, 6, cv2.LINE_AA)
        cv2.polylines(camera, [line], False, GOLD, 3, cv2.LINE_AA)
    centre = TILE // 2, CAMERA_HEIGHT // 2
    cv2.drawMarker(camera, centre, SHADOW, cv2.MARKER_CROSS, 16, 3, cv2.LINE_AA)
    cv2.drawMarker(camera, centre, (255, 255, 255), cv2.MARKER_CROSS, 16, 1, cv2.LINE_AA)
    second = index // fps
    samples = data["samples"]
    row = samples[second]
    track = data["match_tracks"][index]
    neighbour = samples[min(second + 1, len(samples) - 1)]["visual_local_m"]
    origin = row["visual_local_m"]
    if second == len(samples) - 1:
        origin, neighbour = samples[second - 1]["visual_local_m"], origin
    if origin is not None and neighbour is not None and row["screen_right_grid_deg"] is not None:
        e, n = neighbour[0] - origin[0], neighbour[1] - origin[1]
        if hypot(e, n) > .15:
            phi = radians(row["screen_right_grid_deg"] + (track["turn_deg"] if track else 0))
            r, u = e * cos(phi) + n * sin(phi), -e * sin(phi) + n * cos(phi)
            length = hypot(r, u)
            start = round(centre[0] + 12 * r / length), round(centre[1] - 12 * u / length)
            end = round(centre[0] + 44 * r / length), round(centre[1] - 44 * u / length)
            cv2.arrowedLine(camera, start, end, SHADOW, 4, cv2.LINE_AA, tipLength=.29)
            cv2.arrowedLine(camera, start, end, CYAN, 2, cv2.LINE_AA, tipLength=.29)
    reference = north_up.copy()
    previous = None
    extent = data["extent_m"]
    for sample in samples[:second + 1]:
        here = pixels(sample["visual_local_m"], extent) if sample["visual_local_m"] is not None else None
        if previous is not None and here is not None:
            cv2.line(reference, previous, here, SHADOW, 6, cv2.LINE_AA)
            cv2.line(reference, previous, here, GOLD, 3, cv2.LINE_AA)
        previous = here
    if previous is not None:
        cv2.circle(reference, previous, 7, SHADOW, -1, cv2.LINE_AA)
        cv2.circle(reference, previous, 6, GOLD, 2, cv2.LINE_AA)
    fused = registered[FUSED_TOP:FUSED_TOP + FUSED_TILE, FUSED_LEFT:FUSED_LEFT + FUSED_TILE]
    output[CAMERA_TOP:CAMERA_TOP + CAMERA_HEIGHT, X[0] + 30:X[0] + 30 + TILE] = camera
    output[TOP:TOP + TILE, X[1] + 30:X[1] + 30 + TILE] = reference
    output[TOP:TOP + TILE, X[2] + 30:X[2] + 30 + TILE] = cv2.resize(fused, (TILE, TILE), interpolation=cv2.INTER_AREA)
    links = []
    if show_matches and row["match_pairs"]:
        pairs = track["points"] if track else []
        if index == row["frame_index"]:
            pairs = [[i + 1, *pair["frame_xy_px"]] for i, pair in enumerate(row["match_pairs"])]
        for label, (j, x, y) in enumerate(pairs[:len(MATCH)], 1):
            px, py = camera_point([x, y])
            mx, my = pixels(row["match_pairs"][j - 1]["map_en_m"], extent)
            links.append(((X[0] + 30 + px, CAMERA_TOP + py), (X[1] + 30 + mx, TOP + my), label, MATCH[label - 1]))
        lines = output.copy()
        for a, b, _, colour in links:
            cv2.line(lines, a, b, colour, line_width, cv2.LINE_AA)
        output = cv2.addWeighted(output, .37, lines, .63, 0)
        for a, b, label, colour in links:
            label_point(output, a, label, colour)
            label_point(output, b, label, colour)
    cv2.putText(output, f"00:{index / fps:05.2f}", (1640, 132), cv2.FONT_HERSHEY_DUPLEX, 1.08, (230, 244, 234), 2, cv2.LINE_AA)
    cv2.line(output, (56, 196), (56 + round(1808 * (index + 1) / 720), 196), (155, 219, 157), 5, cv2.LINE_AA)
    return output, len(links)


def checked_frame(capture, i, size):
    ok, frame = capture.read()
    if not ok or frame.shape[1::-1] != tuple(size) or capture.get(cv2.CAP_PROP_POS_FRAMES) != i + 1:
        raise ValueError(f"Cannot read the expected video frame {i}")
    return frame


def encode_demo(root, path, ffmpeg, continuous_links=False):
    report = path.with_suffix(".json")
    if path.exists() or report.exists():
        raise FileExistsError("Select a new demo output path")
    data = load_guide(root, "linear")
    clip = CLIPS["linear"]
    folder = root / clip.folder
    info = data["map_overlay"]
    fps = data["alignment"]["timebase"]["fps"]
    if (info is None or fps != 24 or info["frames"] != 720 or info["registered_frames"] != 720
            or len(data["history_overlay"]) != 720 or len(data["match_tracks"]) != 720):
        raise ValueError("A complete straight-flight source and map overlay are required")
    ortho = map_layer(cv2.imread(str(folder / "ground.png")))
    captions = list(STORY)
    if continuous_links:
        captions[1] = (*STORY[1][:3], "Four pairs stay linked throughout. Positions are solved at 1 Hz; landmarks are tracked between samples.")
    cards = [board(phase) for phase in captions]
    src_path, fused_path = folder / clip.video, folder / info["file"]
    cv2.setNumThreads(2)
    first, third = cv2.VideoCapture(str(src_path)), cv2.VideoCapture(str(fused_path))
    args = [str(ffmpeg), "-hide_banner", "-loglevel", "error", "-n", "-f", "rawvideo", "-pixel_format", "bgr24",
            "-video_size", f"{SIZE[0]}x{SIZE[1]}", "-framerate", str(fps), "-i", "pipe:0", "-an", "-c:v", "libx264",
            "-threads", "4", "-preset", "fast", "-crf", "19", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
    encoder = subprocess.Popen(args, stdin=subprocess.PIPE)
    linked_frames = 0
    try:
        if any(not c.isOpened() or c.get(cv2.CAP_PROP_FPS) != fps for c in (first, third)):
            raise ValueError("The two source videos must both play at the recording rate")
        for i in range(720):
            original = checked_frame(first, i, data["frame_size"])
            registered = checked_frame(third, i, info["frame_size"])
            story = next(j for j, phase in enumerate(captions) if phase[0] * fps <= i < phase[1] * fps)
            image, pair_count = compose(cards[story], original, registered, ortho, data, i, fps,
                                        show_matches=continuous_links or story == 1, line_width=2 if continuous_links else 1)
            if continuous_links and pair_count != len(MATCH):
                raise ValueError(f"Frame {i} does not have all four verified landmark pairs")
            linked_frames += bool(pair_count)
            encoder.stdin.write(image.tobytes())
        if first.read()[0] or third.read()[0]:
            raise ValueError("The two source views must have the same 720-frame timeline")
        encoder.stdin.close()
        if encoder.wait(timeout=90):
            raise RuntimeError("FFmpeg failed to write the demo")
    finally:
        first.release()
        third.release()
        if encoder.poll() is None:
            encoder.kill()
            encoder.wait()
    decoded = cv2.VideoCapture(str(path))
    decoded_link_frames = 0
    try:
        codec = round(decoded.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, "little").decode("ascii").lower()
        if not decoded.isOpened() or codec not in ("avc1", "h264") or decoded.get(cv2.CAP_PROP_FPS) != fps:
            raise ValueError("Expected H.264 at 24 fps")
        for i in range(720):
            frame = checked_frame(decoded, i, SIZE)
            if any(frame[CAMERA_TOP + 20:CAMERA_TOP + CAMERA_HEIGHT - 20:16, x + 60:x + 480:16].std() < 8 for x in X):
                raise ValueError(f"Unexpected empty view at frame {i}")
            if continuous_links:
                # This corridor between the first two views is dark unless the coloured links cross it.
                bridge = frame[TOP:TOP + TILE, X[0] + 592:X[1] - 3]
                if np.count_nonzero(bridge.max(axis=2) > 85) < 8:
                    raise ValueError(f"Links are not visible in encoded frame {i}")
                decoded_link_frames += 1
        if decoded.read()[0]:
            raise ValueError("The output timeline is too long")
    finally:
        decoded.release()
    if (sha256(src_path.read_bytes()).hexdigest() != data["alignment"]["video_sha256"]
            or sha256(fused_path.read_bytes()).hexdigest() != info["sha256"]):
        raise ValueError("Source video changed during the render")
    details = {"file": path.name, "language": "en", "scene": "linear", "simulation": True,
               "size": list(SIZE), "fps": fps, "frames": 720, "duration_s": 30, "codec": codec,
               "sha256": sha256(path.read_bytes()).hexdigest(), "source_camera_video_sha256": data["alignment"]["video_sha256"],
               "source_registered_video_sha256": info["sha256"], "link_mode": "all_frames" if continuous_links else "match_explanation",
               "linked_frames": linked_frames, "caption_ranges_s": [list(phase) for phase in captions]}
    if continuous_links:
        details.update(links_per_frame=len(MATCH), decoded_link_frames=decoded_link_frames)
    with report.open("x", encoding="utf-8") as out:
        json.dump(details, out, indent=2)
        out.write("\n")
    print(json.dumps({k: v for k, v in details.items() if k != "caption_ranges_s"}, indent=2))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("examples/bc"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ffmpeg", type=Path, required=True)
    parser.add_argument("--continuous-links", action="store_true", help="Keep four verified landmark links visible in all 720 frames")
    opts = parser.parse_args()
    encode_demo(opts.root, opts.out, opts.ffmpeg.resolve(strict=True), continuous_links=opts.continuous_links)
