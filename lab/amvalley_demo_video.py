"""Render the AMvalley01 three-view research replay from local flight artifacts."""

from argparse import ArgumentParser
import csv
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw

from lab.guide_demo_video import GOLD, MATCH, SIZE, X, checked_frame, font, label_point


FPS, HOLD_S = 24, 2
TILE, TOP, CAMERA_H, MAP_H = 528, 320, 442, 334
RTK_COLOR, INK, SHADE = (207, 241, 133), (240, 248, 239), (19, 34, 29)
BRIDGE_X = X[0] + 599


def require(condition, message):
    if not condition:
        raise ValueError(message)


def checksum(path):
    return sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def load_replay(samples, capture, scores):
    evidence = read_json(capture / "demo-evidence.json")
    visual_id = checksum(capture / "visual-poses.json")
    pos_file = scores / "horizontal-visual-poses.json"
    positions = read_json(pos_file)
    summary = read_json(scores / "horizontal-score.json")
    require(visual_id == evidence["source_visual_sha256"] == positions["source_visual_sha256"]
            and checksum(pos_file) == summary["frozen_visual_sha256"], "Matches and scores must describe the same frozen poses")
    require((positions["query_run"], positions["reference_run"], positions["horizontal_crs"]) == ("AMvalley01", "AMvalley02", "EPSG:32638")
            and positions["query_rtk_used_for_projection"] is False, "Expected the AMvalley01 horizontal replay")
    anchor = positions["anchors"][0]
    reference_rgb = samples / evidence["reference_rgb"]
    require(reference_rgb.name == anchor["anchor_frame"], "Expected the fixed first reference")
    with (scores / "horizontal-score.csv").open(encoding="utf-8", newline="") as f:
        measured = [row for row in csv.DictReader(f) if row["anchor_frame"] == anchor["anchor_frame"]]
    samples = samples.resolve(strict=True)
    pairs, estimate, rtk, error = [], [], [], []
    for match, position, check in zip(evidence["frames"], anchor["frames"], measured, strict=True):
        image, stamp = match["image"], match["time_s"]
        require(image == position["image"] == check["query_image"] and stamp == position["time_s"] == float(check["time_s"]),
                "Match, pose, and RTK timestamps do not agree")
        image_path = (samples / image).resolve(strict=True)
        require(image_path.is_relative_to(samples), "A camera image escaped the local samples directory")
        xy = position["utm_e_n_m"]
        ref = [float(check["rtk_e_m"]), float(check["rtk_n_m"])]
        valid = xy is not None
        require(valid == ("query_xy_px" in match) == (check["status"] == "local_pose"), "Pose status mismatch")
        residual = None
        if valid:
            require(np.array_equal(xy, [float(check["visual_e_m"]), float(check["visual_n_m"])]), "Scored position differs from frozen position")
            residual = float(np.linalg.norm(np.array(xy) - ref))
            require(abs(residual - float(check["horizontal_error_m"])) < 1e-8, "RTK score mismatch")
        pairs.append((image_path, match))
        estimate.append(xy)
        rtk.append(ref)
        error.append(residual)
    good = np.array([e for e in error if e is not None])
    stats = summary["anchors"][0]
    require(stats["anchor_frame"] == reference_rgb.name and len(good) == stats["observed"] > 0 and len(pairs) == stats["total"]
            and np.allclose([np.sqrt(np.mean(good**2)), np.percentile(good, 95)], [stats["rms_m"], stats["p95_m"]], rtol=0, atol=1e-8),
            "The report does not reproduce from the per-fix errors")
    camera_dir = pairs[0][0].parent
    first, last = evidence["frames"][0]["time_s"], evidence["frames"][-1]["time_s"]
    frames = sorted(p for p in camera_dir.glob("*.jpg") if first <= float(p.stem) <= last)
    times = np.array([float(p.stem) - first for p in frames])
    require(frames[::2] == [p for p, _ in pairs] and len(frames) == 2 * len(pairs) - 1
            and np.allclose(times, np.arange(len(times)) / 2, atol=.04, rtol=0), "Expected complete camera images at nominal 2 Hz")
    require(reference_rgb.resolve(strict=True).is_relative_to(samples), "Reference image escaped the local samples directory")
    return evidence, positions, evidence["frames"], frames, times, reference_rgb, estimate, rtk, error, stats


def camera(path):
    bgr = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    require(bgr is not None and bgr.shape == (2048, 2448, 3), f"Unexpected camera image: {path.name}")
    return bgr


def gray_for_flow(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)


def follow(first, second, xy):
    """Display-only optical flow; neither RTK nor the pose solver is used here."""
    p = np.float32(xy[:, None, :] * .5)
    a, b = gray_for_flow(first), gray_for_flow(second)
    options = {"winSize": (31, 31), "maxLevel": 3}
    q, ok1, _ = cv2.calcOpticalFlowPyrLK(a, b, p, None, **options)
    if q is None:
        return np.zeros_like(xy), np.zeros(len(xy), dtype=bool)
    back, ok2, _ = cv2.calcOpticalFlowPyrLK(b, a, q, None, **options)
    if back is None:
        return np.zeros_like(xy), np.zeros(len(xy), dtype=bool)
    kept = (ok1.ravel() == 1) & (ok2.ravel() == 1) & (np.linalg.norm(back[:, 0] - p[:, 0], axis=1) < .85)
    tracked = q[:, 0] * 2
    return tracked, kept & interior(tracked)


def interior(xy):
    return np.isfinite(xy).all(axis=1) & ((xy > [52, 52]) & (xy < [2396, 1996])).all(axis=1)


def spread(query, reference, eligible, preferred):
    ids = np.flatnonzero(eligible & preferred)
    if len(ids) < len(MATCH):
        ids = np.flatnonzero(eligible)
    if not len(ids):
        return []
    xy = np.hstack([query[ids], reference[ids]]) / [2448, 2048, 2448, 2048]
    chosen = [int(np.argmin(np.linalg.norm(xy - .5, axis=1)))]
    while len(chosen) < min(len(ids), len(MATCH)):
        spacing = np.min(np.linalg.norm(xy[:, None] - xy[chosen][None, :], axis=2), axis=1)
        spacing[chosen] = -1
        chosen.append(int(np.argmax(spacing)))
    return sorted(ids[chosen], key=lambda i: tuple(reference[i, ::-1]))


class TerrainView:
    """North-up point raster from the other flight's LiDAR, not an orthophoto."""

    def __init__(self, evidence, positions, reference, estimate, rtk):
        self.K = np.asarray(evidence["camera_matrix"], dtype=float)
        self.D = np.asarray(evidence["distortion"], dtype=float)
        self.xyz = np.asarray(evidence["reference_surface_camera_m"], dtype=float)
        pose = np.asarray(positions["anchors"][0]["camera_to_terra"])
        terra = self.xyz @ pose[:3, :3].T + pose[:3, 3]
        fit = positions["map_to_utm"]
        en = terra[:, :2] @ fit["rotation_row_vectors"] + fit["translation_utm_m"]
        tracks = np.asarray([p for p in estimate if p is not None] + rtk)
        self.origin = (tracks.min(axis=0) + tracks.max(axis=0)) / 2
        w, h = np.maximum(np.ptp(tracks, axis=0) + [35, 33], [105, 68])
        self.scale = min((TILE - 34) / w, (MAP_H - 30) / h)
        px = self.pixel(en)
        show = ((px >= 2) & (px < [TILE - 2, MAP_H - 2])).all(axis=1)
        self.xyz, self.px = self.xyz[show], px[show]
        uv = self.project(np.zeros(3), np.zeros(3))
        uv = np.clip(uv, [0, 0], [2447, 2047])
        self.rgb = reference[uv[:, 1], uv[:, 0]]

    def pixel(self, en):
        return np.rint((np.asarray(en) - self.origin) * [self.scale, -self.scale] + [TILE / 2, MAP_H / 2]).astype(int)

    def project(self, rvec, tvec):
        uv, _ = cv2.projectPoints(self.xyz, rvec, tvec, self.K, self.D)
        return np.rint(uv.reshape(-1, 2)).astype(np.int32)

    def render(self, query, pose, estimate, rtk, current):
        base = np.empty((MAP_H, TILE, 3), dtype=np.uint8)
        base[:] = (23, 40, 33)
        color = self.rgb.astype(float)
        reprojected = 0
        if pose is not None:
            rv, tv = (np.asarray(pose[k], dtype=float) for k in ("reference_to_query_rvec", "reference_to_query_tvec"))
            uv = self.project(rv, tv)
            z = self.xyz @ cv2.Rodrigues(rv)[0][2] + tv[2]
            valid = (z > 0) & ((uv >= 0) & (uv < [2448, 2048])).all(axis=1)
            reprojected = int(np.count_nonzero(valid))
            q = uv[valid]
            color[valid] = .38 * color[valid] + .62 * query[q[:, 1], q[:, 0]]
        for (x, y), c in zip(self.px, (color * .53 + [12, 26, 20]).astype(int), strict=True):
            cv2.circle(base, (x, y), 2, tuple(map(int, c)), -1)
        for axis in range(2):
            size = (TILE, MAP_H)[axis]
            ticks = size / 2 + np.arange(-15, 16) * (10 * self.scale)
            for u in ticks[(ticks > 0) & (ticks < size)]:
                u = round(u)
                a, b = ((u, 0), (u, MAP_H - 1)) if axis == 0 else ((0, u), (TILE - 1, u))
                cv2.line(base, a, b, (48, 65, 55), 1, cv2.LINE_AA)
        for track, color, dashed in ((estimate, GOLD, False), (rtk, RTK_COLOR, True)):
            prev = None
            for xy in track:
                p = self.pixel(xy) if xy is not None else None
                if prev is not None and p is not None:
                    if dashed:
                        cv2.line(base, tuple(prev), tuple((prev + 2 * p) // 3), color, 2, cv2.LINE_AA)
                    else:
                        cv2.line(base, tuple(prev), tuple(p), SHADE, 7, cv2.LINE_AA)
                        cv2.line(base, tuple(prev), tuple(p), color, 4, cv2.LINE_AA)
                prev = p
            if current and prev is not None:
                cv2.circle(base, tuple(prev), 8 if not dashed else 4, SHADE, 3, cv2.LINE_AA)
                cv2.circle(base, tuple(prev), 8 if not dashed else 4, color, 2 if not dashed else -1, cv2.LINE_AA)
        cv2.rectangle(base, (14, MAP_H - 49), (37 + round(10 * self.scale), MAP_H - 12), SHADE, -1)
        cv2.line(base, (23, MAP_H - 21), (23 + round(10 * self.scale), MAP_H - 21), INK, 2, cv2.LINE_AA)
        cv2.putText(base, "10 m", (23, MAP_H - 29), cv2.FONT_HERSHEY_SIMPLEX, .5, INK, 1, cv2.LINE_AA)
        cv2.circle(base, (TILE - 33, 37), 24, SHADE, -1, cv2.LINE_AA)
        cv2.putText(base, "N", (TILE - 39, 30), cv2.FONT_HERSHEY_SIMPLEX, .5, INK, 1, cv2.LINE_AA)
        cv2.arrowedLine(base, (TILE - 33, 52), (TILE - 33, 33), INK, 2, cv2.LINE_AA, tipLength=.35)
        return base, reprojected


def story(t, final, stats):
    if final:
        return (f"{stats['observed']} OF {stats['total']} POSITIONS  /  {stats['rms_m']:.2f} m HORIZONTAL RMS",
                f"Anchor A replay: P95 {stats['p95_m']:.2f} m vs RTK. Short known-area segment; no antenna offset correction or altitude score.")
    if t < 4:
        return ("ONE REAL FLIGHT, THREE SYNCHRONIZED VIEWS",
                "Images replay at 2 Hz from the dataset; visual position and RTK error update at 1 Hz. This is not live inference.")
    if t < 9:
        return ("EACH LINE CONNECTS THE SAME LANDMARK",
                "Four LiDAR-supported inliers are highlighted. Optical flow in intervening images changes the display only, not the navigation position.")
    if t < 14:
        return ("LIDAR PUTS THE MATCHES IN METRES",
                "The north-up panel uses the reference LiDAR surface. At each fix, the camera image is sampled only where that surface is supported.")
    return ("RTK IS THE SCORE, NOT A PER-FRAME INPUT",
            "Coarse overlap selected the reference once. AMvalley01 RTK is compared to the saved camera positions without fitting the test track.")


def dashboard(t, j, final, tracking, n_links, n_inliers, error, past, stats, registered):
    board = Image.new("RGB", SIZE, "#102120")
    d = ImageDraw.Draw(board)

    def text(x, y, s, size, color="#e9f4ee", bold=False):
        d.text((x, y), s, fill=color, font=font(size, bold), anchor="lt")

    text(56, 38, "TRAILFIX  /  FIELD LAB  /  REAL FLIGHT REPLAY", 21, "#9ddbc1", True)
    text(54, 72, "Visual localization in flight", 57, bold=True)
    text(58, 147, "AMvalley01 test flight  /  AMvalley02 RGB + LiDAR anchor  /  18 s, about 70 m", 24, "#acc5ba")
    d.rounded_rectangle((1612, 43, 1864, 154), 15, fill="#1d3430", outline="#39524a", width=2)
    text(1638, 61, "SOURCE TIME" if not final else "END OF FLIGHT", 16, "#a5cabe", True)
    text(1637, 87, f"00:{t:05.2f}", 40, bold=True)
    d.rounded_rectangle((56, 191, 1864, 198), 3, fill="#39524a")
    end = 56 + round(1808 * np.clip(t / 18, 0, 1))
    if end > 56:
        d.rounded_rectangle((56, 191, end, 198), 3, fill="#9ddbc1")
    panels = (("01 / CAMERA", "Onboard image"), ("02 / FIXED REFERENCE", "AMvalley02 / Anchor A"),
              ("03 / MAP OVERLAY", "Navigation vs RTK"))
    for x, (kicker, title) in zip(X, panels, strict=True):
        d.rounded_rectangle((x, 218, x + 588, 897), 16, fill="#1b302d", outline="#37534a", width=2)
        text(x + 30, 241, kicker, 16, "#a5cabe", True)
        text(x + 30, 271, title, 30, bold=True)
    x1, x2, x3 = (x + 30 for x in X)
    tracked = tracking is not None
    state = "TRACK ONLY" if tracked else "VISUAL FIX" if error is not None else "NO VISUAL FIX"
    color = "#b6d6ca" if tracked else "#f9d269"
    text(x1, 786, state, 21, color, True)
    text(x1, 821, "Original RGB keyframes at 2 Hz", 20)
    text(x1, 852, "Cross: optical centre  /  arrow: visual travel direction", 16, "#bed4ca")
    text(x2, 786, (f"{n_links} tracked landmark links" if tracked else f"{n_links} shown  /  {n_inliers} geometric inliers"), 21, "#f9d269", True)
    tracking_caption = {"previous": "Optical flow for display only", "next": "Reverse optical flow for display only"}
    text(x2, 821, tracking_caption.get(tracking, "SIFT + LightGlue + LiDAR-backed PnP"), 20)
    text(x2, 852, "Reference image from a separate flight, not an orthophoto", 16, "#bed4ca")
    text(x3, 667, "Gold: visual path", 17, "#f9d269", True)
    text(x3 + 200, 667, "Mint: RTK antenna", 17, "#85f1cf", True)
    text(x3, 694, "Camera RGB on LiDAR returns" if registered else "Reference LiDAR surface; no new projection", 16, "#bed4ca")
    d.rounded_rectangle((x3, 723, x3 + TILE, 875), 12, fill="#122522", outline="#39524a", width=1)
    text(x3 + 18, 740, "HORIZONTAL ERROR" if not tracked else "NO NEW FIX", 14, "#9ddbc1", True)
    text(x3 + 16, 767, f"{error:.2f} m" if error is not None else "--", 44, "#f9d269" if error is not None else "#a8c8bb", True)
    text(x3 + 18, 832, "vs RTK at this frame" if not tracked else "Intervening camera frame", 15, "#bed4ca")
    good = [value for value in past if value is not None]
    d.line((x3 + 260, 742, x3 + 260, 854), fill="#39524a", width=1)
    text(x3 + 280, 740, "RMS TO DATE", 14, "#9ddbc1", True)
    text(x3 + 278, 770, f"{np.sqrt(np.mean(np.square(good))):.2f} m" if good else "--", 38, bold=True)
    text(x3 + 280, 832, f"{len(good)} / {j + 1} fixes observed", 15, "#bed4ca")
    title, caption = story(t, final, stats)
    d.rounded_rectangle((56, 919, 1864, 1018), 13, fill="#203631", outline="#466459", width=2)
    text(80, 937, title, 25, "#f9d269", True)
    text(80, 973, caption, 20)
    text(57, 1040, "Data: UAVScenes (Wang et al.) / MARS-LVIG (Li et al., HKU MaRS Lab). Edited academic replay: CC BY-NC-SA 4.0.", 16, "#a5bcb2")
    return cv2.cvtColor(np.asarray(board), cv2.COLOR_RGB2BGR)


def panel_point(x, xy):
    return (x + 30 + round(xy[0] * TILE / 2448), TOP + round(xy[1] * CAMERA_H / 2048))


def direction(pose, prior):
    if "reference_to_query_rvec" not in pose or not prior or "reference_to_query_rvec" not in prior:
        return None

    def camera_center(frame):
        rot = cv2.Rodrigues(np.asarray(frame["reference_to_query_rvec"]))[0]
        return rot, -rot.T @ np.asarray(frame["reference_to_query_tvec"])

    r, c = camera_center(pose)
    d = (r @ (c - camera_center(prior)[1]))[:2]
    return d / np.linalg.norm(d) if np.linalg.norm(d) > .15 else None


def compose(board, query, reference, ground, links, K, travel):
    for x, panel in zip(X, (cv2.resize(query, (TILE, CAMERA_H), interpolation=cv2.INTER_AREA), reference, ground), strict=True):
        board[TOP:TOP + len(panel), x + 30:x + 30 + TILE] = panel
    centre = panel_point(X[0], (K[0, 2], K[1, 2]))
    cv2.drawMarker(board, centre, SHADE, cv2.MARKER_CROSS, 18, 4, cv2.LINE_AA)
    cv2.drawMarker(board, centre, INK, cv2.MARKER_CROSS, 16, 2, cv2.LINE_AA)
    if travel is not None:
        a, b = (tuple(np.rint(np.array(centre) + scale * travel).astype(int)) for scale in (13, 52))
        cv2.arrowedLine(board, a, b, SHADE, 5, cv2.LINE_AA, tipLength=.3)
        cv2.arrowedLine(board, a, b, RTK_COLOR, 2, cv2.LINE_AA, tipLength=.3)
    pixels = [(panel_point(X[0], q), panel_point(X[1], r), label) for q, r, label in links]
    layer = board.copy()
    for q, r, label in pixels:
        cv2.line(layer, q, r, MATCH[label - 1], 2, cv2.LINE_AA)
    cv2.addWeighted(board, .2, layer, .8, 0, dst=board)
    for q, r, label in pixels:
        for p in (q, r):
            label_point(board, p, label, MATCH[label - 1])
    return board, [(BRIDGE_X, round(q[1] + (BRIDGE_X - q[0]) / (r[0] - q[0]) * (r[1] - q[1]))) for q, r, _ in pixels]


def camera_states(paths, matches):
    for j, match in enumerate(matches):
        rgb = camera(paths[2 * j])
        middle = camera(paths[2 * j + 1]) if 2 * j + 1 < len(paths) else None
        raw = np.asarray(match.get("query_xy_px", []), dtype=float).reshape((-1, 2))
        ref = np.asarray(match.get("reference_xy_px", []), dtype=float).reshape((-1, 2))
        require(len(raw) == len(ref), "Unpaired landmarks")
        tracked, ok = follow(rgb, middle, raw) if middle is not None and len(raw) else (raw, np.zeros(len(raw), dtype=bool))
        ids = spread(raw, ref, interior(raw) & interior(ref), ok)
        yield rgb, [(raw[i], ref[i], k) for k, i in enumerate(ids, 1)], len(raw), None
        if middle is not None:
            links = [(tracked[i], ref[i], k) for k, i in enumerate(ids, 1) if ok[i]]
            source = "previous"
            following = matches[j + 1]
            if len(links) < len(MATCH) and "query_xy_px" in following:
                nq = np.asarray(following["query_xy_px"], dtype=float)
                nr = np.asarray(following["reference_xy_px"], dtype=float)
                require(nq.shape == nr.shape, "Unpaired landmarks in the next fix")
                back, valid = follow(camera(paths[2 * j + 2]), middle, nq)
                usable = valid & interior(nq) & interior(nr)
                selected = spread(back, nr, usable, usable)
                if len(selected) > len(links):
                    links = [(back[i], nr[i], k) for k, i in enumerate(selected, 1)]
                    source = "next"
            yield middle, links, 0, source


def encode(samples, capture, scores, path, ffmpeg):
    report = path.with_suffix(".json")
    if path.exists() or report.exists():
        raise FileExistsError("Choose a new MP4 and verification manifest path")
    cv2.setNumThreads(2)
    evidence, positions, matches, frames, times, ref_path, estimate, rtk, errors, stats = load_replay(samples, capture, scores)
    ref_valid = camera(ref_path)
    terrain = TerrainView(evidence, positions, ref_valid, estimate, rtk)
    ref = cv2.resize(ref_valid, (TILE, CAMERA_H), interpolation=cv2.INTER_AREA)
    args = [str(ffmpeg), "-hide_banner", "-loglevel", "error", "-n", "-f", "rawvideo", "-pixel_format", "bgr24",
            "-video_size", f"{SIZE[0]}x{SIZE[1]}", "-framerate", str(FPS), "-i", "pipe:0", "-an", "-c:v", "libx264",
            "-threads", "4", "-preset", "fast", "-crf", "19", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
    encoder = subprocess.Popen(args, stdin=subprocess.PIPE)
    expected = []
    projections = 0
    tracked_images = 0
    reverse_images = 0
    try:
        for i, (rgb, links, n_inliers, tracking) in enumerate(camera_states(frames, matches)):
            j, intermediate = divmod(i, 2)
            pose = matches[j] if not intermediate and estimate[j] is not None else None
            err = errors[j] if not intermediate else None
            past = errors[:j + 1]
            travel = direction(pose, matches[j - 1]) if pose is not None and j > 0 else None
            ground, count = terrain.render(rgb, pose, estimate[:j + 1], rtk[:j + 1], not intermediate)
            projections += bool(count)
            tracked_images += bool(intermediate and links)
            reverse_images += tracking == "next"
            final = i == len(frames) - 1
            board = dashboard(times[i], j, final, tracking, len(links), n_inliers, err, past, stats, bool(count))
            image, bridge = compose(board, rgb, ref, ground, links, terrain.K, travel)
            data = image.tobytes()
            for _ in range(FPS * HOLD_S if final else FPS // 2):
                encoder.stdin.write(data)
                expected.append(bridge)
        encoder.stdin.close()
        if encoder.wait(timeout=90):
            raise RuntimeError("FFmpeg could not encode the replay")
    finally:
        if encoder.poll() is None:
            encoder.kill()
            encoder.wait()
    v = cv2.VideoCapture(str(path))
    try:
        codec = round(v.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, "little").decode("ascii").lower()
        require(v.isOpened() and codec in ("avc1", "h264") and v.get(cv2.CAP_PROP_FPS) == FPS, "Expected H.264 at 24 fps")
        for i, bridge in enumerate(expected):
            frame = checked_frame(v, i, SIZE)
            require(all(frame[TOP + 40:TOP + 280:12, x + 65:x + 450:12].std() > 6 for x in X), f"Empty panel at frame {i}")
            for x, y in bridge:
                require(frame[y - 3:y + 4, x - 2:x + 3].max() > 125, f"Missing encoded landmark link at frame {i}")
        require(not v.read()[0], "Extra encoded video frames")
    finally:
        v.release()
    result = {"file": path.name, "language": "en", "query": "AMvalley01", "reference": "AMvalley02 / Anchor A",
              "simulation": False, "offline_replay": True, "size": list(SIZE), "codec": codec, "fps": FPS,
              "frames": len(expected), "duration_s": len(expected) / FPS, "source_camera_images": len(frames),
              "nominal_camera_hz": 2, "nominal_visual_fix_hz": 1, "tracking_only_camera_images_with_links": tracked_images,
              "reverse_display_tracking_camera_images": reverse_images,
              "fixed_pose_map_projection_images": projections, "encoded_frames_with_links": sum(bool(b) for b in expected),
              "encoded_frames_with_four_links": sum(len(b) == 4 for b in expected),
              "sha256": checksum(path), "video_license": "CC-BY-NC-SA-4.0"}
    with report.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("samples", "capture", "scores", "out", "ffmpeg"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    opts = parser.parse_args()
    encode(opts.samples, opts.capture, opts.scores, opts.out, opts.ffmpeg.resolve(strict=True))
