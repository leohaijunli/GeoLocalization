"""Offline sampling and adjacent-frame checks for the Sync Lite replay."""

from dataclasses import dataclass, field
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from .geo import InputError, Reference, Terrain
from .matching import project
from .workflow import Run, evaluate


MAX_CLIP_BYTES = 64 * 1024**2
MAX_SECONDS = 30
MAX_SAMPLES = 12
MIN_PAIR_INLIERS = 12
MAX_PAIR_MAP_ERROR_PX = 3.0


@dataclass
class Sample:
    frame_index: int
    time_s: float
    rgb: np.ndarray | None
    run: Run | None = None
    links: list["Link"] = field(default_factory=list)

    @property
    def status(self) -> str:
        if self.run is None:
            return "decode_error"
        if self.run.match.status == "candidate" and not self.links:
            return "uncorroborated"
        return self.run.match.status


@dataclass(frozen=True)
class Link:
    neighbor: int
    inliers: int
    map_region: np.ndarray


@dataclass
class Replay:
    duration_s: float
    samples: list[Sample]


def read_mp4(data: bytes) -> Replay:
    """Decode at most twelve samples. Times are frame-index / reported frame rate."""
    if not 0 < len(data) <= MAX_CLIP_BYTES:
        raise InputError("MP4 录像须不超过 64 MiB。")
    if data[4:8] != b"ftyp":
        raise InputError("请导入标准 MP4 文件，不支持播放列表或外部媒体地址。")

    # Only allow the local file protocol in OpenCV's FFmpeg backend. This process
    # runs one local request at a time; media is staged and discarded per import.
    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "protocol_whitelist;file|enable_drefs;0"
    with TemporaryDirectory(prefix="trailfix-clip-") as directory:
        path = Path(directory) / "input.mp4"
        path.write_bytes(data)
        capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
        try:
            if not capture.isOpened():
                raise InputError("无法在本机解码录像；请尝试转成常见的 H.264 MP4。")
            fps = capture.get(cv2.CAP_PROP_FPS)
            frames = capture.get(cv2.CAP_PROP_FRAME_COUNT)
            w = capture.get(cv2.CAP_PROP_FRAME_WIDTH)
            h = capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
            if (not all(math.isfinite(value) for value in (fps, frames, w, h)) or not 1 <= fps <= 120
                    or int(frames) < 2 or min(w, h) < 200 or max(w, h) > 4096 or w * h > 9_000_000):
                raise InputError("录像至少需两帧，帧率 1–120 fps，短边至少 200 像素，分辨率最高约 4K。")
            count = int(frames)
            duration_s = count / fps
            if duration_s > MAX_SECONDS + .02:
                raise InputError("请先把录像裁剪至 30 秒以内。")
            n = min(MAX_SAMPLES, count, max(2, math.ceil(duration_s) + 1))
            indices = np.rint(np.linspace(0, count - 1, n)).astype(int)
            samples = []
            for idx in map(int, indices):
                # A failed seek or read is a gap, not a reason to reuse another frame.
                if idx and not capture.set(cv2.CAP_PROP_POS_FRAMES, idx):
                    samples.append(Sample(idx, idx / fps, None))
                    continue
                ok, bgr = capture.read()
                pos = capture.get(cv2.CAP_PROP_POS_FRAMES)
                if not ok or not math.isfinite(pos) or abs(pos - (idx + 1)) > .5:
                    samples.append(Sample(idx, idx / fps, None))
                    continue
                height, width = bgr.shape[:2]
                if min(width, height) < 200 or max(width, height) > 4096 or width * height > 9_000_000:
                    raise InputError("录像包含超出支持范围的视频帧。")
                ratio = min(1.0, 1280 / max(width, height))
                if ratio < 1:
                    bgr = cv2.resize(bgr, (round(width * ratio), round(height * ratio)), interpolation=cv2.INTER_AREA)
                samples.append(Sample(idx, idx / fps, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
            if not any(point.rgb is not None for point in samples):
                raise InputError("没有可解码的抽样帧；请重新导出录像。")
            return Replay(duration_s, samples)
        finally:
            capture.release()


def _local_features(gray, hull):
    mask = np.zeros(gray.shape, dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.rint(hull).astype(np.int32), 255)
    return cv2.SIFT_create(nfeatures=1400, contrastThreshold=.021).detectAndCompute(gray, mask)


def common_region(first: Sample, second: Sample) -> tuple[int, np.ndarray] | None:
    """Require actual adjacent-frame features to agree after projection to the map."""
    if (first.rgb is None or second.rgb is None or first.run is None or second.run is None
            or first.run.match.status != "candidate" or second.run.match.status != "candidate"
            or not 0 < second.time_s - first.time_s <= 3.1):
        return None
    a, b = first.run.match.alignment, second.run.match.alignment
    if a is None or b is None:
        return None

    ap = project(a.homography, a.frame_hull).astype(np.float32)
    bp = project(b.homography, b.frame_hull).astype(np.float32)
    if not np.isfinite(ap).all() or not np.isfinite(bp).all():
        return None
    area, overlap = cv2.intersectConvexConvex(ap, bp)
    minimum = max(64.0, .08 * min(cv2.contourArea(ap), cv2.contourArea(bp)))
    if overlap is None or area < minimum:
        return None

    gray_a = cv2.cvtColor(first.rgb, cv2.COLOR_RGB2GRAY)
    gray_b = cv2.cvtColor(second.rgb, cv2.COLOR_RGB2GRAY)
    thumb_a, thumb_b = (cv2.resize(gray, (96, 72), interpolation=cv2.INTER_AREA) for gray in (gray_a, gray_b))
    if cv2.absdiff(thumb_a, thumb_b).mean() < .35:
        return None  # Repeated/frozen frames are not separate evidence.
    ka, da = _local_features(gray_a, a.frame_hull)
    kb, db = _local_features(gray_b, b.frame_hull)
    if da is None or db is None or min(len(ka), len(kb)) < MIN_PAIR_INLIERS:
        return None

    matcher = cv2.BFMatcher(cv2.NORM_L2)
    pairs = sorted((m.distance / n.distance, m.queryIdx, m.trainIdx)
                   for pair in matcher.knnMatch(da, db, k=2) if len(pair) == 2
                   for m, n in [pair] if n.distance > 0 and m.distance < .76 * n.distance)
    src, dest = [], []
    seen_a, seen_b = set(), set()
    for _, i, j in pairs:
        x, y = ka[i].pt, kb[j].pt
        idx_a, idx_b = tuple(map(round, x)), tuple(map(round, y))
        if idx_a not in seen_a and idx_b not in seen_b:
            src.append(x)
            dest.append(y)
            seen_a.add(idx_a)
            seen_b.add(idx_b)
    if len(src) < MIN_PAIR_INLIERS:
        return None

    map_a = project(a.homography, src)
    map_b = project(b.homography, dest)
    distances = np.linalg.norm(map_a - map_b, axis=1)
    consistent = np.isfinite(distances) & (distances <= MAX_PAIR_MAP_ERROR_PX)
    count = int(consistent.sum())
    if count < MIN_PAIR_INLIERS or count < .5 * len(src):
        return None

    evidence = cv2.convexHull(((map_a[consistent] + map_b[consistent]) * .5).astype(np.float32))
    shared_area, shared = cv2.intersectConvexConvex(overlap, evidence)
    if shared is None or shared_area < minimum:
        return None
    return count, shared.reshape(-1, 2)


def check_replay(replay: Replay, ref: Reference, terrain: Terrain | None, demo: bool = False) -> Replay:
    """Never fill gaps: only adjacent samples that both fit can support each other."""
    for sample in replay.samples:
        sample.links.clear()
        sample.run = evaluate(sample.rgb, ref, terrain, demo) if sample.rgb is not None else None
    for i, (a, b) in enumerate(zip(replay.samples, replay.samples[1:])):
        if (pair := common_region(a, b)) is not None:
            count, region = pair
            a.links.append(Link(i + 1, count, region))
            b.links.append(Link(i, count, region))
    return replay
