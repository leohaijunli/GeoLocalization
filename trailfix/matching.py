"""Single-frame, near-nadir 2D registration. It does not estimate camera pose."""

from collections import OrderedDict
from dataclasses import dataclass
from hashlib import blake2b
import math

import cv2
import numpy as np

from .core.matcher import MIN_HULL_COVERAGE, MIN_INLIERS, MIN_INLIER_RATIO, SiftMatcherBackend
from .core.types import Features

MAX_MEDIAN_RESIDUAL_PX = 2.5


@dataclass
class Alignment:
    homography: np.ndarray
    frame_points: np.ndarray
    map_points: np.ndarray
    frame_hull: np.ndarray
    footprint: np.ndarray
    inlier_ratio: float
    hull_coverage: float
    rmse_px: float

    @property
    def count(self) -> int:
        return len(self.frame_points)


@dataclass
class Match:
    status: str  # candidate | no_match | ambiguous | unsupported_terrain
    message: str
    alignment: Alignment | None = None


def project(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    h = points @ matrix[:, :2].T + matrix[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        return h[:, :2] / h[:, 2:3]


def corners(shape: tuple[int, int]) -> np.ndarray:
    h, w = shape
    return np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)


def _fit(source, dest, frame_shape, map_mask):
    if len(source) < MIN_INLIERS:
        return None, None
    matrix, mask = cv2.findHomography(source, dest, cv2.USAC_MAGSAC, 3.0,
                                      maxIters=3500, confidence=.999)
    if matrix is None or mask is None or not np.isfinite(matrix).all():
        return None, None
    used = mask.ravel().astype(bool)
    count = int(used.sum())
    if count < MIN_INLIERS or count / len(used) < MIN_INLIER_RATIO:
        return None, used
    in_frame, in_map = source[used], dest[used]
    error = np.linalg.norm(project(matrix, in_frame) - in_map, axis=1)
    if not np.isfinite(error).all() or np.median(error) > MAX_MEDIAN_RESIDUAL_PX:
        return None, used
    h, w = frame_shape
    hull = cv2.convexHull(in_frame).reshape(-1, 2)
    hull_coverage = cv2.contourArea(hull) / (w * h)
    cells = np.clip(np.floor(in_frame * (3 / np.array([w, h]))), 0, 2)
    if hull_coverage < MIN_HULL_COVERAGE or len(np.unique(cells, axis=0)) < 4:
        return None, used

    box = corners(frame_shape)
    depth = box @ matrix[2, :2] + matrix[2, 2]
    if np.any(depth * depth[0] <= 0) or np.min(abs(depth)) < .28 * np.max(abs(depth)):
        return None, used  # Horizon in frame or large projective distortion.
    footprint = project(matrix, box).astype(np.float32)
    mh, mw = map_mask.shape
    if not np.isfinite(footprint).all() or np.max(abs(footprint)) > 4 * max(mh, mw):
        return None, used
    area = cv2.contourArea(footprint, oriented=True)
    lengths = np.linalg.norm(footprint - np.roll(footprint, 1, axis=0), axis=1)
    if (not cv2.isContourConvex(footprint) or not 1200 <= area <= 1.6 * mw * mh
            or min(lengths) < 16 or max(lengths) / min(lengths) > 4 * max(h, w) / min(h, w)):
        return None, used
    intersection, _ = cv2.intersectConvexConvex(footprint, corners((mh, mw)))
    if intersection < .55 * area:
        return None, used

    return Alignment(matrix, in_frame, in_map, hull, footprint, count / len(used),
                     hull_coverage, float(np.sqrt(np.mean(error**2)))), used


def _pairs(sift, detector, frame_gray, ortho_points, ortho_desc, factor):
    h, w = frame_gray.shape
    sw, sh = round(w * factor), round(h * factor)
    if min(sw, sh) < 120:
        return None
    image = frame_gray if factor == 1 else cv2.resize(frame_gray, (sw, sh), interpolation=cv2.INTER_AREA)
    points, descriptors = sift.detectAndCompute(image, None)
    if descriptors is None or len(points) < MIN_INLIERS:
        return None
    ratios = sorted((a.distance / b.distance, a.queryIdx, a.trainIdx)
                    for pair in detector.knnMatch(descriptors, ortho_desc, k=2) if len(pair) == 2
                    for a, b in [pair] if b.distance > 0 and a.distance < .77 * b.distance)
    sources, destinations = [], []
    seen_frame, seen_map = set(), set()
    for _, i, j in ratios:
        xy = points[i].pt
        uv = ortho_points[j].pt
        frame_key, map_key = tuple(map(round, xy)), tuple(map(round, uv))
        if frame_key in seen_frame or map_key in seen_map:
            continue  # SIFT may report several orientations at the same point.
        seen_frame.add(frame_key)
        seen_map.add(map_key)
        sources.append(((xy[0] + .5) * w / sw - .5, (xy[1] + .5) * h / sh - .5))
        destinations.append(uv)
    return np.asarray(sources, dtype=np.float32), np.asarray(destinations, dtype=np.float32)


def _distinct(best: Alignment, other: Alignment, frame_shape: tuple[int, int]) -> bool:
    h, w = frame_shape
    probes = np.vstack((corners(frame_shape), [(w - 1) / 2, (h - 1) / 2]))
    spacing = math.sqrt(cv2.contourArea(best.footprint))
    distances = np.linalg.norm(project(best.homography, probes) - project(other.homography, probes), axis=1)
    return np.median(distances) > max(18, .12 * spacing)


@dataclass
class ReferenceIndex:
    features: Features
    map_shape: tuple[int, int]
    model_id: str


_REF_CACHE: OrderedDict[bytes, ReferenceIndex] = OrderedDict()


def prepare_reference(map_rgb: np.ndarray, map_valid: np.ndarray, backend=None) -> ReferenceIndex:
    matcher = backend or SiftMatcherBackend()
    h = blake2b(digest_size=16)
    h.update(matcher.model_id.encode("utf-8"))
    h.update(f"{map_rgb.shape}:{map_rgb.dtype}".encode("ascii"))
    h.update(np.ascontiguousarray(map_rgb).view(np.uint8))
    h.update(np.ascontiguousarray(map_valid, dtype=np.uint8))
    key = h.digest()
    if key in _REF_CACHE:
        _REF_CACHE.move_to_end(key)
        return _REF_CACHE[key]
    ref = cv2.cvtColor(map_rgb, cv2.COLOR_RGB2GRAY)
    mask = cv2.erode(map_valid.astype(np.uint8), np.ones((9, 9), np.uint8))
    index = ReferenceIndex(matcher.extract_with_mask(ref, mask), tuple(map_valid.shape), matcher.model_id)
    _REF_CACHE[key] = index
    if len(_REF_CACHE) > 4:
        _REF_CACHE.popitem(last=False)
    return index


def match_frame(frame_rgb: np.ndarray, map_rgb: np.ndarray, map_valid: np.ndarray, *,
                ref_index: ReferenceIndex | None = None, backend=None) -> Match:
    matcher = backend or SiftMatcherBackend()
    index = ref_index if ref_index is not None else prepare_reference(map_rgb, map_valid, matcher)
    if len(index.features.desc) < MIN_INLIERS:
        return Match("no_match", "底图可区分的特征太少。请换有道路交汇、裸岩或岸线的正射底图。")
    q = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
    h, w = q.shape
    candidates = []
    for factor in (1.0, .66, .42):
        sw, sh = round(w * factor), round(h * factor)
        if min(sw, sh) < 120:
            continue
        qf = matcher.features(q, long_edge=0 if factor == 1.0 else max(sw, sh))
        if len(qf.desc) < MIN_INLIERS:
            continue
        source, dest = matcher.pairs(qf, index.features)
        primary, used = _fit(source, dest, q.shape, map_valid)
        if primary is not None:
            candidates.append(primary)
        if used is not None and (~used).sum() >= MIN_INLIERS:
            # A second coherent fit among outliers can indicate repeated terrain.
            secondary, _ = _fit(source[~used], dest[~used], q.shape, map_valid)
            if secondary is not None:
                candidates.append(secondary)

    if not candidates:
        return Match("no_match", "没有找到足够且分布合理的对应地标。请检查离线区域或换清晰的近垂直俯拍照片。")
    best = max(candidates, key=lambda fit: (fit.count, fit.hull_coverage, -fit.rmse_px))
    if any(other.count >= .72 * best.count and _distinct(best, other, q.shape) for other in candidates):
        return Match("ambiguous", "照片存在多个相近的匹配候选，不能可靠选出位置。请缩小已知区域或换能看到不同地标的照片。")
    return Match("candidate", "已找到候选位置。请先核对两张图中的地标，再标记脚下或同位置的起飞点。", best)
