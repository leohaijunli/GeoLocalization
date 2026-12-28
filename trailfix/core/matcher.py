"""Pluggable matcher backends (SIFT, RaCo-ALIKED+LightGlue, SE2-LoFTR) & PnP."""

from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
import math
from pathlib import Path
from typing import Protocol, runtime_checkable
import cv2
import numpy as np
from .types import Features, Pose, PriorHint, Surface

MIN_INLIERS = 20
MIN_INLIER_RATIO = .30
MIN_HULL_COVERAGE = .10
MAX_REPROJECT_PX = 8.
MAX_MEDIAN_PX = 4.
MIN_GRID_CELLS = 4
MAX_OBS_POS_SIGMA_M = 50.
# Stage12 Phase 4 relaxed-acceptance floors. Only used by the explicit
# adaptive/soft acceptance path; the strict solve_pose path is unchanged.
# Expressed relative to the strict gates so the relaxation margins remain
# interpretable if the strict gates are retuned for another map/platform.
# Numeric values are bit-identical to the previous constants (0.20, 7.0,
# 0.06, 3) so frozen outputs are unchanged.
SOFT_MIN_INLIER_RATIO = round(MIN_INLIER_RATIO * 2.0 / 3.0, 2)
SOFT_MAX_MEDIAN_PX = 1.75 * MAX_MEDIAN_PX
SOFT_MIN_HULL = 0.6 * MIN_HULL_COVERAGE
SOFT_MIN_GRID_CELLS = max(1, MIN_GRID_CELLS - 1)
TILE_MODEL_PX = 640
QUERY_MODEL_PX = 448
RACO_ALIKED_MODELS = {
    "raco_aliked_extractor_k512.onnx": (
        "https://huggingface.co/kornia/raco-aliked/resolve/8f251612206a539335b62671c970bd80911495e3/",
        "83209276023a54ff4e820cb69900aed4ecc3cc39b072411ff20fe0062e4c2026"),
    "lightglue_matcher_k512.onnx": (
        "https://huggingface.co/kornia/lightglue/resolve/68c04837a6fe52a082beb1fecded7438a99c8496/",
        "4e5348ecffd09e428ae3368a44e5b6c8800a45ae2d2b3a72691a6504dc2138fe"),
}


def _file_sha256(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@runtime_checkable
class MatcherBackend(Protocol):
    model_id: str
    model_sha256: dict[str, str]
    runtime: str
    rotation_equivariant: bool

    def features(self, gray: np.ndarray, long_edge: int, turns: int = 0) -> Features: ...
    def pairs(self, query: Features, ref: Features) -> tuple[np.ndarray, np.ndarray]: ...


def source_pixels(xy, source_shape, model_wh, quarter_turns):
    h, w = source_shape
    rw, rh = (h, w) if quarter_turns % 2 else (w, h)
    x, y = ((xy + .5) * (np.array([rw, rh]) / model_wh) - .5).T
    if quarter_turns == 1:
        x, y = w - 1 - y, x
    elif quarter_turns == 2:
        x, y = w - 1 - x, h - 1 - y
    elif quarter_turns == 3:
        x, y = y, h - 1 - x
    return np.column_stack((x, y))


def tile_starts(length, window, stride):
    last = max(0, length - window)
    n = max(1, math.ceil(last / stride))
    return sorted({round(i * last / n) for i in range(n + 1)})


def extract_reference_tiles(image, affine, matcher, tile_meters, stride_meters, tile_model_px=TILE_MODEL_PX):
    h, w = image.shape
    side, stride = round(tile_meters / affine.a), round(stride_meters / affine.a)
    tiles = []
    for v in tile_starts(h, side, stride):
        for u in tile_starts(w, side, stride):
            tile = matcher.features(image[v:v + side, u:u + side], tile_model_px)
            x, y = affine * (tile.xy[:, 0] + u + .5, tile.xy[:, 1] + v + .5)
            tile.xy = np.column_stack((x, y))
            tiles.append(tile)
    return tiles


class SiftMatcherBackend:
    model_id = "opencv-sift-v1"
    rotation_equivariant = False

    def __init__(self, ref_features=6000, query_features=3000, contrast_threshold=.021, ratio=.77):
        self.ratio = ratio
        self.runtime = f"opencv-{cv2.__version__}"
        self.model_sha256 = {"opencv_sift": f"cv2-{cv2.__version__}-ct{contrast_threshold}"}
        self._ref = cv2.SIFT_create(nfeatures=ref_features, contrastThreshold=contrast_threshold)
        self._qry = cv2.SIFT_create(nfeatures=query_features, contrastThreshold=contrast_threshold)
        self._bf = cv2.BFMatcher(cv2.NORM_L2)

    def extract_with_mask(self, gray, mask=None) -> Features:
        pts, desc = self._ref.detectAndCompute(gray, mask)
        if desc is None or not len(pts):
            e = np.empty((0, 2), np.float32)
            return Features(e, e, np.empty((0, 128), np.float32))
        xy = np.asarray([p.pt for p in pts], np.float32)
        h, w = gray.shape[:2]
        return Features(xy, xy / np.array([max(w, 1), max(h, 1)], np.float32), desc.astype(np.float32))

    def features(self, gray, long_edge=0, turns=0) -> Features:
        rot = gray if turns == 0 else np.ascontiguousarray(np.rot90(gray, turns))
        h, w = rot.shape[:2]
        if long_edge and max(h, w) > long_edge:
            s = long_edge / max(h, w)
            sw, sh = max(32, round(w * s)), max(32, round(h * s))
            img = cv2.resize(rot, (sw, sh), interpolation=cv2.INTER_AREA)
        else:
            sw, sh, img = w, h, rot
        pts, desc = self._qry.detectAndCompute(img, None)
        if desc is None or not len(pts):
            e = np.empty((0, 2), np.float32)
            return Features(e, e, np.empty((0, 128), np.float32))
        raw = np.asarray([p.pt for p in pts], np.float32)
        xy = source_pixels(raw, gray.shape[:2], np.array([sw, sh], np.float32), turns).astype(np.float32)
        return Features(xy, xy / np.array([max(gray.shape[1], 1), max(gray.shape[0], 1)], np.float32), desc.astype(np.float32))

    def pairs(self, query: Features, ref: Features):
        if not len(query.desc) or not len(ref.desc):
            return np.empty((0, 2), np.float32), np.empty((0, 2), np.float32)
        ratios = sorted((a.distance / b.distance, a.queryIdx, a.trainIdx)
                        for p in self._bf.knnMatch(query.desc, ref.desc, k=2) if len(p) == 2
                        for a, b in [p] if b.distance > 0 and a.distance < self.ratio * b.distance)
        src, dst, sq, sr = [], [], set(), set()
        for _, i, j in ratios:
            xy, uv = query.xy[i], ref.xy[j]
            qk, rk = (round(float(xy[0])), round(float(xy[1]))), (round(float(uv[0])), round(float(uv[1])))
            if qk in sq or rk in sr:
                continue
            sq.add(qk); sr.add(rk); src.append(xy); dst.append(uv)
        if not src:
            return np.empty((0, 2), np.float32), np.empty((0, 2), np.float32)
        return np.asarray(src, np.float32), np.asarray(dst, np.float32)


class RaCoAlikedLightGlueMatcher:
    model_id = "raco-aliked-k512-lightglue"
    rotation_equivariant = False

    def __init__(self, models: Path, threads: int = 4, *, device="cpu"):
        import onnxruntime as ort
        provider = {"cpu": "CPUExecutionProvider", "cuda": "CUDAExecutionProvider"}[device]
        if provider not in ort.get_available_providers():
            raise RuntimeError(f"{provider} unavailable: {ort.get_available_providers()}")
        self.provider = provider
        self.runtime = ort.__version__
        opts = ort.SessionOptions()
        opts.intra_op_num_threads, opts.inter_op_num_threads, opts.log_severity_level = threads, 1, 3
        self.model_sha256, sessions = {}, []
        for name, (_, digest) in RACO_ALIKED_MODELS.items():
            path = Path(models) / name
            self.model_sha256[name] = _file_sha256(path)
            if self.model_sha256[name] != digest:
                raise ValueError(f"Unexpected ONNX model bytes: {name}")
            session = ort.InferenceSession(str(path), opts, providers=[provider])
            if session.get_providers()[0] != provider:
                raise RuntimeError(f"{name} failed to initialize {provider}")
            session.disable_fallback()
            sessions.append(session)
        self.extractor, self.matcher = sessions

    def features(self, gray, long_edge, turns=0) -> Features:
        rot = np.ascontiguousarray(np.rot90(gray, turns))
        h, w = rot.shape
        gw, gh = (max(32, round(v * long_edge / max(w, h) / 32) * 32) for v in (w, h))
        img = cv2.resize(rot, (gw, gh), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        rgb = np.broadcast_to(img, (1, 3, gh, gw)).copy()
        xy, norm, desc = self.extractor.run(["keypoints", "normalized_keypoints", "descriptors"], {"images": rgb})
        return Features(source_pixels(xy[0], gray.shape, [gw, gh], turns), norm, desc)

    def pairs(self, query: Features, ref: Features):
        (indices,) = self.matcher.run(["matches0"], {
            "normalized_keypoints": np.stack((query.normalized, ref.normalized)),
            "descriptors": np.stack((query.desc, ref.desc))})
        idx = indices[0]
        keep = (idx >= 0) & (idx < len(ref.xy))
        return query.xy[keep], ref.xy[idx[keep]]


class Se2LoFtrMatcher:
    """SE(2)-equivariant LoFTR ONNX ablation adapter (image0/image1 -> k0,k1,conf)."""

    model_id = "se2-loftr-onnx"
    rotation_equivariant = True

    def __init__(self, model_path: Path, expected_sha256: str | None = None, threads: int = 4, min_confidence: float = .25):
        import onnxruntime as ort
        path = Path(model_path)
        digest = _file_sha256(path)
        if expected_sha256 and digest != expected_sha256.lower():
            raise ValueError(f"SE2-LoFTR SHA256 mismatch: {digest}")
        self.runtime, self.min_confidence, self.model_sha256 = ort.__version__, min_confidence, {path.name: digest}
        opts = ort.SessionOptions()
        opts.intra_op_num_threads, opts.inter_op_num_threads, opts.log_severity_level = threads, 1, 3
        self.session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])

    def _prep(self, gray, long_edge):
        h, w = gray.shape
        gw, gh = (max(32, round(v * long_edge / max(w, h) / 32) * 32) for v in (w, h))
        return (cv2.resize(gray, (gw, gh), interpolation=cv2.INTER_AREA).astype(np.float32) / 255)[None, None], [gw, gh]

    def pairs_dense(self, query_gray, ref_gray, ref_affine, query_long_edge=QUERY_MODEL_PX, ref_long_edge=TILE_MODEL_PX, turns=0):
        rot = query_gray if turns == 0 else np.ascontiguousarray(np.rot90(query_gray, turns))
        qt, qw = self._prep(rot, query_long_edge)
        rt, rw = self._prep(ref_gray, ref_long_edge)
        k0, k1, conf = self.session.run(["keypoints0", "keypoints1", "confidence"], {"image0": qt, "image1": rt})
        keep = np.asarray(conf).reshape(-1) >= self.min_confidence
        if not np.any(keep):
            return np.empty((0, 2), np.float32), np.empty((0, 2), np.float32)
        q_xy = source_pixels(np.asarray(k0)[keep], query_gray.shape, qw, turns)
        r_px = source_pixels(np.asarray(k1)[keep], ref_gray.shape, rw, 0)
        ex, ny = ref_affine * (r_px[:, 0] + .5, r_px[:, 1] + .5)
        return q_xy.astype(np.float32), np.column_stack((ex, ny)).astype(np.float32)


@dataclass
class PnpAttempt:
    """Single-pass PnP result, including diagnostics for rejected near-misses."""

    pose: Pose | None
    count: int
    total: int = 0
    raw_inliers: int = 0
    median_px: float = float("inf")
    hull_fraction: float = 0.0
    grid_cells: int = 0
    centre_in: bool = False
    physical_ok: bool = False
    reason: str = "ok"
    observability_ok: bool = False
    support: tuple | None = None


def _solve_pnp_attempt(source, xy, surface: Surface, camera: dict, bounds,
                       minimum_inliers: int = MIN_INLIERS, *,
                       min_inlier_ratio: float = MIN_INLIER_RATIO,
                       max_median_px: float = MAX_MEDIAN_PX,
                       min_hull: float = MIN_HULL_COVERAGE,
                       min_cells: int = MIN_GRID_CELLS,
                       max_reproject_px: float = MAX_REPROJECT_PX,
                       allow_partial_geometry: bool = False,
                       enforce_geometry_gate: bool = True,
                       strict_partial_reference: bool = False,
                       min_pos_rank: int = 2,
                       max_obs_pos_sigma_m: float = MAX_OBS_POS_SIGMA_M,
                       compute_info: bool = False,
                       dsm_sigma_m: float = 0.0) -> PnpAttempt:
    z, good = surface.heights(xy)
    image = np.ascontiguousarray(source[good], dtype=np.float64)
    n = len(image)
    if n < minimum_inliers:
        return PnpAttempt(None, 0, n, reason="too_few_pairs")
    origin = np.array([*bounds[:2], 0.])
    xyz = np.column_stack((xy[good], z)) - origin
    k, dist = np.asarray(camera["K"]), np.asarray(camera["dist"])
    ok, rv, tv, ii = cv2.solvePnPRansac(xyz, image, k, dist, iterationsCount=2500,
                                        reprojectionError=max_reproject_px, confidence=.999,
                                        flags=cv2.SOLVEPNP_AP3P)
    if not ok or ii is None:
        return PnpAttempt(None, 0, n, reason="ransac_failed")
    raw = len(ii)
    if raw < minimum_inliers:
        return PnpAttempt(None, raw, n, raw_inliers=raw, reason="raw_inliers")
    if raw / n < min_inlier_ratio:
        return PnpAttempt(None, raw, n, raw_inliers=raw, reason="ratio")
    keep = ii.ravel()
    rv, tv = cv2.solvePnPRefineLM(xyz[keep], image[keep], k, dist, rv, tv)
    proj, _ = cv2.projectPoints(xyz, rv, tv, k, dist)
    residual = np.linalg.norm(proj.reshape((-1, 2)) - image, axis=1)
    keep = np.flatnonzero(residual <= max_reproject_px)
    count = len(keep)
    if count < minimum_inliers:
        return PnpAttempt(None, count, n, raw_inliers=raw, reason="inliers")
    ratio = count / n
    size = np.array([camera["width"], camera["height"]])
    hull = cv2.convexHull(np.float32(image[keep]))
    fraction = float(cv2.contourArea(hull) / np.prod(size))
    cells = np.clip(np.floor(image[keep] * (3 / size)), 0, 2)
    cells_n = int(len(np.unique(cells, axis=0)))
    centre_in = bool(cv2.pointPolygonTest(hull, k[:2, 2].tolist(), False) >= 0)
    geometry_ok = bool(fraction >= min_hull and cells_n >= min_cells and centre_in)
    strict_geometry_ok = bool(fraction >= MIN_HULL_COVERAGE and cells_n >= MIN_GRID_CELLS
                              and centre_in)
    median_px = float(np.median(residual[keep]))
    rcw = cv2.Rodrigues(rv)[0]
    r = rcw.T
    p = origin - r @ tv.ravel()
    depth = (xyz[keep] @ rcw[2]) + tv.ravel()[2]
    physical_ok = bool(
        np.isfinite(p).all() and r[2, 2] <= -.60 and not (depth <= 0).any()
        and 65 < p[2] - np.median(z[keep]) < 850
        and bounds[0] <= p[0] <= bounds[2] and bounds[1] <= p[1] <= bounds[3]
    )
    attempt = PnpAttempt(None, count, n, raw, median_px, fraction, cells_n, centre_in,
                         physical_ok, "ok")
    if ratio < min_inlier_ratio:
        attempt.reason = "ratio"
        return attempt
    if median_px > max_median_px:
        attempt.reason = "median"
        return attempt
    if not geometry_ok and enforce_geometry_gate:
        attempt.reason = "geometry"
        return attempt
    if not physical_ok:
        attempt.reason = "physical"
        return attempt
    info = sigma_px = pos_rank = sigma_range = None
    if compute_info or allow_partial_geometry:
        info, sigma_px, pos_rank, sigma_range = pnp_information_matrix(
            xyz[keep], image[keep], rv, tv, k, dist,
            max_obs_pos_sigma_m=max_obs_pos_sigma_m,
            dsm_sigma_m=dsm_sigma_m)
    obs_ok = bool(pos_rank is not None and pos_rank >= min_pos_rank)
    attempt.observability_ok = obs_ok
    partial_basis = strict_geometry_ok if strict_partial_reference else geometry_ok
    if not partial_basis and allow_partial_geometry:
        if not obs_ok:
            attempt.reason = "unobservable"
            return attempt
    pose = Pose(p, r, count, fraction, median_px,
                info_6x6=info, pixel_sigma=sigma_px, geometry_ok=geometry_ok,
                observability_rank=pos_rank, pos_sigma_range_m=sigma_range)
    attempt.pose = pose
    if not strict_geometry_ok:
        attempt.support = (xyz[keep] + origin, image[keep])
    return attempt


def solve_pose(source, xy, surface: Surface, camera: dict, bounds, minimum_inliers=MIN_INLIERS, *,
               min_inlier_ratio: float = MIN_INLIER_RATIO,
               max_median_px: float = MAX_MEDIAN_PX,
               min_hull: float = MIN_HULL_COVERAGE,
               max_reproject_px: float = MAX_REPROJECT_PX,
               min_cells: int = MIN_GRID_CELLS):
    attempt = _solve_pnp_attempt(
        source, xy, surface, camera, bounds, minimum_inliers,
        min_inlier_ratio=min_inlier_ratio, max_median_px=max_median_px,
        min_hull=min_hull, min_cells=min_cells, max_reproject_px=max_reproject_px,
        allow_partial_geometry=False, enforce_geometry_gate=True,
        compute_info=False)
    return attempt.pose, attempt.count


def solve_pose_relaxed(source, xy, surface: Surface, camera: dict, bounds,
                       minimum_inliers=MIN_INLIERS, *,
                       min_inlier_ratio: float = SOFT_MIN_INLIER_RATIO,
                       max_median_px: float = SOFT_MAX_MEDIAN_PX,
                       min_hull: float = SOFT_MIN_HULL,
                       min_cells: int = SOFT_MIN_GRID_CELLS,
                       max_reproject_px: float = MAX_REPROJECT_PX,
                       min_pos_rank: int = 2,
                       max_obs_pos_sigma_m: float = MAX_OBS_POS_SIGMA_M,
                       enforce_geometry_gate: bool = True,
                       dsm_sigma_m: float = 0.0):
    """Return a relaxed-gate Pose plus full PnpAttempt diagnostics.

    The strict ``geometry_ok`` flag is still computed with the Stage11
    thresholds, so a relaxed pose with sub-threshold hull remains marked as
    partial geometry and must pass the PnP observability rank check.
    """
    attempt = _solve_pnp_attempt(
        source, xy, surface, camera, bounds, minimum_inliers,
        min_inlier_ratio=min_inlier_ratio, max_median_px=max_median_px,
        min_hull=min_hull, min_cells=min_cells, max_reproject_px=max_reproject_px,
        allow_partial_geometry=True, enforce_geometry_gate=enforce_geometry_gate,
        strict_partial_reference=True, min_pos_rank=min_pos_rank,
        max_obs_pos_sigma_m=max_obs_pos_sigma_m, compute_info=True,
        dsm_sigma_m=dsm_sigma_m)
    if attempt.pose is not None:
        attempt.pose.geometry_ok = bool(
            attempt.hull_fraction >= MIN_HULL_COVERAGE
            and attempt.grid_cells >= MIN_GRID_CELLS and attempt.centre_in)
    return attempt.pose, attempt


def merge_correspondences(
    pairs_list: list[tuple[np.ndarray, np.ndarray]],
    *,
    px_bin: float = 2.0,
    map_tol_m: float = 5.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Pool 2D-3D (query_px, world_xy) matches across overlapping tiles.

    Matches landing in the same ``(query_px, world_xy)`` bin are averaged so
    tile overlap never double-counts a single physical correspondence inside
    RANSAC or ``pnp_information_matrix``. Distinct world hypotheses for the
    same query pixel (e.g. repeating forest texture) remain separated by
    ``map_tol_m`` so RANSAC resolves the conflict rather than dropping truth.
    """
    src_chunks: list[np.ndarray] = []
    dst_chunks: list[np.ndarray] = []
    for src, dst in pairs_list:
        s = np.asarray(src, dtype=np.float64).reshape(-1, 2)
        d = np.asarray(dst, dtype=np.float64).reshape(-1, 2)
        if len(s) == 0 or len(s) != len(d):
            continue
        valid = np.isfinite(s).all(axis=1) & np.isfinite(d).all(axis=1)
        if np.any(valid):
            src_chunks.append(s[valid])
            dst_chunks.append(d[valid])
    if not src_chunks:
        return np.empty((0, 2), dtype=np.float32), np.empty((0, 2), dtype=np.float32)

    all_src = np.vstack(src_chunks)
    all_dst = np.vstack(dst_chunks)
    px_scale = max(float(px_bin), 1e-3)
    map_scale = max(float(map_tol_m), 1e-3)
    keys = np.column_stack((
        np.rint(all_src[:, 0] / px_scale),
        np.rint(all_src[:, 1] / px_scale),
        np.rint(all_dst[:, 0] / map_scale),
        np.rint(all_dst[:, 1] / map_scale),
    )).astype(np.int64)
    _, inv, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    m = len(counts)
    merged_src = np.zeros((m, 2), dtype=np.float64)
    merged_dst = np.zeros((m, 2), dtype=np.float64)
    np.add.at(merged_src, inv, all_src)
    np.add.at(merged_dst, inv, all_dst)
    merged_src /= counts[:, None]
    merged_dst /= counts[:, None]
    return merged_src.astype(np.float32), merged_dst.astype(np.float32)


def solve_pose_joint(
    pairs_list: list[tuple[np.ndarray, np.ndarray]],
    surface: Surface,
    camera: dict,
    bounds,
    minimum_inliers: int = MIN_INLIERS,
    *,
    px_bin: float = 2.0,
    map_tol_m: float = 5.0,
    allow_partial_geometry: bool = True,
    enforce_geometry_gate: bool | None = None,
    min_pos_rank: int = 2,
    max_obs_pos_sigma_m: float = MAX_OBS_POS_SIGMA_M,
    min_inlier_ratio: float = MIN_INLIER_RATIO,
    max_median_px: float = MAX_MEDIAN_PX,
    min_hull: float = MIN_HULL_COVERAGE,
    min_cells: int = MIN_GRID_CELLS,
    max_reproject_px: float = MAX_REPROJECT_PX,
    dsm_sigma_m: float = 0.0,
) -> tuple[Pose | None, PnpAttempt]:
    """Merge correspondences across overlapping tiles and run one joint PnP solve."""
    src, dst = merge_correspondences(pairs_list, px_bin=px_bin, map_tol_m=map_tol_m)
    gate = (not allow_partial_geometry) if enforce_geometry_gate is None else bool(enforce_geometry_gate)
    attempt = _solve_pnp_attempt(
        src, dst, surface, camera, bounds, minimum_inliers,
        min_inlier_ratio=min_inlier_ratio, max_median_px=max_median_px,
        min_hull=min_hull, min_cells=min_cells, max_reproject_px=max_reproject_px,
        allow_partial_geometry=allow_partial_geometry,
        enforce_geometry_gate=gate,
        min_pos_rank=min_pos_rank, max_obs_pos_sigma_m=max_obs_pos_sigma_m,
        compute_info=True, dsm_sigma_m=dsm_sigma_m,
    )
    return attempt.pose, attempt


def tile_bounds(image_shape, affine, tile_meters, stride_meters):
    """World (xmin, ymin, xmax, ymax) box for each tile in extract_reference_tiles order."""
    h, w = image_shape[:2]
    side, stride = round(tile_meters / affine.a), round(stride_meters / affine.a)
    boxes = []
    for v in tile_starts(h, side, stride):
        for u in tile_starts(w, side, stride):
            x0, y0 = affine * (u, v)
            x1, y1 = affine * (min(w, u + side), min(h, v + side))
            boxes.append((min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)))
    return boxes


def select_prior_rotation(r_world_camera) -> int:
    """Nearest quarter-turn CCW aligning a nadir camera image with North-up ortho."""
    r = np.asarray(r_world_camera, dtype=float)
    scores = (
        r[0, 0] - r[1, 1],    # 0 deg
        r[0, 1] + r[1, 0],    # 90 deg CCW
        -r[0, 0] + r[1, 1],   # 180 deg
        -r[0, 1] - r[1, 0],   # 270 deg CCW
    )
    return int(max(range(4), key=lambda k: scores[k]))


def project_ground_footprint(position_m, r_world_camera, camera: dict, surface: Surface | None = None, *,
                             pad_m: float = 0.0, fallback_agl_m: float = 150.0):
    """Project image corners and midpoints onto the DSM (or flat plane) to bound search."""
    w, h = float(camera["width"]), float(camera["height"])
    pts = np.array([
        [0., 0.], [w * .5, 0.], [w - 1., 0.],
        [0., h * .5], [w * .5, h * .5], [w - 1., h * .5],
        [0., h - 1.], [w * .5, h - 1.], [w - 1., h - 1.],
    ], dtype=np.float64).reshape(-1, 1, 2)
    k = np.asarray(camera["K"], dtype=np.float64)
    dist = np.asarray(camera["dist"], dtype=np.float64)
    norm = cv2.undistortPoints(pts, k, dist).reshape(-1, 2)
    dirs = np.column_stack([norm, np.ones(len(norm))]) @ np.asarray(r_world_camera, dtype=np.float64).T
    centre = np.asarray(position_m, dtype=np.float64)
    valid = dirs[:, 2] < -1e-2
    if not np.any(valid):
        return None
    z0 = centre[2] - float(fallback_agl_m)
    if surface is not None and np.any(surface.valid):
        z0 = float(np.median(surface.z[surface.valid]))
    z = np.full(len(dirs), z0, dtype=np.float64)
    if surface is not None:
        v_surf = valid.copy()
        for _ in range(5):
            idx = np.flatnonzero(v_surf)
            if not len(idx):
                break
            scale = (z[idx] - centre[2]) / dirs[idx, 2]
            hit = centre + scale[:, None] * dirs[idx]
            hz, good = surface.heights(hit[:, :2])
            v_surf[idx[~good]] = False
            v_surf[idx[good]] = np.isfinite(hz) & (hz < centre[2])
            z[idx[good]] = hz
        if int(np.sum(v_surf)) >= 3:
            valid = v_surf
        else:
            z.fill(centre[2] - float(fallback_agl_m))
    scale = (z[valid] - centre[2]) / dirs[valid, 2]
    hits = centre + scale[:, None] * dirs[valid]
    if not len(hits) or not np.isfinite(hits).all():
        return None
    return (float(hits[:, 0].min() - pad_m), float(hits[:, 1].min() - pad_m),
            float(hits[:, 0].max() + pad_m), float(hits[:, 1].max() + pad_m))


def select_prior_tiles(boxes, footprint, *, max_tiles: int | None = None) -> list[int]:
    """Return tile indices overlapping footprint, sorted closest-first (fallback nearest)."""
    if not boxes or footprint is None:
        return list(range(len(boxes)))
    fx0, fy0, fx1, fy1 = footprint
    fcx, fcy = 0.5 * (fx0 + fx1), 0.5 * (fy0 + fy1)

    def dist2(b):
        cx, cy = 0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])
        return (cx - fcx) ** 2 + (cy - fcy) ** 2

    hits = [i for i, b in enumerate(boxes)
            if b[2] >= fx0 and b[0] <= fx1 and b[3] >= fy0 and b[1] <= fy1]
    if not hits:
        hits = [min(range(len(boxes)), key=lambda i: dist2(boxes[i]))]
    else:
        hits.sort(key=lambda i: dist2(boxes[i]))
    return hits if max_tiles is None else hits[:max_tiles]


def prior_search_plan(prior: PriorHint | None, boxes, camera: dict, surface: Surface | None = None, *,
                      k_sigma: float = 3.0, min_pad_m: float = 50.0,
                      max_heading_sigma_deg: float = 45.0, max_tiles: int | None = 4,
                      fallback_rotations=(0, 2, 1, 3)):
    """Plan (rotations, tile_indices, footprint) from a causal ESKF prior."""
    if prior is None:
        return tuple(fallback_rotations), None, None
    pad = max(min_pad_m, k_sigma * prior.sigma_m)
    footprint = project_ground_footprint(prior.position_m, prior.rotation_world_camera,
                                         camera, surface, pad_m=pad)
    indices = select_prior_tiles(boxes, footprint, max_tiles=max_tiles) if footprint is not None else None
    if prior.heading_sigma_deg <= max_heading_sigma_deg:
        rots = (select_prior_rotation(prior.rotation_world_camera),)
    else:
        best = select_prior_rotation(prior.rotation_world_camera)
        rots = (best,) + tuple(r for r in fallback_rotations if r != best)
    return rots, indices, footprint


def _skew(v):
    x, y, z = v
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]], dtype=np.float64)


def horizontal_covariance(info):
    """Marginal EN covariance, or None for an unconstrained horizontal direction."""
    f = np.asarray(info, dtype=float)
    if f.shape != (6, 6) or not np.isfinite(f).all():
        return None
    f = (f + f.T) * .5
    try:
        b = f[:2, 2:]
        en = f[:2, :2] - b @ np.linalg.pinv(f[2:, 2:], hermitian=True) @ b.T
        vals, vecs = np.linalg.eigh((en + en.T) * .5)
    except np.linalg.LinAlgError:
        return None
    if vals[0] <= 1e-10 or not np.isfinite(vals).all():
        return None
    return (vecs / vals) @ vecs.T


def pnp_information_matrix(xyz, image_xy, rv, tv, k, dist, *,
                           pixel_sigma: float | None = None,
                           max_obs_pos_sigma_m: float = MAX_OBS_POS_SIGMA_M,
                           dsm_sigma_m: float = 0.0):
    """Exact 6x6 PnP Jacobian information matrix in [delta_p_cw, delta_theta_c].

    Uses OpenCV's analytical projection Jacobian d[u,v]/dX_c at (rvec=0, tvec=0)
    chained with dX_c/d[delta_p_cw, delta_theta_c] = [-R_cw, skew(X_c)].
    When ``dsm_sigma_m > 0``, propagates first-order vertical DSM uncertainty
    into per-point pixel covariance via Sherman-Morrison inversion:
        Sigma_px_i = sigma_px^2 I_2 + dsm_sigma_m^2 j_z j_z^T,
        j_z = J_Xc @ R_cw @ [0, 0, 1]^T.
    Marginal position rank is computed via the Schur complement so single-sided
    shoreline geometry is kept cleanly with high variance on weak axes.
    """
    xyz = np.asarray(xyz, dtype=np.float64)
    image_xy = np.asarray(image_xy, dtype=np.float64)
    k = np.asarray(k, dtype=np.float64)
    dist = np.asarray(dist, dtype=np.float64)
    rcw = cv2.Rodrigues(rv)[0]
    tvec = tv.ravel()
    xc = xyz @ rcw.T + tvec
    proj, jac = cv2.projectPoints(xc, np.zeros(3), np.zeros(3), k, dist)
    err = np.linalg.norm(proj.reshape(-1, 2) - image_xy, axis=1)
    med = float(np.median(err)) if len(err) else 0.0
    sigma_px = max(1.4826 * med, 1.5) if pixel_sigma is None else max(float(pixel_sigma), 0.5)
    huber_k = 2.0 * sigma_px
    weights = np.where(err <= huber_k, 1.0, huber_k / np.maximum(err, 1e-9))

    px_var = sigma_px ** 2
    inv_var = 1.0 / px_var
    z_var = max(float(dsm_sigma_m), 0.0) ** 2
    rz_col = rcw[:, 2]
    # Batched pose Jacobians. Project the rank-one DSM term without N small inverses.
    j_xc = jac[:, 3:6].reshape(-1, 2, 3)
    x, y, z = xc.T
    skew = np.zeros((len(xc), 3, 3))
    skew[:, 0, 1], skew[:, 0, 2] = -z, y
    skew[:, 1, 0], skew[:, 1, 2] = z, -x
    skew[:, 2, 0], skew[:, 2, 1] = -y, x
    J = np.concatenate((j_xc @ (-rcw), j_xc @ skew), axis=2)
    weighted = J * (weights * inv_var)[:, None, None]
    if z_var > 0:
        jz = j_xc @ rz_col
        factor = z_var / (px_var + z_var * np.sum(jz**2, axis=1))
        proj_z = np.einsum("ni,nij->nj", jz, weighted)
        weighted -= (factor[:, None] * jz)[:, :, None] * proj_z[:, None, :]
    info = J.reshape(-1, 6).T @ weighted.reshape(-1, 6)
    info = 0.5 * (info + info.T)
    vals, vecs = np.linalg.eigh(info)
    vals = np.maximum(vals, 0.0)
    info = (vecs * vals) @ vecs.T
    info = 0.5 * (info + info.T)

    l_pp, l_pt, l_tt = info[:3, :3], info[:3, 3:], info[3:, 3:]
    reg = max(1e-6, 1e-12 * float(np.trace(l_tt)))
    schur = l_pp - l_pt @ np.linalg.solve(l_tt + reg * np.eye(3), l_pt.T)
    schur = 0.5 * (schur + schur.T)
    pos_eigs = np.linalg.eigvalsh(schur)
    min_info = 1.0 / (max_obs_pos_sigma_m ** 2)
    pos_rank = int(np.sum(pos_eigs >= min_info))
    min_sigma = float(1.0 / math.sqrt(pos_eigs[-1])) if pos_eigs[-1] > 1e-12 else float("inf")
    max_sigma = float(1.0 / math.sqrt(pos_eigs[0])) if pos_eigs[0] > 1e-12 else float("inf")
    return info, float(sigma_px), pos_rank, (min_sigma, max_sigma)


def solve_pose_info(source, xy, surface: Surface, camera: dict, bounds,
                    minimum_inliers: int = MIN_INLIERS, *,
                    allow_partial_geometry: bool = True,
                    min_pos_rank: int = 2,
                    max_obs_pos_sigma_m: float = MAX_OBS_POS_SIGMA_M,
                    min_inlier_ratio: float = MIN_INLIER_RATIO,
                    max_median_px: float = MAX_MEDIAN_PX,
                    min_hull: float = MIN_HULL_COVERAGE,
                    max_reproject_px: float = MAX_REPROJECT_PX,
                    min_cells: int = MIN_GRID_CELLS,
                    dsm_sigma_m: float = 0.0):
    """PnP solver returning Pose with exact 6x6 Jacobian information matrix.

    Preserves full-geometry poses identically to solve_pose, and when
    allow_partial_geometry=True also retains well-conditioned partial-coverage
    frames (e.g., single-sided shoreline) so the ESKF can fuse only the
    observable subspace without hard-rejecting the whole frame.
    """
    attempt = _solve_pnp_attempt(
        source, xy, surface, camera, bounds, minimum_inliers,
        min_inlier_ratio=min_inlier_ratio, max_median_px=max_median_px,
        min_hull=min_hull, min_cells=min_cells, max_reproject_px=max_reproject_px,
        allow_partial_geometry=allow_partial_geometry,
        enforce_geometry_gate=not allow_partial_geometry,
        min_pos_rank=min_pos_rank, max_obs_pos_sigma_m=max_obs_pos_sigma_m,
        compute_info=True, dsm_sigma_m=dsm_sigma_m)
    return attempt.pose, attempt.count
