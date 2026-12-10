"""Coordinate estimates for explicitly identified, visible hiker ground points."""

from dataclasses import dataclass
from datetime import datetime, timezone
import math

import cv2
import numpy as np

from .geo import InputError, Reference, Terrain
from .matching import Match, match_frame, project


RELIEF_LIMIT_M = 25.0  # A prototype scope gate, not a horizontal-error bound.


@dataclass
class Run:
    reference: Reference
    terrain: Terrain | None
    frame_shape: tuple[int, int]
    match: Match
    demo: bool
    relief_m: float | None


def evaluate(frame: np.ndarray, ref: Reference, terrain: Terrain | None, demo: bool = False) -> Run:
    match = match_frame(frame, ref.rgb, ref.valid)
    h, w = frame.shape[:2]
    relief = None
    if match.alignment is not None and terrain is not None:
        x, y = np.meshgrid(np.linspace(0, w - 1, 11), np.linspace(0, h - 1, 11))
        map_xy = project(match.alignment.homography, np.column_stack((x.ravel(), y.ravel())))
        heights = terrain.sample_in_reference(ref, map_xy)
        valid = heights[np.isfinite(heights)]
        if len(valid) >= .70 * len(heights):
            lo, hi = np.percentile(valid, (5, 95))
            relief = float(hi - lo)
            if relief > RELIEF_LIMIT_M:
                match = Match("unsupported_terrain", "底图匹配成功，但预计有明显地形起伏；二维模型不适用，不输出坐标。",
                              match.alignment)
    return Run(ref, terrain, (h, w), match, demo, relief)


def quality(run: Run) -> dict | None:
    fit = run.match.alignment
    if fit is None:
        return None
    return {
        "inliers": fit.count,
        "match_inlier_ratio": round(fit.inlier_ratio, 3),
        "frame_hull_coverage": round(fit.hull_coverage, 3),
        "ortho_fit_rmse_px": round(fit.rmse_px, 2),
        "dem_relief_p95_minus_p05_m": None if run.relief_m is None else round(run.relief_m, 1),
    }


def coordinate(run: Run, xy, kind, visually_checked: bool, *, map_support=None) -> dict:
    fit = run.match.alignment
    if run.match.status != "candidate" or fit is None:
        raise InputError("当前没有通过检查的匹配候选，不能生成坐标。")
    if visually_checked is not True or kind not in ("self", "takeoff"):
        raise InputError("请先核对地标、确认适用地形，再标记此前拍到且仍是你当前位置的地面点。")
    if not isinstance(xy, (list, tuple)) or len(xy) != 2 or any(type(x) not in (float, int) for x in xy):
        raise InputError("请在航拍照片上标记一个有效位置。")
    h, w = run.frame_shape
    x, y = xy
    if not (0 <= x <= w - 1 and 0 <= y <= h - 1):
        raise InputError("标记不在航拍照片范围内。")
    if cv2.pointPolygonTest(fit.frame_hull, (float(x), float(y)), False) < 0:
        raise InputError("标记点在绿色匹配支撑区之外，不能外推。请选覆盖你所在位置的更清晰照片。")
    px, py = project(fit.homography, np.array([[x, y]]))[0]
    ref = run.reference
    mh, mw = ref.valid.shape
    if not (0 <= px <= mw - 1 and 0 <= py <= mh - 1 and ref.valid[round(py), round(px)]):
        raise InputError("标记点在正射底图有效范围之外，不输出坐标。")
    if map_support is not None and not any(
        cv2.pointPolygonTest(region, (float(px), float(py)), False) >= 0 for region in map_support
    ):
        raise InputError("标记点不在相邻帧共同支持的区域内，不能从这帧输出坐标。")
    lon, lat = ref.wgs84(px, py)
    height, datum = None, None
    if run.terrain is not None:
        sample = float(run.terrain.sample_in_reference(ref, np.array([[px, py]]))[0])
        if math.isfinite(sample):
            height, datum = round(sample, 1), run.terrain.datum

    return {
        "demo": run.demo,
        "point_type": kind,
        "latitude": round(lat, 6),
        "longitude": round(lon, 6),
        "horizontal_datum": "WGS84 / EPSG:4326",
        "horizontal_accuracy_m": None,
        "ground_elevation_m": height,
        "vertical_datum": datum,
        "elevation_source": run.terrain.label if height is not None else None,
        "ortho_source": ref.label,
        "method": "2d_near_nadir_visual_registration",
        "verified_in_field": False,
        "calculated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "map_xy": [round(px, 2), round(py, 2)],
        "quality": quality(run),
    }
