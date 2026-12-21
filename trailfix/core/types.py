"""Shared data contracts: Surface, Features, Pose, HealthCode, GuideOutput."""

from __future__ import annotations
from dataclasses import dataclass
from enum import StrEnum
import math
from typing import Any
import numpy as np


class HealthCode(StrEnum):
    OK = "ok"
    DEGRADED = "degraded"
    INITIALIZING = "initializing"
    UNRELIABLE = "unreliable"
    UNAVAILABLE = "unavailable"
    AMBIGUOUS = "ambiguous"
    NO_MATCH = "no_match"


@dataclass
class Features:
    xy: np.ndarray
    normalized: np.ndarray
    desc: np.ndarray


@dataclass
class Pose:
    easting_northing_height: np.ndarray
    r_world_camera: np.ndarray
    inliers: int
    hull_fraction: float
    median_px: float

    def key(self):
        return self.inliers, self.hull_fraction, -self.median_px


@dataclass
class Surface:
    z: np.ndarray
    valid: np.ndarray
    transform: object

    def heights(self, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        u, v = (~self.transform) * (xy[:, 0], xy[:, 1])
        u, v = u - .5, v - .5
        i, j = np.floor(u).astype(int), np.floor(v).astype(int)
        h, w = self.z.shape
        good = (i >= 0) & (i < w - 1) & (j >= 0) & (j < h - 1)
        safe = np.flatnonzero(good)
        good[safe] = (self.valid[j[safe], i[safe]] & self.valid[j[safe], i[safe] + 1]
                      & self.valid[j[safe] + 1, i[safe]] & self.valid[j[safe] + 1, i[safe] + 1])
        k = np.flatnonzero(good)
        ix, iy = i[k], j[k]
        dx, dy = u[k] - ix, v[k] - iy
        a = (1 - dx) * self.z[iy, ix] + dx * self.z[iy, ix + 1]
        b = (1 - dx) * self.z[iy + 1, ix] + dx * self.z[iy + 1, ix + 1]
        return (1 - dy) * a + dy * b, good


@dataclass(frozen=True)
class GuideOutput:
    """Unified output contract (pose, 3x3/6x6 cov, health code, timestamp)."""

    frame_id: int | str
    timestamp_us: int
    health: HealthCode
    position_m: np.ndarray | None = None
    rotation_world_body: np.ndarray | None = None
    cov_3x3: np.ndarray | None = None
    cov_6x6: np.ndarray | None = None
    visual_age_s: float | None = None
    inliers: int | None = None
    hull_fraction: float | None = None
    median_reproj_px: float | None = None
    latency_ms: float | None = None
    source: str = "visual"

    def __post_init__(self) -> None:
        if type(self.timestamp_us) is not int or self.timestamp_us < 0:
            raise ValueError("timestamp_us must be a non-negative int")
        for attr, shape in (("position_m", (3,)), ("rotation_world_body", (3, 3)),
                            ("cov_6x6", (6, 6)), ("cov_3x3", (3, 3))):
            val = getattr(self, attr)
            if val is not None:
                arr = np.asarray(val, dtype=float)
                if arr.shape != shape or not np.isfinite(arr).all():
                    raise ValueError(f"{attr} must be finite with shape {shape}")
                object.__setattr__(self, attr, arr)
        if self.cov_6x6 is not None and self.cov_3x3 is None:
            object.__setattr__(self, "cov_3x3", self.cov_6x6[:3, :3].copy())
        if self.latency_ms is not None and (not math.isfinite(self.latency_ms) or self.latency_ms < 0):
            raise ValueError("latency_ms must be non-negative and finite")

    @property
    def horizontal_sigma_m(self) -> float | None:
        if self.cov_3x3 is None:
            return None
        tr = float(np.trace(self.cov_3x3[:2, :2]))
        return math.sqrt(tr) if math.isfinite(tr) and tr >= 0 else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "trailfix-guide-output-v1", "frame_id": self.frame_id,
            "timestamp_us": self.timestamp_us, "health": str(self.health),
            "position_m": None if self.position_m is None else self.position_m.tolist(),
            "rotation_world_body": None if self.rotation_world_body is None else self.rotation_world_body.tolist(),
            "cov_3x3": None if self.cov_3x3 is None else self.cov_3x3.tolist(),
            "cov_6x6": None if self.cov_6x6 is None else self.cov_6x6.tolist(),
            "horizontal_sigma_m": self.horizontal_sigma_m, "visual_age_s": self.visual_age_s,
            "inliers": self.inliers, "hull_fraction": self.hull_fraction,
            "median_reproj_px": self.median_reproj_px, "latency_ms": self.latency_ms,
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "GuideOutput":
        return cls(
            frame_id=d["frame_id"], timestamp_us=int(d["timestamp_us"]),
            health=HealthCode(d["health"]), position_m=d.get("position_m"),
            rotation_world_body=d.get("rotation_world_body"),
            cov_3x3=d.get("cov_3x3"), cov_6x6=d.get("cov_6x6"),
            visual_age_s=d.get("visual_age_s"), inliers=d.get("inliers"),
            hull_fraction=d.get("hull_fraction"), median_reproj_px=d.get("median_reproj_px"),
            latency_ms=d.get("latency_ms"), source=d.get("source", "visual"),
        )
