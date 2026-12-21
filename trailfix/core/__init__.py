"""Core localization contracts shared by desktop TrailFix and LTC replay."""

from .types import Features, GuideOutput, HealthCode, Pose, Surface

__all__ = ["Features", "GuideOutput", "HealthCode", "Pose", "Surface"]


def __getattr__(name: str):
    if name == "MapStore":
        from .map_store import MapStore
        return MapStore
    if name in {"MatcherBackend", "RaCoAlikedLightGlueMatcher", "Se2LoFtrMatcher",
                "SiftMatcherBackend", "extract_reference_tiles", "solve_pose",
                "source_pixels", "tile_starts"}:
        from . import matcher
        return getattr(matcher, name)
    if name in {"Filter", "Fix", "Hypothesis", "IMU", "RobustFilter",
                "initial_velocity", "navigation_health", "observation_cov",
                "preintegrate", "quality_scale", "to_guide_output"}:
        from . import filter as _f
        return getattr(_f, name)
    raise AttributeError(name)
