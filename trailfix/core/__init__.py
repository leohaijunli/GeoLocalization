"""Core localization contracts shared by desktop TrailFix and LTC replay."""

from .types import Features, GuideOutput, HealthCode, Pose, PriorHint, Surface, VoMeasurement

__all__ = ["Features", "GuideOutput", "HealthCode", "Pose", "PriorHint", "Surface", "VoMeasurement"]


def __getattr__(name: str):
    if name == "MapStore":
        from .map_store import MapStore
        return MapStore
    if name == "KltVoBridge":
        from .vo_bridge import KltVoBridge
        return KltVoBridge
    if name in {"PreGateResult", "assess_matchability"}:
        from . import pregate
        return getattr(pregate, name)
    if name in {"MatcherBackend", "RaCoAlikedLightGlueMatcher", "Se2LoFtrMatcher",
                "SiftMatcherBackend", "extract_reference_tiles", "pnp_information_matrix",
                "prior_search_plan", "project_ground_footprint", "select_prior_rotation",
                "select_prior_tiles", "solve_pose", "solve_pose_info", "source_pixels",
                "tile_bounds", "tile_starts"}:
        from . import matcher
        return getattr(matcher, name)
    if name in {"H_VEL", "Filter", "Fix", "Hypothesis", "IMU", "RobustFilter",
                "information_marginal_logdet", "initial_velocity", "navigation_health",
                "observation_cov", "preintegrate", "quality_scale", "to_guide_output",
                "DelayedStateBuffer", "HeadingBiasEstimator",
                "transform_camera_info_to_body"}:
        from . import filter as _f
        return getattr(_f, name)
    raise AttributeError(name)
