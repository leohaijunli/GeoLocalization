"""Low-cost image scene gates shared by DSM-VO and visual-branch routing.

The LTC water sequence is dominated by low-texture water (local grey std below
six levels). A downscaled box-standard-deviation map separates it from forest,
suburb and urban frames with a wide margin at ~3 ms per frame, before paying
for KLT + DSM raycasting or dispatching a landmark matcher.
"""

from __future__ import annotations

import numpy as np


def low_texture_fraction(
    gray: np.ndarray,
    *,
    scale: float = 0.25,
    window: int = 5,
    std_threshold: float = 6.0,
) -> float:
    """Return fraction of downscaled pixels whose local grey std is below threshold."""
    import cv2

    img = np.asarray(gray)
    if img.ndim != 2 or img.size == 0:
        return 0.0
    small = cv2.resize(img, None, fx=float(scale), fy=float(scale), interpolation=cv2.INTER_AREA)
    small = small.astype(np.float32)
    k = max(1, int(window))
    mean = cv2.blur(small, (k, k))
    mean_sq = cv2.blur(small * small, (k, k))
    std = np.sqrt(np.maximum(mean_sq - mean * mean, 0.0))
    return float((std < float(std_threshold)).mean())


def is_water_like(gray: np.ndarray, *, min_fraction: float = 0.35, **kwargs) -> bool:
    return low_texture_fraction(gray, **kwargs) >= float(min_fraction)


def choose_visual_branch(
    gray: np.ndarray,
    *,
    min_water_fraction: float = 0.35,
    **kwargs,
) -> str:
    """Route low-texture water frames to the landmark matcher, else default matcher."""
    return "water_landmark" if is_water_like(gray, min_fraction=min_water_fraction, **kwargs) else "default"
