"""Fast GeoAnchor-style visual matchability pre-gate (< 2 ms per frame).

Rejects featureless water, fog, or uniform forest-canopy frames before paying
for expensive descriptor extraction or global map-tile fallback search.
"""

from __future__ import annotations
from dataclasses import dataclass
import cv2
import numpy as np


@dataclass(frozen=True)
class PreGateResult:
    matchable: bool
    score: float
    reason: str
    active_cell_fraction: float
    edge_density: float
    laplacian_var: float


def assess_matchability(gray: np.ndarray, *, grid: int = 4, cell_std_min: float = 14.0,
                        min_active_fraction: float = 0.35, min_edge_density: float = 0.025,
                        min_laplacian_var: float = 40.0) -> PreGateResult:
    """Estimate whether a grayscale aerial frame carries enough structure for map matching."""
    if gray is None or gray.ndim != 2 or gray.size == 0:
        return PreGateResult(False, 0.0, "empty_frame", 0.0, 0.0, 0.0)
    h, w = gray.shape
    scale = 320.0 / max(h, w)
    small = cv2.resize(gray, (max(32, round(w * scale)), max(32, round(h * scale))),
                       interpolation=cv2.INTER_AREA) if scale < 1.0 else gray
    sh, sw = small.shape
    lap_var = float(cv2.Laplacian(small, cv2.CV_32F).var())
    edges = cv2.Canny(small, 60, 150)
    edge_density = float(np.count_nonzero(edges)) / float(edges.size)
    active = total = 0
    for gy in range(grid):
        y0, y1 = (gy * sh) // grid, ((gy + 1) * sh) // grid
        for gx in range(grid):
            x0, x1 = (gx * sw) // grid, ((gx + 1) * sw) // grid
            cell = small[y0:y1, x0:x1]
            if cell.size == 0:
                continue
            total += 1
            if float(cell.std()) >= cell_std_min:
                active += 1
    active_frac = active / max(total, 1)
    # Composite normalized score in [0, 1] for telemetry / ranking.
    score = float(min(1.0, (active_frac + min(edge_density / 0.10, 1.0)
                            + min(lap_var / 250.0, 1.0)) / 3.0))
    if lap_var < min_laplacian_var:
        return PreGateResult(False, score, "low_laplacian", active_frac, edge_density, lap_var)
    if active_frac < min_active_fraction:
        return PreGateResult(False, score, "low_active_cells", active_frac, edge_density, lap_var)
    if edge_density < min_edge_density:
        return PreGateResult(False, score, "low_edge_density", active_frac, edge_density, lap_var)
    return PreGateResult(True, score, "ok", active_frac, edge_density, lap_var)
