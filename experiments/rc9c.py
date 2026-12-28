"""RC9-C. Tempered position-only likelihood for map points tracked by LK."""
import numpy as np
from trailfix.core.filter import POSITION_STD, skew


def correct_position(state, residual, ext, hz, *, weight=1.):
    """Camera centre innovation in map axes. Never renew the absolute map clock."""
    h = np.zeros((3, 15))
    h[:, :3] = np.eye(3)
    h[:, 6:9] = -state.r @ skew(ext[:3, 3])
    hp = h @ state.cov
    noise = np.diag(POSITION_STD**2)
    nis = float(residual @ np.linalg.solve(hp @ h.T + noise, residual))
    # Gate before tempering. Do not hide outliers behind inflated noise.
    if not np.isfinite(nis) or nis > 11.345:
        return dict(reason='innovation', nis=nis if np.isfinite(nis) else None)
    # Tracks survive up to 3 s. Limit their aggregate nominal information
    # to one position fix per lifetime, even with overlapping anchors.
    if not 0 < weight <= 1:
        raise ValueError('Expected information weight in (0, 1]')
    noise *= (3 * hz) / weight
    gain = np.linalg.solve(hp @ h.T + noise, hp).T
    dx = gain @ residual
    state._apply(dx, gain, noise, state.t, h_mat=h, update_visual_time=False)
    return dict(reason='accepted', nis=nis, dp_m=float(np.linalg.norm(dx[:3])))


if __name__ == '__main__':
    from experiments.rc9a3 import run
    run(30, 'fixed', 31, 'cposition')
