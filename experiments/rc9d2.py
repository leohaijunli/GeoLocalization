"""D2: recover only failed strict PnP frames with attitude-conditioned translation."""
import numpy as np
from trailfix.core.filter import POSITION_STD, skew

MODES = {'d2a':('geometry',), 'd2b':('median',),
         'd2c':('geometry','median'), 'd2d':('geometry','median')}


def recover_update(state, shift, ext, hz, depth, basis, mode, reason):
    if reason not in MODES[mode]:
        raise ValueError('Unexpected rejection class')
    axes = basis if mode=='d2d' else np.eye(3)
    rank = len(axes)
    if rank not in (2,3) or not np.allclose(axes@axes.T,np.eye(rank)):
        raise ValueError('Invalid projection')
    h = np.zeros((rank,15))
    h[:,:3] = axes
    h[:,6:9] = -axes@state.r@skew(ext[:3,3])
    hp = h@state.cov
    # Shared IMU attitude uncertainty, using the same conservative floor as A4.
    angle_var = max(np.linalg.eigvalsh(state.cov[6:9,6:9])[-1],np.deg2rad(.5)**2)
    noise = axes@np.diag(POSITION_STD**2 + depth**2*angle_var)@axes.T
    res = axes@shift
    nis = float(res@np.linalg.solve(hp@h.T+noise,res))
    result = dict(recovered_from=reason, dimensions=rank, depth_m=float(depth),
                  nis=nis if np.isfinite(nis) else None)
    # Same 99% gate probability for 2- and 3-dimensional innovations.
    if not np.isfinite(nis) or nis > {2:9.210,3:11.345}[rank]:
        return dict(result,reason='innovation')
    noise *= 3*hz
    gain = np.linalg.solve(hp@h.T+noise,hp).T
    dx = gain@res
    state._apply(dx,gain,noise,state.t,h_mat=h,update_visual_time=False)
    return dict(result,reason='accepted',dp_m=float(np.linalg.norm(dx[:3])))


if __name__=='__main__':
    import argparse
    from experiments.rc9a3 import run
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--groups',nargs='+',choices=MODES,default=list(MODES))
    for group in parser.parse_args().groups:
        print('LTC trial', group, flush=True)
        run(30,'fixed',31,group)
