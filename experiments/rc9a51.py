"""RC9-A5.1. Monitor LK at frame rate, dispatch at the same map opportunities as A4."""
import numpy as np
from trailfix.core.matcher import MIN_INLIERS, MAX_MEDIAN_PX


def quality(age, hz, baseline_px, initial_count, pose, tracks, limit=MAX_MEDIAN_PX):
    # Scale published 30 fps grace and decay periods in seconds. Sparse features
    # retain the LTC hard solve floor. Map dispatch never relaxes pose acceptance.
    frames = age * 30. / hz
    fraction = min(1., max(0., (frames-15.)/100.))
    absolute = limit + 2.*max(0.,1.-frames/15.)
    relative = (2.-.65*fraction)*baseline_px if frames>=15 else None
    n = len(tracks)
    spread = float(np.std(tracks[:,:2],axis=0).min()) if n else 0.
    median = float(pose['median_px']) if pose else None
    if pose is None:
        reason='lost'
    elif n<MIN_INLIERS:
        reason='few'
    elif n<.4*initial_count:
        reason='drop'
    elif spread<30:
        reason='collapse'
    elif median>absolute:
        reason='absolute'
    elif relative is not None and median>relative:
        reason='relative'
    elif age>=3*hz:
        reason='age'
    else:
        reason=None
    return dict(reason=reason,age=age,n=n,start_n=initial_count,spread=spread,
                median_px=median,base_px=baseline_px,absolute=absolute,relative=relative)
