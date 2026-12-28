"""Read frozen predictions only after the visual stage, then evaluate against AHRS3."""
import json
import numpy as np
from batvik.scale import FLIGHT, OUT, ROOT, SIZES, checked, save
from batvik.dataset import reference_xy
from experiments.rc6 import score


def report():
    control=json.loads((ROOT/'early_visual.json').read_bytes())
    result=[]
    for size in SIZES:
        source=OUT/f'{size}.json'
        if not source.exists():
            continue
        pred=json.loads(source.read_bytes())
        checked(pred,control)
        assert pred['tile_m']==size and pred['max_stride_m']==size//2
        rows=pred['rows']
        metrics=score(FLIGHT,pred)
        truth=reference_xy(FLIGHT,[r['timestamp_us'] for r in rows])
        errors=[None if r['camera_pose'] is None else float(np.linalg.norm(
            np.asarray(r['camera_pose']['enu_m'])[:2]-xy)) for r,xy in zip(rows,truth,strict=True)]
        result.append(dict(tile_m=size,tiles=pred['tiles'],pairs=sum(r['pairs'] for r in rows),
                           max_matches=[r['max_matches'] for r in rows],
                           max_pnp_inliers=[r['inliers'] for r in rows],
                           errors_m=errors,max_m=max((e for e in errors if e is not None),default=None),
                           **metrics))
        print(result[-1])
    if len(result)==len(SIZES):
        save(OUT/'scores.json',dict(frames=[r['frame'] for r in control['rows']],results=result))


if __name__=='__main__':
    report()
