"""RC5 camera recall before fusion, including queries with no pose in the denominator."""
import json
from pathlib import Path
import numpy as np
from pyproj import Transformer
from scipy.spatial.transform import Rotation
from lab.ltc.io_utils import fingerprint
from lab.ltc.ltc_forest_cases import MAP_CRS
from lab.ltc.ltc_visual_recall import reference_at_keyframes, height_transform, score_rows


def recall(run, cache=None, frames=None, grid=None):
    result = dict(visual_poses=None, visual_xy5_deg5_hits=None, visual_xy5_deg5_recall=None,
                  visual_xyz5_deg5_hits=None, visual_xyz5_deg5_recall=None)
    if run is None:
        return result
    case = run['case']
    assets = cache/'long_assets' if '_' in case else Path('lab/ltc/stage11_assets')
    ins = assets/f'ins-slice-{case}.csv'
    if case == 'forest-repeat' and not ins.exists():
        ins = assets/'ins-slice.csv'
    ext = cache/case/'extrinsics.json'
    if fingerprint(ins) != run['reference_hash'] or fingerprint(ext) != run['inputs']['extrinsics.json']:
        raise ValueError(f'Changed calibration or reference for {case}')
    rows = [j['visual'] for j in run['jobs'][:len(frames)]]
    if [v['frame'] for v in rows] != [f['frame'] for f in frames]:
        raise ValueError(f'Unexpected query sequence for {case}')
    stamps = np.array([v['timestamp_us'] for v in rows], dtype=np.int64)
    transform = (height_transform(grid) if grid else
                 Transformer.from_crs('EPSG:4258', MAP_CRS, always_xy=True))
    xyz, msl, rotations, _ = reference_at_keyframes(
        ins.read_text('ascii'), stamps, np.array(json.loads(ext.read_bytes())['T_bc']), transform)
    hits = count = 0
    for v, point, rot in zip(rows, xyz, rotations, strict=True):
        pose = v.get('camera_pose')
        if pose is None:
            continue
        count += 1
        xy = np.linalg.norm(point[:2] - pose['enu_m'][:2])
        angle = np.degrees(Rotation.from_matrix(rot.T @ pose['r_world_camera']).magnitude())
        hits += int(xy <= 5 and angle <= 5)
    result.update(visual_poses=count, visual_xy5_deg5_hits=hits, visual_xy5_deg5_recall=hits/len(rows))
    # Without GCG2016, the projected Z is not in the DSM height datum.
    if grid:
        score = score_rows(rows, xyz, msl, rotations)
        result.update(visual_xyz5_deg5_hits=score['hits_5m_5deg'], visual_xyz5_deg5_recall=score['r5_5'])
    return result
