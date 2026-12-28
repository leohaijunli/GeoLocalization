"""Freeze map and LK inputs during an unchanged D1-C replay. No INS for selection."""
import json
from unittest.mock import patch
import numpy as np
from experiments import rc9a2 as track,rc9a3 as replay
from experiments.ltc_long_download import ROOT,CASES
from trailfix.core import matcher

CASE=CASES['forest'].name
OUT=ROOT/'runs/rc9d3'
FILE=f'{CASE}_30hz_fixed_d1c.json'
BASE=ROOT/'runs/rc9_long'/FILE


def capture():
    OUT.mkdir(exist_ok=True)
    records, pairs, candidates = [],{},[]
    original=matcher._solve_pnp_attempt
    visual=replay.Capture.visual_row
    follow=replay.follow
    index=0

    def observe(source,xy,surface,camera,bounds,*args,**kwargs):
        result=original(source,xy,surface,camera,bounds,*args,**kwargs)
        candidates.append((result,np.column_stack((source,xy)),args,kwargs))
        return result

    def record(item,kind,pred=None):
        attempt,points,args,kw=item
        key=f'{kind}_{index}'
        pairs[key]=points
        records.append(dict(key=key,index=index,kind=kind,args=args,kw=kw,
            before=attempt.reason,xyz=None if attempt.pose is None else attempt.pose.easting_northing_height,
            prediction=pred))

    def keyframe(self,*args,**kwargs):
        candidates.clear()
        row=visual(self,*args,**kwargs)
        pose=row.get('camera_pose')
        if pose is not None:
            for item in candidates:
                if item[0].pose is not None and np.linalg.norm(
                        item[0].pose.easting_northing_height-np.array(pose['enu_m']))<1e-5:
                    record(item,'map')
                    break
        return row

    def step(old,gray,tracks,before,now,*args,**kwargs):
        nonlocal index
        index+=1
        candidates.clear()
        result=follow(old,gray,tracks,before,now,*args,**kwargs)
        if candidates:
            assert len(candidates)==1
            record(candidates[0],'lk',now)
        return result

    with patch.object(track,'_solve_pnp_attempt',observe),patch.object(matcher,'_solve_pnp_attempt',observe),\
         patch.object(replay.Capture,'visual_row',keyframe),patch.object(replay,'follow',step):
        replay.run(30,'fixed',65,'d1c',long_case=CASE,output_dir=OUT)
    old=json.loads(BASE.read_bytes())['rows']
    new=json.loads((OUT/FILE).read_bytes())['rows']
    assert len(new)==len(old)==1951 and index==1950
    np.testing.assert_allclose([r['body'] for r in new],[r['body'] for r in old],rtol=0,atol=1e-6)
    def convert(v):
        return np.asarray(v).tolist()
    np.savez(OUT/'correspondences.npz',**pairs)
    (OUT/'observations.json').write_text(json.dumps(records,default=convert,allow_nan=False))
    print('Frozen',len(records),'including maps',sum(r['kind']=='map' for r in records))


if __name__=='__main__':
    capture()
