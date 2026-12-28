"""Replay D1-C on the 65-second LTC clips without cropping or interpolating frames."""
import argparse
from experiments.ltc_long_download import HOME,CASES,timeline,load,FLIGHT,FOREST_LONG,WATER_LONG
from experiments.rc9a3 import run,g


def load_forest_overlap(cache):
    """Same image IDs, start, historical map and INS slice as the Stage 13.3 audit."""
    case=CASES['forest']
    old=FOREST_LONG
    folder=HOME/case.name
    stamps,_=timeline(case)
    a,b=old.first-case.first,old.last-case.first+1
    files={i:folder/f'{i}.png' for i in range(old.first,old.last+1)}
    hashes=load(folder/'frames_50hz.json')
    anchors=load(cache/old.name/'inputs.json')['camera']['frames']
    if any(hashes[str(r['frame'])]!=r['sha256'] or
           stamps[r['frame']-case.first]!=r['timestamp_us'] for r in anchors):
        raise ValueError('Stage 13.3 anchors changed')
    return files,stamps[a:b]


def load_clip(name):
    case=next(c for c in (*CASES.values(), WATER_LONG) if c.name==name)
    data=HOME/name
    meta=load(data/'inputs.json')
    if not meta or meta['campaign']!=FLIGHT or meta['case']!=name:
        raise ValueError(f'Incomplete manifest for {name}')
    stamps,anchors=timeline(case)
    files={i:data/f'{i}.png' for i in range(case.first,case.last+1)}
    hashes=load(data/'frames_50hz.json')
    if meta['camera']['frames']!=[dict(r,sha256=hashes[str(r['frame'])]) for r in anchors]:
        raise ValueError('Anchor mismatch')
    for i,p in files.items():
        if not p.exists() or p.stat().st_size==0:
            raise FileNotFoundError(p)
    if tuple(load(data/'map.json')['bounds_m'])!=case.bounds:
        raise ValueError('Map bounds mismatch')
    inputs={k:g.fingerprint(HOME/FLIGHT/k) for k in ('camera.json','imu_noise.json','extrinsics.json')}
    inputs['imu.csv']=meta['imu']['sha256']
    base=dict(config=load(g.ROOT/'configs/rc8_navigation.json')['config'],inputs=inputs,
              reference_hash=meta['reference']['sha256'])
    print(name,len(files),'frames',len(anchors),'anchors',flush=True)
    return HOME,files,stamps,base


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case',choices=[*CASES,'overlap'],default='forest')
    args=p.parse_args()
    if args.case=='overlap':
        run(30,'fixed',31,'d1c',long_case=FOREST_LONG.name)
    else:
        run(30,'fixed',65,'d1c',long_case=CASES[args.case].name)
