"""RC9-E1 frozen LTC replay and E2 water holdout. No per-case tuning."""
import argparse
from contextlib import nullcontext
from pathlib import Path
from experiments import ltc_long_download as src, rc9d5d as ahrs, rc9d5c as pnp
from experiments import rc9_long_score, rc9a3
from experiments.rc9_readonly import offline
from trailfix.core.matcher import RACO_ALIKED_MODELS

OUT = src.ROOT/'runs/rc9e'
CASES = {'water':src.WATER_LONG,'forest':src.CASES['forest']}
BETA = .005


def verify_baseline():
    paths = ['configs/rc8_navigation.json','experiments/rc9_madgwick_bridge.c',
             'third_party/Madgwick_Filter/madgwickFilter.c','third_party/Madgwick_Filter/madgwickFilter.h',
             'runs/rc9d3/native/madgwick_ltc.dll','trailfix/core/filter.py','trailfix/core/matcher.py']
    paths += ['experiments/'+k+'.py' for k in ('rc9a3','rc9a2','rc9d4a','rc9d5c','rc9d5d','rc9_tracking',
             'rc9_readonly','rc73','rc9_long','rc9_long_score','rc9b_score')]
    return dict(version='RC9-E1',engine='bjohnsonfl/Madgwick_Filter',beta=BETA,
        imu_hz=200,image_hz=50,tracking_hz=30,map_hz=1,preflight_s=120,
        initialization='first INS quaternion only',sigma_deg=list(pnp.SIGMA_DEG),
        models={k:v[1] for k,v in RACO_ALIKED_MODELS.items()},
        sha256={k:src.fingerprint(src.ROOT/k) for k in paths})


def freeze():
    path=src.ROOT/'configs/rc9e1.json'
    actual=verify_baseline()
    if not path.exists():
        src.save(path,actual)
    if src.load(path)!=actual:
        raise ValueError('RC9-E1 baseline changed')
    return src.fingerprint(path)


def prepare_water():
    case=src.WATER_LONG
    data=src.HOME/case.name
    data.mkdir(exist_ok=True)
    raw=src.HOME/src.CASES['water'].name
    ts,anchors=src.timeline(case)
    if not src.maps(case,None,False):
        raise FileNotFoundError('Missing 31 s water map tiles')
    for f in ('camera.json','extrinsics.json','imu_noise.json'):
        src.copy_checked(src.RAW/f,data/f,src.fingerprint(src.RAW/f))
    ref=src.sensors(case,ts)
    index=src.load(raw/'frames_50hz.json')
    hashes={}
    for i in range(case.first,case.last+1):
        f=f'{i}.png'
        if not src.copy_checked(raw/f,data/f,index[str(i)]):
            raise FileNotFoundError(raw/f)
        hashes[str(i)]=index[str(i)]
    src.save(data/'frames_50hz.json',hashes)
    for a in anchors:
        a['sha256']=hashes[str(a['frame'])]
    src.save(data/'inputs.json',dict(campaign=case.campaign,case=case.name,map_bounds=case.bounds,
        camera=dict(frames=anchors,hz=50,first=case.first,last=case.last,index='frames_50hz.json',anchor_hz=1),
        imu=dict(file='imu.csv',sha256=src.fingerprint(data/'imu.csv')),
        reference=dict(file=ref.relative_to(src.HOME).as_posix(),sha256=src.fingerprint(ref))))
    print('Verified',len(hashes),'images')


def run(key,live=False):
    digest=freeze()
    case=CASES[key]
    if key=='water':
        prepare_water()
    mode='live' if live else 'cache'
    folder=OUT/case.name/mode
    folder.mkdir(parents=True,exist_ok=True)
    data=src.HOME/case.name
    meta=src.load(data/'inputs.json')
    for f,h in [(data/'imu.csv',meta['imu']['sha256']),(src.HOME/meta['reference']['file'],meta['reference']['sha256'])]:
        if src.fingerprint(f)!=h:
            raise ValueError(f)
    att=ahrs.ImuAttitude('johnson',True,BETA,case=case.name)
    src.save(folder/'protocol.json',dict(baseline=digest,case=case.name,mode=mode,
        files={k:src.fingerprint(data/k) for k in ('inputs.json','frames_50hz.json','map.json')},
        imu_updates=att.filter.updates))
    with nullcontext() if live else offline():
        pnp.run(att,'rc9e1',case=case.name,destination=folder)
    if freeze()!=digest:
        raise ValueError('Configuration changed during replay')
    ahrs.score(att,folder)
    rc9_long_score.score(case,folder)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--case',choices=CASES,default='water')
    parser.add_argument('--live',action='store_true')
    args=parser.parse_args()
    run(args.case,args.live)
