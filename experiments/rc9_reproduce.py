"""Clean-checkout LTC download and online-model replay, separate from cached records."""
import argparse
from pathlib import Path
from unittest.mock import patch
import requests
from experiments import rc9e4 as t, rc9e as e
from experiments.rc9e import src
from lab.ltc.ltc_flight_overview import GEOID_SHA256,GEOID_NAME

MODELS=src.HOME/'models'
GEOID=src.ROOT/'runs/rc8_3d'/GEOID_NAME

def download(keys):
    src.RAW.mkdir(parents=True,exist_ok=True)
    with requests.Session() as s:
        for rel in (*src.METADATA,'imu.csv','ins.csv'):
            src.fetch(s,src.BASE+rel,src.RAW/Path(rel).name,400_000_000,
                      278248128 if rel=='imu.csv' else None)
        for key in keys:
            case=e.CASES[key]
            out=src.HOME/case.name
            out.mkdir(exist_ok=True)
            if key=='forest':
                if not src.stage(key,s,True):
                    raise ValueError('Incomplete forest')
            else:
                ts,anchors=src.timeline(case)
                for f in ('camera.json','extrinsics.json','imu_noise.json'):
                    src.copy_checked(src.RAW/f,out/f,src.fingerprint(src.RAW/f))
                ref=src.sensors(case,ts)
                with patch.dict(src.CASES,water=case):
                    hashes=src.images('water',s,True)
                if not src.maps(case,s,True):
                    raise ValueError('Incomplete water map')
                for a in anchors:
                    a['sha256']=hashes[str(a['frame'])]
                src.save(out/'inputs.json',dict(campaign=case.campaign,case=case.name,map_bounds=case.bounds,
                    camera=dict(frames=anchors,hz=50,first=case.first,last=case.last,index='frames_50hz.json',anchor_hz=1),
                    imu=dict(file='imu.csv',sha256=src.fingerprint(out/'imu.csv')),
                    reference=dict(file=ref.relative_to(src.HOME).as_posix(),sha256=src.fingerprint(ref))))
        GEOID.parent.mkdir(parents=True,exist_ok=True)
        MODELS.mkdir(exist_ok=True)
        for path,url,sha in [(GEOID,'https://cdn.proj.org/'+GEOID_NAME,GEOID_SHA256)]+[
                (MODELS/name,url+name,sha) for name,(url,sha) in e.RACO_ALIKED_MODELS.items()]:
            if path.exists() and src.fingerprint(path)!=sha:
                raise ValueError('Existing asset differs from pinned hash: '+str(path))
            src.fetch(s,url,path,512_000_000,sha=sha)

def check(key,models=True):
    case=e.CASES[key]
    folder=src.HOME/case.name
    meta=src.load(folder/'inputs.json')
    paths={folder/'imu.csv':meta['imu']['sha256'],src.HOME/meta['reference']['file']:meta['reference']['sha256'],GEOID:GEOID_SHA256}
    if models:
        paths.update({MODELS/n:v[1] for n,v in e.RACO_ALIKED_MODELS.items()})
    idx=src.load(folder/'frames_50hz.json')
    paths.update({folder/f'{i}.png':idx[str(i)] for i in range(case.first,case.last+1)})
    for path,sha in paths.items():
        if src.fingerprint(path)!=sha:
            raise ValueError(path)
    if not src.maps(case,None,False):
        raise ValueError('Incomplete maps')
    from experiments.rc9_long import load_clip
    _,_,_,info=load_clip(case.name)
    for name,sha in info['inputs'].items():
        if src.fingerprint(folder/name)!=sha:
            raise ValueError(name)
    print('Verified',case.name,'models checked:',models)

def replay(key,label):
    case=e.CASES[key]
    data=src.HOME/case.name
    folder=src.ROOT/'runs/rc9_live'/case.name/label
    folder.mkdir(parents=True,exist_ok=True)
    (src.ROOT/'runs/real').mkdir(parents=True,exist_ok=True)
    with patch.multiple(t.base,CASE=case,DATA=data,REF=src.HOME/'long_assets'/f'ins-slice-{case.name}.csv'):
        a=t.base.Single() if label=='E3-B' else t.StartupPrior(label[-1])
        src.save(folder/'protocol.json',dict(case=case.name,experiment=label,mode='live CPU',
            preflight_bias_rad_s=a.bias.tolist(),files={p:src.fingerprint(data/p) for p in
            ['inputs.json','frames_50hz.json','map.json']},models={n:v[1] for n,v in e.RACO_ALIKED_MODELS.items()}))
        with patch.object(e.rc9a3,'CACHE',MODELS),patch.object(e.rc9a3.g,'load_imu',a.load),patch.object(e.rc9a3,'view',a.view),patch.object(e.pnp,'refine',a.refine):
            e.pnp.run(a,label,case=case.name,destination=folder)
        if hasattr(a,'log'):
            t.save('startup_prior.csv',a.log,folder)
        a.score(folder,src.load(folder/(case.name+'_30hz_fixed_d1c.json'))['rows'])
        e.rc9_long_score.score(case,folder)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['download','check','check-data','replay'])
    p.add_argument('--case',choices=['both',*e.CASES],default='both')
    p.add_argument('--variant',choices=['all','E3-B','E4-A','E4-B'],default='all')
    args=p.parse_args()
    keys=list(e.CASES) if args.case=='both' else [args.case]
    if args.action=='download':
        download(keys)
    for key in keys:
        check(key,args.action!='check-data')
        if args.action=='replay':
            for variant in (['E3-B','E4-A','E4-B'] if args.variant=='all' else [args.variant]):
                replay(key,variant)
