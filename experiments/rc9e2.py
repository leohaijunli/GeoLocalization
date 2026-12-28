"""Water diagnostic runs. The frozen RC9-E1 files and outputs are read-only."""
import argparse
from contextlib import ExitStack
from unittest.mock import patch
from experiments import rc9e as e, rc9c
from experiments.rc9e_report import read

CASE=e.src.WATER_LONG
ROOT=e.OUT/CASE.name
BASE=ROOT/'cache'
FILE=CASE.name+'_30hz_fixed_d1c.json'
VARIANTS={'A':('reference',.1,True),'B':('johnson',.5,True),
          'D':('johnson',.1,False),'C':('johnson',1.,True)}

def validate():
    manifest=e.src.load(BASE/'protocol.json')
    if manifest['baseline']!=e.freeze() or manifest['case']!=CASE.name:
        raise ValueError('Wrong baseline')
    folder=e.src.HOME/CASE.name
    meta=e.src.load(folder/'inputs.json')
    files={folder/k:v for k,v in manifest['files'].items()}
    files[folder/'imu.csv']=meta['imu']['sha256']
    files[e.src.HOME/meta['reference']['file']]=meta['reference']['sha256']
    for path,h in files.items():
        if e.src.fingerprint(path)!=h:
            raise ValueError(path)
    return manifest

def no_update(*args,**kwargs):
    return dict(reason='disabled')

def run(label):
    protocol=validate()
    engine,sigma,enable=VARIANTS[label]
    folder=ROOT/('E2-'+label)
    folder.mkdir(exist_ok=True)
    data=e.src.HOME/CASE.name
    if engine=='reference':
        att=e.pnp.Attitude(e.src.HOME/'long_assets'/f'ins-slice-{CASE.name}.csv',
                           e.src.load(data/'extrinsics.json'))
    else:
        att=e.ahrs.ImuAttitude(engine,True,e.BETA,case=CASE.name)
        assert att.filter.updates==protocol['imu_updates']
    protocol.pop('imu_updates')
    protocol.update(experiment=folder.name,attitude=engine,sigma_deg=[sigma,sigma,1.],
                    lk_position_updates=enable,runner_sha256=e.src.fingerprint(e.src.ROOT/'experiments/rc9e2.py'))
    e.src.save(folder/'protocol.json',protocol)
    with ExitStack() as stack:
        stack.enter_context(e.offline())
        stack.enter_context(patch.object(e.pnp,'SIGMA_DEG',tuple(protocol['sigma_deg'])))
        if not enable:
            stack.enter_context(patch.object(rc9c,'correct_position',no_update))
        e.pnp.run(att,folder.name,case=CASE.name,destination=folder)
    validate()
    result=e.src.load(folder/FILE)
    assert not result['summary']['known_start']
    if not enable:
        assert result['summary']['position']['disabled']>0 and not result['summary']['position'].get('accepted')
    e.rc9_long_score.score(CASE,folder)
    print('COMPLETE',folder.name,result['summary']['nav'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('label',choices=VARIANTS)
    run(p.parse_args().label)
