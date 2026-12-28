"""Run unchanged water E3-B on the forest clip, substituting only case and paths."""
from unittest.mock import patch
from experiments import rc9e3 as trial
from experiments.rc9e import CASES, OUT, freeze, src
from experiments.rc9e_report import read
from experiments.rc9d1_score import save
import numpy as np

CASE=CASES['forest']
DATA=src.HOME/CASE.name
ROOT=OUT/CASE.name
OLD=src.ROOT/'runs/rc9d3/d5d_johnson_0p005_ground'
NEW=ROOT/'E3-B'
WATER=OUT/CASES['water'].name/'E3-B'/'protocol.json'
FILE=CASE.name+'_30hz_fixed_d1c.json'

def validate():
    water=src.load(WATER)
    if water['baseline']!=freeze() or water['runner']!=src.fingerprint(src.ROOT/'experiments/rc9e3.py'):
        raise ValueError('Frozen runner or configuration mismatch')
    meta=src.load(DATA/'inputs.json')
    inputs={DATA/'imu.csv':meta['imu']['sha256'],src.HOME/meta['reference']['file']:meta['reference']['sha256']}
    if any(src.fingerprint(path)!=sha for path,sha in inputs.items()):
        raise ValueError('Invalid forest sensor inputs')
    return dict(baseline=water['baseline'],case=CASE.name,mode='cache',imu_updates=None,
                files={k:src.fingerprint(DATA/k) for k in ('inputs.json','frames_50hz.json','map.json')})

def run():
    validate()
    print('Verified frozen water E3-B and forest sensors',flush=True)
    ROOT.mkdir(parents=True,exist_ok=True)
    with patch.multiple(trial,CASE=CASE,ROOT=ROOT,FILE=FILE,DATA=DATA,
                        REF=src.HOME/'long_assets'/f'ins-slice-{CASE.name}.csv',validate=validate):
        trial.run('B')
    water=src.load(WATER)
    forest=src.load(NEW/'protocol.json')
    assert all(forest[k]==water[k] for k in water if k not in ('case','files'))

if __name__=='__main__':
    run()
