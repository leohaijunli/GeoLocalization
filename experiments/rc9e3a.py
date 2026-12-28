"""Control for shared preflight bias with the original Madgwick prior."""
from experiments.rc9e3 import CASE,ROOT,FILE,Single,validate,e,patch

def run():
    protocol=validate()
    folder=ROOT/'E3-A'
    folder.mkdir(exist_ok=True)
    adapter=Single()
    att=e.ahrs.ImuAttitude('johnson',True,e.BETA,case=CASE.name)
    assert att.filter.updates==protocol['imu_updates']
    protocol.update(experiment=folder.name,attitude='johnson',gravity=False,
        preflight_bias_rad_s=adapter.bias.tolist(),prior='continuous Madgwick',
        runner=e.src.fingerprint(e.src.ROOT/'experiments/rc9e3a.py'),
        adapter=e.src.fingerprint(e.src.ROOT/'experiments/rc9e3.py'))
    e.src.save(folder/'protocol.json',protocol)
    with e.offline(),patch.object(e.rc9a3.g,'load_imu',adapter.load):
        e.pnp.run(att,folder.name,case=CASE.name,destination=folder)
    validate()
    data=e.src.load(folder/FILE)
    assert data['summary']['experiment']==folder.name and not data['summary']['known_start']
    e.rc9_long_score.score(CASE,folder)
    print('COMPLETE',folder.name,data['summary']['nav'])

if __name__=='__main__':
    run()
