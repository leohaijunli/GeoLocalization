"""Screen the new velocity gate on fixed historical winter images and positions."""
import json,sys,cv2
import numpy as np
from pathlib import Path
from experiments import geofusion as g
from experiments.report_real import out
from lab.ltc.ltc_attention import VelocityAttention

def check(cache, case):
    r=json.loads((out/'shore/dsm-1.5'/f'{case}.json').read_bytes())
    data=cache/case
    def read(name):
        f=data/name
        assert g.fingerprint(f)==r['inputs'][name]
        return json.loads(f.read_bytes())
    meta=read('map.json')
    bounds=tuple(map(int,meta['bounds_m']))
    origin=np.array([*bounds[:2],0.])
    store=g.MapStore(data/'ortho.tif',data/'dsm.tif',expected_crs=g.MAP_CRS,expected_bounds=bounds,
        expected_ortho_sha256=meta['ortho']['sha256'],expected_dsm_sha256=meta['dsm']['sha256'])
    ext=np.asarray(read('extrinsics.json')['T_bc'])
    loc=g.VelocityRefitOnlineLocalizer(g.RefitOnlineConfig(**r['config']['fusion']))
    flow=VelocityAttention(store.load_surface(),read('camera.json'),loc.cfg.init_window_s)
    frames=read('inputs.json')['camera']['frames'][:len(r['jobs'])]
    imu=g.load_imu(data/'imu.csv',frames[0]['timestamp_us'])
    noise=g.imu_noise(read('imu_noise.json'))
    visual={j['visual']['frame']:j['visual'] for j in r['jobs']}
    def match(row,prior):
        state=loc.state
        v=visual[row['frame']].copy()
        if state is not None:
            path=data/f"{row['frame']}.png"
            assert g.fingerprint(path)==row['sha256']
            gray=cv2.imdecode(np.frombuffer(path.read_bytes(),np.uint8),0)
            obs,log=flow.observe(state.t,gray,state.p+state.r@ext[:3,3]+origin,
                state.r@ext[:3,:3],state.v,state.cov[3:6,3:6],v['status']=="no_match")
            if v['status']=="no_match":
                print(case,row['frame'],log,flush=True)
            if obs is not None:
                v.update(flow=log,vo_obs=[a.tolist() for a in obs])
        return v
    jobs,pos=g.replay(frames,match,loc,imu,noise,ext,origin,0.)
    print(case,"updates",loc.stats.vo_updates,"same_positions",pos==r['positions'])

if __name__=="__main__":
    cv2.setNumThreads(1)
    for name in ['forest-repeat','forest_long_31s']:
        check(Path(sys.argv[1]),name)
