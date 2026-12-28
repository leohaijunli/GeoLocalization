from experiments.probe_rotations import probe
from experiments import geofusion as g
from lab.ltc.ltc_bootstrap import pool,fit
import numpy as np, json, sys, cv2
from pathlib import Path
cache=Path(sys.argv[1])
case=sys.argv[2]
folder=cache/case
ext=np.array(json.loads((folder/'extrinsics.json').read_bytes())['T_bc'])
seq=[]
for row,tiles,surf,cam,bounds in probe(cache,case,int(sys.argv[3])):
    stamp=row["timestamp_us"]
    if not seq and 'first' not in globals():
        first=stamp
        imu=g.load_imu(folder/'imu.csv',first)
    t=(stamp-first)*1e-6
    s=pool(t,sum(tiles,[]),surf,cam,bounds)
    if s is None:
        print(row['frame'],'no seed',flush=True)
        continue
    seq=[x for x in seq if t-x.t<=4]+[s]
    ans,log=fit(seq,imu,ext,cam,bounds,20,70)
    ref=g.parse_reference((cache/'long_assets'/f'ins-slice-{case}.csv').read_text('ascii'),np.array([f['timestamp_us'] for f in json.loads((folder/'inputs.json').read_bytes())['camera']['frames']]))[0][round(t)]
    if "diagnostic_position" in log: log["diagnostic_error"]=round(np.linalg.norm(np.array(log.pop("diagnostic_position"))[:2]-ref),1)
    print(row['frame'],s.pose.inliers,round(np.linalg.norm(s.pose.easting_northing_height[:2]-ref),1),log,round(np.linalg.norm(ans[0][:2]-ref),1) if ans else None,flush=True)
