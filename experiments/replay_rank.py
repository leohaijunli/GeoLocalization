"""Evaluate candidate selection without recomputing detector or matching."""
import sys
import json
from pathlib import Path
import numpy as np
import cv2
from experiments import geofusion as g
from experiments.report_real import out, summarize, save
from lab.ltc.ltc_shore_rank import ShoreRank


def read(p):
    return json.loads(p.read_bytes())


def evaluate(cache):
    target = out/'rank_replay'
    target.mkdir(exist_ok=True)
    table = []
    cv2.setNumThreads(1)
    for path in sorted((out/'shore/dsm-1.5').glob('*.json'),key=lambda p:'water' not in p.name):
        r = read(path)
        name = r["case"]
        data = cache/name
        assert all(g.fingerprint(data/k)==v for k,v in r["inputs"].items())
        meta = read(data/'map.json')
        bounds = tuple(map(int,meta['bounds_m']))
        store = g.MapStore(data/'ortho.tif', data/'dsm.tif',expected_crs=g.MAP_CRS,
                           expected_bounds=bounds,expected_ortho_sha256=meta["ortho"]["sha256"],
                           expected_dsm_sha256=meta["dsm"]["sha256"])
        ranker = ShoreRank(*store.load_ortho(),read(data/'camera.json'),store.load_surface())
        rows = [j["visual"] for j in r["jobs"]]
        manifest = read(data/'inputs.json')["camera"]["frames"]
        def match(row, prior):
            if len(row.get("candidates") or []) < 2:
                return row
            p = data/f"{row['frame']}.png"
            assert g.fingerprint(p)==next(m['sha256'] for m in manifest if m['frame']==row['frame'])
            return ranker.rank(cv2.imdecode(np.frombuffer(p.read_bytes(),np.uint8),0),row)
        ext = np.array(read(data/'extrinsics.json')['T_bc'],float)
        origin = np.array([*bounds[:2],0.])
        ts = np.array([x['timestamp_us'] for x in rows])
        imu = g.load_imu(data/'imu.csv',ts[0])
        noise = g.imu_noise(read(data/'imu_noise.json'))
        loc = g.VelocityRefitOnlineLocalizer(g.RefitOnlineConfig(**r['config']['fusion']))
        jobs,pos = g.replay(rows,match,loc,imu,noise,ext,origin,0,visual_prior=False)
        assets = cache/'long_assets' if '_' in name else g.ROOT/'lab/ltc/stage11_assets'
        ref = assets/('ins-slice.csv' if name=='forest-repeat' else f'ins-slice-{name}.csv')
        assert g.fingerprint(ref)==r['reference_hash']
        truth,_ = g.parse_reference(ref.read_text('ascii'),ts)
        e = [None if p is None else float(np.linalg.norm(p-y[:2])) for p,y in zip(pos,truth,strict=True)]
        audits = [j['visual'].get('shoreline_rank',{}) for j in jobs]
        s = summarize(name,e)
        s.update(before_m=(r['metrics'] or {}).get('rmse_m'),
                 selected=sum(a.get("reason")=="selected" for a in audits))
        if not s["selected"]:
            np.testing.assert_equal(e,r["errors_m"])
        (target/path.name).write_text(json.dumps(dict(audits=audits,errors_m=e),allow_nan=False))
        print(name,s["selected"],s["rmse_m"],s["within10"],flush=True)
        table.append(s)
        del ranker
    save("rank_replay.csv",table)


if __name__ == '__main__':
    evaluate(Path(sys.argv[1]))
