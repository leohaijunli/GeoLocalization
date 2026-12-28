"""Paired horizontal comparison at the 32 archived Stage 13.3 forest timestamps."""
from unittest.mock import patch
import numpy as np
from archive.legacy_baseline import run_stage13_2_verify as legacy
from experiments.rc9a2 import CACHE,read,g
from experiments.rc9_long_score import OUT,save
from lab.ltc.ltc_forest_score import error_stats,parse_reference


def main():
    name='forest_long_31s'
    data=CACHE/name
    inputs=CACHE/'long_assets'
    archive=g.ROOT/'runs/real/ablation_rc5_v1/stage13'/f'{name}.json'
    old=read(archive)
    visual=inputs/f'{name}_stage13_visual.json'
    ins=inputs/f'ins-slice-{name}.csv'
    assert old['archive_match'] and g.fingerprint(visual)==old['visual_sha256']
    v=read(visual)
    assert g.fingerprint(data/'map.json')==v['map_sha256']
    assert g.fingerprint(data/'inputs.json')==v['inputs_sha256']
    with patch.object(legacy,'error_stats',wraps=error_stats) as capture:
        check=legacy._eval_visual_json(name,data,visual,ins,use_info_matrix=True,
            max_refit_speed_mps=70.,init_speed_corroborate_recovery=True)
        a=np.array(capture.call_args.args[0])
    print('Stage 13.3',check,flush=True)
    assert all(old[k]==check[k] for k in ('outputs','within','rmse_m','p95_m','max_m'))
    stamps=np.array([r['timestamp_us'] for r in v['rows']])
    coords,_=parse_reference(ins.read_text('ascii'),stamps)
    run=read(OUT/f'{name}_30hz_fixed_d1c.json')
    rows=run['rows'][::30]
    assert len(a)==len(rows)==32
    assert all(x['frame']==y['frame'] and x['timestamp_us']==y['timestamp_us']
               for x,y in zip(rows,v['rows'],strict=True))
    # Match historical estimator score: project reference before interpolation,
    # then round each individual radial error to centimetres.
    b=np.array([round(float(np.linalg.norm(np.asarray(r['body'][:2])-p)),2)
                for r,p in zip(rows,coords,strict=True)])
    scores=[]
    for model,err in (('Stage 13.3',a),('RC9-D1-C',b)):
        scores.append(dict(model=model,frames=len(err),**error_stats(err),
                           hits5=int(sum(err<=5)),hits10=int(sum(err<=10)),hits25=int(sum(err<=25))))
    print(scores)
    save('forest_stage133_vs_d1c.csv',scores,OUT)
    save('forest_stage133_frames.csv',[dict(frame=r['frame'],timestamp_us=r['timestamp_us'],
         stage133_horizontal_m=x,d1c_horizontal_m=y) for r,x,y in zip(rows,a,b,strict=True)],OUT)


if __name__=='__main__':
    main()
