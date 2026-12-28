"""Stage 13 archived scores vs recomputed RC5 final positions."""
from pathlib import Path
import csv,json,sys
import numpy as np
from experiments.report_real import out,stage13,summarize,save
from experiments.visual_metrics import recall

# Project labels based on footprint locations, not official LTC administrative names.
def location(case):
    if case in ('forest-repeat','forest_long_31s','forest_summer_11s'):
        return '波恩周边','科滕福斯特','森林'
    if case=='forest02':
        return '绍尔兰','韦斯特费尔德以南','森林'
    if case in ('water_long_31s','random-water01'):
        return '波恩周边','巴特洪内夫莱茵河段','水域'
    if case=='urban01':
        return '索林根','市中心','城市'
    if case=='suburb01':
        return '雷姆沙伊德','市区东侧','郊区'
    if case in ('suburb_long_31s','suburb_winter_11s','suburb_summer_11s'):
        return '索林根','市中心以西','郊区'
    raise ValueError(case)

def report(cache, grid=None):
    old=stage13(cache)
    raw=json.loads((cache/'stage13_3_verify/stage13_3_verify_summary.json').read_bytes())
    jobs=[(k,k,14 if '_' not in k else 12) for k in old]
    for record in raw['speed_gate']['cases']:
        if record['fusion']=='info' and record['evals']['70']['frames']==32:
            name=record['case']
            m=record['evals']['70']
            jobs.append((name,name+'__full',32))
            old[name+'__full']=dict(m,within10=int(m['within'].split('/')[1]),source='stage13_3_info70')
    rows=[]
    for name,k,n in jobs:
        case='forest-repeat' if name=='forest01' else name
        p=out/'full_validation/subspace'/f'{case}.json'
        if not p.exists():p=out/'rc5_eval/subspace'/f'{case}.json'
        m=old[k]
        meta=json.loads((cache/case/'inputs.json').read_bytes())
        frames=meta['camera']['frames'][:n]
        if len(frames)!=n:
            raise ValueError(case)
        first,last=frames[0]['frame'],frames[-1]['frame']
        campaign=meta['campaign']
        region,area,scene=location(case)
        month=campaign[:7]
        label=f"{region}·{area}｜{month}｜{scene}｜{n-1}秒"
        row=dict(航段名称=label,区域=region,子区域=area,年月=month,场景=scene,
                 ltc_clip=f"{campaign}_{first}-{last}",campaign=campaign,
                 first_frame=first,last_frame=last,archive=meta['camera']['url'].split('/')[-1],
                 case=case,queries=n,source=m['source'],stage13_outputs=m['outputs'],
                 stage13_rmse=m.get('rmse_m'),stage13_within10=m['within10'],stage13_p95=m.get('p95_m'),
                 status='pending',outputs=None,rmse_m=None,p95_m=None,max_m=None,within10=None,over25=None,partial=None)
        row.update(recall(None))
        if p.exists():
            r=json.loads(p.read_bytes())
            assert r['config']['variant']=='subspace' and r['delay_s']==0 and r['case']==case
            assert len(r['errors_m'])>=n
            scores=summarize(case,r['errors_m'][:n])
            scores.pop('frames')
            row.update(scores,status='done',partial=sum(j['result']=='partial' for j in r['jobs'][:n]))
            row.update(recall(r, cache, frames, grid))
        rows.append(row)
    rows.sort(key=lambda r:(r['区域'],r['子区域'],r['年月'],r['queries']))
    assert len({r['航段名称'] for r in rows})==len(rows)
    save('stage13_vs_rc5.csv',rows)

if __name__=='__main__':
    report(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv)>2 else None)
