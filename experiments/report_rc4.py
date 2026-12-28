"""Summarize zero-delay summer ablations, keeping missing outputs in the denominator."""
import json
from experiments.report_real import out,save,summarize


def main():
    rows,frames=[],[]
    for path in sorted((out/'rc4_eval').glob('*/*.json')):
        version=path.parent.name
        run=json.loads(path.read_bytes())
        if run['delay_s']!=0:
            raise ValueError(path)
        jobs=run['jobs']
        assert len(jobs)==len(run['errors_m'])==12
        rows.append(dict(variant=version,**summarize(run['case'],run['errors_m']),
            accepted=run['counts']['accepted'],
            attention=sum(j['visual'].get('attention',{}).get('reason')=='selected' for j in jobs),
            flow=sum(j['visual'].get('flow',{}).get('accepted',False) for j in jobs),
            cache_hits=run['pair_cache']['hits'],cache_misses=run['pair_cache']['misses']))
        if version!='memory':
            continue
        for job,e in zip(jobs,run['errors_m'],strict=True):
            v=job['visual']
            attention=v.get("attention",{})
            frames.append(dict(case=run['case'],frame=v['frame'],t_s=job['capture'],error_m=e,
                status=v["status"],fix=job["result"],temporal=v.get("temporal",{}).get("reason"),
                flow=v.get("flow",{}).get("reason"),attention=attention.get("reason"),
                history_s=attention.get("times"),weights=attention.get("weights"),
                candidate_scores=attention.get("probability")))
    if len(frames)!=24:
        raise ValueError("Both summer memory runs are required")
    save("rc4_ablation.csv",rows)
    save("rc4_frames.csv",frames)


if __name__=="__main__":
    main()
