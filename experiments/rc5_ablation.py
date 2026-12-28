"""Paired 32-frame LTC ablations. Use python -m experiments.rc5_ablation."""
import csv, json, sys, os
from pathlib import Path
from types import SimpleNamespace
from copy import deepcopy
from unittest.mock import patch
import numpy as np
import cv2
from experiments import geofusion as g
from experiments.compare_rc4 import ReplayCache
from trailfix.core.filter import observation_cov
from lab.ltc.ltc_shore_route import ShoreRoute
from lab.ltc import ltc_landmark_vision as lm
cache=Path.home()/'AppData/Local/Temp/opencode/trailfix-ltc'
out=Path('runs/real')
dest=out/'ablation_rc5_v1'
cases=[s+'_long_31s' for s in ('water','forest','suburb')]
def read(p): return json.loads(p.read_bytes())
def save(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,allow_nan=False),encoding='utf8')
    tmp.replace(p)
def check(case):
    r=read(out/'full_validation/subspace'/(case+'.json'))
    d=cache/case
    assert r['case']==case and r['config']['variant']=='subspace' and r['delay_s']==0
    assert all(g.fingerprint(d/k)==v for k,v in r['inputs'].items())
    assert all(g.fingerprint(Path(k))==v for k,v in r['code'].items())
    assert g.fingerprint(cache/'long_assets'/('ins-slice-'+case+'.csv'))==r['reference_hash']
    frames=read(d/'inputs.json')['camera']['frames']
    assert len(frames)==len(r['errors_m'])==len(r['jobs'])==32
    assert all(j['visual']['frame']==f['frame'] and j['visual']['timestamp_us']==f['timestamp_us'] and g.fingerprint(d/(str(f['frame'])+'.png'))==f['sha256'] for f,j in zip(frames,r['jobs']))
    return r
def control():
    sys.path.insert(0,str(Path('archive/legacy_baseline').resolve()))
    from run_stage13_2_verify import _eval_visual_json
    old=read(cache/'stage13_3_verify/stage13_3_verify_summary.json')['speed_gate']['cases']
    for case in cases:
        r=check(case)
        save(dest/'full'/(case+'.json'),r)
        a=cache/'long_assets'
        v=a/(case+'_stage13_visual.json')
        rows=read(v)['rows']
        assert [(str(i['frame']),i['timestamp_us']) for i in rows]==[(str(j['visual']['frame']),j['visual']['timestamp_us']) for j in r['jobs']]
        score=_eval_visual_json(case,cache/case,v,a/('ins-slice-'+case+'.csv'),use_info_matrix=True,max_refit_speed_mps=70.,init_speed_corroborate_recovery=True)
        ref=next(i['evals']['70'] for i in old if i['fusion']=='info' and i['case']==case)
        score['archive_match']=all(score[k]==ref[k] for k in ('outputs','frames','within','rmse_m','median_m','p95_m','max_m'))
        score['visual_sha256']=g.fingerprint(v)
        print(case,score,flush=True)
        save(dest/'stage13'/(case+'.json'),score)
if __name__=='__main__' and sys.argv[1:]==['control']: control()

def run_case(case,variant,model):
    target=dest/variant/(case+'.json')
    base=check(case)
    if target.exists():
        prev=read(target)
        assert prev['inputs']==base['inputs'] and prev['reference_hash']==base['reference_hash'] and len(prev['errors_m'])==32
        return
    cfg=deepcopy(base['config'])
    if variant=='no_shore':
        cfg['structure'].update(route=False,shoreline=False)
    args=SimpleNamespace(out=out,cache=cache,limit=None,assets=cache/'long_assets',delay=0.,device='cpu')
    detector=ReplayCache(model,out/'pairs'/case)
    print('BEGIN',variant,case,flush=True)
    if variant=='no_shore':
        result=g.run(args,cfg,case,detector)
        assert not any(j['visual'].get('boundary') for j in result['jobs'])
    else:
        result=treatment(args,cfg,case,detector,variant,base)
    for key in ('inputs','models','provider','runtime','reference_hash','delay_s'):
        assert result[key]==base[key],key
    assert len(result['errors_m'])==len(result['jobs'])==32
    result['pair_cache']=dict(hits=detector.hits,misses=detector.misses)
    result['experiment']=variant
    save(target,result)
    print('SCORE',variant,case,result['metrics'],result['counts'],flush=True)

def batch(variant):
    model=g.RaCoAlikedLightGlueMatcher(cache,1,device='cpu')
    for case in cases:
        run_case(case,variant,model)
if __name__=='__main__' and sys.argv[1:]==['no_shore']: batch('no_shore')

def directional(grad):
    length=np.linalg.norm(grad,axis=1)
    good=np.isfinite(length)&(length>1.e-6)
    if good.sum()<4:
        return None
    normals=grad[good]/length[good,None]
    lam,V=np.linalg.eigh(normals.T@normals/len(normals))
    return V[:,0],float(1./max(.04,lam[0]/lam[1]))

def direction_from_image(route,gray,p):
    mask=lm.query_mask(gray)
    uv=np.argwhere(mask-cv2.erode(mask,np.ones((3,3),np.uint8)))[:,::-1]
    if len(uv)<4: return None
    uv=uv[np.linspace(0,len(uv)-1,min(len(uv),lm.SHORELINE_SAMPLES),dtype=int)]
    if route.features is None:
        route.features=lm.map_features(route.ortho,route.affine)
    if not hasattr(route,'height'):
        route.height=float(np.median(route.surface.z[route.surface.valid]))
    xy=lm.backproject(*uv.T,np.array(p['r_world_camera']),np.array(p['enu_m']),
                      route.camera,route.surface,route.height)[:,:2]
    ok,d,grad=route._sample(xy)
    if ok.mean()<lm.MAP_SUPPORT_MIN: return None
    return directional(grad[np.abs(d)<=lm.SHORE_MEDIAN_MAX_M])

def adaptive_scale(delta,P,R):
    nis=float(delta@np.linalg.solve(P+R,delta))
    return nis,float(np.clip(nis/5.991465,1.,25.))

def treatment(args,cfg,case,detector,variant,base):
    # Only use prior-independent landmark detections. No previous filter states,
    # post-fusion decisions or reference coordinates enter the online path.
    frozen={j['visual']['frame']:j['visual'] for j in base['jobs']
            if j['visual']['search_mode']=='shore_global'}
    def search(route,row,gray,refs,matcher,bounds):
        v=deepcopy(frozen.get(row['frame']))
        if v is not None and variant=='direction':
            obs=direction_from_image(route,gray,v['camera_pose'])
            if obs is not None:
                v['camera_pose']['shore_axis']=obs[0].tolist()
                v['camera_pose']['shore_factor']=obs[1]
        return v
    class Localizer(g.VelocityRefitOnlineLocalizer):
        def apply_delayed_fix(self,fix,imu,noise,**kw):
            q=kw.get('pose_quality')
            if self.state is not None and q is not None and kw.get('single_candidate',True):
                R=observation_cov(q).copy()
                if variant=='direction' and 'shore_axis' in q:
                    axis=np.array(q['shore_axis'])
                    R[:2,:2]+=(q['shore_factor']-1.)*(axis@R[:2,:2]@axis)*np.outer(axis,axis)
                    assert kw.get('info_body') is None
                    kw['r_pose']=R
                if variant=='adaptive':
                    assert abs(self.state.t-fix.t)<1.e-5
                    info=kw.get('info_body')
                    C=g.horizontal_covariance(info) if info is not None else None
                    nis,scale=adaptive_scale(fix.p[:2]-self.state.p[:2],self.state.cov[:2,:2],
                                              R[:2,:2] if C is None else C)
                    q.update(xy_nis=nis,cov_factor=scale)
                    kw['r_pose']=R*scale
                    if info is not None: kw['info_body']=info/scale
            return super().apply_delayed_fix(fix,imu,noise,**kw)
    # Original route has no dependence on prior or state. Returning a detection
    # through g.run still clears window history and preserves causal feedback.
    with patch.object(ShoreRoute,'search',search),patch.object(g,'VelocityRefitOnlineLocalizer',Localizer):
        result=g.run(args,cfg,case,detector)
    if variant=='recheck':
        assert np.allclose(result['errors_m'],base['errors_m'],rtol=0,atol=1.e-6)
    return result

if __name__=='__main__' and sys.argv[1:] in (['direction'],['adaptive'],['recheck']):
    batch(sys.argv[1])
