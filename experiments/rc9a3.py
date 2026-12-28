"""RC9-A3 water replay. 30 fps real images, adaptive map keyframes and per-frame PnP."""
import argparse
import json
from time import perf_counter
from unittest.mock import patch
import numpy as np
import cv2
from experiments.rc9a2 import (CASE, EMPTY, prepare, read, CACHE, source, g, view, agrees,
    follow, replenish, bootstrap, scores, height_transform, OLD, GEOID_NAME,
    reference_at_keyframes, ins_at_camera_times)
from experiments.rc9_capture import Capture, QueryCache, ROOT
from trailfix.core.matcher import MIN_INLIERS

OUT = g.ROOT/'runs/rc9a3'


def sample(files, stamps, hz):
    # Use integer frame IDs, never interpolate an image or change its measured time.
    n=len(stamps)-1
    if n%50 or len(files)!=len(stamps) or not 1<=hz<=50:
        raise ValueError('Expected whole seconds of 50 Hz images')
    target=stamps[0]+np.arange(n//50*hz+1)*1e6/hz
    right=np.clip(stamps.searchsorted(target),1,n)
    indices=right-(target-stamps[right-1] < stamps[right]-target)
    if np.any(np.diff(indices)<=0) or np.max(abs(stamps[indices]-target))>10100:
        raise ValueError('Missing frames')
    ids=np.array(list(files))[indices]
    if not np.array_equal(ids[::hz],list(files)[::50]):
        raise ValueError('Keyframe alignment')
    return ids.tolist(),stamps[indices]


def trigger(step,hz,last_key,pose,n,policy):
    if step%hz:
        return None
    if step<=hz:
        return 'startup'
    if policy=='fixed':
        return 'fixed'
    if pose is None:
        return 'lost'
    if n<40 or pose['median_px']>3:
        return 'weak'
    if step-last_key>=3*hz:
        return 'age'
    return None


def run(hz,policy,seconds,variant='a3',*,long_case=None,output_dir=None,window=None):
    from experiments.rc9a51 import quality
    dual=variant in ('dual51','margin51','guard51','guard35')
    if dual and policy!='adaptive':
        raise ValueError('dual51 requires adaptive policy')
    from experiments.rc9d1 import START, weight_at
    refit_trial = variant in ('d11a','d11b','d11c','d11d')
    from experiments.rc9d2 import MODES, recover_update
    recovery_trial = variant in MODES
    schedule = 'd1c' if refit_trial or recovery_trial else variant
    startup = schedule in START
    position=variant=='cposition' or startup
    relative=variant in ('bvelocity','bcontrol','bonly') or position
    dense=[]
    if relative:
        if position:
            from experiments.rc9c import correct_position
        else:
            from experiments.rc9b import velocity_residual,apply_velocity
        if policy!='fixed' or hz!=30:
            raise ValueError('B2 uses fixed 1 Hz maps and 30 Hz tracking')
    cv2.setNumThreads(1)
    case=long_case or CASE
    if long_case=='forest_long_31s':
        from experiments.rc9_long import load_forest_overlap
        cache=CACHE
        files,stamps=load_forest_overlap(cache)
        base=read(source(case))
    elif long_case:
        from experiments.rc9_long import load_clip
        cache,files,stamps,base=load_clip(case)
    else:
        cache=CACHE
        files,stamps=prepare(case,50)
        base=read(source(case))
    ids,ts=sample(files,stamps,hz)
    ids,ts=ids[:seconds*hz+1],ts[:seconds*hz+1]
    data=cache/case
    cfg=base['config']
    for name,digest in base['inputs'].items():
        if g.fingerprint(data/name)!=digest:
            raise ValueError(name)
    info=read(data/'map.json')
    bounds=tuple(info['bounds_m'])
    cam=read(data/'camera.json')
    ext=np.array(read(data/'extrinsics.json')['T_bc'])
    origin=np.array([*bounds[:2],0.])
    store=g.MapStore(data/'ortho.tif',data/'dsm.tif',expected_crs=g.MAP_CRS,
        expected_bounds=bounds,expected_ortho_sha256=info['ortho']['sha256'],
        expected_dsm_sha256=info['dsm']['sha256'],cache_dir=ROOT/'tiles'/case)
    surface=store.load_surface()
    model=QueryCache(g.RaCoAlikedLightGlueMatcher(CACHE,1,device='cpu'),ROOT/'pairs'/case)
    search=Capture(model,'fast')
    search.seeds={}
    search.image,search.affine=store.load_ortho()
    refs,_=store.load_or_extract_tiles(search.image,search.affine,model,
        g.fv.TILE_METERS,g.fv.STRIDE_METERS,g.fv.TILE_MODEL_PX)
    boxes=g.tile_bounds(search.image.shape,search.affine,g.fv.TILE_METERS,g.fv.STRIDE_METERS)
    adaptive=g.fv.AdaptiveAcceptance(**cfg['acceptance'])
    imu=g.load_imu(data/'imu.csv',int(ts[0]))
    noise=g.imu_noise(read(data/'imu_noise.json'))
    if window is not None:
        window.noise=noise
    loc=g.VelocityRefitOnlineLocalizer(g.RefitOnlineConfig(**cfg['fusion']))
    if refit_trial:
        from experiments.rc9d11 import Trial
        loc=Trial(loc.cfg,variant,ext,origin,hz)
    frames=read(data/'inputs.json')['camera']['frames'][:seconds+1]
    rows=[]
    times=(ts-ts[0])*1e-6

    def image(i):
        gray=cv2.imdecode(np.frombuffer(files[ids[i]].read_bytes(),np.uint8),0)
        if gray is None or gray.shape!=(cam['height'],cam['width']):
            raise ValueError(ids[i])
        return gray

    class Timeline(list):
        def match(self,frame,prior):
            if not self.reason:
                self.result={}
            else:
                plan=None if prior and prior.source=='eskf_wide' else boxes
                self.result=search.visual_row(frame,self.gray,refs,model,surface,cam,bounds,
                    prior=prior,tile_boxes=plan,adaptive=adaptive,merge_audit=[],**cfg['vision'])
            return self.result

        def __iter__(self):
            tracks=EMPTY
            last_key=-10*hz
            base_px,start_count=0.,0
            previous=None
            used=-1
            recovery=None
            initial=None
            for index,frame in enumerate(super().__iter__()):
                i=index*hz
                assert frame['frame']==ids[i] and frame['timestamp_us']==ts[i]
                if not i:
                    self.gray=image(0)
                    rows.append(dict(frame=ids[0],status='start'))
                row=rows[-1]
                key_pose=previous
                if variant in ('adaptive4','fused4','dual51','margin51','guard51','guard35') and recovery is not None:
                    key_pose=recovery[0]
                self.reason=trigger(i,hz,last_key,key_pose,len(tracks),policy)
                if dual and i>hz:
                    self.reason=row['quality']['reason']
                    if variant in ('guard51','guard35') and i<=hz*loc.cfg.init_window_s:
                        self.reason='startup'
                start=perf_counter()
                if dual and not self.reason:
                    self.result={}
                    loc.step_fast('imu',int(ts[i]),times[i],imu,noise)
                else:
                    yield frame
                row.update(trigger=self.reason,map_ms=(perf_counter()-start)*1e3,
                           pairs=self.result.get('pairs_evaluated',0))
                state=loc.state
                if startup:
                    row.update(refits=loc.refit_count, rejected_refits=loc.refit_rejected_count)
                if state is None:
                    raise RuntimeError('Global initialization failed')
                if window is not None:
                    window.update(loc,self.result.get('camera_pose'),times[i],imu,ext,origin,row)
                row['body']=(state.p+origin).tolist()
                if relative:
                    row['velocity']=state.v.tolist()
                    if not i:
                        dense.append([int(ts[i]),*row['body'],*row['velocity']])
                before=view(state,ext,origin)
                pose=self.result.get('camera_pose')
                points=search.seeds.pop(ids[i],None)
                if pose and points is not None and abs(state.last-times[i])<1e-7 and (agrees(pose,before) or (i==0 and window is not None and window.start is not None)):
                    renewed=replenish(tracks,np.column_stack(points),pose,surface,cam,times[i])
                    if renewed is not tracks:
                        tracks=renewed
                        last_key=i
                        base_px,start_count=float(pose['median_px']),len(tracks)
                        row['anchor']=True
                        row['key_camera']=pose['enu_m']
                if i==0:
                    initial=(tracks.copy(),before)
                print(index,self.reason,len(tracks),row['pairs'],flush=True)
                if i==len(ids)-1:
                    break
                pred=state.clone()
                for j in range(i+1,i+hz+1):
                    if relative:
                        # Sample the propagated state on a uniform 200 Hz grid. A clone
                        # avoids changing integration boundaries in the 30 Hz trial.
                        probe=pred.clone()
                        while (len(dense)*5000)<int(ts[j]-ts[0]):
                            offset=len(dense)*5000
                            if offset*1e-6>probe.t:
                                probe.predict(imu,offset*1e-6,noise)
                            elif abs(probe.t-offset*1e-6)>1e-9:
                                raise RuntimeError('Dense grid out of order')
                            dense.append([int(ts[0])+offset,*(probe.p+origin),*probe.v])
                        prior_tracks=tracks
                    pred.predict(imu,times[j],noise)
                    now=view(pred,ext,origin)
                    gray=image(j)
                    start=perf_counter()
                    incoming=len(tracks)
                    tracks,previous,reason=follow(self.gray,gray,tracks,before,now,surface,cam,bounds,times[j])
                    r=dict(frame=ids[j],status=reason,n=len(tracks),input_points=incoming,
                           tracking_ms=(perf_counter()-start)*1000)
                    if previous:
                        r['camera']=previous['enu_m']
                    recovery=None
                    if variant!='a3' and not previous and reason in ('geometry','median','raw_inliers','inliers'):
                        from experiments.rc9a4 import recover,partial
                        recovery=recover(tracks,now,surface,cam,bounds)
                        if recovery is not None:
                            pose,mask,axes,values,depth=recovery
                            r.update(constrained=pose['enu_m'],support=pose['inliers'],
                                     rank=len(values),residual_px=pose['median_px'])
                            if variant in ('adaptive4','fused4','dual51','margin51','guard51','guard35'):
                                tracks=tracks[mask]
                            if (variant in ('fused4','dual51','margin51','guard51','guard35') and used!=last_key and times[j]>loc.cfg.init_window_s
                                    and times[j]-pred.last>1 and j%hz):
                                if partial(pred,pose['enu_m']-now['enu_m'],axes,values,depth,ext):
                                    loc.state=pred.clone()
                                    loc.buffer.record(loc.state)
                                    used=last_key
                                    r['partial']=True
                        r['tracking_ms']=1000*(perf_counter()-start)
                    if dual:
                        candidate=previous if recovery is None else recovery[0]
                        r['quality']=quality(j-last_key,hz,base_px,start_count,candidate,tracks,
                                             limit=3.5 if variant in ('margin51','guard35') else 4.)
                    if j==round(.1*hz) and len(tracks)>=MIN_INLIERS:
                        dv=bootstrap(initial[0],tracks,initial[1],now,surface,cam,times[j])
                        if dv is not None:
                            pred.v[:2]+=dv
                            pred.p[:2]+=dv*times[j]
                            loc.state=pred.clone()
                            loc.buffer.record(loc.state)
                            r['initial_dv']=dv.tolist()
                            if window is not None:
                                window.boot(pred)
                    if relative:
                        if position:
                            weight = weight_at(schedule,times[j],loc.cfg.init_window_s) if startup else 1.
                            if (not startup and times[j]<=loc.cfg.init_window_s) or weight==0:
                                update=dict(reason='initialization')
                            elif j%hz==0:
                                update=dict(reason='map_epoch')
                            elif recovery_trial and recovery is not None and reason in MODES[variant]:
                                update=recover_update(pred,pose['enu_m']-now['enu_m'],ext,
                                                      hz,depth,axes,variant,reason)
                                if update['reason']=='accepted':
                                    loc.state=pred.clone()
                                    loc.buffer.record(loc.state)
                            elif previous is None:
                                update=dict(reason='no_pnp')
                            else:
                                update=correct_position(pred,previous['enu_m']-now['enu_m'],ext,hz,weight=weight)
                                if startup:
                                    update['weight']=weight
                                if update['reason']=='accepted':
                                    if refit_trial and times[j]<=loc.cfg.init_window_s:
                                        loc.remember(times[j],previous['enu_m'])
                                    loc.state=pred.clone()
                                    loc.buffer.record(loc.state)
                            r['position_update']=update
                        elif j<=round(.1*hz):
                            r['flow_update']=dict(reason='initialization')
                        else:
                            obs,why=velocity_residual(prior_tracks,tracks,before,now,surface,cam,times[j]-times[j-1])
                            r['flow_update']=dict(reason=why)
                            if obs is not None and variant!='bcontrol':
                                r['flow_update']=apply_velocity(pred,obs,velocity_only=variant=='bonly')
                                if r['flow_update']['reason']=='accepted':
                                    loc.state=pred.clone()
                                    loc.buffer.record(loc.state)
                        r['velocity']=pred.v.tolist()
                    r['body']=(pred.p+origin).tolist()
                    rows.append(r)
                    before=view(pred,ext,origin)
                    self.gray=gray
    timeline=Timeline(frames)
    start=perf_counter()
    with patch.object(g.fv,'_run_search',search.search_extra):
        jobs,_=g.replay(timeline,timeline.match,loc,imu,noise,ext,origin,0.,
                        adaptive_feedback=adaptive.auto_geometry)
    runtime=perf_counter()-start
    dispatched=rows[::hz]
    if dual:
        for row in dispatched:
            row['map_result']='skipped'
        dispatched=[r for r in dispatched if r['trigger']]
    for row,job in zip(dispatched,jobs,strict=True):
        row['map_result']=job['result'] if row['trigger'] else 'skipped'
    ins=cache/'long_assets'/f'ins-slice-{case}.csv'
    if g.fingerprint(ins)!=base['reference_hash']:
        raise ValueError('Reference mismatch')
    text=ins.read_text('ascii')
    transform=height_transform(OLD/GEOID_NAME)
    cameras=reference_at_keyframes(text,ts,ext,transform)[0]
    lon,lat,_,height,_=ins_at_camera_times(text,ts)
    truth=np.column_stack(transform.transform(lon,lat,height,errcheck=True))
    err=np.array([r['body'] for r in rows])-truth
    ce=[]
    extra=[]
    for j,row in enumerate(rows):
        row.update(timestamp_us=int(ts[j]),error_enu=err[j].tolist())
        if 'constrained' in row:
            extra.append(row['constrained']-cameras[j])
            row['conditional_error_m']=float(np.linalg.norm(extra[-1]))
        if 'camera' in row:
            ce.append(row['camera']-cameras[j])
            row['camera_error_m']=float(np.linalg.norm(ce[-1]))
    summary=dict(hz=hz,policy=policy,frames=len(rows),nav=scores(err),key_times=scores(err[::hz]),
                 track=scores(np.array(ce)) if ce else None,wall_s=runtime,
                 anchors=sum(r.get('anchor',False) for r in rows),
                 searches=sum(bool(r.get('trigger')) for r in rows),
                 pairs=sum(r.get('pairs',0) for r in rows),cache=True)
    folder=OUT
    if variant!='a3':
        folder=OUT.parent/('rc9a51' if dual else 'rc9a4')
        summary.update(variant=variant,partial=sum(bool(r.get('partial')) for r in rows),
                       constrained=scores(np.array(extra)) if extra else None,
                       overall=scores(np.array(ce+extra)) if ce or extra else None)
    if relative:
        from collections import Counter
        folder=OUT.parent/('rc9c' if position else 'rc9b')
        if startup:
            folder=OUT.parent/'rc9d1'
            summary.update(start_s=START[schedule],refit_window_s=loc.cfg.init_window_s,
                           refits=loc.refit_count, ramp=variant=='d1d')
            if refit_trial:
                folder=OUT.parent/'rc9d11'
                summary.update(refit_events=loc.events,refit_enabled=loc.cfg.enable_refit)
            if recovery_trial:
                folder=OUT.parent/'rc9d2'
                summary['recovered']=dict(Counter(r['position_update']['recovered_from']
                    for r in rows[1:] if r['position_update']['reason']=='accepted'
                    and 'recovered_from' in r['position_update']))
        kind='position' if position else 'flow'
        summary[kind]=dict(Counter(r[kind+'_update']['reason'] for r in rows[1:]))
        if int(ts[-1]-ts[0])==5000*len(dense):
            dense.append([int(ts[-1]),*rows[-1]['body'],*rows[-1]['velocity']])
    if long_case and seconds+1<len(read(data/'inputs.json')['camera']['frames']):
        print('Prefix only',seconds,'s',summary['nav'],'end error ENU',err[-1],
              '3D',np.linalg.norm(err[-1]),'pair misses',model.misses,flush=True)
        return rows
    print(summary)
    if long_case:
        folder=OUT.parent/'rc9_long'
        summary.update(case=case,delay_s=0.,pair_hits=model.hits,pair_misses=model.misses)
    if output_dir is not None:
        folder=output_dir
    if window is not None:
        summary.update(experiment=window.name,known_start=window.start is not None)
    folder.mkdir(exist_ok=True)
    suffix='' if variant=='a3' else '_'+variant
    path=folder/f'water_{seconds}s_{hz}hz_{policy}{suffix}.json'
    if long_case:
        path=folder/f'{case}_{hz}hz_{policy}{suffix}.json'
    if relative:
        np.save(path.with_suffix('.npy'),np.asarray(dense,float))
    path.write_text(json.dumps(dict(summary=summary,rows=rows),indent=2,allow_nan=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--hz',type=int,choices=(10,25,30,50),default=30)
    p.add_argument('--policy',choices=('fixed','adaptive'),default='adaptive')
    p.add_argument('--seconds',type=int,choices=range(1,32),default=31)
    p.add_argument('--variant',choices=('a3','shadow4','adaptive4','fused4','dual51','margin51','guard51','guard35'),default='a3')
    run(**vars(p.parse_args()))
