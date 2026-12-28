"""Water RC9-A2: fixed RC8 map observations, 10 Hz flow and ESKF. Run as a module."""
from copy import deepcopy
from time import perf_counter
import json
import cv2
import numpy as np
from experiments.rc9a import prepare, read, source, g, CACHE, OUT, OLD, GEOID_NAME, height_transform, reference_at_keyframes
from experiments.rc9_tracking import support, MIN_INLIERS, _solve_pnp_attempt
from lab.ltc.ltc_flight_overview import ins_at_camera_times
from trailfix.core.filter import log_so3

CASE = 'water_long_31s'
HZ = 10
EMPTY = np.empty((0, 5))


def view(state, ext, origin):
    return dict(enu_m=state.p+origin+state.r@ext[:3,3], r_world_camera=state.r@ext[:3,:3])


def agrees(candidate, predicted):
    dp = np.linalg.norm(candidate['enu_m']-predicted['enu_m'])
    dr = np.linalg.norm(log_so3(predicted['r_world_camera'].T@candidate['r_world_camera']))
    return bool(dp <= 12 and dr <= np.deg2rad(1.5))


def project(xyz, pose, cam):
    pts=(xyz-pose['enu_m'])@pose['r_world_camera']
    return cv2.projectPoints(pts,np.zeros(3),np.zeros(3),np.array(cam['K'],float),
                             np.array(cam['dist'],float))[0].reshape(-1,2)


def follow(old, gray, tracks, before, now, surface, cam, bounds, t):
    tracks=tracks[t-tracks[:,4] <= 3.001]
    if not len(tracks):
        return EMPTY,None,'empty'
    heights,valid=surface.heights(tracks[:,2:4])
    tracks=tracks[valid]
    if not len(tracks):
        return EMPTY,None,'outside'
    xyz=np.column_stack((tracks[:,2:4],heights))
    a=np.ascontiguousarray(tracks[:,:2],np.float32)
    guess=np.float32(a+project(xyz,now,cam)-project(xyz,before,cam))
    params=dict(winSize=(31,31),maxLevel=4,flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    b,ok,_=cv2.calcOpticalFlowPyrLK(old,gray,a,guess,**params)
    back,rev,_=cv2.calcOpticalFlowPyrLK(gray,old,b,a.copy(),**params)
    mask=(ok.ravel() & rev.ravel()).astype(bool)
    mask &= np.linalg.norm(back-a,axis=1)<=1
    mask &= ((b>=0)&(b<gray.shape[::-1])).all(axis=1)
    kept=np.column_stack((b[mask],tracks[mask,2:]))
    if len(kept)<MIN_INLIERS:
        return kept,None,'few'
    attempt=_solve_pnp_attempt(kept[:,:2],kept[:,2:4],surface,cam,bounds,
                               compute_info=True,dsm_sigma_m=1.5)
    if attempt.pose is None:
        return kept,None,attempt.reason
    pose=g.fv._pose_dict(attempt.pose)
    if not agrees(pose,now):
        return kept,None,'innovation'
    good=np.linalg.norm(project(xyz[mask],pose,cam)-kept[:,:2],axis=1)<=8
    return kept[good],pose,'ok'


def replenish(tracks,pairs,pose,surface,cam,t):
    add=support(pairs,pose,surface,cam)
    if len(add)<MIN_INLIERS:
        return tracks
    # Replace duplicates with fresh observations, preserve other surviving tracks.
    for start,scale in ((0,4.),(2,1.)):
        keys={tuple(x) for x in np.floor(add[:,start:start+2]/scale)}
        tracks=tracks[[tuple(x) not in keys for x in np.floor(tracks[:,start:start+2]/scale)]]
    return np.vstack((np.column_stack((add,np.full(len(add),t))),tracks))[:512]


def bootstrap(first, current, before, now, surface, cam, dt):
    """First image pair only. Compare rays at the same DSM height, removing IMU rotation."""
    lookup={tuple(r[2:4]):r[:2] for r in first}
    if len(current)<MIN_INLIERS or not .08<dt<.12:
        return None
    old=np.array([lookup[tuple(r[2:4])] for r in current])
    z,valid=surface.heights(current[:,2:4])
    if len(z)<MIN_INLIERS:
        return None
    def intercept(uv,pose):
        uv=cv2.undistortPoints(uv[valid].reshape(-1,1,2),np.array(cam['K'],float),
                               np.array(cam['dist'],float)).reshape(-1,2)
        rays=np.column_stack((uv,np.ones(len(uv))))@pose['r_world_camera'].T
        return pose['enu_m'][:2]+rays[:,:2]*((z-pose['enu_m'][2])/rays[:,2])[:,None]
    v=(intercept(old,before)-intercept(current[:,:2],now))/dt
    center=np.median(v,axis=0)
    inliers=np.linalg.norm(v-center,axis=1)<5.
    if inliers.sum()<max(MIN_INLIERS,.6*len(v)) or not np.linalg.norm(center)<70:
        return None
    return np.median(v[inliers],axis=0)


def fuse(state, pose, ext, origin):
    fix=g.body_fix(pose,state.t,ext,origin)
    info=g.body_info_from_quality(pose,fix.r,ext)
    if info is None:
        return False
    # Limit repeated evidence from the same map, with additional floor on uncertainty.
    effective=np.linalg.solve(np.eye(6)+info@np.diag([9.]*3+[np.deg2rad(.5)**2]*3),info)/HZ
    last=state.last
    ok=state.correct_information(fix,effective,min_dof=.05)[0]
    state.last=last
    return bool(ok)


def replay(files,ts,base,data,cam,ext,bounds,surface,bank,mode):
    origin=np.array([*bounds[:2],0.])
    imu=g.load_imu(data/'imu.csv',int(ts[0]))
    noise=g.imu_noise(read(data/'imu_noise.json'))
    loc=g.VelocityRefitOnlineLocalizer(g.RefitOnlineConfig(**base['config']['fusion']))
    output=[]
    ids=list(files)
    frames=[deepcopy(j['visual']) for j in base['jobs']]
    times=(ts-ts[0])*1e-6
    def image(i):
        frame=cv2.imdecode(np.frombuffer(files[ids[i]].read_bytes(),np.uint8),0)
        if frame is None or frame.shape!=(cam['height'],cam['width']):
            raise ValueError(ids[i])
        return frame

    class Timeline(list):
        def __iter__(self):
            tracks=EMPTY
            old=None
            for k,frame in enumerate(super().__iter__()):
                i=k*HZ
                assert frame['timestamp_us']==ts[i] and frame['frame']==ids[i]
                yield frame  # geofusion delivers this map observation before resuming
                state=loc.state
                if state is None:
                    raise RuntimeError('Requires initialized water replay')
                row=dict(frame=ids[i],body=(state.p+origin).tolist(),status='key')
                output.append(row)
                if i==len(ts)-1:
                    break
                if mode!='baseline' and (mode!='start' or i==0):
                    if old is None:
                        old=image(i)
                    before=view(state,ext,origin)
                    pose=frame.get('camera_pose')
                    key=str(ids[i])
                    # Only seed from current accepted fixes, never use future decisions.
                    if abs(state.last-times[i])<1e-7 and pose and key in bank:
                        row['anchor_ok']=agrees(pose,before)
                        if row['anchor_ok']:
                            tracks=replenish(tracks,bank[key],pose,surface,cam,times[i])
                pred=state.clone()
                for j in range(i+1,i+HZ+1):
                    pred.predict(imu,times[j],noise)
                    entry=dict(frame=ids[j],status='imu')
                    if mode!='baseline' and (mode!='start' or j==1):
                        gray=image(j)
                        start=perf_counter()
                        now=view(pred,ext,origin)
                        previous=tracks
                        tracks,fix,why=follow(old,gray,tracks,before,now,surface,cam,bounds,times[j])
                        entry.update(status=why,n=len(tracks),tracking_ms=1000*(perf_counter()-start))
                        if j==1 and mode in ('start','combined'):
                            dv=bootstrap(previous,tracks,before,now,surface,cam,times[j])
                            if dv is not None:
                                pred.v[:2]+=dv
                                pred.p[:2]+=dv*times[j]
                                loc.state=pred.clone()
                                loc.buffer.record(loc.state)
                                entry['initial_dv_mps']=dv.tolist()
                        if fix is not None:
                            entry['camera']=fix['enu_m']
                            if mode in ('fusion','combined') and j<i+HZ and times[j]>loc.cfg.init_window_s:
                                if fuse(pred,fix,ext,origin):
                                    loc.state=pred.clone()
                                    loc.buffer.record(loc.state)
                                    entry['fused']=True
                        before=view(pred,ext,origin)
                        old=gray
                    if j<i+HZ:
                        entry['body']=(pred.p+origin).tolist()
                        output.append(entry)
                    elif mode!='baseline' and (mode!='start' or i==0):
                        # Save the incoming track before applying the next absolute map fix.
                        entry.pop('frame')
                        output[-1]['next_key_track']=entry
    jobs,xy=g.replay(Timeline(frames),lambda row,prior:row,loc,imu,noise,ext,origin,0.)
    if mode in ('baseline','tracking'):
        np.testing.assert_allclose(xy,base['positions'],rtol=0,atol=1e-6)
    for r,job in zip(output[::HZ],jobs,strict=True):
        r['map_result']=job['result']
    for j in range(HZ,len(ts),HZ):
        if 'next_key_track' in output[j-1]:
            output[j].update(output[j-1].pop('next_key_track'))
    return output


def scores(err):
    d=np.linalg.norm(err,axis=1)
    h=np.linalg.norm(err[:,:2],axis=1)
    return dict(count=len(d),enu_rmse=np.sqrt(np.mean(err**2,axis=0)).tolist(),
        rmse=float(np.sqrt(np.mean(d**2))),peak=float(max(d)),p95=float(np.percentile(d,95)),
        cep=np.percentile(h,[50,95]).tolist(),hits=[int(sum(d<=x)) for x in (5,10,25)])


def main():
    cv2.setNumThreads(1)
    files,ts=prepare(CASE,HZ)
    data=CACHE/CASE
    base=read(source(CASE))
    for name,digest in base['inputs'].items():
        if g.fingerprint(data/name)!=digest:
            raise ValueError(name)
    info=read(data/'map.json')
    bounds=tuple(info['bounds_m'])
    cam=read(data/'camera.json')
    ext=np.array(read(data/'extrinsics.json')['T_bc'])
    surface=g.MapStore(data/'ortho.tif',data/'dsm.tif',expected_crs=g.MAP_CRS,
        expected_bounds=bounds,expected_ortho_sha256=info['ortho']['sha256'],
        expected_dsm_sha256=info['dsm']['sha256'],cache_dir=OUT/'tiles'/CASE).load_surface()
    import argparse
    choices=('baseline','tracking','fusion','start','combined')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=choices,action='append')
    for mode in parser.parse_args().mode or choices:
        with np.load(OUT/(CASE+'.npz')) as bank:
            assert str(bank['baseline'])==g.fingerprint(source(CASE))
            rows=replay(files,ts,base,data,cam,ext,bounds,surface,bank,mode)
        ins=CACHE/'long_assets'/f'ins-slice-{CASE}.csv'
        assert g.fingerprint(ins)==base['reference_hash']
        text=ins.read_text('ascii')
        transform=height_transform(OLD/GEOID_NAME)
        cameras=reference_at_keyframes(text,ts,ext,transform)[0]
        lon,lat,_,height,_=ins_at_camera_times(text,ts)
        truth=np.column_stack(transform.transform(lon,lat,height,errcheck=True))
        errors=np.array([r['body'] for r in rows])-truth
        ce=[]
        for j,r in enumerate(rows):
            r.update(timestamp_us=int(ts[j]),error_enu=errors[j].tolist())
            if 'camera' in r:
                ce.append(r['camera']-cameras[j])
                r['camera_error_m']=float(np.linalg.norm(ce[-1]))
        result=dict(nav=scores(errors),key=scores(errors[::HZ]),updates=sum(r.get('fused',False) for r in rows),
                    visual=scores(np.array(ce)) if ce else None)
        print(mode,result,flush=True)
        (OUT/f'a2_{mode}.json').write_text(json.dumps(dict(summary=result,rows=rows),allow_nan=False,indent=2))


if __name__=='__main__':
    main()
