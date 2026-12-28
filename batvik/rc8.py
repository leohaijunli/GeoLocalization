"""Båtvik RC8 zero-delay replay. Only score() reads AHRS3."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from experiments.rc6 import load_maps
from experiments.rc73 import Adaptive
from experiments import geofusion as g
from batvik.dataset import Batvik, reference_xy, table
from trailfix.core.filter import IMU
from trailfix.core.matcher import extract_reference_tiles
from lab.ltc.ltc_attention import GeometricAttention, VelocityAttention
from lab.ltc.ltc_bootstrap import MatchRecorder, TemporalRecovery
from lab.ltc.ltc_window import MapWindow

BASE = g.ROOT/"configs/rc8_navigation.json"
TIMELINE = "camera/image_timestamps.csv"
SENSOR = "gimbal/realtime_data_custom.csv"


def prepare(seq, indices, calibration):
    times, gyro, acc = seq.gimbal_imu()
    if len(times)<2:
        raise ValueError("Need at least two IMU samples")
    if calibration["frame"] != "gimbal_imu":
        raise ValueError("Expected gimbal IMU rigidly attached to camera")
    ext = np.asarray(calibration["T_ic"],float)
    rot = ext[:3,:3] if ext.shape==(4,4) else None
    if (rot is None or not np.isfinite(ext).all() or not np.allclose(ext[3],[0,0,0,1])
            or not np.allclose(rot.T@rot,np.eye(3),atol=1e-6) or np.linalg.det(rot)<0):
        raise ValueError("Invalid camera to IMU transform")
    offset = calibration["imu_to_camera_us"]
    if type(offset) is not int:
        raise ValueError("Clock offset must be integer microseconds")
    times = times+offset
    first,last = seq.stamps[indices[0]],seq.stamps[indices[-1]]
    if first<times[0] or last>times[-1]:
        raise ValueError("IMU does not cover selected frames")
    lo = times.searchsorted(first,side="right")-1
    hi = min(len(times),max(lo+2,times.searchsorted(last)+1))
    t = (times[lo:hi]-first)*1e-6
    # Enforce the acquisition interval on the sensor clock before drift correction.
    if len(t)>1 and np.diff(t).max()/seq.clock_info["rate"]>.010001:
        raise ValueError("IMU gap exceeds frozen RC8 10 ms limit")
    imu = IMU(t,np.column_stack((gyro,acc))[lo:hi])
    return imu,g.imu_noise(calibration["noise"]),ext


def navigate(seq, indices, maps, sensors, matcher):
    cfg = json.loads(BASE.read_bytes())["config"]
    gray_map, affine, surface, bounds = maps
    imu, noise, ext = sensors
    camera = seq.camera
    frames = [seq.frames[i] for i in indices]
    origin = np.array([*bounds[:2],0.])
    fv = g.fv
    refs = extract_reference_tiles(gray_map,affine,matcher,fv.TILE_METERS,fv.STRIDE_METERS,fv.TILE_MODEL_PX)
    if not refs:
        raise ValueError("No tiles")
    boxes = g.tile_bounds(gray_map.shape,affine,fv.TILE_METERS,fv.STRIDE_METERS)
    search = Adaptive(matcher,"fast")
    search.image,search.affine = gray_map,affine
    if any(cfg["map_view"][k]!=v for k,v in search.settings.items()):
        raise ValueError("RC8 settings changed")
    boundary = None
    adaptive = fv.AdaptiveAcceptance(**cfg["acceptance"])
    loc = g.VelocityRefitOnlineLocalizer(g.RefitOnlineConfig(**cfg["fusion"]))
    attention = None
    if cfg.get("structure", {}).get("attention"):
        attention = GeometricAttention(imu,ext,noise,loc.cfg.max_prior_age_s,
            ambiguous_only=cfg["structure"]["attention"]=="ambiguous")
    recovery = None
    if cfg.get("structure", {}).get("temporal"):
        recovery = TemporalRecovery(imu,ext,surface,camera,bounds,
                                    cfg["vision"]["minimum_inliers"],loc.cfg,
                                    cfg["vision"]["dsm_sigma_m"])

    flow = None
    if cfg.get("structure", {}).get("flow"):
        flow = VelocityAttention(surface,camera,loc.cfg.init_window_s)

    window = None
    if cfg.get("structure", {}).get("window"):
        window = MapWindow(imu,noise,ext,origin,surface,camera,loc.cfg.init_window_s,
                           cfg["vision"]["dsm_sigma_m"],partial=cfg["structure"].get("subspace",False))

    def match(row, prior):
        gray = seq.image(row["frame"])
        audit = []
        search_boxes = None if prior and prior.source == "eskf_wide" else boxes
        detector = MatchRecorder(matcher) if recovery else matcher
        result = fv.visual_row(row, gray, refs, detector, surface, camera, bounds,
                             prior=prior, tile_boxes=search_boxes, adaptive=adaptive,
                             boundary=boundary, merge_audit=audit, **cfg["vision"])
        result["merge_audit"] = audit
        if window:
            if (loc.state is not None and prior is not None and result["status"]=="no_match"
                    and not result.get("candidates")):
                updated,result["window"] = window.collect(detector.groups,loc.state)
                if updated is not None:
                    result["_window_state"] = updated
            else:
                window.frames.clear()
        if flow and loc.state is not None:
            state = loc.state
            position = state.p + state.r @ ext[:3,3] + origin
            obs,record = flow.observe(state.t, gray, position, state.r @ ext[:3,:3],
                state.v, state.cov[3:6,3:6], state.t-state.last>0 and result["status"]=="no_match")
            result["flow"] = record
            if obs is not None:
                if window:
                    window.frames.clear()
                result["vo_obs"] = [a.tolist() for a in obs]
        if recovery:
            t = (row["timestamp_us"] - frames[0]["timestamp_us"]) * 1e-6
            if attention and not attention.ambiguous_only:
                attention.update(result,t,prior,adaptive.prior_chi2)
            recovery.update(result,t,detector.groups,prior,adaptive,loc.state is not None)
            if attention and attention.ambiguous_only:
                attention.update(result,t,prior,adaptive.prior_chi2)

        return result

    with patch.object(fv,"visual_row",search.visual_row), patch.object(fv,"_run_search",search.search_extra):
        jobs, positions = g.replay(frames,match,loc,imu,noise,ext,origin,0.,cfg["scale"],
            visual_prior=cfg["feedback"]["enabled"],adaptive_feedback=adaptive.auto_geometry)
    rows = [dict(frame=f["frame"], timestamp_us=f["timestamp_us"], xy_m=p,
                 result=j["result"], visual=j["visual"]["status"],
                 pairs=j["visual"]["pairs_evaluated"], image_sha256=g.fingerprint(seq.images[f["frame"]]))
            for f,j,p in zip(frames,jobs,positions,strict=True)]
    return dict(dataset="batvik", mode="RC8", crs="EPSG:3067", rows=rows,
                timeline_sha256=g.fingerprint(seq.root/TIMELINE), bounds=list(bounds),
                imu_sha256=g.fingerprint(seq.root/SENSOR), camera=camera, clock=seq.clock_info,
                config_sha256=g.fingerprint(BASE), models=matcher.model_sha256,
                ortho_sha256=g.fingerprint(seq.maps.ortho_path),dem_sha256=g.fingerprint(seq.maps.dsm_path))


def visual_probe(seq, indices, maps, model):
    """Independent RC8 cold starts. No reference, IMU, fusion or pose prior."""
    cfg = json.loads(BASE.read_bytes())["config"]
    gray, affine, surface, bounds = maps
    fv = g.fv
    refs = extract_reference_tiles(gray,affine,model,fv.TILE_METERS,fv.STRIDE_METERS,fv.TILE_MODEL_PX)
    gate = fv.AdaptiveAcceptance(**cfg["acceptance"])
    rows = []
    for i in indices:
        search = Adaptive(model,"fast")
        search.image,search.affine = gray,affine
        with patch.object(fv,"_run_search",search.search_extra):
            v = search.visual_row(seq.frames[i],seq.image(i),refs,model,surface,seq.camera,
                                  bounds,adaptive=gate,merge_audit=[],**cfg["vision"])
        rows.append(dict(frame=i,timestamp_us=int(seq.stamps[i]),camera_pose=v["camera_pose"],
                         status=v["status"],pairs=v["pairs_evaluated"],inliers=v["max_pnp_inliers"],
                         max_matches=v["max_pairs"],extra_view=v["extra_view"],
                         image_sha256=g.fingerprint(seq.images[i])))
        print(i,v["status"],v["max_pairs"],v["max_pnp_inliers"],flush=True)
    return dict(dataset="batvik",mode="RC8_visual_only",crs="EPSG:3067",rows=rows,
                timeline_sha256=g.fingerprint(seq.root/TIMELINE),bounds=list(bounds),
                config_sha256=g.fingerprint(BASE),models=model.model_sha256,
                ortho_sha256=g.fingerprint(seq.maps.ortho_path),dem_sha256=g.fingerprint(seq.maps.dsm_path))


def score(root, pred):
    if (pred["dataset"],pred["mode"],pred["crs"])!=("batvik","RC8","EPSG:3067"):
        raise ValueError("Expected RC8 Batvik navigation output")
    if pred["timeline_sha256"]!=g.fingerprint(root/TIMELINE):
        raise ValueError("Flight mismatch")
    stamps,_ = table(root/TIMELINE,"timestamp [s]")
    rows = pred["rows"]
    ts = [r["timestamp_us"] for r in rows]
    if not ts or min(np.diff(ts),default=1)<=0 or any(
            not 0<=r["frame"]<len(stamps) or stamps[r["frame"]]!=r["timestamp_us"] for r in rows):
        raise ValueError("Invalid frame timeline")
    truth = reference_xy(root,ts)
    errors = []
    for row,xy in zip(rows,truth,strict=True):
        if row["xy_m"] is None:
            errors.append(None)
            continue
        p = np.asarray(row["xy_m"],float)
        if p.shape!=(2,) or not np.isfinite(p).all():
            raise ValueError("Invalid prediction")
        errors.append(float(np.linalg.norm(p-xy)))
    valid = [x for x in errors if x is not None]
    return dict(metric="gimbal_imu_xy_vs_AHRS3_m", queries=len(ts), outputs=len(valid),
                availability=len(valid)/len(ts), within10_all=sum(x<=10 for x in valid)/len(ts),
                rmse_m=float(np.sqrt(np.mean(np.square(valid)))) if valid else None,
                max_m=max(valid,default=None), p95_m=float(np.percentile(valid,95)) if valid else None,
                errors_m=errors, pairs=sum(r["pairs"] for r in rows),
                reference_sha256=g.fingerprint(root/"mavlink/AHRS3.csv"))


def inspect_flight(root):
    """Map-free, reference-free audit before choosing a run."""
    seq = Batvik(root,root/"unused_ortho",root/"unused_dem")
    times,gyro,acc = seq.gimbal_imu()
    if len(times)<2 or len(seq.frames)<2:
        raise ValueError("Need at least two sensor samples and frames")
    sizes = {}
    for path in seq.images:
        gray = cv2.imdecode(np.frombuffer(path.read_bytes(),np.uint8),cv2.IMREAD_GRAYSCALE)
        if gray is None or gray.shape[1]*540!=gray.shape[0]*960:
            raise ValueError(f"Invalid image {path.name}")
        size = f"{gray.shape[1]}x{gray.shape[0]}"
        sizes[size] = sizes.get(size,0)+1
    dt = np.diff(times)
    return dict(frames=len(seq.frames), sizes=sizes, duration_s=float(np.ptp(seq.stamps)/1e6),
                camera_gap_ms=(np.percentile(np.diff(seq.stamps),[0,50,100])/1000).tolist(),
                samples=len(times),clock=seq.clock_info, imu_mean_hz=float(1e6/dt.mean()),
                imu_gap_over_10ms=int(np.count_nonzero(dt/seq.clock_info["rate"]>10001)),
                covered_before_offset=int(((seq.stamps>=times[0])&(seq.stamps<=times[-1])).sum()),
                median_acc_norm=float(np.median(np.linalg.norm(acc,axis=1))),
                median_gyro_norm=float(np.median(np.linalg.norm(gyro,axis=1))),
                timeline_sha256=g.fingerprint(root/TIMELINE),imu_sha256=g.fingerprint(root/SENSOR))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["inspect","check","visual","run","score"])
    p.add_argument("root",type=Path)
    for key in ("ortho","dem","models","calibration","predictions","out"):
        p.add_argument("--"+key,type=Path)
    p.add_argument("--bounds",nargs=4,type=float)
    p.add_argument("--start",type=int,default=0)
    p.add_argument("--limit",type=int)
    p.add_argument("--stride",type=int,default=1)
    a = p.parse_args()
    if a.out and a.out.exists():
        p.error("Choose a new output file")
    if a.action=="inspect":
        result = inspect_flight(a.root)
    elif a.action=="score":
        if not a.predictions:
            p.error("Missing --predictions")
        pred = json.loads(a.predictions.read_bytes())
        if pred.get("mode")=="RC8_visual_only":
            from experiments.rc6 import score as score_camera
            result = score_camera(a.root,pred)
            result["mode"] = pred["mode"]
        else:
            result = score(a.root,pred)
    else:
        if not (a.ortho and a.dem and a.bounds):
            p.error("Provide --ortho --dem --bounds WEST SOUTH EAST NORTH")
        if a.action=="run" and not (a.out and a.calibration and a.models):
            p.error("Provide --models --calibration --out")
        if a.action=="visual" and not (a.out and a.models):
            p.error("Provide --models --out")
        seq = Batvik(a.root,a.ortho,a.dem)
        if not 0<=a.start<len(seq.frames) or a.stride<1 or (a.limit is not None and a.limit<1):
            p.error("Invalid selection")
        indices = range(a.start,len(seq.frames),a.stride)[:a.limit]
        if a.limit and len(indices)!=a.limit:
            p.error("Requested more frames than available")
        maps = load_maps(seq,a.bounds)
        if min(maps[0].shape)*maps[1].a<g.fv.TILE_METERS:
            p.error("Map smaller than one RC8 tile")
        if a.action in ("visual","run"):
            cv2.setNumThreads(1)
            cv2.ocl.setUseOpenCL(False)
            model = g.RaCoAlikedLightGlueMatcher(a.models,1,device="cpu")
            if model.model_sha256!=json.loads((BASE.parent/"rc6_navigation.json").read_bytes())["models"]:
                raise ValueError("Model mismatch")
        if a.action=="visual":
            result = visual_probe(seq,indices,maps,model)
        else:
            times,_,_ = seq.gimbal_imu()
            result = dict(frames=len(indices), image_shape=seq.image(indices[0]).shape,
                camera_us=[int(seq.stamps[i]) for i in (indices[0],indices[-1])],
                imu_us=[int(times[0]),int(times[-1])],max_gap_us=int(np.diff(times).max()),
                clock=seq.clock_info,calibrated=bool(a.calibration))
        if a.calibration and a.action!="visual":
            sensors = prepare(seq,indices,json.loads(a.calibration.read_bytes()))
        if a.action=="run":
            result = navigate(seq,indices,maps,sensors,model)
            result["calibration_sha256"] = g.fingerprint(a.calibration)
    data = json.dumps(result,allow_nan=False,indent=2)
    if a.out:
        a.out.parent.mkdir(exist_ok=True,parents=True)
        with a.out.open("x",encoding="utf8") as f:
            f.write(data)
        print(a.out)
    else:
        print(data)


if __name__=="__main__":
    main()
