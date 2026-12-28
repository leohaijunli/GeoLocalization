"""Audit original 13 s clips and test the current soft gate on cached geometry.
No synthetic IMU, no replacement of unknown matches by reference coordinates.
"""
import csv
import json
from lab.ltc.io_utils import fingerprint
import cv2
import numpy as np
from experiments.short_geometry import ROOT, RES, DATA, fit_camera
from lab.ltc import ltc_forest_vision as fv
from lab.ltc.ltc_forest_cases import CASES
from lab.ltc.ltc_forest_score import frozen_rows, parse_reference, summarize
from trailfix.core.matcher import PnpAttempt, pnp_information_matrix, horizontal_covariance
from trailfix.core.types import Pose, PriorHint


def metric(errors):
    s = summarize(errors)
    return dict(outputs=s["outputs"], rmse=(s["horizontal_error_on_outputs"] or {}).get("rmse_m"),
                success10=s["within_m_all_samples"]["10"], fa25=sum(x is not None and x>25 for x in errors))


def audit():
    for p in sorted(RES.glob("ltc-*-scores.json")):
        if any(word in p.name for word in ("pnp10","robust","landmark")):
            continue
        doc = json.loads(p.read_bytes())
        case, visual, traj, stamps = frozen_rows(RES/doc["frozen_visual"]["file"],
            p.with_name(p.name.replace("scores","trajectories")),doc["frozen_trajectories_sha256"])
        items = doc["natural"]["rows"]
        assert len(items)==14 and abs(stamps[-1]-stamps[0]-13000000)<13000
        assert [(i["frame"],i["timestamp_us"]) for i in items]==[(i["frame"],i["timestamp_us"]) for i in visual["rows"]]
        metrics = {}
        for branch, key in (("visual","visual_en_m"),("fusion","vision_imu_en_m")):
            errors = [r["errors_m"][key] for r in items]
            m = metric(errors)
            metrics.update({branch+"_"+k:v for k,v in m.items()})
        yield dict(case=case.name, campaign=case.campaign, terrain=case.terrain.name,
                   first=case.first,last=case.last,queries=len(items),**metrics)


def make_pose(e, K, frozen):
    pts = np.asarray(e["inlier_pairs"])
    uv = np.ascontiguousarray(pts[:,:2])
    offset = pts[:,2:].mean(axis=0)
    xyz = np.ascontiguousarray(pts[:,2:]-offset)
    if frozen:
        R = np.asarray(frozen["r_world_camera"])
        rv = cv2.Rodrigues(R.T)[0]
        tv = -R.T @ (frozen["enu_m"]-offset)
    else:
        ok,rv,tv = cv2.solvePnP(xyz,uv,K,np.zeros(5))
        if not ok:
            return None,None
        R = cv2.Rodrigues(rv)[0].T
    center = offset - R @ tv.ravel()
    error = np.linalg.norm(uv-cv2.projectPoints(xyz,rv,tv,K,np.zeros(5))[0].reshape(-1,2),axis=1)
    keep = error <= fv.MAX_REPROJECT_PX
    if keep.sum()<fv.MIN_INLIERS:
        return None,None
    info,sigma,rank,spread = pnp_information_matrix(xyz[keep],uv[keep],rv,tv,K,np.zeros(5),dsm_sigma_m=1.5)
    hull = cv2.convexHull(uv[keep].astype("float32"))
    fraction = cv2.contourArea(hull)/(1600*1100)
    cells = np.unique(np.clip(np.floor(uv[keep]*3/[1600,1100]),0,2),axis=0)
    pose = Pose(center,R,int(keep.sum()),fraction,float(np.median(error[keep])),info,sigma,
                False,rank,spread,"soft")
    bounds = CASES[e["case"]].bounds
    valid = (bounds[0]<=center[0]<=bounds[2] and bounds[1]<=center[1]<=bounds[3] and
             R[2,2]<=-.60 and 65<center[2]-np.median(pts[keep,4])<850 and
             np.all((xyz[keep]@R[:,2]+tv.ravel()[2])>0))
    return pose,PnpAttempt(pose,pose.inliers,e["pairs"],e["count"],pose.median_px,
                           fraction,len(cells),False,bool(valid))


def gate(path, window):
    d = json.loads(path.read_bytes())
    name = d["case"]
    assert fingerprint(RES/d["visual_file"])==d["visual_sha256"]
    records = json.loads((RES/d["visual_file"]).read_bytes())["rows"]
    CASES[name].validate_timeline(records)
    config=json.loads((ROOT/"configs/geofusion.json").read_bytes())
    cfg=fv.AdaptiveAcceptance(**(config["acceptance"] | config["variants"]["auto"]["acceptance"]))
    history, fit, output = [],[],[]
    for e,f in zip(d["frames"],records,strict=True):
        assert e["frame"]==f["frame"]
        t=f["timestamp_us"]*1e-6
        old=f["camera_pose"]
        point = np.array(old["enu_m"]) if old else None
        mode=e["status"]
        if old:
            fit.append((np.asarray(e["inlier_pairs"]),old))
        if len(fit)>=2:
            K=fit_camera(fit)
            pose,attempt=make_pose(dict(e,case=name),K,old)
            if not old and mode=="no_match" and pose is not None and len(history)>=2:
                past = history[-window:]
                b = past[-1]
                X = np.array([[1.,a[0]-t] for a in past])
                weights = np.linalg.pinv(X)[0]
                pred = sum(w*a[1] for w,a in zip(weights,past))
                cov = sum(w*w*a[3] for w,a in zip(weights,past))
                prior=PriorHint(pred,b[2],cov_3x3=cov,source="two_visual_fixes")
                if t-b[0]<=config["fusion"]["max_horizon_s"] and t-b[0]<=8:
                    ok,_=fv._accept_soft_records([dict(pose=pose,attempt=attempt,tile=e["ref"])],prior,cfg)
                    if ok:
                        point=pose.easting_northing_height
                        mode="proxy_recovery"
            if point is not None and pose is not None:
                cov=horizontal_covariance(pose.info_6x6)
                if cov is not None:
                    C=np.eye(3)
                    C[:2,:2]=cov
                    history.append((t,point,pose.r_world_camera,C))
        output.append((f,point,mode))
    truth,_=parse_reference((DATA/"stage11_assets"/f"ins-slice-{name}.csv").read_text("ascii"),
                           np.array([f["timestamp_us"] for f in records]))
    for (f,point,mode),ref in zip(output,truth,strict=True):
        err=None if point is None else float(np.linalg.norm(point[:2]-ref))
        yield dict(case=name,frame=f["frame"],status=mode,
                   base_camera_error_m=err if f["camera_pose"] else None,proxy_camera_error_m=err)


def save(out,name,rows):
    with (out/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    out=ROOT/"runs/short13"
    out.mkdir(parents=True,exist_ok=True)
    old=list(audit())
    save(out,"historical13.csv",old)
    rows=[dict(r,history=window) for window in (2,3) for path in sorted(RES.glob("ltc-match-evidence-*.json")) for r in gate(path,window)]
    save(out,"gate_frames.csv",rows)
    report=[]
    for name in sorted({r["case"] for r in rows}):
        for method,window in [("base",2),("proxy",2),("proxy",3)]:
            m=metric([r[method+"_camera_error_m"] for r in rows if r["case"]==name and r["history"]==window])
            report.append(dict(case=name,method=method if method=="base" else f"cv{window}",**m))
    save(out,"gate_comparison.csv",report)
    print((out/"gate_comparison.csv").read_text())
    for r in rows:
        if r["status"]=="proxy_recovery":
            print(r)
