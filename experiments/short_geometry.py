"""Short-clip geometry audit. No IMU reconstruction, no reference in camera fitting."""
from pathlib import Path
import csv
import json
import time
import zipfile
import ast
import cv2
import numpy as np
from lab.ltc.ltc_forest_score import parse_reference
from lab.ltc.io_utils import fingerprint
from trailfix.core import matcher as m

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "lab/ltc"
RES = DATA / "results"


def legacy():
    with zipfile.ZipFile(ROOT / "archive/legacy_baseline/core_original.zip") as z:
        src = ast.parse(z.read("trailfix/core/matcher.py"))
    src.body = [n for n in src.body if isinstance(n, ast.FunctionDef)
                and n.name in ("_skew", "pnp_information_matrix")]
    ns = dict(np=np, cv2=cv2, math=m.math, MAX_OBS_POS_SIGMA_M=m.MAX_OBS_POS_SIGMA_M)
    exec(compile(src, "archived_matcher", "exec"), ns)
    return ns["pnp_information_matrix"]


def fit_camera(pairs):
    # Infer a pinhole approximation from archived, unambiguous poses only.
    samples = []
    for points, pose in pairs:
        xyz = (points[:,2:] - pose["enu_m"]) @ np.asarray(pose["r_world_camera"])
        samples.append(np.c_[xyz[:,:2]/xyz[:,2:], points[:,:2]])
    x = np.vstack(samples)
    K = np.eye(3)
    for k in (0,1):
        K[k,k], K[k,2] = np.polyfit(x[:,k], x[:,2+k], 1)
    return K


def clip(path, rows, jobs):
    d = json.loads(path.read_bytes())
    case = d["case"]
    visual = RES / d["visual_file"]
    assert fingerprint(visual) == d["visual_sha256"]
    frames = json.loads(visual.read_bytes())["rows"]
    traj = json.loads((RES/f"ltc-robust-{case}-trajectories.json").read_bytes())["natural"]
    stamps = np.array([f["timestamp_us"] for f in frames])
    truth,_ = parse_reference((DATA/f"stage11_assets/ins-slice-{case}.csv").read_text("ascii"), stamps)
    data = list(zip(d["frames"], frames, traj, truth, strict=True))
    exact = {e["frame"]:(np.asarray(e["inlier_pairs"]), f["camera_pose"])
             for e,f,t,ref in data if e["exact"]}
    for e,f,t,ref in data:
        assert e["frame"] == f["frame"] == t["frame"] and f["timestamp_us"] == t["timestamp_us"]
        pts = np.asarray(e["inlier_pairs"])
        assert len(pts) == e["count"]
        K = fit_camera([v for k,v in exact.items() if k != e["frame"]])
        origin = pts[:,2:].mean(axis=0)
        xyz = np.ascontiguousarray(pts[:,2:] - origin)
        uv = np.ascontiguousarray(pts[:,:2])
        dist = np.zeros(5)
        r = dict(case=case, campaign=d["campaign"], frame=e["frame"], status=e["status"],
                 inliers=len(pts), fx=K[0,0], fy=K[1,1], raw_error_m=None,
                 refit_camera_to_body_ref_m=None, median_px=None, sigma_m=None, old_skip=None, new_skip=None, d2=None, logdet=None)
        if e["exact"]:
            p = f["camera_pose"]
            rcw = np.asarray(p["r_world_camera"]).T
            rv = cv2.Rodrigues(rcw)[0]
            tv = -rcw @ (p["enu_m"] - origin)
            error = np.asarray(t["visual_en_m"]) - ref
            r["raw_error_m"] = np.linalg.norm(error)
        else:
            ok,rv,tv = cv2.solvePnP(xyz,uv,K,dist)
            if not ok:
                rows.append(r)
                continue
        center = origin - cv2.Rodrigues(rv)[0].T @ tv.ravel()
        r["refit_camera_to_body_ref_m"] = np.linalg.norm(center[:2]-ref)
        args = xyz,uv,rv,tv,K,dist
        jobs.append(args)
        r["median_px"] = np.median(np.linalg.norm(cv2.projectPoints(xyz,rv,tv,K,dist)[0].reshape(-1,2)-uv,axis=1))
        info = m.pnp_information_matrix(*args,dsm_sigma_m=1.5)[0]
        C = m.horizontal_covariance(info)
        if C is not None:
            r["sigma_m"] = np.sqrt(np.linalg.eigvalsh(C)[-1])
        if e["exact"]:
            r["old_skip"] = len(pts)>=60
            r["new_skip"] = bool(r["old_skip"] and C is not None and r["sigma_m"]<=10)
            if C is not None:
                r["d2"] = error @ np.linalg.solve(C,error)
                r["logdet"] = np.linalg.slogdet(C)[1]
        rows.append(r)


def main():
    rows,jobs = [],[]
    for path in sorted(RES.glob("ltc-match-evidence-*.json")):
        clip(path,rows,jobs)
    old = legacy()
    new = m.pnp_information_matrix
    diffs = []
    for args in jobs:
        a,b = [fn(*args,dsm_sigma_m=1.5)[0] for fn in (old,new)]
        diffs.append(np.linalg.norm(a-b)/np.linalg.norm(a))
    timings = {old:[],new:[]}
    for i in range(6):
        for fn in ((old,new) if i%2 else (new,old)):
            tic = time.perf_counter()
            for args in jobs:
                fn(*args,dsm_sigma_m=1.5)
            timings[fn].append(1000*(time.perf_counter()-tic)/len(jobs))
    summary = dict(old_ms=float(np.median(timings[old])),new_ms=float(np.median(timings[new])),
                   maximum_relative_difference=float(max(diffs)),cases={})
    for case in sorted({r["case"] for r in rows}):
        all_rows = [r for r in rows if r["case"]==case]
        valid = [r for r in all_rows if r["d2"] is not None]
        train = [r for r in rows if r["campaign"]!=valid[0]["campaign"] and r["d2"] is not None]
        alpha2 = np.mean([np.mean([r["d2"] for r in train if r["case"]==k])
                          for k in sorted({r["case"] for r in train})])/2
        d2 = np.array([r["d2"] for r in valid])
        logdet = np.array([r["logdet"] for r in valid])
        summary["cases"][case] = dict(queries=len(all_rows), valid=len(valid),
            raw_rmse_m=np.sqrt(np.mean([r["raw_error_m"]**2 for r in valid])),
            old_skip=sum(r["old_skip"] for r in valid),new_skip=sum(r["new_skip"] for r in valid),
            scale=np.sqrt(alpha2),coverage=[int(sum(d2/s<=5.991465)) for s in (1,alpha2)],
            nll=[np.log(2*np.pi*s)+.5*np.mean(d2/s+logdet) for s in (1,alpha2)])
    out = ROOT/"runs/short_geometry"
    out.mkdir(exist_ok=True,parents=True)
    with (out/"frames.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    report = json.dumps(summary,indent=2,allow_nan=False)
    (out/"summary.json").write_text(report)
    print(report)


if __name__=="__main__":
    main()
