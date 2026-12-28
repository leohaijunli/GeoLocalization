"""Proxy test using spatial partitions of cached inliers, not true map tiles."""
import csv
import json
import cv2
import numpy as np
from experiments.short_geometry import RES, ROOT, fit_camera
from lab.ltc.io_utils import fingerprint
from trailfix.core.matcher import pnp_information_matrix
from trailfix.core.merge_gain import dominates, predict_gain, worst_sigma
from trailfix.core.types import Pose


class ReplaySurface:
    def __init__(self, xyz):
        self.xyz = xyz

    def heights(self, xy):
        # Repeated query bins may have a mean xy. Use nearest archived DSM point.
        distance = np.linalg.norm(xy[:, None] - self.xyz[None, :, :2], axis=2)
        good = distance.min(axis=1) <= 5.
        return self.xyz[distance.argmin(axis=1)[good], 2], good


def solve(points, K):
    origin = points[:, 2:].mean(axis=0)
    xyz = np.ascontiguousarray(points[:, 2:] - origin)
    uv = np.ascontiguousarray(points[:, :2])
    dist = np.zeros(5)
    ok, rv, tv = cv2.solvePnP(xyz, uv, K, dist)
    if not ok:
        raise ValueError("Failed to solve cached geometry")
    R = cv2.Rodrigues(rv)[0].T
    info, sigma, _, _ = pnp_information_matrix(xyz, uv, rv, tv, K, dist, dsm_sigma_m=1.5)
    return Pose(origin - R @ tv.ravel(), R, len(points), 0., 0., info, sigma)


def evaluate():
    for file in sorted(RES.glob("ltc-match-evidence-*.json")):
        doc = json.loads(file.read_bytes())
        visual = RES / doc["visual_file"]
        if fingerprint(visual) != doc["visual_sha256"]:
            raise ValueError("Mismatched cache")
        frames = json.loads(visual.read_bytes())["rows"]
        exact = {e["frame"]:(np.asarray(e["inlier_pairs"]), f["camera_pose"])
                 for e,f in zip(doc["frames"],frames,strict=True) if e["exact"]}
        for frame, (pts, _) in exact.items():
            K = fit_camera([v for k,v in exact.items() if k != frame])
            pts = pts[pts[:,0].argsort()]
            base = pts[:max(20,int(.7*len(pts)))]
            anchor, joint = solve(base,K), solve(pts,K)
            surface = ReplaySurface(pts[:,2:])
            camera = dict(K=K, dist=np.zeros(5))
            for label, other in (("duplicate",base),("extended",pts[len(base)//2:])):
                pairs = [(p[:,:2],p[:,2:4]) for p in (base,other)]
                a = predict_gain(anchor,base[:,:2],pairs,surface,camera,1.5)
                observed = 0. if label=="duplicate" else 1-worst_sigma(joint.info_6x6)/worst_sigma(anchor.info_6x6)
                yield dict(case=doc["case"],frame=frame,condition=label,n=len(base),
                           auto_keep=a["gain"]>0 and dominates(anchor,joint), predicted=a["gain"],observed=observed,consistent=a["consistent"])


if __name__ == "__main__":
    out = ROOT/"runs/short_geometry"
    out.mkdir(exist_ok=True,parents=True)
    rows = list(evaluate())
    with (out/"gain_proxy.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for label in ("duplicate","extended"):
        subset=[r for r in rows if r["condition"]==label]
        print(label,len(subset),"trigger",sum(r["predicted"]>=.10 for r in subset),
              "pass",sum(r["predicted"]>=.10 and r["observed"]>=.05 for r in subset),
              "auto_keep",sum(r["auto_keep"] for r in subset), "miss",sum(r["predicted"]<.10 and r["observed"]>=.05 for r in subset))
