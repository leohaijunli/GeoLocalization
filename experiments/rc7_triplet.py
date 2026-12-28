"""Causal RC7-D length control. No future image is used."""
import argparse
from collections import deque, Counter
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
from lab.ltc import ltc_two_frame as pair
from experiments.rc7 import settings, DEST, ROOT, QueryCache, args_for, g, compare, baseline, CASES


class SequenceWindow:
    def __init__(self, window, cfg):
        self.w, self.cfg = window, cfg
        self.history = deque(maxlen=cfg["length"])
        if cfg["mode"] != "D" or cfg["length"] not in (2, 3):
            raise ValueError("Expected RC7-D with two or three frames")

    def observe(self, row, gray, groups, state, prior):
        w, cfg, hist = self.w, self.cfg, self.history
        water = float(pair.query_mask(gray).mean())
        fire = pair.triggered("D", water, row.get("camera_pose"), cfg)
        log = row["pair_audit"] = dict(water=water, trigger=fire, reason="startup")
        if state is None or prior is None or state.t <= w.horizon:
            hist.clear()
            return
        if "_window_state" in row or "init_velocity" in row:
            log["reason"] = "protected"
            hist.clear()
            return
        if hist and not 0 < state.t - hist[-1][0].t <= cfg["max_dt_s"]:
            hist.clear()
        hist.append((state.clone(), list(groups), row["frame"]))
        if not fire or len(hist) < hist.maxlen:
            log["reason"] = "warming" if fire else "single"
            return
        log.update(frames=[f for _,_,f in hist],reason="support")
        # Start before the oldest visual correction, reconstruct nominal states
        # from IMU alone and retain each map cell only at its newest occurrence.
        states, points = [], []
        s = hist[0][0].clone()
        for snapshot, matches, _ in hist:
            if snapshot.t > s.t:
                s.predict(w.imu, snapshot.t, w.noise)
            data = pair.select(matches, w.surface, s, w.ext, w.origin, w.camera)
            if data is None:
                return
            states.append(s.clone())
            points.append(data)
        for i in range(len(points)-2, -1, -1):
            for newer in points[i+1:]:
                points[i] = pair.unique_ground(points[i], newer)
        log["cells"] = [len(xyz) for xyz, _ in points]
        if min(log["cells"]) < cfg["min_cells"]:
            return
        solver = pair.MapWindow(w.imu, w.noise, w.ext, w.origin, w.surface,
                                w.camera, w.horizon, w.dsm_sigma, partial=True)
        solver.frames = [(snapshot, *data) for snapshot, data in zip(states, points)]
        try:
            updated = solver.solve(narrow=True)
        except np.linalg.LinAlgError:
            log["reason"] = "singular"
            return
        log["reason"] = "validation"
        if updated is None or not np.isfinite(updated.cov).all():
            return
        step = float(np.linalg.norm(updated.p[:2]-state.p[:2]))
        if not np.isfinite(step) or step > cfg["max_step_m"]:
            log["reason"] = "jump"
            return
        log.update(reason="applied", step_m=step, original_status=row["status"],
                   original_pose=row.get("camera_pose"))
        row.update(camera_pose=None, candidates=[], status="no_match",
                   window=dict(reason="rc7_sequence"), _window_state=updated)
        row.pop("vo_obs", None)
        hist.clear()
        w.frames.clear()


def evaluate(cache, case, length):
    cfg = settings("D")
    cfg["two_frame"]["length"] = length
    cfg["variant"] = f"rc7_D{length}"
    path = DEST / f"D{length}" / (case+".json")
    if path.exists():
        raise FileExistsError(path)
    matcher = QueryCache(g.RaCoAlikedLightGlueMatcher(cache,1,device="cpu"), ROOT/"pairs"/case)
    with patch.object(pair,"TwoFrame",SequenceWindow):
        result = g.run(args_for(cache),cfg,case,matcher)
    result["pair_cache"] = dict(hits=matcher.hits,misses=matcher.misses)
    if length == 2:
        control = json.loads((DEST/"D"/(case+".json")).read_bytes())
        np.testing.assert_allclose(result["errors_m"],control["errors_m"],rtol=0,atol=1.e-6)
    compare(case,result,baseline())
    print(result["metrics"],Counter(j["visual"]["pair_audit"]["reason"] for j in result["jobs"]))
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result,allow_nan=False),encoding="utf8")
    tmp.rename(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache",type=Path)
    parser.add_argument("--length",type=int,choices=[2,3],default=3)
    parser.add_argument("--case",choices=CASES,default=CASES[0])
    a = parser.parse_args()
    evaluate(a.cache,a.case,a.length)
