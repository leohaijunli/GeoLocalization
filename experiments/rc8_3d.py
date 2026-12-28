"""Observe the frozen RC8 ESKF state at publication time. No INS input to the filter.

From project root: python -m experiments.rc8_3d
The default reuses deterministic visual features / matched pairs. The navigation
loop, search, geometric checks and ESKF are executed for every image.
"""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter
import json
import os
from unittest.mock import patch

import numpy as np

from experiments import check_rc8
from experiments.rc73 import Adaptive, QueryCache, ROOT, g


CACHE = Path(os.environ.get("LTC_CACHE", Path.home() / "AppData/Local/Temp/opencode/trailfix-ltc"))
OUT = g.ROOT / "runs/rc8_3d"
SITES = ("water_long_31s", "forest_long_31s", "suburb_long_31s")
REVISITS = ("forest_summer_11s", "suburb_winter_11s", "suburb_summer_11s")


def source(case):
    return ROOT / ("rc73_fast" if case in SITES else "paper_ltc/proposed") / (case + ".json")


def read(path):
    return json.loads(path.read_bytes())


def replay(case, model, timed=False):
    baseline = read(source(case))
    states = []
    times = []
    pair_counts = []
    original = g.replay

    def observed(frames, match, loc, imu, noise, ext, origin, *args, **kw):
        class ObservedFrames(list):
            def __iter__(self):
                for frame in super().__iter__():
                    n = model.n_pairs if timed else 0
                    t0 = perf_counter()
                    yield frame
                    times.append(perf_counter() - t0)
                    if timed:
                        pair_counts.append(model.n_pairs - n)
                    # The loop has delivered this frame's corrections and emitted XY.
                    state = loc.state
                    if state is not None:
                        t = (frame["timestamp_us"] - self[0]["timestamp_us"]) * 1e-6
                        if abs(state.t - t) > 1e-7:
                            raise RuntimeError("Unexpected output time")
                    states.append(None if state is None else (state.p + origin).tolist())
        return original(ObservedFrames(frames), match, loc, imu, noise, ext, origin, *args, **kw)

    pairs = model if timed else QueryCache(model, ROOT / "pairs" / case)
    with patch.object(g, "replay", observed):
        result = Adaptive(pairs, "fast").evaluate(CACHE, case, "rc73_fast")
    for k in ("case", "config", "reference_hash", "inputs", "models", "delay_s"):
        if result[k] != baseline[k]:
            raise ValueError(f"{case}: inconsistent {k}")
    if result["config"] != read(g.ROOT / "configs/rc8_navigation.json")["config"] or result["delay_s"] != 0:
        raise ValueError("Not the frozen zero-delay RC8 baseline")
    rows = []
    for xyz, xy, prior_xy, job, old in zip(states, result["positions"], baseline["positions"],
                                           result["jobs"], baseline["jobs"], strict=True):
        if (xyz and xyz[:2]) != xy or (xy is None) != (prior_xy is None):
            raise ValueError("Recorded state does not reproduce XY availability")
        if xy is not None:
            np.testing.assert_allclose(xy, prior_xy, rtol=0, atol=1e-6)
        v = job["visual"]
        if job["result"] != old["result"] or any(v[k] != old["visual"][k] for k in ("frame", "timestamp_us")):
            raise ValueError("Mismatched time or decision")
        rows.append(dict(frame=v["frame"], timestamp_us=v["timestamp_us"], body_enh_m=xyz,
                         update=job["result"], camera_pose=v.get("camera_pose")))
    record = dict(case=case, source_sha256=g.fingerprint(source(case)), reference_hash=result["reference_hash"],
                  inputs=result["inputs"], rows=rows)
    if timed:
        for row, elapsed, count, job in zip(rows, times, pair_counts, result["jobs"], strict=True):
            if count != job["visual"]["pairs_evaluated"] or not elapsed >= job["measured_s"] > 0:
                raise ValueError("Invalid ONNX counts or timing")
            row.update(compute_s=elapsed, visual_s=job["measured_s"], pairs=count)
        record["benchmark"] = dict(provider=model.provider, runtime=model.runtime, threads=1,
              tile_cache_hit=bool(result["cache_hit"]), query_pair_cache=False,
              range="serial frame start to position emission, including no-output attempts",
              warmup="one synthetic query, tile and match before first segment")
    return record


class CountingMatcher(g.RaCoAlikedLightGlueMatcher):
    n_pairs = 0

    def pairs(self, query, ref):
        self.n_pairs += 1
        return super().pairs(query, ref)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--timed", action="store_true", help="Measure serial CPU processing without the persistent query/pair caches")
    parser.add_argument("--case", choices=SITES + REVISITS, action="append")
    args = parser.parse_args()
    check_rc8.verify()
    folder = OUT / "timed" if args.timed else OUT
    folder.mkdir(parents=True, exist_ok=True)
    model = CountingMatcher(CACHE, 1, device="cpu")
    if args.timed:
        image = np.random.default_rng(0).integers(0,256,(480,640),dtype=np.uint8)
        model.pairs(model.features(image,g.fv.QUERY_MODEL_PX),model.features(image,g.fv.TILE_MODEL_PX))
    for case in args.case or SITES + REVISITS:
        record = replay(case, model, args.timed)
        path = folder / (case + ".json")
        path.with_suffix(".tmp").write_text(json.dumps(record, allow_nan=False), encoding="utf8")
        path.with_suffix(".tmp").replace(path)
        print("Verified XYZ replay", case, len(record["rows"]), flush=True)


if __name__ == "__main__":
    main()
