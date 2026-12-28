"""Foreground RC8 replay with verified ONNX GPU execution and fresh caches."""
import argparse
from collections import Counter
from datetime import datetime
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import onnxruntime as ort

from experiments import rc7_tiles
from experiments.rc73 import Adaptive, CASES, g
from trailfix.core.matcher import RACO_ALIKED_MODELS


PROVIDERS = {"cuda": "CUDAExecutionProvider", "dml": "DmlExecutionProvider"}
CACHE = Path(os.getenv("LTC_CACHE", Path.home() / "AppData/Local/Temp/opencode/trailfix-ltc"))
LONG = "forest_winter_65s"
LENGTHS = {**dict.fromkeys(CASES, 32), LONG: 66, "forest_summer_11s": 12,
           "suburb_winter_11s": 12, "suburb_summer_11s": 12}


def profile_counts(events, provider):
    counts = Counter()
    for event in events:
        args = event.get("args", {})
        if (event.get("cat") == "Node" and args.get("provider")
                and "memcpy" not in args.get("op_name", "").lower()):
            counts[args["provider"]] += 1
    if not counts[provider]:
        raise RuntimeError(f"No compute nodes ran on {provider} during warm-up. Observed {dict(counts)}")
    return dict(counts)


class ProfiledMatcher(g.RaCoAlikedLightGlueMatcher):
    """Use the frozen feature extraction and matching code with profiled sessions."""
    def __init__(self, models, provider, folder):
        self.provider = provider
        self.runtime = ort.__version__
        self.model_sha256 = {}
        sessions = []
        for name, (_, expected) in RACO_ALIKED_MODELS.items():
            path = models / name
            digest = g.fingerprint(path)
            if digest != expected:
                raise ValueError(f"Unexpected ONNX model bytes: {path}")
            self.model_sha256[name] = digest
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = opts.inter_op_num_threads = 1
            opts.log_severity_level = 3
            opts.enable_profiling = True
            opts.profile_file_prefix = str(folder / path.stem)
            if provider == PROVIDERS["dml"]:
                opts.enable_mem_pattern = False
                opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            session = ort.InferenceSession(str(path), opts, providers=[provider])
            session.disable_fallback()
            if session.get_providers()[0] != provider:
                raise RuntimeError(f"{name}: failed to initialize {provider}")
            sessions.append(session)
        self.extractor, self.matcher = sessions
        self.reset_progress()

    def reset_progress(self):
        self.extractions = self.matches = 0
        self.last_log = perf_counter()

    def progress(self):
        if perf_counter() - self.last_log >= 10:
            print(f"ONNX progress: {self.extractions} feature extractions, "
                  f"{self.matches} matched image pairs", flush=True)
            self.last_log = perf_counter()

    def features(self, gray, long_edge, turns=0):
        result = super().features(gray, long_edge, turns)
        self.extractions += 1
        self.progress()
        return result

    def pairs(self, query, ref):
        result = super().pairs(query, ref)
        self.matches += 1
        self.progress()
        return result

    def check(self):
        image = np.random.default_rng(0).integers(0, 256, (480, 640), dtype=np.uint8)
        query = self.features(image, g.fv.QUERY_MODEL_PX)
        tile = self.features(image, g.fv.TILE_MODEL_PX)
        pairs = self.pairs(query, tile)
        if not all(np.isfinite(x).all() for x in (query.desc, tile.desc, *pairs)):
            raise ValueError("Non-finite ONNX outputs")
        audit = {}
        for label, session in (("RaCo-ALIKED", self.extractor), ("LightGlue", self.matcher)):
            events = json.loads(Path(session.end_profiling()).read_bytes())
            audit[label] = profile_counts(events, self.provider)
            print(label, "warm-up compute events", audit[label], flush=True)
        return audit


def prepare(models, device):
    provider = PROVIDERS[device]
    available = ort.get_available_providers()
    print(f"ONNX Runtime {ort.__version__}, requested {provider}, available {available}", flush=True)
    if provider not in available:
        raise RuntimeError(f"{provider} unavailable. Check the GPU environment. CPU replay was not started.")
    if device == "cuda" and hasattr(ort, "preload_dlls"):
        ort.preload_dlls()
    with TemporaryDirectory(prefix="rc8_profile_") as folder:
        model = ProfiledMatcher(models, provider, Path(folder))
        audit = model.check()
    return model, audit


def check_data(cache, case, limit):
    folder = cache / case
    manifest = folder / "inputs.json"
    ins = cache / "long_assets" / f"ins-slice-{case}.csv"
    if not manifest.is_file() or not ins.is_file():
        hint = " Run Download_RC8_LTC_65s.cmd first." if case == LONG else ""
        raise FileNotFoundError(f"{case}: {len(list(folder.glob('*.png')))}/{LENGTHS[case]} PNGs, "
                                f"manifest={manifest.is_file()}, INS={ins.is_file()}.{hint}")
    record = json.loads(manifest.read_bytes())
    frames = record["camera"]["frames"]
    if len(frames) != LENGTHS[case] or (limit and limit > len(frames)):
        raise ValueError(f"{case}: expected {LENGTHS[case]} frames, found {len(frames)}, limit={limit}")
    stamps = np.array([f["timestamp_us"] for f in frames[:limit]], dtype=np.int64)
    if np.any(abs(np.diff(stamps) - 1000000) >= 1000):
        raise ValueError(f"{case}: non-contiguous timestamps")
    for f in frames[:limit]:
        path = folder / f"{f['frame']}.png"
        if g.fingerprint(path) != f["sha256"]:
            raise ValueError(f"Image hash mismatch: {path}")
    if g.fingerprint(folder / "imu.csv") != record["imu"]["sha256"]:
        raise ValueError(f"{case}: IMU hash mismatch")
    g.parse_reference(ins.read_text("ascii"), stamps)
    for name in ("map.json", "camera.json", "extrinsics.json", "imu_noise.json", "ortho.tif", "dsm.tif"):
        if not (folder / name).is_file():
            raise FileNotFoundError(folder / name)


def replay(cache, case, output, model, audit, limit=None, measured=False):
    settings = json.loads((g.ROOT / "configs/rc8_navigation.json").read_bytes())
    args = SimpleNamespace(cache=cache, assets=cache / "long_assets", out=output,
                           limit=limit, delay=None if measured else 0., device=model.provider)
    print(f"Starting {case}, {limit or LENGTHS[case]} queries. Preparing map tiles.", flush=True)
    model.reset_progress()
    start = perf_counter()
    # Replace only the frozen runner's paths and timing options. Do not use its
    # persistent query or pair cache, which would mask actual GPU work.
    with patch.object(rc7_tiles, "args_for", return_value=args):
        run = Adaptive(model, "fast").evaluate(cache, case, "rc73_fast")
    wall_s = perf_counter() - start
    if run["config"] != settings["config"] or run["provider"] != model.provider or run["cache_hit"]:
        raise RuntimeError("RC8 configuration, provider or tile cache mismatch")
    times = np.array([j["measured_s"] for j in run["jobs"]])
    if len(times) != (limit or LENGTHS[case]) or model.matches != sum(
            job["visual"]["pairs_evaluated"] for job in run["jobs"]):
        raise RuntimeError("Incomplete replay or inconsistent ONNX pair counts")
    captures = [j['capture'] for j in run['jobs']]
    query_hz = (len(times)-1)/(captures[-1]-captures[0])
    outputs = sum(p is not None for p in run['positions'])
    run["execution"] = dict(baseline=settings["tag"], warmup_nodes=audit,
                            feature_extractions=model.extractions, matches=model.matches,
                            query_hz=query_hz, nav_equiv_hz=query_hz*outputs/len(times),
                            absolute_equiv_hz=query_hz*run['counts']['accepted']/len(times),
                            wall_outputs_per_s=outputs/wall_s, visual_queries_per_s=len(times)/float(times.sum()),
                            elapsed_s=wall_s, mean_visual_s=float(times.mean()),
                            p95_visual_s=float(np.percentile(times, 95)), limit=limit)
    path = output / (case + ".json")
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(run, allow_nan=False), encoding="utf8")
    tmp.rename(path)
    print("Saved", path, run["metrics"], "within 10 m", run["success10"],
          "P95 visual seconds", run["execution"]["p95_visual_s"],
          "wall outputs/s", round(outputs/wall_s, 4), flush=True)
    return run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=PROVIDERS, default="cuda")
    p.add_argument("--cache", type=Path, default=CACHE)
    p.add_argument("--models", type=Path, help="Defaults to the LTC cache root")
    p.add_argument("--case", choices=LENGTHS, action="append", help="Repeat for several flights")
    p.add_argument("--limit", type=int, help="Use the first N queries for a smoke test")
    p.add_argument("--out", type=Path, help="New directory for this run")
    p.add_argument("--measured", action="store_true", help="Model a serial worker using measured service times")
    p.add_argument("--check", action="store_true", help="Verify both GPU models only")
    p.add_argument("--check-data", action="store_true", help="Validate clip inputs without running ONNX")
    a = p.parse_args()
    if a.limit is not None and a.limit < 2:
        p.error("INS scoring requires --limit of at least 2")
    cases = list(dict.fromkeys(a.case or [CASES[0]]))
    if not a.check or a.check_data:
        for case in cases:
            check_data(a.cache, case, a.limit)
            print("Inputs verified", case, flush=True)
        if a.check_data and not a.check:
            return
    model, audit = prepare(a.models or a.cache, a.device)
    print("GPU check passed", model.provider, flush=True)
    if a.check:
        return
    tag = "measured" if a.measured else "accuracy"
    output = a.out or g.ROOT / "runs/rc8_gpu" / f"{a.device}_{tag}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    output.mkdir(parents=True, exist_ok=False)
    for case in cases:
        replay(a.cache, case, output, model, audit, a.limit, a.measured)


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError) as exc:
        sys.exit(f"RC8 stopped: {exc}")
