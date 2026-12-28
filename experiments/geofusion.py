"""GeoFusion single-pass closed-loop evaluation with a serial image worker."""
import argparse
from collections import deque
from copy import deepcopy
from trailfix.core.matcher import horizontal_covariance
from dataclasses import asdict
import json
import hashlib
import math
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from lab.ltc import ltc_forest_vision as fv
from lab.ltc.io_utils import fingerprint, write_json
from lab.ltc.ltc_forest_cases import MAP_CRS
from lab.ltc.ltc_forest_fusion import body_fix, imu_noise, load_imu
from lab.ltc.ltc_forest_score import error_stats, parse_reference
from lab.ltc.ltc_stage11_eval import _stage12_multi_fixes
from trailfix.core.map_store import MapStore
from trailfix.core.matcher import RaCoAlikedLightGlueMatcher, tile_bounds
from trailfix.core.filter import skew
from trailfix.core.online import body_info_from_quality, choose_search_mode
from trailfix.core.online_refit import RefitOnlineConfig, VelocityRefitOnlineLocalizer
from trailfix.core.types import PriorHint

ROOT = Path(__file__).resolve().parents[1]


def camera_prior(state, ext, origin, wide=False):
    """Push forward body pose covariance, including lever arm and cross terms."""
    g = np.eye(6)
    g[:3, 3:] = -state.r @ skew(ext[:3, 3])
    g[3:, 3:] = ext[:3, :3].T
    cov = g @ state.pose_cov_6x6 @ g.T
    angle = math.degrees(math.sqrt(max(0., np.linalg.eigvalsh(cov[3:, 3:])[-1])))
    return PriorHint(state.p + state.r @ ext[:3, 3] + origin, state.r @ ext[:3, :3],
                     cov_3x3=cov[:3, :3].copy(), heading_sigma_deg=angle,
                     source="eskf_wide" if wide else "eskf")


def replay(frames, match, loc, imu, noise, ext, origin, delay=None, scale=1.0, *,
           visual_prior=True, adaptive_feedback=False):
    """Freeze the prior at capture. Only completed jobs can influence later priors."""
    if delay is not None and (not math.isfinite(delay) or delay < 0):
        raise ValueError("Invalid service time")
    queue = deque()
    jobs, outputs = [], []
    first = frames[0]["timestamp_us"]
    free = 0.0
    last = -1.0

    def advance(t):
        if loc.state is not None and loc.state.t < t:
            loc.step_fast("imu", first + round(t * 1e6), t, imu, noise)

    uncertain = False
    revisions = 0
    pending_windows = {}

    def deliver(now):
        nonlocal uncertain, revisions
        while queue and queue[0]["arrival"] <= now:
            job = queue.popleft()
            t, arrival, row = job["capture"], job["arrival"], job["visual"]
            window = pending_windows.pop(t,None)
            advance(arrival)
            if arrival - t > loc.cfg.max_horizon_s:
                uncertain = True
                job["result"] = "expired"
                continue
            fixes, qualities = _stage12_multi_fixes(row, t, ext, origin)
            if not fixes and row.get("camera_pose") is not None:
                qualities = [row["camera_pose"]]
                fixes = [body_fix(qualities[0], t, ext, origin)]
            if not fixes:
                uncertain = True
                if window is not None:
                    revision,updated = window
                    if revision == revisions:
                        if arrival>t:
                            updated.predict(imu,arrival,noise)
                        loc.state = updated
                        loc.buffer.record(updated)
                        revisions += 1
                        job["result"] = "partial"
                        continue
                    row["window"]["reason"] = "stale_window"
                if row.get("vo_obs") is not None and loc.state is not None:
                    if arrival == t:
                        velocity,cov = row["vo_obs"]
                        before = loc.stats.vo_updates
                        loc.step_fast(row["frame"],row["timestamp_us"],t,imu,noise,
                                      vo_vel=np.asarray(velocity),vo_cov=np.asarray(cov))
                        row["flow"]["accepted"] = loc.stats.vo_updates>before
                    else:
                        velocity,cov = row["vo_obs"]
                        updated = loc.buffer.apply_delayed_velocity(
                            t,np.asarray(velocity),np.asarray(cov),imu,noise,arrival)
                        row["flow"]["accepted"] = updated is not None
                        if updated is not None:
                            loc.state = updated
                            loc.buffer.record(updated)
                            loc.stats.vo_updates += 1
                    revisions += int(row["flow"]["accepted"])
                job["result"] = "no_fix"
                continue
            infos = [body_info_from_quality(q, f.r, ext) if loc.cfg.use_info_matrix else None
                     for f, q in zip(fixes, qualities)]
            infos = [m / scale**2 if m is not None else None for m in infos]
            if row.get("init_velocity") is not None:
                if loc.state is not None:
                    job["result"] = "stale_init"
                    continue
                loc.initialize(fixes[0], np.asarray(row["init_velocity"], float))
                ok = True
            elif len(fixes) == 1:
                ok = loc.apply_delayed_fix(fixes[0], imu, noise, current_t=arrival,
                                           pose_quality=qualities[0], info_body=infos[0])[0]
            else:
                ok = loc.apply_multi_fix(fixes, qualities, imu, noise, current_t=arrival,
                                         info_bodies=infos, single_candidate=False)[0]
            advance(arrival)
            job["result"] = "accepted" if ok else "rejected"
            revisions += int(ok)
            # Prior-only acceptance cannot by itself validate the local search region.
            uncertain = (not ok or len(fixes) > 1 or
                         qualities[0].get("acceptance_mode") == "relaxed_prior")

    for frame in frames:
        t = (frame["timestamp_us"] - first) * 1e-6
        if t <= last:
            raise ValueError("Camera timestamps must increase")
        last = t
        deliver(t)
        advance(t)
        state = loc.state
        prior = None
        if visual_prior and state is not None and t - state.last <= loc.cfg.max_prior_age_s:
            if adaptive_feedback:
                wide = uncertain or choose_search_mode(state, t, loc.cfg) == "global_full"
                prior = camera_prior(state, ext, origin, wide)
            else:
                cov = state.pose_cov_6x6
                prior = PriorHint(state.p + state.r @ ext[:3, 3] + origin,
                                  state.r @ ext[:3, :3], cov_3x3=cov[:3, :3].copy(),
                                  heading_sigma_deg=math.degrees(math.sqrt(max(
                                      0., np.linalg.eigvalsh(cov[3:, 3:])[-1]))))
        tic = perf_counter()
        visual = match(frame, prior)
        if "_window_state" in visual:
            pending_windows[t] = (revisions,visual.pop("_window_state"))
        elapsed = perf_counter() - tic
        start = max(t, free)
        free = start + (elapsed if delay is None else delay)
        job = dict(capture=t, start=start, arrival=free, measured_s=elapsed,
                   prior=prior is not None, prior_source=prior.source if prior else None, result="pending", visual=visual)
        jobs.append(job)
        queue.append(job)
        deliver(t)
        outputs.append(None if loc.state is None else (loc.state.p + origin)[:2].tolist())
    return jobs, outputs


def run(args, cfg, case_name, matcher):
    data_dir = args.cache / case_name
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    manifest = json.loads((data_dir / "inputs.json").read_bytes())
    map_info = json.loads((data_dir / "map.json").read_bytes())
    bounds = tuple(int(x) for x in map_info["bounds_m"])
    if tuple(int(x) for x in manifest["map_bounds"]) != bounds:
        raise ValueError(f"{case_name}: inputs.json and map.json bounds disagree")
    camera = json.loads((data_dir / "camera.json").read_bytes())
    frames = manifest["camera"]["frames"][:args.limit]

    tile_cache = args.out / "tiles" / case_name
    store = MapStore(
        data_dir / "ortho.tif",
        data_dir / "dsm.tif",
        expected_crs=MAP_CRS,
        expected_bounds=bounds,
        expected_ortho_sha256=map_info["ortho"]["sha256"],
        expected_dsm_sha256=map_info["dsm"]["sha256"],
        cache_dir=tile_cache,
    )
    gray_map, affine = store.load_ortho()
    surface = store.load_surface()
    refs, cache_hit = store.load_or_extract_tiles(
        gray_map, affine, matcher, fv.TILE_METERS, fv.STRIDE_METERS, fv.TILE_MODEL_PX
    )
    boxes = tile_bounds(gray_map.shape, affine, fv.TILE_METERS, fv.STRIDE_METERS)


    boundary = None
    if cfg.get("structure", {}).get("shoreline"):
        from lab.ltc.ltc_shore_update import ShoreUpdate
        boundary = ShoreUpdate(gray_map, affine, camera, surface)
    route = cfg.get("structure", {}).get("route", False)
    if route:
        from lab.ltc.ltc_shore_route import ShoreRoute
        boundary = ShoreRoute(gray_map, affine, camera, surface)
    checkpoint = None
    if route and getattr(args, "resume_landmarks", False):
        # The landmark solver is global and independent of the ESKF prior.
        key = [cfg, matcher.provider, matcher.runtime, matcher.model_sha256, cv2.__version__,
               [fingerprint(data_dir / f) for f in ("inputs.json", "map.json", "camera.json")],
               [fingerprint(p) for folder in ("trailfix/core", "lab/ltc")
                for p in sorted((ROOT/folder).glob("*.py"))], fingerprint(Path(__file__))]
        digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
        checkpoint = args.out / "landmarks" / case_name / digest
        checkpoint.mkdir(parents=True, exist_ok=True)
    adaptive = fv.AdaptiveAcceptance(**cfg["acceptance"])
    loc = VelocityRefitOnlineLocalizer(RefitOnlineConfig(**cfg["fusion"]))
    ext = np.asarray(json.loads((data_dir / "extrinsics.json").read_bytes())["T_bc"], float)
    origin = np.array([*bounds[:2], 0.0])
    imu = load_imu(data_dir / "imu.csv", frames[0]["timestamp_us"])
    noise = imu_noise(json.loads((data_dir / "imu_noise.json").read_bytes()))
    attention = None
    if cfg.get("structure", {}).get("attention"):
        from lab.ltc.ltc_attention import GeometricAttention
        attention = GeometricAttention(imu,ext,noise,loc.cfg.max_prior_age_s,
            ambiguous_only=cfg["structure"]["attention"]=="ambiguous")
    recovery = None
    if cfg.get("structure", {}).get("temporal"):
        from lab.ltc.ltc_bootstrap import MatchRecorder, TemporalRecovery
        recovery = TemporalRecovery(imu,ext,surface,camera,bounds,
                                    cfg["vision"]["minimum_inliers"],loc.cfg,
                                    cfg["vision"]["dsm_sigma_m"])

    flow = None
    if cfg.get("structure", {}).get("flow"):
        from lab.ltc.ltc_attention import VelocityAttention
        flow = VelocityAttention(surface,camera,loc.cfg.init_window_s)

    window = None
    if cfg.get("structure", {}).get("window"):
        from lab.ltc.ltc_window import MapWindow
        window = MapWindow(imu,noise,ext,origin,surface,camera,loc.cfg.init_window_s,
                           cfg["vision"]["dsm_sigma_m"],partial=cfg["structure"].get("subspace",False))

    pair_policy = None
    if cfg.get("two_frame"):
        if args.delay != 0 or not (window and recovery) or boundary is not None:
            raise ValueError("Two-frame trials require zero-delay RC6 without shoreline")
        from lab.ltc.ltc_two_frame import TwoFrame
        pair_policy = TwoFrame(window, cfg["two_frame"])

    def match(row, prior):
        img_path = data_dir / f"{row['frame']}.png"
        if fingerprint(img_path) != row["sha256"]:
            raise ValueError(f"{case_name}: unexpected camera bytes for {img_path.name}")
        gray = cv2.imdecode(np.frombuffer(img_path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
        if gray is None or gray.shape != (camera["height"], camera["width"]):
            raise ValueError(f"{case_name}: unexpected dimensions for {img_path.name}")
        if route:
            saved = checkpoint / f"{row['timestamp_us']}.json" if checkpoint else None
            if saved and saved.exists():
                return dict(json.loads(saved.read_bytes()), resumed=True)
            landmark = boundary.search(row, gray, refs, matcher, bounds)
            if landmark is not None:
                if window:
                    window.frames.clear()
                landmark["merge_audit"] = []
                if saved:
                    tmp = saved.with_suffix(".tmp")
                    tmp.write_text(json.dumps(landmark, allow_nan=False), encoding="utf8")
                    tmp.replace(saved)
                print(case_name, row["frame"], "landmark", flush=True)
                return landmark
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
        if pair_policy is not None:
            pair_policy.observe(result, gray, detector.groups, loc.state, prior)
        print(case_name, row["frame"], perf_counter(), flush=True)
        return result

    jobs, outputs = replay(frames, match, loc, imu, noise, ext, origin, args.delay, cfg["scale"],
                           visual_prior=cfg.get("feedback", {}).get("enabled", True),
                           adaptive_feedback=adaptive.auto_geometry)
    ins = args.assets / f"ins-slice-{case_name}.csv"
    if case_name == "forest-repeat" and not ins.exists():
        ins = args.assets / "ins-slice.csv"
    stamps = np.array([f["timestamp_us"] for f in frames], dtype=np.int64)
    truth, qa = parse_reference(ins.read_text("ascii"), stamps)
    errors = [None if p is None else float(np.linalg.norm(p - ref[:2]))
              for p, ref in zip(outputs, truth, strict=True)]
    valid = [e for e in errors if e is not None]
    # Score exactly one unambiguous observation per frame, after navigation freezes.
    d2, volumes = [], []
    for job, ref in zip(jobs, truth, strict=True):
        def raw_error(p):
            if p is None:
                return None
            point = body_fix(p, job["capture"], ext, origin).p + origin
            return float(np.linalg.norm(point[:2] - ref[:2]))

        for entry in job["visual"]["merge_audit"]:
            if "before" in entry:
                for key in ("before", "after"):
                    entry[key + "_m"] = raw_error(entry.pop(key))
        boundary_log = job["visual"].get("boundary", {})
        if "base" in boundary_log:
            boundary_log["base_error_m"] = raw_error(boundary_log["base"])
        pose = job["visual"].get("camera_pose")
        job["visual_error_m"] = raw_error(pose)
        if not pose or pose.get("info_6x6") is None:
            continue
        fix = body_fix(pose, job["capture"], ext, origin)
        cov = horizontal_covariance(body_info_from_quality(pose, fix.r, ext))
        if cov is None:
            continue
        err = (fix.p + origin)[:2] - ref[:2]
        d2.append(float(err @ np.linalg.solve(cov, err)))
        volumes.append(float(np.linalg.slogdet(cov)[1]))
    cal = None
    if d2:
        z = np.asarray(d2) / cfg["scale"]**2
        cal = dict(n=len(d2), mean_d2=float(np.mean(d2)), coverage95=float(np.mean(z <= 5.991465)),
                   nll=float(np.log(2*np.pi) + 2*np.log(cfg["scale"]) + .5*np.mean(z + volumes)))
    return dict(case=case_name, reference_hash=fingerprint(ins), calibration=cal, reference_qa=qa,
                inputs={name: fingerprint(data_dir/name) for name in
                        ("inputs.json","map.json","imu.csv","camera.json","extrinsics.json","imu_noise.json")},
                code={str(p.relative_to(ROOT)): fingerprint(p) for folder in ("experiments","trailfix/core","lab/ltc")
                      for p in (ROOT/folder).glob("*.py")}, config=cfg, acceptance=asdict(adaptive), fusion=asdict(loc.cfg),
                provider=matcher.provider, runtime=matcher.runtime, cache_hit=cache_hit,
                models=matcher.model_sha256, delay_s=args.delay, jobs=jobs, positions=outputs,
                errors_m=errors, metrics=error_stats(valid), availability=len(valid)/len(frames),
                success10=sum(e <= 10 for e in valid)/len(frames),
                counts={k: sum(j["result"] == k for j in jobs)
                        for k in ("accepted","partial","rejected","expired","pending","no_fix","stale_init")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cache", "models", "assets", "out"):
        parser.add_argument("--" + key, type=Path, required=key == "models")
    parser.add_argument("--case", action="append")
    parser.add_argument("--limit", type=int, help="First N frames only")
    parser.add_argument("--resume-landmarks", action="store_true")
    parser.add_argument("--split", type=Path, help="JSON list of independent case names")
    parser.add_argument("--plan", type=Path, help="Frozen protocol JSON")
    parser.add_argument("--partition", choices=["calibration","test"])
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--delay", type=float, help="Fixed service seconds, default measured")
    parser.add_argument("--variant", action="append", help="Repeat for ablations")
    parser.add_argument("--dsm", type=float, action="append", help="Repeat for DSM sweeps")
    parser.add_argument("--calibration", type=Path, help="Directory of separate calibration runs")
    parser.add_argument("--check", action="store_true", help="Model warm-up only")
    args = parser.parse_args()
    if args.resume_landmarks and (args.delay is None or args.plan):
        parser.error("Landmark reuse requires fixed delay outside frozen plans")
    if args.limit is not None and (args.limit < 1 or args.plan):
        parser.error("Use a positive frame limit outside frozen plans only")
    cfg = json.loads((ROOT / "configs/geofusion.json").read_bytes())
    if args.check:
        detector = RaCoAlikedLightGlueMatcher(args.models, cfg["threads"], device=args.device)
        img = np.random.default_rng(0).integers(0, 256, (480, 640), dtype=np.uint8)
        q = detector.features(img, fv.QUERY_MODEL_PX, 0)
        r = detector.features(img, fv.TILE_MODEL_PX, 0)
        print(detector.provider, detector.runtime, "matches", len(detector.pairs(q, r)[0]))
        return
    if args.plan or args.partition:
        if not (args.plan and args.partition and args.cache) or args.case or args.split:
            parser.error("Use --plan with --partition and --cache instead of --case/--split")
        plan = json.loads(args.plan.read_bytes())
        if fingerprint(ROOT / "configs/geofusion.json") != plan["config"]:
            parser.error("Configuration changed since freeze")
        args.case = [c["name"] for c in plan["clips"] if c["split"] == args.partition]
        for c in plan["clips"]:
            if fingerprint(args.cache / c["name"] / "inputs.json") != c["digest"]:
                parser.error(f"Manifest changed: {c['name']}")
    if args.split:
        names = json.loads(args.split.read_bytes())
        if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
            parser.error("Expected a list of clip names")
        args.case = (args.case or []) + names
    if args.case and len(set(args.case)) != len(args.case):
        parser.error("Duplicate evaluation clip")
    if not args.case or not args.cache or not args.assets or not args.out:
        parser.error("Provide --case --cache --assets --out for replay")
    variants = cfg.pop("variants")
    cfg["scale"] = 1.
    if args.calibration:
        source = [json.loads(p.read_bytes()) for p in args.calibration.glob("*.json")]
        if any(r["case"] in args.case for r in source):
            parser.error("Evaluation clip used for calibration")
        if args.plan:
            expected = sorted(c["name"] for c in plan["clips"] if c["split"] == "calibration")
            if sorted(r["case"] for r in source) != expected or any(
                    r["protocol_hash"] != fingerprint(args.plan) for r in source):
                parser.error("Unexpected calibration partition or protocol")
        if source and any(r["config"] != source[0]["config"] for r in source):
            parser.error("Mixed calibration configurations")
        values = [r["calibration"]["mean_d2"] for r in source if r["calibration"]]
        if not values or not 0 < sum(values) < math.inf:
            parser.error("No usable calibration data")
        cfg["scale"] = math.sqrt(np.mean(values)/2)
        cfg["calibration_cases"] = [r["case"] for r in source]
    detector = RaCoAlikedLightGlueMatcher(args.models, cfg["threads"], device=args.device)
    for variant in args.variant or ["full"]:
        if variant not in variants:
            parser.error(f"Choose from {list(variants)}")
        for sigma in args.dsm or [cfg["vision"]["dsm_sigma_m"]]:
            if not math.isfinite(sigma) or sigma < 0:
                parser.error("Invalid DSM sigma")
            conf = deepcopy(cfg)
            conf["variant"] = variant
            for key, patch in variants[variant].items():
                conf[key].update(patch)
            conf["vision"]["dsm_sigma_m"] = sigma
            directory = args.out / variant / f"dsm-{sigma:g}"
            directory.mkdir(parents=True, exist_ok=True)
            for case in args.case:
                if not case or Path(case).name != case or case == "..":
                    parser.error("Invalid case name")
                out = directory / f"{case}.json"
                if out.exists():
                    raise FileExistsError(out)
                result = run(args, conf, case, detector)
                result["protocol_hash"] = fingerprint(args.plan) if args.plan else None
                write_json(out, result)
                print(variant, case, result["metrics"], result["counts"], flush=True)


if __name__ == "__main__":
    main()
