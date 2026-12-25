"""Same-protocol external matcher horizontal benchmark (MDPI Sensors Table 7).

Compares multiple visual matcher backends under the EXACT SAME tiles, DSM,
PnP thresholds, asynchronous ESKF (`max_refit_speed_mps=70.0`), and scoring
convention (`parse_reference` + `body_fix`, `landmark_visual=None` on water):

  Built-in / zero extra download:
    - `sift`            : OpenCV SIFT + L2 ratio test (`SiftMatcherBackend`)
    - `raco-aliked-mnn` : RaCo-ALIKED + vectorized mutual-NN cosine (`MutualNNAdapter`,
                          reuses existing RaCo-ALIKED tile feature cache!)
    - `raco-aliked-lg`  : RaCo-ALIKED + LightGlue ONNX (supports `--reuse case=path.json`
                          so already-frozen JSONs run in seconds!)

  Optional learned external baselines:
    - `xfeat-onnx`      : XFeat ONNX (`--xfeat-model <xfeat.onnx>`)
    - `xfeat-torch`     : XFeat via `torch.hub` (`verlab/accelerated_features`)
    - `disk-lg`         : Kornia `DISK.from_pretrained('depth')` + `LightGlueMatcher('disk')`
                          (uses `torch` + `kornia` directly; downloads weights on first run)

Two 100%-fair protocols (ZERO cross-matcher prior leakage):
  - `strict-global` (default): global search over all 550 m tiles, NO priors,
    strict-only PnP (`MIN_INLIERS=20`). Pure apples-to-apples matcher comparison.
  - `stage13_3`: identical Stage 13.3 front-end (`no_centre_in`, conditional merge
    `skip=60`, `dsm_sigma_m=1.5`), NO cross-matcher priors (global unless a matcher
    is evaluated with its own self-prior via `--self-prior matcher:case=path.json`).

Outputs:
  - `<out>/visuals/<case>_<matcher>_<protocol>.json`
  - `<out>/external_matcher_summary.json`
  - `<out>/external_matcher_table.md`  (copy-pasteable Table 7 draft!)

Example (Windows PowerShell, zero downloads — starts with SIFT + MNN + reused RaCo-LG):
  python run_external_matcher_bench.py `
    --cache <prepared_ltc_cache> `
    --models <onnx_models_dir> `
    --ins <ins_slices_dir> `
    --out C:\\Users\\leeli\\AppData\\Local\\Temp\\opencode\\trailfix-ltc\\external_bench `
    --cases water_long_31s suburb_winter_11s suburb_summer_11s `
    --matchers sift raco-aliked-mnn raco-aliked-lg `
    --protocol strict-global `
    --reuse raco-aliked-lg:water_long_31s=<water_baseline_visual.json> `
    --reuse raco-aliked-lg:suburb_winter_11s=<winter_baseline_visual.json> `
    --reuse raco-aliked-lg:suburb_summer_11s=<summer_baseline_visual.json>
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from lab.ltc.io_utils import fingerprint, write_json
from lab.ltc.ltc_forest_cases import MAP_CRS
from lab.ltc.ltc_forest_fusion import body_fix, imu_noise, load_imu
from lab.ltc.ltc_forest_score import error_stats, parse_reference
from lab.ltc.ltc_forest_vision import (
    MIN_INLIERS,
    QUERY_MODEL_PX,
    ROTATIONS,
    STRIDE_METERS,
    TILE_METERS,
    TILE_MODEL_PX,
    AdaptiveAcceptance,
    _load_causal_priors,
    tile_bounds,
    visual_row,
)
from lab.ltc.ltc_stage11_eval import _stage12_multi_fixes
from trailfix.core.dsm_vo import DsmVoBridge
from trailfix.core.filter import REACQ_AGE_S, REACQ_MIN_HULL, REACQ_MIN_INLIERS
from trailfix.core.map_store import MapStore
from trailfix.core.matcher import (
    RaCoAlikedLightGlueMatcher,
    SiftMatcherBackend,
    source_pixels,
)
from trailfix.core.multi_hypothesis import MultiHypothesisESKF
from trailfix.core.online import body_info_from_quality
from trailfix.core.online_refit import RefitOnlineConfig, VelocityRefitOnlineLocalizer
from trailfix.core.types import Features
from trailfix.core.xfeat import MutualNNAdapter, XFeatMatcher
from lab.ltc.ltc_forest_cases import (
    CASES, FOREST_LONG, FOREST_LONG_TERRAIN, SUBURB, SUBURB_LONG,
)
from lab.ltc.ltc_forest_cases import ForestCase

# Cross-season cases are not in the frozen CASES registry; inject them so the
# robust-fusion prior generator (case_for) can resolve them for end-to-end runs.
_INJECTED_CASES = {
    "forest_summer_11s": ForestCase(
        "forest_summer_11s", "2022-06-10-10-42-22", 167600, 168150, 5,
        FOREST_LONG.bounds, FOREST_LONG.tiles, FOREST_LONG_TERRAIN),
    "suburb_summer_11s": ForestCase(
        "suburb_summer_11s", "2022-06-14-10-16-48", 215700, 216250, 12,
        SUBURB_LONG.bounds, SUBURB_LONG.tiles, SUBURB),
    "suburb_winter_11s": ForestCase(
        "suburb_winter_11s", "2024-01-29-12-31-01", 163900, 164450, 13,
        SUBURB_LONG.bounds, SUBURB_LONG.tiles, SUBURB),
}
for _name, _case in _INJECTED_CASES.items():
    CASES[_name] = _case


ALL_MATCHERS = (
    "sift",
    "raco-aliked-mnn",
    "raco-aliked-lg",
    "xfeat-onnx",
    "xfeat-torch",
    "disk-lg",
)


class KorniaDiskLightGlueMatcher:
    """Optional external baseline wrapping Kornia DISK + LightGlueMatcher('disk')."""

    model_id = "kornia-disk-lightglue-k1024"
    rotation_equivariant = False

    def __init__(self, *, max_keypoints: int = 1024, device: str = "cpu", threads: int = 4) -> None:
        import torch
        import kornia.feature as KF
        import kornia.feature.disk.disk as _disk_mod

        torch.set_num_threads(max(1, int(threads)))
        self._torch = torch
        self._device = torch.device(device)
        self._max_kp = int(max_keypoints)
        # Kornia's download helper defaults to weights_only=True, but the DISK
        # depth checkpoint is a legacy (pre-1.6) zipfile, so allow the trusted
        # kornia-hosted URL to load with weights_only=False.
        _orig_load = _disk_mod.load_state_dict_from_url

        def _load_trusted(url, *, timeout: float | None = None, **kwargs):
            kwargs.setdefault("weights_only", False)
            return _orig_load(url, timeout=timeout, **kwargs)

        _disk_mod.load_state_dict_from_url = _load_trusted
        try:
            self._disk = KF.DISK.from_pretrained("depth").to(self._device).eval()
            self._lg = KF.LightGlueMatcher("disk").to(self._device).eval()
        finally:
            _disk_mod.load_state_dict_from_url = _orig_load
        self.runtime = f"torch-{torch.__version__}:{device}+kornia-disk-lg"
        self.model_sha256 = {"kornia_disk_lg": f"depth-k{self._max_kp}"}

    def features(self, gray: np.ndarray, long_edge: int = 0, turns: int = 0) -> Features:
        rot = gray if turns == 0 else np.ascontiguousarray(np.rot90(gray, turns))
        h, w = rot.shape[:2]
        if long_edge and max(h, w) > long_edge:
            s = long_edge / max(h, w)
            sw, sh = max(32, round(w * s)), max(32, round(h * s))
            img = cv2.resize(rot, (sw, sh), interpolation=cv2.INTER_AREA)
        else:
            sw, sh, img = w, h, rot

        # DISK expects 3-channel RGB float tensor in [0, 1], dims divisible by 16.
        pad_h = (16 - sh % 16) % 16
        pad_w = (16 - sw % 16) % 16
        if pad_h or pad_w:
            img_pad = cv2.copyMakeBorder(img, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=0)
        else:
            img_pad = img
        rgb = np.repeat(img_pad[:, :, None], 3, axis=2).astype(np.float32) / 255.0
        ten = self._torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(self._device)
        with self._torch.inference_mode():
            feat = self._disk(ten, n=self._max_kp, pad_if_not_divisible=False)[0]
            kpts = feat.keypoints.detach().cpu().numpy().astype(np.float32)
            desc = feat.descriptors.detach().cpu().numpy().astype(np.float32)
        if len(kpts) == 0:
            e2 = np.empty((0, 2), dtype=np.float32)
            return Features(e2, e2, np.empty((0, 128), dtype=np.float32))
        keep = (kpts[:, 0] < sw) & (kpts[:, 1] < sh)
        kpts = kpts[keep]
        desc = desc[keep]
        if len(kpts) == 0:
            e2 = np.empty((0, 2), dtype=np.float32)
            return Features(e2, e2, np.empty((0, 128), dtype=np.float32))
        xy = source_pixels(kpts, gray.shape[:2], np.array([sw, sh], np.float32), turns).astype(np.float32)
        norm = xy / np.array([max(gray.shape[1], 1), max(gray.shape[0], 1)], np.float32)
        return Features(xy, norm, desc)

    def pairs(self, query: Features, ref: Features) -> tuple[np.ndarray, np.ndarray]:
        if not len(query.desc) or not len(ref.desc):
            e2 = np.empty((0, 2), dtype=np.float32)
            return e2, e2
        t = self._torch
        d0 = t.from_numpy(query.desc).reshape(-1, query.desc.shape[-1]).unsqueeze(0).to(self._device)
        d1 = t.from_numpy(ref.desc).reshape(-1, ref.desc.shape[-1]).unsqueeze(0).to(self._device)
        l0 = t.from_numpy(query.normalized).reshape(-1, 2).to(self._device)
        l1 = t.from_numpy(ref.normalized).reshape(-1, 2).to(self._device)
        # Kornia LightGlueMatcher expects descriptors (B, N, D) and keypoints as
        # local affine frames (LAF) of shape (B, N, 2, 3).
        laf0 = t.zeros((1, len(l0), 2, 3), dtype=t.float32, device=self._device)
        laf1 = t.zeros((1, len(l1), 2, 3), dtype=t.float32, device=self._device)
        laf0[0, :, 0, 0] = 1.0
        laf0[0, :, 1, 1] = 1.0
        laf0[0, :, :, 2] = l0
        laf1[0, :, 0, 0] = 1.0
        laf1[0, :, 1, 1] = 1.0
        laf1[0, :, :, 2] = l1
        with t.inference_mode():
            try:
                _, idxs = self._lg(d0, d1, laf0, laf1, hw1=(1, 1), hw2=(1, 1))
            except TypeError:
                _, idxs = self._lg(d0, d1, laf0, laf1)
        idxs = idxs.reshape(-1, idxs.shape[-1]) if idxs.dim() > 2 else idxs
        idxs_np = idxs.detach().cpu().numpy()
        if len(idxs_np) == 0:
            e2 = np.empty((0, 2), dtype=np.float32)
            return e2, e2
        return query.xy[idxs_np[:, 0]].astype(np.float32), ref.xy[idxs_np[:, 1]].astype(np.float32)


def _parse_kv_map(items: list[str] | None, *, expect_pair_key: bool = True) -> dict[Any, Path]:
    out: dict[Any, Path] = {}
    for raw in items or []:
        if "=" not in raw:
            raise ValueError(f"Expected key=path, got: {raw}")
        key_str, path_str = raw.split("=", 1)
        if expect_pair_key:
            if ":" not in key_str:
                raise ValueError(f"Expected matcher:case=path, got: {raw}")
            m, c = key_str.split(":", 1)
            out[(m.strip(), c.strip())] = Path(path_str.strip())
        else:
            out[key_str.strip()] = Path(path_str.strip())
    return out


def _build_matcher(name: str, args: argparse.Namespace):
    if name == "sift":
        return SiftMatcherBackend()
    if name == "raco-aliked-lg":
        if args.models is None:
            raise ValueError("--models is required for raco-aliked-lg")
        return RaCoAlikedLightGlueMatcher(args.models, args.threads)
    if name == "raco-aliked-mnn":
        if args.models is None:
            raise ValueError("--models is required for raco-aliked-mnn")
        base = RaCoAlikedLightGlueMatcher(args.models, args.threads)
        return MutualNNAdapter(base, min_cos=args.min_cos, max_ratio=args.max_ratio)
    if name == "xfeat-onnx":
        if args.xfeat_model is None:
            raise ValueError("--xfeat-model is required for xfeat-onnx")
        return XFeatMatcher(
            backend="onnx",
            model_path=args.xfeat_model,
            expected_sha256=args.xfeat_sha256,
            threads=args.threads,
            provider=args.provider,
            top_k=args.top_k,
            min_cos=args.min_cos,
            max_ratio=args.max_ratio,
        )
    if name == "xfeat-torch":
        return XFeatMatcher(
            backend="torch",
            threads=args.threads,
            device=args.device,
            top_k=args.top_k,
            min_cos=args.min_cos,
            max_ratio=args.max_ratio,
        )
    if name == "disk-lg":
        return KorniaDiskLightGlueMatcher(
            max_keypoints=args.disk_max_kp, device=args.device, threads=args.threads
        )
    raise ValueError(f"Unsupported matcher: {name}")


def _body_en(pose: dict[str, Any], t_bc: np.ndarray, origin: np.ndarray) -> np.ndarray:
    r_wc = np.asarray(pose["r_world_camera"], dtype=float)
    r_wb = r_wc @ t_bc[:3, :3].T
    cam_local = np.asarray(pose["enu_m"], dtype=float) - origin
    body_local = cam_local - r_wb @ t_bc[:3, 3]
    return body_local[:2] + origin[:2]


def _run_visual(
    data_dir: Path,
    case_name: str,
    matcher_name: str,
    matcher,
    out_json: Path,
    *,
    protocol: str,
    cache_dir: Path | None,
    self_prior_path: Path | None,
) -> tuple[dict[str, Any], float]:
    """Run identical Stage 13.3 or strict-global visual search for one (case, matcher)."""
    manifest = json.loads((data_dir / "inputs.json").read_bytes())
    map_info = json.loads((data_dir / "map.json").read_bytes())
    bounds = tuple(int(x) for x in map_info["bounds_m"])
    campaign = str(manifest.get("campaign", case_name))
    frames = manifest["camera"]["frames"]
    camera = json.loads((data_dir / "camera.json").read_bytes())

    store = MapStore(
        data_dir / "ortho.tif",
        data_dir / "dsm.tif",
        expected_crs=MAP_CRS,
        expected_bounds=bounds,
        expected_ortho_sha256=map_info["ortho"]["sha256"],
        expected_dsm_sha256=map_info["dsm"]["sha256"],
        cache_dir=cache_dir,
    )
    gray_ortho, affine = store.load_ortho()
    surface = store.load_surface()
    refs, cache_hit = store.load_or_extract_tiles(
        gray_ortho, affine, matcher, TILE_METERS, STRIDE_METERS, TILE_MODEL_PX
    )
    boxes = tile_bounds(gray_ortho.shape, affine, TILE_METERS, STRIDE_METERS)

    if protocol == "stage13_3":
        adaptive = AdaptiveAcceptance(enabled=True, require_centre_in=False)
        merge_tiles = True
        merge_only_weak = True
        merge_skip = 3 * MIN_INLIERS
        dsm_sigma = 1.5
    else:
        adaptive = AdaptiveAcceptance(enabled=False, require_centre_in=True)
        merge_tiles = False
        merge_only_weak = True
        merge_skip = None
        dsm_sigma = 0.0

    priors = {}
    if self_prior_path is not None:
        ext = json.loads((data_dir / "extrinsics.json").read_bytes())
        priors = _load_causal_priors(
            self_prior_path, np.asarray(ext["T_bc"], float), np.array([*bounds[:2], 0.0])
        )

    print(
        f"[{case_name} | {matcher_name} | {protocol}] tiles={len(refs)} cache_hit={cache_hit} "
        f"priors={len(priors)}",
        flush=True,
    )
    t_start = time.perf_counter()
    rows = []
    for row in frames:
        path = data_dir / f"{row['frame']}.png"
        if fingerprint(path) != row["sha256"]:
            raise ValueError(f"Unexpected camera bytes: {path.name}")
        gray = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
        if gray is None or gray.shape != (camera["height"], camera["width"]):
            raise ValueError(f"Unexpected camera frame dimensions: {path.name}")
        res = visual_row(
            row, gray, refs, matcher, surface, camera, bounds, MIN_INLIERS, ROTATIONS,
            prior=priors.get(row["frame"]),
            tile_boxes=boxes if priors else None,
            allow_fallback=True,
            adaptive=adaptive,
            merge_tile_correspondences=merge_tiles,
            merge_only_on_weak=merge_only_weak,
            merge_skip_min_inliers=merge_skip,
            dsm_sigma_m=dsm_sigma,
        )
        rows.append(res)
        print(
            f"  {res['frame']}: {res['status']} pairs={res['max_pairs']} "
            f"inl={res['max_pnp_inliers']} t={res.get('latency_ms', 0.0) / 1000.0:.2f}s",
            flush=True,
        )
    wall_s = time.perf_counter() - t_start
    payload = {
        "schema": "ltc-forest-visual-v1",
        "campaign": campaign,
        "case": case_name,
        "horizontal_crs": MAP_CRS,
        "inputs_sha256": fingerprint(data_dir / "inputs.json"),
        "map_sha256": fingerprint(data_dir / "map.json"),
        "model_sha256": matcher.model_sha256,
        "method": {
            "matcher_id": getattr(matcher, "report_id", matcher.model_id),
            "matcher_key": matcher_name,
            "protocol": protocol,
            "reference_cache_hit": cache_hit,
            "reference_windows": len(refs),
            "tile_m": TILE_METERS,
            "max_stride_m": STRIDE_METERS,
            "query_long_edge_px": QUERY_MODEL_PX,
            "tile_edge_px": TILE_MODEL_PX,
            "inliers_min": MIN_INLIERS,
            "merge_tile_correspondences": merge_tiles,
            "merge_only_on_weak": merge_only_weak,
            "merge_skip_min_inliers": merge_skip,
            "dsm_sigma_m": dsm_sigma,
            "wall_time_s": wall_s,
            "runtime": matcher.runtime,
        },
        "rows": rows,
    }
    write_json(out_json, payload)
    return payload, wall_s


def _generate_self_prior(data_dir: Path, visual_json: Path, prior_path: Path) -> Path:
    """Run the robust fusion over a matcher's pass-1 visual to emit its own
    causal prior (a ``natural``+``guide_output`` trajectory report that
    ``_load_causal_priors`` can read back).  Used only by ``--end-to-end``."""
    from lab.ltc import ltc_fusion_robust

    if prior_path.exists():
        prior_path.unlink()
    ltc_fusion_robust.fuse(data_dir, visual_json, fingerprint(visual_json), prior_path,
                           continuous_imu=True)
    return prior_path


def _raw_audit(visual: dict[str, Any], data_dir: Path, ins_path: Path) -> dict[str, Any]:
    rows = visual["rows"]
    map_info = json.loads((data_dir / "map.json").read_bytes())
    origin = np.array([*map_info["bounds_m"][:2], 0.0], dtype=float)
    t_bc = np.asarray(json.loads((data_dir / "extrinsics.json").read_bytes())["T_bc"], dtype=float)
    stamps = np.array([int(r["timestamp_us"]) for r in rows], dtype=np.int64)
    coords, _ = parse_reference(ins_path.read_text(encoding="utf-8"), stamps)

    errs = []
    status_counts: dict[str, int] = {}
    lat_ms = []
    for row, truth in zip(rows, coords):
        st = str(row.get("status", "no_match"))
        status_counts[st] = status_counts.get(st, 0) + 1
        if "latency_ms" in row and row["latency_ms"] is not None:
            lat_ms.append(float(row["latency_ms"]))
        pose = row.get("camera_pose")
        if pose is not None:
            errs.append(float(np.linalg.norm(_body_en(pose, t_bc, origin) - truth[:2])))
    fa_25 = sum(1 for e in errs if e > 25.0)
    stats = error_stats(errs) if errs else None
    total_wall_s = visual.get("method", {}).get("wall_time_s")
    if total_wall_s is None and lat_ms:
        total_wall_s = sum(lat_ms) / 1000.0
    return {
        "n_frames": len(rows),
        "n_fix": len(errs),
        "status_counts": status_counts,
        "raw_stats": stats,
        "false_accepts_gt25m": fa_25,
        "total_wall_s": total_wall_s,
        "mean_s_per_frame": None if total_wall_s is None else float(total_wall_s) / max(len(rows), 1),
    }


def _eval_eskf(
    visual: dict[str, Any],
    data_dir: Path,
    ins_path: Path,
    *,
    use_info_matrix: bool,
    use_multi_hypothesis: bool,
    max_refit_speed_mps: float = 70.0,
) -> dict[str, Any]:
    """Evaluate frozen visual JSON with ESKF (`landmark_visual=None` on water)."""
    rows = visual["rows"]
    map_info = json.loads((data_dir / "map.json").read_bytes())
    bounds = tuple(int(x) for x in map_info["bounds_m"])
    t_bc = np.asarray(json.loads((data_dir / "extrinsics.json").read_bytes())["T_bc"], dtype=float)
    camera = json.loads((data_dir / "camera.json").read_bytes())
    imu = load_imu(data_dir / "imu.csv", rows[0]["timestamp_us"])
    noise = imu_noise(json.loads((data_dir / "imu_noise.json").read_bytes()))
    origin = np.array([*bounds[:2], 0.0], dtype=float)

    store = MapStore(
        data_dir / "ortho.tif",
        data_dir / "dsm.tif",
        expected_crs=MAP_CRS,
        expected_bounds=bounds,
        expected_ortho_sha256=map_info["ortho"]["sha256"],
        expected_dsm_sha256=map_info["dsm"]["sha256"],
    )
    dsm_vo = DsmVoBridge(store.load_surface(), camera["K"], camera["dist"])
    loc = VelocityRefitOnlineLocalizer(
        RefitOnlineConfig(use_info_matrix=use_info_matrix, max_refit_speed_mps=max_refit_speed_mps)
    )
    mh = MultiHypothesisESKF() if use_multi_hypothesis else None

    t0 = rows[0]["timestamp_us"]
    positions: list[list[float] | None] = []
    prev_gray = prev_t = prev_p_cam = prev_r_wc = None

    for row in rows:
        stamp = int(row["timestamp_us"])
        t = (stamp - t0) * 1e-6
        pose = row.get("camera_pose")
        fixes = [(body_fix(pose, t, t_bc, origin), pose)] if pose is not None else []
        multi_fixes, multi_qualities = _stage12_multi_fixes(row, t, t_bc, origin)
        has_visual = bool(fixes) or bool(multi_fixes)
        gray = cv2.imdecode(
            np.frombuffer((data_dir / f"{row['frame']}.png").read_bytes(), np.uint8),
            cv2.IMREAD_GRAYSCALE,
        )

        est = None
        if loc.state is not None and prev_gray is not None and prev_p_cam is not None and not has_visual:
            pred = loc.state.clone()
            pred.predict(imu, t, noise)
            est = dsm_vo.estimate(prev_gray, gray, prev_p_cam, prev_r_wc, pred.r @ t_bc[:3, :3], t - prev_t)

        pos = None
        if loc.state is None:
            init_fix = fixes[0][0] if fixes else (multi_fixes[0] if multi_fixes else None)
            if init_fix is not None:
                loc.initialize(init_fix)
                if mh is not None:
                    mh.seed_from_state(loc.state)
                pos = (loc.state.p[:2] + origin[:2]).tolist()
        else:
            use_vo = (
                est is not None and est.valid
                and est.velocity_world is not None and est.cov_vel is not None
                and not has_visual
            )
            loc.step_fast(
                row["frame"], stamp, t, imu, noise,
                vo_vel=est.velocity_world if use_vo else None,
                vo_cov=est.cov_vel if use_vo else None,
            )
            if mh is not None and mh.is_multimodal:
                mh.predict_all(
                    imu, t, noise,
                    vo_vel=est.velocity_world if use_vo else None,
                    vo_cov=est.cov_vel if use_vo else None,
                )
            if has_visual:
                ref_pose = pose if pose is not None else (multi_qualities[0] if multi_qualities else {})
                coast_s = t - loc.state.last
                strict_mode = str(ref_pose.get("acceptance_mode") or "strict") == "strict"
                strong = (
                    strict_mode
                    and coast_s >= REACQ_AGE_S
                    and (ref_pose.get("inliers") or 0) >= REACQ_MIN_INLIERS
                    and (ref_pose.get("hull_fraction") or 0.0) >= REACQ_MIN_HULL
                )
                if multi_fixes:
                    info_bodies = [
                        body_info_from_quality(q, f.r, t_bc) if use_info_matrix else None
                        for f, q in zip(multi_fixes, multi_qualities)
                    ]
                    can_branch = (
                        mh is not None and not strong and loc.refit_count >= 2
                        and (mh.is_multimodal or mh.count_modes(multi_fixes, multi_qualities) >= 2)
                    )
                    if can_branch:
                        if not mh.is_multimodal:
                            mh.seed_from_state(loc.state)
                        mh.observe_candidates(multi_fixes, multi_qualities, info_bodies=info_bodies)
                        if mh.active_state is not None:
                            loc.state = mh.active_state.clone()
                            loc.buffer.record(loc.state)
                    else:
                        loc.apply_multi_fix(
                            multi_fixes, multi_qualities, imu, noise, current_t=t,
                            strong_reacq=strong, single_candidate=True, info_bodies=info_bodies,
                        )
                        if mh is not None and loc.state is not None:
                            mh.seed_from_state(loc.state)
                else:
                    fix, pose_dict = fixes[0]
                    info_b = body_info_from_quality(pose_dict, fix.r, t_bc) if use_info_matrix else None
                    if mh is not None and mh.is_multimodal and not strong:
                        mh.observe_candidates([fix], [pose_dict], info_bodies=[info_b])
                        if mh.active_state is not None:
                            loc.state = mh.active_state.clone()
                            loc.buffer.record(loc.state)
                    else:
                        loc.apply_delayed_fix(
                            fix, imu, noise, current_t=t, pose_quality=pose_dict,
                            info_body=info_b, strong_reacq=strong, single_candidate=True,
                        )
                        if mh is not None and loc.state is not None:
                            mh.seed_from_state(loc.state)
            active_state = mh.active_state if (mh is not None and mh.is_multimodal) else loc.state
            pos = (active_state.p[:2] + origin[:2]).tolist()

        positions.append(pos)
        prev_gray = gray
        prev_t = t
        if loc.state is not None:
            prev_p_cam = loc.state.p + loc.state.r @ t_bc[:3, 3] + origin
            prev_r_wc = loc.state.r @ t_bc[:3, :3]
        else:
            prev_p_cam = prev_r_wc = None

    stamps = np.array([int(r["timestamp_us"]) for r in rows], dtype=np.int64)
    coords, _ = parse_reference(ins_path.read_text(encoding="utf-8"), stamps)
    errs = [
        None if p is None else float(np.linalg.norm(np.asarray(p[:2]) - truth[:2]))
        for p, truth in zip(positions, coords)
    ]
    valid = [e for e in errs if e is not None]
    stats = error_stats(valid) if valid else None
    counts = None
    if valid:
        counts = {
            "le5": sum(1 for e in valid if e <= 5.0),
            "le10": sum(1 for e in valid if e <= 10.0),
            "le25": sum(1 for e in valid if e <= 25.0),
            "n_out": len(valid),
        }
    return {
        "metrics": stats,
        "counts": counts,
        "refit_count": loc.refit_count,
        "mh_splits": mh.stats.splits if (mh is not None and hasattr(mh, "stats")) else 0,
    }


def _fmt_num(val: float | None, digits: int = 2) -> str:
    return "—" if val is None else f"{val:.{digits}f}"


def _write_markdown_table(summary: dict[str, Any], out_path: Path) -> None:
    lines = [
        f"# External Matcher Horizontal Benchmark (`protocol={summary['protocol']}`, `max_refit_speed_mps=70.0`)",
        "",
        "| Case | Matcher | Time (s) | Raw Fix | Raw Med / RMSE / Max (m) | >25 m FA | ESKF base RMSE/Med | ESKF +info RMSE/Med | +info+MH (splits) | ≤5 / ≤10 / ≤25 m |",
        "|---|---|---:|---:|---|---:|---|---|---|---|",
    ]
    for rec in summary["results"]:
        raw = rec["raw"]
        rs = raw["raw_stats"]
        raw_str = "—" if rs is None else f"{rs['median_m']:.2f} / {rs['rmse_m']:.2f} / {rs['max_m']:.2f}"
        eb = rec["eskf_base"]["metrics"]
        ei = rec["eskf_info"]["metrics"]
        em = rec["eskf_info_mh"]["metrics"]
        ec = rec["eskf_info_mh"]["counts"]
        splits = rec["eskf_info_mh"]["mh_splits"]
        b_str = "—" if eb is None else f"{eb['rmse_m']:.2f} / {eb['median_m']:.2f}"
        i_str = "—" if ei is None else f"{ei['rmse_m']:.2f} / {ei['median_m']:.2f}"
        m_str = "—" if em is None else f"{em['rmse_m']:.2f} / {em['median_m']:.2f} ({splits})"
        c_str = "0 / 0 / 0" if ec is None else f"{ec['le5']} / {ec['le10']} / {ec['le25']}"
        lines.append(
            f"| `{rec['case']}` | `{rec['matcher']}` | {_fmt_num(raw['total_wall_s'], 1)} | "
            f"{raw['n_fix']}/{raw['n_frames']} | {raw_str} | {raw['false_accepts_gt25m']} | "
            f"{b_str} | {i_str} | {m_str} | {c_str} |"
        )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache", type=Path, required=True, help="Prepared LTC cache directory")
    p.add_argument("--ins", type=Path, required=True, help="Directory holding ins-slice-<case>.csv files")
    p.add_argument("--out", type=Path, required=True, help="Output directory")
    p.add_argument("--models", type=Path, default=None, help="Directory containing RaCo-ALIKED / LightGlue ONNX models")
    p.add_argument("--feature-cache", type=Path, default=None, help="Optional MapStore tile feature cache dir")
    p.add_argument("--cases", nargs="+", default=["water_long_31s", "suburb_winter_11s", "suburb_summer_11s"])
    p.add_argument("--matchers", nargs="+", choices=ALL_MATCHERS, default=["sift", "raco-aliked-mnn", "raco-aliked-lg"])
    p.add_argument("--protocol", choices=("strict-global", "stage13_3"), default="strict-global")
    p.add_argument("--reuse", nargs="*", default=[], help="Reuse frozen JSON: matcher:case=path.json")
    p.add_argument("--self-prior", nargs="*", default=[], help="Optional self-prior JSON: matcher:case=path.json")
    p.add_argument("--xfeat-model", type=Path, default=None)
    p.add_argument("--xfeat-sha256", default=None)
    p.add_argument("--disk-max-kp", type=int, default=1024)
    p.add_argument("--top-k", type=int, default=2048)
    p.add_argument("--min-cos", type=float, default=0.80)
    p.add_argument("--max-ratio", type=float, default=0.92)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--provider", default="CPUExecutionProvider")
    p.add_argument("--device", default="cpu")
    p.add_argument("--end-to-end", action="store_true",
                   help="Two-pass per matcher: pass-1 global visual (no prior) -> robust-fusion "
                        "self-prior -> pass-2 prior-guided visual -> ESKF. Requires --protocol "
                        "stage13_3 acceptance; much slower (each visual pass runs the full search).")
    args = p.parse_args()

    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    reuse_map = _parse_kv_map(args.reuse, expect_pair_key=True)
    prior_map = _parse_kv_map(args.self_prior, expect_pair_key=True)

    vis_dir = args.out / "visuals"
    vis_dir.mkdir(parents=True, exist_ok=True)
    results = []

    matchers_cache: dict[str, Any] = {}
    for matcher_name in args.matchers:
        for case_name in args.cases:
            data_dir = args.cache / case_name
            ins_candidates = [args.ins / f"ins-slice-{case_name}.csv"]
            if case_name == "forest01":
                ins_candidates.append(args.ins / "ins-slice.csv")
            elif case_name in ("water_base", "water_landmark"):
                ins_candidates.append(args.ins / "ins-slice-random-water01.csv")
            ins_path = next((p for p in ins_candidates if p.exists()), ins_candidates[0])
            if not data_dir.exists() or not ins_path.exists():
                raise FileNotFoundError(f"Missing data or INS slice for {case_name}: {data_dir} / {ins_path}")

            reused = reuse_map.get((matcher_name, case_name))
            if args.end_to_end:
                out_json = vis_dir / f"{case_name}_{matcher_name}_{args.protocol}_e2e.json"
            else:
                out_json = vis_dir / f"{case_name}_{matcher_name}_{args.protocol}.json"
            if reused is not None:
                print(f"[reuse] {case_name} | {matcher_name} <- {reused}", flush=True)
                visual = json.loads(reused.read_text(encoding="utf-8"))
                out_json.write_text(reused.read_text(encoding="utf-8"), encoding="utf-8")
            elif out_json.exists():
                print(f"[resume] {case_name} | {matcher_name} <- {out_json}", flush=True)
                visual = json.loads(out_json.read_text(encoding="utf-8"))
            else:
                if matcher_name not in matchers_cache:
                    matchers_cache[matcher_name] = _build_matcher(matcher_name, args)
                matcher = matchers_cache[matcher_name]
                if args.end_to_end:
                    priors_dir = args.out / "priors"
                    priors_dir.mkdir(parents=True, exist_ok=True)
                    # The plain {protocol} visual is the global no-prior pass-1;
                    # reuse it instead of re-running the expensive global search.
                    noprior_json = vis_dir / f"{case_name}_{matcher_name}_{args.protocol}.json"
                    pass1_json = vis_dir / f"{case_name}_{matcher_name}_{args.protocol}_e2e_pass1.json"
                    if pass1_json.exists():
                        pass1_src = pass1_json
                        print(f"[resume-pass1] {case_name} | {matcher_name} <- {pass1_json}", flush=True)
                    elif noprior_json.exists():
                        pass1_src = noprior_json
                        print(f"[e2e-pass1-reuse] {case_name} | {matcher_name} <- {noprior_json.name}", flush=True)
                    else:
                        _run_visual(data_dir, case_name, matcher_name, matcher, pass1_json,
                                    protocol=args.protocol, cache_dir=args.feature_cache,
                                    self_prior_path=None)
                        pass1_src = pass1_json
                        print(f"[e2e-pass1] {case_name} | {matcher_name} -> {pass1_json.name}", flush=True)
                    prior_path = priors_dir / f"{case_name}_{matcher_name}_prior.json"
                    print(f"[e2e-prior] {case_name} | {matcher_name}: fusing {pass1_src.name} -> prior", flush=True)
                    _generate_self_prior(data_dir, pass1_src, prior_path)
                    visual, _ = _run_visual(data_dir, case_name, matcher_name, matcher, out_json,
                                            protocol=args.protocol, cache_dir=args.feature_cache,
                                            self_prior_path=prior_path)
                else:
                    visual, _ = _run_visual(
                        data_dir, case_name, matcher_name, matcher, out_json,
                        protocol=args.protocol,
                        cache_dir=args.feature_cache,
                        self_prior_path=prior_map.get((matcher_name, case_name)),
                    )

            raw = _raw_audit(visual, data_dir, ins_path)
            eskf_base = _eval_eskf(visual, data_dir, ins_path, use_info_matrix=False, use_multi_hypothesis=False, max_refit_speed_mps=70.0)
            eskf_info = _eval_eskf(visual, data_dir, ins_path, use_info_matrix=True, use_multi_hypothesis=False, max_refit_speed_mps=70.0)
            eskf_mh = _eval_eskf(visual, data_dir, ins_path, use_info_matrix=True, use_multi_hypothesis=True, max_refit_speed_mps=70.0)
            results.append({
                "case": case_name,
                "matcher": matcher_name,
                "protocol": args.protocol,
                "visual_json": str(out_json),
                "reused": reused is not None,
                "raw": raw,
                "eskf_base": eskf_base,
                "eskf_info": eskf_info,
                "eskf_info_mh": eskf_mh,
            })

    summary = {
        "schema": "external-matcher-bench-v1",
        "protocol": args.protocol,
        "max_refit_speed_mps": 70.0,
        "cases": args.cases,
        "matchers": args.matchers,
        "results": results,
    }
    e2e_suffix = "_e2e" if args.end_to_end else ""
    summary_path = args.out / f"external_matcher_summary_{args.protocol}{e2e_suffix}.json"
    table_path = args.out / f"external_matcher_table_{args.protocol}{e2e_suffix}.md"
    write_json(summary_path, summary)
    _write_markdown_table(summary, table_path)
    print(f"\n[done] Summary: {summary_path}\n[done] Table:   {table_path}")


if __name__ == "__main__":
    main()
