"""Dataset-neutral RC6 single-frame evaluation. No navigation or GPS prior."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import rasterio

from lab.ltc import ltc_forest_vision as fv
from lab.ltc.io_utils import fingerprint, write_json
from trailfix.core.matcher import RaCoAlikedLightGlueMatcher, extract_reference_tiles, tile_bounds
from trailfix.datasets.batvik import Batvik, reference_xy
from trailfix.datasets.sequence import LTC

CONFIG = Path(__file__).resolve().parents[1]/"configs/geofusion.json"


def load_maps(seq, bounds):
    store = seq.maps
    if seq.dataset == "ltc":
        if bounds is not None:
            raise ValueError("LTC uses its frozen map window")
        gray, affine = store.load_ortho()
        bounds = store.expected_bounds
    else:
        if bounds is None:
            raise ValueError("Specify a fixed map window in EPSG:3067")
        with rasterio.open(store.ortho_path) as src:
            if src.crs != rasterio.crs.CRS.from_epsg(3067) or src.count < 3:
                raise ValueError("Expected TM35FIN RGB ortho")
            if src.transform.b or src.transform.d or not np.isclose(src.transform.a, -src.transform.e):
                raise ValueError("Expected north-up square pixels")
            window = src.window(*bounds)
            if (window.col_off < -1e-5 or window.row_off < -1e-5 or
                    window.col_off+window.width > src.width+1e-5 or
                    window.row_off+window.height > src.height+1e-5):
                raise ValueError("Window outside orthophoto")
            if not np.allclose(window.flatten(), np.round(window.flatten()), rtol=0, atol=1e-5):
                raise ValueError("Align map window to raster pixels")
            window = rasterio.windows.Window(*map(round, window.flatten()))
            affine = src.window_transform(window)
            rgb = src.read([1, 2, 3], window=window)
            gray = cv2.cvtColor(rgb.transpose(1, 2, 0), cv2.COLOR_RGB2GRAY)
        with rasterio.open(store.dsm_path) as dem:
            w,s,e,n = dem.bounds
            if not (w <= bounds[0] < bounds[2] <= e and s <= bounds[1] < bounds[3] <= n):
                raise ValueError("Window outside DEM")
    return gray, affine, store.load_surface(), bounds


def predict(seq, indices, maps, model):
    gray, affine, surface, bounds = maps
    config = json.loads(CONFIG.read_bytes())
    config["acceptance"].update(config["variants"]["subspace"]["acceptance"])
    gate = fv.AdaptiveAcceptance(**config["acceptance"])
    refs = extract_reference_tiles(gray, affine, model, fv.TILE_METERS, fv.STRIDE_METERS, fv.TILE_MODEL_PX)
    if not refs:
        raise ValueError("No reference tiles in map window")
    boxes = tile_bounds(gray.shape, affine, fv.TILE_METERS, fv.STRIDE_METERS)
    rows = []
    for i in indices:
        r = fv.visual_row(seq.frames[i], seq.image(i), refs, model, surface, seq.camera, bounds,
                          adaptive=gate, tile_boxes=boxes, **config["vision"])
        pose = r.get("camera_pose")
        rows.append(dict(frame=r["frame"], timestamp_us=r["timestamp_us"], status=r["status"],
                         camera_pose=pose, image_sha256=fingerprint(seq.images[i])))
    return dict(dataset=seq.dataset, mode="single_frame", crs=seq.maps.expected_crs,
                timeline_sha256=fingerprint(seq.root/"camera/image_timestamps.csv")
                if isinstance(seq, Batvik) else None,
                surface=seq.surface_kind, bounds=list(bounds), config_sha256=fingerprint(CONFIG),
                ortho_sha256=seq.maps.ortho_sha256, elevation_sha256=fingerprint(seq.maps.dsm_path),
                models=model.model_sha256, rows=rows)


def score(root, predictions):
    if predictions["dataset"] != "batvik" or predictions["crs"] != "EPSG:3067":
        raise ValueError("Expected Båtvik predictions")
    if predictions["timeline_sha256"] != fingerprint(root/"camera/image_timestamps.csv"):
        raise ValueError("Flight timeline does not match predictions")
    rows = predictions["rows"]
    times = [r["timestamp_us"] for r in rows]
    if not times or (np.diff(times) <= 0).any():
        raise ValueError("Invalid prediction times")
    truth = reference_xy(root, times)
    errors = [float(np.linalg.norm(p["enu_m"][:2]-xy))
              for r,xy in zip(rows,truth,strict=True) if (p := r["camera_pose"]) is not None]
    return dict(metric="camera_vs_AHRS3_horizontal", queries=len(rows), poses=len(errors),
                rmse_m=float(np.sqrt(np.mean(np.square(errors)))) if errors else None,
                p95_m=float(np.percentile(errors,95)) if errors else None,
                within10_all=sum(e <= 10 for e in errors)/len(rows))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=["ltc","batvik"])
    p.add_argument("root", type=Path)
    for key in ("ortho","dem","models","out","score"):
        p.add_argument("--"+key, type=Path)
    p.add_argument("--bounds", nargs=4, type=int)
    p.add_argument("--device", default="cpu", choices=["cpu","cuda"])
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--limit", type=int, default=1)
    a = p.parse_args()
    if a.score:
        if a.dataset != "batvik":
            p.error("Use existing LTC reference evaluator for LTC")
        print(json.dumps(score(a.root,json.loads(a.score.read_bytes())), allow_nan=False))
        return
    if a.dataset == "batvik" and not (a.ortho and a.dem and a.bounds):
        p.error("Båtvik needs --ortho --dem --bounds WEST SOUTH EAST NORTH")
    seq = LTC(a.root) if a.dataset == "ltc" else Batvik(a.root,a.ortho,a.dem)
    if not 0 <= a.start < len(seq.frames) or min(a.stride,a.limit) < 1:
        p.error("Invalid frame selection")
    indices = range(a.start,len(seq.frames),a.stride)[:a.limit]
    maps = load_maps(seq,a.bounds)
    if not a.models:
        print(seq.dataset,len(seq.frames),seq.image(a.start).shape,seq.maps.expected_crs,maps[3])
        if isinstance(seq,Batvik):
            print("Gimbal samples",len(seq.gimbal_imu()[0]))
            for i in indices:
                seq.rotation_at(seq.stamps[i])
        return
    if not a.out or a.out.exists():
        p.error("Specify a new --out JSON file")
    model = RaCoAlikedLightGlueMatcher(a.models,1,device=a.device)
    write_json(a.out,predict(seq,indices,maps,model))


if __name__ == "__main__":
    main()
