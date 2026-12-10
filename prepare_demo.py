"""Build the bundled simulated photo and its reference files from two local rasters."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from pyproj import Transformer
import rasterio


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ortho", type=Path)
    parser.add_argument("dem", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    opts = parser.parse_args()
    out = opts.output
    out.mkdir(parents=True, exist_ok=True)
    if any((out / f).exists() for f in ("ortho.tif", "dem.tif", "frame.jpg", "scenario.json")):
        parser.error("the output directory already contains a demo; choose a new directory")

    with rasterio.open(opts.ortho) as src:
        if src.shape != (1300, 1700) or src.crs.to_epsg() != 32613 or tuple(src.bounds) != (478617, 4435612, 479977, 4436652):
            parser.error("ortho does not match the Boulder archive extent documented in demo/SOURCES.md")
        profile = src.profile
        rgb = np.ascontiguousarray(src.read((1, 2, 3)).transpose(1, 2, 0))
        east, north = src.transform @ (430.5, 483.5)
        lon, lat = Transformer.from_crs(src.crs, 4326, always_xy=True).transform(east, north)
    profile.update(driver="GTiff", count=3, compress="JPEG", photometric="YCBCR",
                   interleave="pixel", tiled=True, blockxsize=256, blockysize=256, jpeg_quality=94)
    with rasterio.open(out / "ortho.tif", "w", **profile) as dst:
        dst.write(rgb.transpose(2, 0, 1))
        dst.update_tags(SOURCE="USDA FSA NAIP via USGS The National Map")

    with rasterio.open(opts.dem) as src:
        dem_profile = src.profile
        heights = src.read(1)
        x, y = Transformer.from_crs(32613, src.crs, always_xy=True).transform(east, north)
        r, c = src.index(x, y)
        elevation = float(heights[r, c])
    dem_profile.update(driver="GTiff", compress="DEFLATE", predictor=3)
    with rasterio.open(out / "dem.tif", "w", **dem_profile) as dst:
        dst.write(heights, 1)
        dst.set_band_unit(1, "metre")
        dst.update_tags(SOURCE="USGS The National Map / 3DEP", VERTICAL_DATUM="NAVD88")

    # The view is a warped crop of the reference, not a real second-camera observation.
    quad = np.float32([[139, 190], [918, 108], [960, 675], [220, 723]])
    frame_corners = np.float32([[0, 0], [859, 0], [859, 639], [0, 639]])
    warp = cv2.getPerspectiveTransform(quad, frame_corners)
    frame = cv2.warpPerspective(rgb, warp, (860, 640))
    frame = cv2.GaussianBlur(frame, (3, 3), .6)
    noise = np.random.default_rng(42).normal(0, .95, frame.shape[:2])
    frame = np.clip(frame * [1.085, 1.04, .99] + [4, 4, 7] + noise[..., None], 0, 255).astype(np.uint8)
    marker = cv2.perspectiveTransform(np.float32([[[430, 483]]]), warp)[0, 0]
    p = tuple(np.round(marker).astype(int).tolist())
    cv2.circle(frame, p, 7, (245, 242, 221), -1, cv2.LINE_AA)
    cv2.circle(frame, p, 5, (221, 109, 33), -1, cv2.LINE_AA)
    Image.fromarray(frame).save(out / "frame.jpg", "JPEG", quality=90)

    scenario = {
        "name": "Boulder Valley Ranch / 模拟航拍照片",
        "frame_is_simulated": True,
        "ortho_credit": "USDA NAIP · USGS The National Map",
        "dem_credit": "USGS 3DEP · The National Map",
        "vertical_datum": "NAVD88",
        "frame_marker_xy": [round(float(v), 2) for v in marker],
        "reference_marker_xy": [430, 483],
        "expected_latitude": lat,
        "expected_longitude": lon,
        "expected_ground_elevation_m": round(elevation, 1),
    }
    (out / "scenario.json").write_text(json.dumps(scenario, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(scenario, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
