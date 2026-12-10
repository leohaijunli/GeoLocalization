"""Prepare a Blender-only Guide fixture from a known BC ortho + photogrammetric DTM."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.windows import Window, from_bounds

from lab.guide_replay import SCHEMA


ROOT = Path(__file__).resolve().parents[1]
MORICE = ROOT / "examples" / "bc" / "downloaded" / "morice"
S3 = "https://imagery-uav-bc.s3.amazonaws.com/skeena/morice/2026/wedzin_morice_km61/odm_dem/dtm.tif"
STAC = ("https://images.a11s.one/collections/stac-imagery-uav-bc/items/"
        "skeena-morice-2026-wedzin_morice_km61-odm_dem-dtm")
WINDOW = Window(375, 375, 450, 450)


def prepare(folder):
    if folder.exists():
        raise FileExistsError(folder)
    ortho = MORICE / "ortho.tif"
    source = json.loads((MORICE / "manifest.json").read_text(encoding="utf8"))
    if sha256(ortho.read_bytes()).hexdigest() != source["sha256"]:
        raise ValueError("Unexpected Morice texture checksum")
    with rasterio.open(ortho) as ds:
        crs = ds.crs
        if crs.to_epsg() != 32609:
            raise ValueError("Unexpected horizontal CRS")
        transform = ds.window_transform(WINDOW)
        rgb = ds.read((1, 2, 3), window=WINDOW).transpose(1, 2, 0)
        valid = ds.dataset_mask(window=WINDOW) > 0
        west, north = transform @ (0, 0)
        east, south = transform @ (WINDOW.width, WINDOW.height)
    bbox = west, south, east, north
    width, height = round(east - west), round(north - south)
    if (width, height) != (90, 90) or not valid.all():
        raise ValueError("The known window no longer has complete ortho coverage")

    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
                      GDAL_HTTP_TIMEOUT="30", GDAL_HTTP_MAX_RETRY="1", GDAL_PAM_ENABLED="NO"):
        with rasterio.open(S3) as ds:
            if ds.crs != crs:
                raise ValueError("DTM and orthophoto horizontal CRS do not agree")
            clip = from_bounds(*bbox, ds.transform)
            values = ds.read(1, window=clip, out_shape=(height, width),
                             masked=True, resampling=Resampling.bilinear)
            if np.ma.getmaskarray(values).any() or not np.isfinite(values).all():
                raise ValueError("DTM has missing values in the chosen window; do not invent heights")
            dtm_grid = ds.window_transform(clip) @ Affine.scale(clip.width / width, clip.height / height)
    values = np.asarray(values, dtype=np.float32)
    # Input cells are centred at half-pixel; Blender vertices are on the window edges.
    xx, yy = np.meshgrid(np.linspace(-.5, width - .5, 73, dtype=np.float32),
                         np.linspace(-.5, height - .5, 73, dtype=np.float32))
    ground_offset = float(np.median(values))
    grid = cv2.remap(values, xx, yy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) - ground_offset

    folder.mkdir(parents=True)
    Image.fromarray(np.ascontiguousarray(rgb)).save(folder / "ground.png")
    Image.fromarray(valid.astype(np.uint8) * 255).save(folder / "valid.png")
    (folder / "terrain.json").write_text(json.dumps(grid.round(5).tolist()) + "\n", encoding="utf8")
    with rasterio.open(folder / "dtm-window.tif", "w", driver="GTiff", width=width, height=height, count=1,
                       dtype="float32", crs=crs, transform=dtm_grid, compress="deflate", predictor=3) as ds:
        ds.write(values, 1)
        ds.update_tags(SOURCE=S3, LICENCE="CC BY 4.0", CREDIT="New Graph Environment and contributors",
                       VERTICAL_DATUM="Not declared in the source item; do not use for absolute height validation")

    experiment = {"terrain_type": "Photogrammetric bare-earth DTM; used as relative relief",
                  "site": "Wedzin Kwa / Morice River, BC", "source_dtm": S3, "source_dtm_catalog": STAC,
                  "source_ortho_catalog": source["catalog"], "acquisition": source["acquisition"],
                  "source_horizontal_crs": source["crs"], "source_bounds": bbox,
                  "credit": source["credit"], "license": source["license"], "dtm_window_spacing_m": 1,
                  "ortho_spacing_m": source["gsd_m"], "relief_range_m": float(np.ptp(grid)),
                  "local_zero_removed_from_dtm_m": ground_offset, "vertical_datum_verified": False}
    (folder / "terrain-source.json").write_text(json.dumps(experiment, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    meta = {"schema": SCHEMA, "coordinate_frame": "synthetic-local-only", "extent_m": [width, height],
            "frame_size": [896, 672], "lens_mm": 25.7, "sensor_width_mm": 36, "sample_interval_s": 1,
            "terrain_source": "Morice River photogrammetric DTM and ortho, CC BY 4.0; simulated camera",
            "imu_stream": None}
    (folder / "fixture.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8")
    print(json.dumps(experiment, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, help="New output directory for the fixed Morice River test window")
    prepare(p.parse_args().folder)
