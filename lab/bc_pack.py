"""Download a small, attributed BC ortho tile; verify the package offline."""

from argparse import ArgumentParser
from datetime import date
from hashlib import sha256
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.io import MemoryFile
from rasterio.transform import Affine
from rasterio.windows import from_bounds

from trailfix.geo import load_reference


H = "https://geospatial.hakai.org/ags/rest/services/RPAS/"
MORICE_ID = "skeena-morice-2026-wedzin_morice_km61-odm_orthophoto-odm_orthophoto"
SITES = {
    "quadra": {"title": "Quadra Island / Annex", "date": "2021-05-27", "url": H + "RPAS_Mosaic_RI_2021/ImageServer/exportImage",
               "catalog": "https://doi.org/10.21966/mc7v-dx06", "credit": "Hakai Institute / Hakai Geospatial; McInnes and Holmes",
               "bbox": (1055712, 566859, 1055836, 566997), "epsg": 3153, "size": (1240, 1380), "raster": 39},
    "botanical": {"title": "Botanical Beach", "date": "2025-06-25", "url": H + "Rocky_Intertidal_orthos_2025/ImageServer/exportImage",
                  "catalog": "https://doi.org/10.21966/mc7v-dx06", "credit": "Hakai Institute / Hakai Geospatial; McInnes and Holmes",
                  "bbox": (1114774, 391192, 1114890, 391294), "epsg": 3153, "size": (1160, 1020), "raster": 2224},
    "morice": {"title": "Wedzin Kwa / Morice River", "date": "2026-09-23",
               "url": "https://imagery-uav-bc.s3.amazonaws.com/skeena/morice/2026/wedzin_morice_km61/odm_orthophoto/odm_orthophoto.tif",
               "catalog": "https://images.a11s.one/collections/stac-imagery-uav-bc/items/" + MORICE_ID,
               "credit": "New Graph Environment and contributors, stac-imagery-uav-bc",
               "bbox": (610920, 6007182, 611160, 6007422), "epsg": 32609, "size": (1200, 1200)},
}


def get_hakai(site):
    query = urlencode({"bbox": ",".join(map(str, site["bbox"])), "bboxSR": site["epsg"], "imageSR": site["epsg"],
                       "size": ",".join(map(str, site["size"])), "format": "tiff", "f": "image",
                       "pixelType": "U8", "adjustAspectRatio": "false", "interpolation": "RSP_BilinearInterpolation",
                       "mosaicRule": json.dumps({"mosaicMethod": "esriMosaicLockRaster", "lockRasterIds": [site["raster"]]})})
    endpoint = site["url"] + "?" + query
    with urlopen(endpoint, timeout=50) as response:
        payload = response.read(32_000_001)
    if not payload.startswith((b"II*\0", b"MM\0*")) or len(payload) > 32_000_000:
        raise ValueError("Expected a bounded GeoTIFF from the official export API")
    with MemoryFile(payload) as mem, mem.open() as ds:
        if ds.crs.to_epsg() != site["epsg"] or tuple(ds.bounds) != site["bbox"]:
            raise ValueError("Unexpected raster bounds/CRS")
        rgb = ds.read((1, 2, 3))
        return rgb, np.any(rgb, axis=0), ds.transform, endpoint


def get_cog(site):
    # Read only a window over HTTP; do not download a province or the whole source object.
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
                      GDAL_HTTP_TIMEOUT="30", GDAL_HTTP_MAX_RETRY="1", GDAL_PAM_ENABLED="NO"):
        with rasterio.open(site["url"]) as ds:
            if ds.crs.to_epsg() != site["epsg"]:
                raise ValueError("The published GeoTIFF's CRS changed")
            w, h = site["size"]
            window = from_bounds(*site["bbox"], ds.transform)
            rgb = ds.read((1, 2, 3), window=window, out_shape=(3, h, w), resampling=Resampling.bilinear)
            mask = ds.dataset_mask(window=window, out_shape=(h, w), resampling=Resampling.nearest) > 0
            transform = ds.window_transform(window) @ Affine.scale(window.width / w, window.height / h)
            return rgb, mask, transform, site["url"]


def fetch(key, output):
    site = SITES[key]
    if output.exists():
        raise FileExistsError(output)
    rgb, mask, transform, source = (get_hakai(site) if "raster" in site else get_cog(site))
    if not mask.any():
        raise ValueError("No valid imagery at this site's selected window")
    w, h = site["size"]
    if rgb.shape != (3, h, w):
        raise ValueError("Unexpected raster dimensions")
    output.mkdir(parents=True)
    tiff = output / "ortho.tif"
    with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True), rasterio.open(
        tiff, "w", driver="GTiff", width=w, height=h, count=3, dtype="uint8", crs=f"EPSG:{site['epsg']}",
        transform=transform, photometric="RGB", tiled=True, blockxsize=256, blockysize=256,
        compress="deflate", predictor=2
    ) as dst:
        dst.write(rgb)
        dst.write_mask(mask.astype("uint8") * 255)
        dst.update_tags(TITLE=site["title"], SOURCE=site["catalog"], CREDIT=site["credit"], LICENSE="CC BY 4.0",
                        PROCESSING="Source clipped, RGB exported and validity mask preserved", ACQUISITION_DATE=site["date"])
    data = tiff.read_bytes()
    ref = load_reference(data, site["title"])
    to_wgs = Transformer.from_crs(site["epsg"], 4326, always_xy=True)
    manifest = {"site": key, "title": site["title"], "acquisition": site["date"], "download_date": date.today().isoformat(),
                "catalog": site["catalog"], "source": source, "credit": site["credit"],
                "license": "https://creativecommons.org/licenses/by/4.0/", "raster": tiff.name, "width_height": [w, h],
                "crs": f"EPSG:{site['epsg']}", "bbox_projected": site["bbox"], "bbox_wgs84": to_wgs.transform_bounds(*site["bbox"]),
                "gsd_m": round(ref.gsd_m, 4), "valid_fraction": round(float(ref.valid.mean()), 4),
                "file_bytes": len(data), "sha256": sha256(data).hexdigest(), "dem_included": False}
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    return check(output)


def check(folder):
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf8"))
    data = (folder / "ortho.tif").read_bytes()
    if len(data) != manifest["file_bytes"] or sha256(data).hexdigest() != manifest["sha256"]:
        raise ValueError("Offline GeoTIFF failed the manifest hash or length check")
    ref = load_reference(data, manifest["title"])
    if list(ref.rgb.shape[1::-1]) != manifest["width_height"] or ref.crs.to_epsg() != int(manifest["crs"].split(":")[1]):
        raise ValueError("Unexpected dimensions or CRS in cached GeoTIFF")
    return {"offline_read_ok": True, **manifest}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    download = modes.add_parser("download")
    download.add_argument("site", choices=SITES)
    download.add_argument("folder", type=Path)
    modes.add_parser("check").add_argument("folder", type=Path)
    args = parser.parse_args()
    print(json.dumps(fetch(args.site, args.folder) if args.mode == "download" else check(args.folder), ensure_ascii=False, indent=2))
