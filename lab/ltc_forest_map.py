"""Build a fixed NRW orthophoto and photogrammetric DSM for the LTC forest clip."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.windows import Window, from_bounds

from lab.ltc_forest_cases import CASES, MAP_CRS, ORIGINAL
from lab.ltc_forest_inputs import fetch_file
from lab.uav_visloc_check import fingerprint, write_json


NRW = "https://www.opengeodata.nrw.de/produkte/geobasis/"
DOP = NRW + "lusat/hist/hist_dop/hist_dop_jp2_f10/hist_dop_2023/epsg_25832/"
BDOM = NRW + "hm/bdom50_las/bdom50_las/"
ORTHO_GSD, DSM_GSD = .2, .5
DSM_YEAR = 2025


def map_source(cache, name, base, digest, fetch):
    path = cache / name
    if fetch:
        fetch_file(base + name, path, 80_000_000)
    if fingerprint(path) != digest:
        raise ValueError(f"Source differs from the fixed forest map: {name}")


def dop_transform(source, easting, northing):
    """Verify the JP2's embedded map grid against the provider's tile ID."""
    expected = from_origin(easting * 1000, (northing + 1) * 1000, .1, .1)
    if (source.width, source.height) != (10_000, 10_000) or source.count < 3:
        raise ValueError(f"Unexpected NRW orthophoto dimensions: {source.name}")
    if source.crs != CRS.from_string(MAP_CRS):
        raise ValueError(f"Unexpected NRW orthophoto CRS: {source.crs}")
    if not source.transform.almost_equals(expected):
        raise ValueError(f"Orthophoto georeferencing disagrees with the tile grid: {source.name}")
    return source.transform


def map_grid(gsd, bounds):
    xmin, ymin, xmax, ymax = bounds
    return from_origin(xmin, ymax, gsd, gsd), (round((ymax - ymin) / gsd), round((xmax - xmin) / gsd))


def snapped_window(area, transform):
    window = from_bounds(*area, transform=transform)
    # Planned crop and tile edges lie on exact grid lines, up to floating-point roundoff.
    raw = window.flatten()
    snapped = tuple(round(v) for v in raw)
    if not np.allclose(raw, snapped, atol=1e-5, rtol=0):
        raise ValueError("Orthophoto crop is not aligned to the pixel grid")
    return Window(*snapped)


def gray_mosaic(cache, case):
    transform, shape = map_grid(ORTHO_GSD, case.bounds)
    gray, seen = np.zeros(shape, np.uint8), np.zeros(shape, bool)
    xmin, ymin, xmax, ymax = case.bounds
    sources = []
    for tile in case.tiles:
        area = (max(xmin, tile.east * 1000), max(ymin, tile.north * 1000),
                min(xmax, (tile.east + 1) * 1000), min(ymax, (tile.north + 1) * 1000))
        path = cache / tile.dop_file
        if not (area[0] < area[2] and area[1] < area[3]):
            raise ValueError(f"Tile outside the search region: {path.name}")
        with rasterio.open(path) as src:
            original = dop_transform(src, tile.east, tile.north)
            area_px = snapped_window(area, original)
            dest = snapped_window(area, transform)
            part = src.read((1, 2, 3), window=area_px, out_shape=(3, int(dest.height), int(dest.width)),
                            resampling=Resampling.average)
            if part.dtype != np.uint8 or not np.any(part):
                raise ValueError(f"Unreadable orthophoto: {path.name}")
            # Integer RGB luma; stored as one 8-bit band without changing georeferencing.
            r, g, b = part.astype(np.uint16)
            patch = ((77*r + 150*g + 29*b + 128) >> 8).astype(np.uint8)
            s = dest.toslices()
            if seen[s].any():
                raise ValueError("Unexpected overlap in adjoining orthophoto clips")
            gray[s], seen[s] = patch, True
        sources.append({"url": DOP + path.name, "file": path.name, "sha256": fingerprint(path),
                        "acquired": tile.dop_date})
    if not seen.all():
        raise ValueError("This map must cover the entire common search box")
    return gray, transform, sources


def surface_mosaic(cache, case):
    import laspy

    transform, shape = map_grid(DSM_GSD, case.bounds)
    sums = np.zeros(shape, dtype=np.float64)
    counts = np.zeros(shape, dtype=np.uint16)
    xmin, ymin, xmax, ymax = case.bounds
    sources = []
    for tile in case.tiles:
        name = tile.dsm_file
        path = cache / name
        with laspy.open(path) as f:
            lo, hi = f.header.mins, f.header.maxs
            expected = np.array([tile.east * 1000, tile.north * 1000])
            if not (np.allclose(lo[:2], expected, atol=2, rtol=0)
                    and np.allclose(hi[:2], expected + 1000, atol=2, rtol=0)):
                raise ValueError(f"Unexpected bDOM tile extent: {name}")
            for points in f.chunk_iterator(300_000):
                x, y, z = (np.asarray(getattr(points, name), dtype=float) for name in "xyz")
                good = (xmin <= x) & (x < xmax) & (ymin < y) & (y <= ymax) & np.isfinite(z)
                ix = np.floor((x[good] - xmin) / DSM_GSD).astype(int)
                iy = np.floor((ymax - y[good]) / DSM_GSD).astype(int)
                np.add.at(sums, (iy, ix), z[good])
                np.add.at(counts, (iy, ix), 1)
        sources.append({"url": BDOM + name, "file": name, "sha256": fingerprint(path), "year": DSM_YEAR})
    valid = counts > 0
    if valid.mean() < .85:
        raise ValueError(f"Not enough DSM cells covered: {valid.mean():.1%}")
    z = np.full(shape, -9999, dtype=np.float32)
    z[valid] = (sums[valid] / counts[valid]).astype(np.float32)
    return z, transform, sources


def save_tif(path, image, transform, nodata=None):
    if path.exists():
        raise FileExistsError(path)
    with rasterio.open(path, "w", driver="GTiff", width=image.shape[1], height=image.shape[0], count=1,
                       dtype=image.dtype, crs=MAP_CRS, transform=transform, nodata=nodata,
                       compress="deflate", tiled=True) as out:
        out.write(image, 1)


def build(cache, out, fetch=False, case=ORIGINAL):
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / name for name in ("map.json", "ortho.tif", "dsm.tif")]
    if any(p.exists() for p in paths):
        raise FileExistsError(out)
    if fetch:
        cache.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        jobs = [pool.submit(map_source, cache, name, base, digest, fetch) for tile in case.tiles
                for name, base, digest in ((tile.dop_file, DOP, tile.dop_sha256),
                                           (tile.dsm_file, BDOM, tile.dsm_sha256))]
        for job in jobs:
            job.result()
    with rasterio.Env(GDAL_NUM_THREADS="2"):
        gray, g_transform, g_sources = gray_mosaic(cache, case)
    dates = ", ".join(sorted({tile.dop_date for tile in case.tiles}))
    print(f"Ortho: {gray.shape[1]} x {gray.shape[0]}, {ORTHO_GSD} m/px, {dates}", flush=True)
    z, z_transform, z_sources = surface_mosaic(cache, case)
    valid = z != -9999
    print(f"DSM: {z.shape[1]} x {z.shape[0]}, {DSM_GSD} m/px, {valid.mean():.1%} valid", flush=True)
    save_tif(paths[1], gray, g_transform)
    save_tif(paths[2], z, z_transform, nodata=-9999)
    write_json(paths[0], {
        "horizontal_crs": MAP_CRS, "bounds_m": case.bounds, "dsm_vertical_crs": "DHHN2016 (EPSG:7837)",
        "license": "Geobasis NRW / dl-de/zero-2-0", "source_years_differ": True,
        "ortho": {"file": paths[1].name, "sha256": fingerprint(paths[1]), "gsd_m": ORTHO_GSD,
                  "source": g_sources, "processing": "crop and area-average RGB, then convert to 8-bit luma"},
        "dsm": {"file": paths[2].name, "sha256": fingerprint(paths[2]), "gsd_m": DSM_GSD, "source": z_sources,
                "valid_fraction": float(valid.mean()), "processing": "mean surface points in each 0.5 m cell, no fill",
                "z_range_m": [float(z[valid].min()), float(z[valid].max())]},
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--case", choices=CASES, default=ORIGINAL.name)
    parser.add_argument("--fetch-tiles", action="store_true")
    args = parser.parse_args()
    build(args.cache, args.out, args.fetch_tiles, CASES[args.case])
