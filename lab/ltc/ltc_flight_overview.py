"""Describe the four demo flight windows from frozen INS slices and the DSM."""

from argparse import ArgumentParser
import csv
from hashlib import sha256
from io import StringIO
from pathlib import Path

import numpy as np
import rasterio
from pyproj import datadir
from pyproj.transformer import TransformerGroup

from lab.uav_visloc_check import fingerprint, write_json

from . import RESULTS_DIR
from .ltc_demo_video import DEFAULT
from .ltc_forest_cases import CASES, MAP_CRS
from .ltc_forest_score import immutable_json
from .ltc_forest_summary import case_files
from .ltc_forest_vision import Surface
from .ltc_pnp_compare import load_run


GEOID_NAME = "de_bkg_gcg2016.tif"
GEOID_SHA256 = "598f18324dea7f8e72421d18add7ac6228259adf91eeb335cc9c27d98484f7ac"
INS_FIELDS = ("longitude", "latitude", "altitude", "undulation", "velocity.x", "velocity.y")


def height_transform(grid):
    if grid.name != GEOID_NAME or fingerprint(grid) != GEOID_SHA256:
        raise ValueError("Use the pinned BKG GCG2016 grid from the PROJ CDN")
    datadir.append_data_dir(grid.resolve().parent)
    candidates = TransformerGroup("EPSG:4979", f"{MAP_CRS}+7837", always_xy=True, allow_ballpark=False)
    for transform in candidates.transformers:
        for operation in transform.operations:
            for source in operation.grids:
                if (source.short_name == GEOID_NAME and source.full_name and Path(source.full_name).is_file()
                        and fingerprint(Path(source.full_name)) == GEOID_SHA256):
                    return transform
    raise ValueError("PROJ did not find a non-ballpark transformation with the pinned vertical grid")


def ins_at_camera_times(text, stamps):
    rows = list(csv.DictReader(StringIO(text)))
    times = np.array([int(row["timestamp"]) for row in rows], dtype=np.int64)
    steps = np.diff(times)
    if (not len(steps) or len(stamps) < 2 or (np.diff(stamps) <= 0).any()
            or not times[0] <= stamps[0] < stamps[-1] <= times[-1]
            or (steps <= 0).any() or steps.max() > 10_001):
        raise ValueError("INS must bracket the camera timestamps without gaps")
    signals = np.array([[float(row[field]) for field in INS_FIELDS] for row in rows])
    if not np.isfinite(signals).all():
        raise ValueError("Non-finite INS height, position or velocity")
    lon, lat, msl, undulation, north, east = (
        np.interp(stamps - times[0], times - times[0], values) for values in signals.T
    )
    return lon, lat, msl, msl + undulation, np.hypot(north, east)


def stats(values):
    return {"min": float(np.min(values)), "median": float(np.median(values)), "max": float(np.max(values))}


def measure_case(case, folder, cache, transform):
    observation, _, score, score_digest = load_run(case, case_files(folder, case))
    data = cache / case.name
    reference = score["reference"]
    text = (data / "ins-slice.csv").read_text(encoding="ascii")
    if sha256(text.encode("ascii")).hexdigest() != reference["normalized_slice_sha256"]:
        raise ValueError(f"INS slice differs from the scored reference: {case.name}")
    frames = observation["rows"]
    stamps = np.array([row["timestamp_us"] for row in frames], dtype=np.int64)
    lon, lat, msl, ellipsoid, speed = ins_at_camera_times(text, stamps)
    east, north, nhn = transform.transform(lon, lat, ellipsoid, errcheck=True)

    map_info = immutable_json(data / "map.json", observation["map_sha256"])
    dsm_path = data / "dsm.tif"
    dsm_hash = map_info["dsm"]["sha256"]
    if (map_info["horizontal_crs"] != MAP_CRS or map_info["dsm_vertical_crs"] != "DHHN2016 (EPSG:7837)"
            or fingerprint(dsm_path) != dsm_hash):
        raise ValueError(f"Unexpected DSM coordinates or contents: {case.name}")
    with rasterio.open(dsm_path) as dsm:
        if dsm.crs is None or dsm.crs.to_string() != MAP_CRS:
            raise ValueError(f"Unexpected DSM CRS: {case.name}")
        surface = Surface(dsm.read(1), dsm.read_masks(1) != 0, dsm.transform)
    ground, valid = surface.heights(np.column_stack((east, north)))
    if not valid.all():
        raise ValueError(f"No verified DSM height under every INS sample: {case.name}")
    clearance = nhn - ground
    if not np.isfinite(clearance).all() or not (clearance > 0).all():
        raise ValueError(f"Invalid reference clearance: {case.name}")
    duration = (stamps[-1] - stamps[0]) * 1e-6
    rows = [{"frame": row["frame"], "t_s": (row["timestamp_us"] - int(stamps[0])) * 1e-6,
             "ins_msl_m": float(msl[k]), "ins_dhhn2016_m": float(nhn[k]), "dsm_dhhn2016_m": float(ground[k]),
             "height_above_dsm_m": float(clearance[k]), "horizontal_ground_speed_mps": float(speed[k])}
            for k, row in enumerate(frames)]
    return {"case": case.name, "campaign": case.campaign, "samples": len(rows), "duration_s": duration,
            "ins_msl_m": stats(msl), "height_above_dsm_m": stats(clearance),
            "horizontal_ground_speed_mps": stats(speed), "horizontal_ground_speed_kmh": stats(3.6 * speed),
            "path_average_horizontal_speed_mps": reference["reference_sampled_path_length_m"] / duration,
            "dsm_sha256": dsm_hash, "map_manifest_sha256": observation["map_sha256"],
            "dop_acquisition_dates": sorted({tile["acquired"] for tile in map_info["ortho"]["source"]}),
            "reference_sha256": reference["normalized_slice_sha256"], "baseline_score_sha256": score_digest,
            "rows": rows}


def overview(folder, cache, grid, out):
    if out.exists():
        raise FileExistsError(out)
    transform = height_transform(grid)
    cases = {terrain: measure_case(CASES[name], folder, cache, transform) for terrain, name in DEFAULT}
    write_json(out, {"schema": "ltc-flight-overview-v1", "scope": "Camera keyframe times in the four demo clips",
                     "height": "INS altitude (MSL); above-DSM height uses WGS84 ellipsoid altitude+undulation "
                               "converted to DHHN2016, minus the bilinear DSM surface (not bare-earth AGL)",
                     "speed": "Horizontal ground speed from INS NED north/east velocity, not airspeed",
                     "vertical_grid": {"file": GEOID_NAME, "sha256": GEOID_SHA256,
                                       "source": "https://cdn.proj.org/" + GEOID_NAME,
                                       "operation": transform.description, "accuracy_m": transform.accuracy},
                     "cases": cases})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=RESULTS_DIR)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--geoid-grid", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    opts = parser.parse_args()
    overview(opts.folder, opts.cache, opts.geoid_grid, opts.out)
