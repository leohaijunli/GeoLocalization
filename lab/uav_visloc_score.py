"""Score frozen UAV-VisLoc v3 estimates against the publisher's coordinates."""

from argparse import ArgumentParser
from collections import Counter
import csv
from hashlib import sha256
from io import StringIO
import json
from math import cos, isfinite, radians, sin
from pathlib import Path
import re
import zipfile

import numpy as np
import pyproj

from lab.uav_visloc_check import DATASET, FLIGHTS, SCHEMA, STATUSES, fingerprint, verified_archive, write_json


GEOD = pyproj.Geod(ellps="WGS84")
LIMITS_M = (5, 10, 25, 50)


def is_lonlat(value):
    return (isinstance(value, list) and len(value) == 2
            and all(type(x) in (int, float) for x in value)
            and -180 <= value[0] <= 180 and -90 <= value[1] <= 90)


def read_frozen(estimates_path, expected_sha256):
    """Verify the frozen bytes and account for every frame before opening reference labels."""
    contents = estimates_path.read_bytes()
    digest = sha256(contents).hexdigest()
    if digest != expected_sha256.lower():
        raise ValueError(f"Estimate SHA-256 does not match the freeze record: {digest}")
    estimates = json.loads(contents)
    if (estimates.get("schema") != SCHEMA or estimates.get("dataset") != DATASET
            or estimates["flights"].keys() != FLIGHTS.keys()):
        raise ValueError("Expected frozen estimates for the two v3 flights")
    for flight, (count, _, _, _) in FLIGHTS.items():
        rows = estimates["flights"][flight]["rows"]
        if [row["frame"] for row in rows] != [f"{flight}_{i:04d}.JPG" for i in range(1, count + 1)]:
            raise ValueError(f"Missing, duplicate, or out-of-order estimate rows for flight {flight}")
        for row in rows:
            status, coord = row["status"], row["estimate_lonlat"]
            valid_coordinate = is_lonlat(coord) if status == "candidate" else coord is None
            if status not in STATUSES or not valid_coordinate:
                raise ValueError(f"Invalid frozen estimate: {row['frame']}")
    return estimates, digest


def reference_coordinates(raw, flight, expected):
    table = csv.DictReader(StringIO(raw.decode("utf-8-sig")))
    if not {"filename", "lat", "lon"}.issubset(table.fieldnames or ()):
        raise ValueError(f"Unexpected UAV-coordinate headers for flight {flight}: {table.fieldnames}")
    result = {}
    for row in table:
        name = row["filename"].strip()
        match = re.fullmatch(rf"({flight}_[0-9]{{4}})(?:\.JPG)?", name, flags=re.IGNORECASE)
        if match is None:
            raise ValueError(f"Unexpected UAV-coordinate frame ID: {name!r}")
        frame = match[1] + ".JPG"
        lonlat = [float(row["lon"]), float(row["lat"])]
        if frame in result or not is_lonlat(lonlat):
            raise ValueError(f"Duplicate or invalid UAV-coordinate row: {frame}")
        result[frame] = lonlat
    if result.keys() != expected:
        raise ValueError(f"Reference and estimates disagree on the frame list for flight {flight}")
    return result


def score_rows(rows, labels, reference):
    width, height = reference["mosaic_wh"]
    lon0, lat0 = reference["edge_lonlat"]
    dx, dy = reference["degrees_per_px_xy"]
    scored = []
    for row in rows:
        lon, lat = labels[row["frame"]]
        # Independent coverage diagnostic; it never filters the scored population.
        inside = 0 <= (lon - lon0) / dx < width and 0 <= (lat - lat0) / dy < height
        item = {"frame": row["frame"], "status": row["status"], "label_in_map_extent": inside,
                "horizontal_error_m": None, "east_error_m": None, "north_error_m": None}
        if row["status"] == "candidate":
            azimuth, _, distance = GEOD.inv(lon, lat, *row["estimate_lonlat"])
            if not isfinite(distance) or distance < 0:
                raise ValueError(f"Impossible distance for {row['frame']}")
            item.update(horizontal_error_m=distance, east_error_m=distance * sin(radians(azimuth)),
                        north_error_m=distance * cos(radians(azimuth)))
        scored.append(item)
    return scored


def summarize(rows):
    n = len(rows)
    outputs = [row for row in rows if row["status"] == "candidate"]
    status = Counter(row["status"] for row in rows)
    errors = np.array([row["horizontal_error_m"] for row in outputs], dtype=np.float64)
    accuracy = {}
    for limit in LIMITS_M:
        count = int((errors <= limit).sum())
        accuracy[str(limit)] = {"count": count, "fraction_of_all_frames": count / n}
    metrics = None
    if len(errors):
        metrics = {
            "median": float(np.median(errors)), "rmse": float(np.sqrt(np.mean(errors**2))),
            "p95": float(np.percentile(errors, 95)), "max": float(errors.max()),
            "median_east": float(np.median([r["east_error_m"] for r in outputs])),
            "median_north": float(np.median([r["north_error_m"] for r in outputs])),
        }
    return {
        "frames": n, "status_counts": {key: status[key] for key in STATUSES},
        "output_fraction": len(outputs) / n, "no_output_fraction": 1 - len(outputs) / n,
        "labels_in_map_extent": sum(row["label_in_map_extent"] for row in rows),
        "horizontal_error_m_on_outputs": metrics, "within_m_inclusive": accuracy,
        "outputs_over_50m": len(outputs) - accuracy["50"]["count"],
    }


def run(data, estimates_path, expected_sha256, out):
    if out.exists():
        raise FileExistsError(out)
    estimates, digest = read_frozen(estimates_path, expected_sha256)
    flights = estimates["flights"]
    archives = {}
    for flight, result in flights.items():
        path, identity = verified_archive(data, flight)
        if identity != result["archive"]:
            raise ValueError(f"Frozen estimates use a different archive for flight {flight}")
        archives[flight] = path

    all_rows = []
    report = {
        "schema": "trailfix-uav-visloc-scores-v1", "dataset": DATASET,
        "frozen_estimates": {"file": estimates_path.name, "sha256": digest},
        "scoring": "WGS84 ellipsoidal horizontal distance to the publisher's frame coordinates",
        "threshold_denominator": "all query frames, including ones with no estimate",
        "pyproj": pyproj.__version__, "code_sha256": fingerprint(Path(__file__)), "flights": {},
    }
    for flight, result in flights.items():
        label_name = f"{flight}/{flight}-UAV-coordinates.csv"
        with zipfile.ZipFile(archives[flight]) as z:
            raw = z.read(label_name)
        rows = result["rows"]
        labels = reference_coordinates(raw, flight, {r["frame"] for r in rows})
        scored = score_rows(rows, labels, result["reference"])
        report["flights"][flight] = {
            "reference_labels": {"member": label_name, "sha256": sha256(raw).hexdigest()},
            "summary": summarize(scored), "rows": scored,
        }
        all_rows.extend(scored)
    report["combined"] = summarize(all_rows)
    write_json(out, report)
    for flight, entry in report["flights"].items():
        print(f"Flight {flight}: {entry['summary']}")
    print(f"Combined: {report['combined']}")
    print(f"Saved scores: {out}")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Directory with verified v3 ZIPs")
    parser.add_argument("--estimates", type=Path, required=True, help="Previously frozen estimates JSON")
    parser.add_argument("--expected-sha256", required=True, help="SHA-256 printed by the estimation step")
    parser.add_argument("--out", type=Path, required=True, help="New scores JSON file")
    args = parser.parse_args()
    run(args.data, args.estimates, args.expected_sha256, args.out)
