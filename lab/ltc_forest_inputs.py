"""Stage a fixed LTC clip without fetching the full camera archives."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
from io import RawIOBase, StringIO
from pathlib import Path
import re
from threading import Lock
from zipfile import ZipFile, ZIP_STORED
import zlib

from lab.ltc_forest_cases import CASES, FOREST, MAP_CRS, ORIGINAL
from lab.uav_visloc_check import fingerprint, write_json


FOREST_CODES = FOREST.codes
PIXELS = 1600 * 1100
FOREST_MIN = FOREST.minimum
IMU_AXES = [f"{signal}.{axis}" for signal in ("gyro", "accel") for axis in "xyz"]
METADATA = ("camera.csv", "meta/semantic_coverage.csv", "meta/image_bounding_boxes.csv",
            "calibration/camera.json", "calibration/extrinsics.json", "calibration/imu_noise.json")
_FETCH_LOCK = Lock()
_FETCH_PATH_LOCKS = {}


def fetch_file(url, path, cap):
    """Fetch a bounded supplemental file without replacing a local copy."""
    # Two scenes from the same campaign can request the same cache file concurrently.
    with _FETCH_LOCK:
        lock = _FETCH_PATH_LOCKS.setdefault(path.resolve(), Lock())
    with lock:
        _fetch_file(url, path, cap)


def _fetch_file(url, path, cap):
    import requests

    if path.exists():
        return
    with requests.get(url, headers={"Accept-Encoding": "identity"}, stream=True, timeout=(12, 45)) as response:
        response.raise_for_status()
        if response.status_code != 200 or int(response.headers.get("Content-Length", 0)) > cap:
            raise OSError(f"Unexpected download size or status: {url}")
        temp = path.with_name(path.name + ".partial")
        size = 0
        with temp.open("xb") as f:
            for chunk in response.iter_content(1 << 20):
                size += len(chunk)
                if size > cap:
                    raise OSError(f"Download exceeded size cap: {url}")
                f.write(chunk)
        if not size or size != int(response.headers.get("Content-Length", size)):
            raise OSError(f"Incomplete download: {url}")
        temp.rename(path)


class Ranges:
    """Read only bounded byte ranges; fail closed if the server sends a full file."""

    def __init__(self, url, session):
        self.url, self.session = url, session
        self.size, self.etag = None, None

    def get(self, start, stop=None):
        if stop is not None and not (0 <= start < stop and stop - start <= 12_000_000):
            raise ValueError("Invalid or oversized HTTP byte range")
        if stop is None and not (-12_000_000 <= start < 0):
            raise ValueError("Expected a bounded HTTP suffix range")
        query = f"{start}-{stop-1}" if stop is not None else str(start)
        headers = {"Range": "bytes=" + query, "Accept-Encoding": "identity"}
        if self.etag:
            headers["If-Match"] = self.etag
        with self.session.get(self.url, headers=headers, stream=True, timeout=(12, 35)) as resp:
            span = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", resp.headers.get("Content-Range", ""))
            if resp.status_code != 206 or span is None:
                raise OSError(f"No bounded range from {self.url}: HTTP {resp.status_code}")
            a, b, size = map(int, span.groups())
            if ((a, b + 1) != (start, stop) if stop is not None else (a, b + 1) != (max(0, size + start), size)):
                raise OSError(f"Unexpected range from {self.url}: {span[0]}")
            tag = resp.headers.get("ETag")
            if self.size is not None and (size != self.size or tag != self.etag):
                raise OSError(f"Source changed during range reads: {self.url}")
            self.size, self.etag = size, tag
            data = resp.raw.read(b + 2 - a)
            if len(data) != b + 1 - a:
                raise OSError(f"Incomplete range from {self.url}")
            return data


class ZipRanges(RawIOBase):
    """Present the ZIP central directory to the stdlib without downloading the archive."""

    def __init__(self, source):
        self.source = source
        self.tail = source.get(-2_000_000)
        self.pos = 0

    def tell(self):
        return self.pos

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        pos = (0, self.pos, self.source.size)[whence] + offset
        if pos < 0:
            raise OSError("Negative ZIP offset")
        self.pos = pos
        return pos

    def read(self, length=-1):
        start = self.pos
        size = self.source.size
        stop = size if length < 0 else min(size, start + length)
        if stop <= start:
            return b""
        self.pos = stop
        tail_start = size - len(self.tail)
        if start >= tail_start:
            return self.tail[start - tail_start:stop - tail_start]
        return self.source.get(start, stop)


def camera_rows(cache, case=ORIGINAL):
    with (cache / "camera.csv").open(encoding="utf-8-sig", newline="") as f:
        stamps = {int(row["index"]): int(row["timestamp"]) for row in csv.DictReader(f)}
    selected = set(range(case.first, case.last + 1))
    terrain = case.terrain
    with (cache / "semantic_coverage.csv").open(encoding="utf-8-sig", newline="") as f:
        all_rows = {int(row["image_index"]): row for row in csv.DictReader(f) if int(row["image_index"]) in selected}
    cover = {i: sum(int(r[k]) for k in terrain.codes) / PIXELS for i, r in all_rows.items()}
    if (set(cover) != selected or min(cover.values()) < terrain.minimum
            or (terrain.continuous_urban_limit is not None
                and any(int(r["111"]) > terrain.continuous_urban_limit * PIXELS for r in all_rows.values()))):
        raise ValueError(f"{terrain.name} coverage requirement failed, including intervening frames")
    if not all(19_000 <= stamps[i + 1] - stamps[i] <= 21_000 for i in range(case.first, case.last)):
        raise ValueError("Raw camera timestamps are not consecutive 50 Hz frames")
    with (cache / "image_bounding_boxes.csv").open(encoding="utf-8-sig", newline="") as f:
        covered = set()
        xmin, ymin, xmax, ymax = case.bounds
        for row in csv.DictReader(f):
            index = int(row["image_index"])
            if index not in selected:
                continue
            if index in covered or not all(
                    xmin <= float(row[f"{corner}_utm_x"]) <= xmax and ymin <= float(row[f"{corner}_utm_y"]) <= ymax
                    for corner in ("ul", "ur", "lr", "ll")):
                raise ValueError(f"Published footprint outside the fixed map or repeated: {index}")
            covered.add(index)
    if covered != selected:
        raise ValueError("Missing footprints for the selected interval")
    result = []
    for i in case.frame_ids:
        row = {"frame": i, "timestamp_us": stamps[i],
               "forest_fraction": sum(int(all_rows[i][k]) for k in FOREST_CODES) / PIXELS}
        if terrain != FOREST:
            row["terrain_fraction"] = cover[i]
        result.append(row)
    return result, min(cover.values())


def frame_bytes(source, member):
    if (member.compress_type != ZIP_STORED or member.file_size != member.compress_size
            or not 0 < member.file_size < 3_000_000):
        raise ValueError(f"Unexpected PNG archive entry: {member.filename}")
    data = source.get(member.header_offset, member.header_offset + 30 + len(member.filename) + 128 + member.file_size)
    if not data.startswith(b"PK\x03\x04"):
        raise ValueError("Invalid PNG ZIP member header")
    l_name, l_extra = (int.from_bytes(data[k:k+2], "little") for k in (26, 28))
    if data[30:30+l_name].decode("ascii") != member.filename or l_extra > 128:
        raise ValueError("ZIP central and local headers disagree")
    start = 30 + l_name + l_extra
    png = data[start:start+member.file_size]
    if (len(png) != member.file_size or not png.startswith(b"\x89PNG\r\n\x1a\n")
            or zlib.crc32(png) != member.CRC):
        raise ValueError(f"Invalid PNG bytes: {member.filename}")
    return png


def camera_images(rows, out, case):
    import requests

    url = case.base + f"images/{case.campaign}_images_{case.chunk:05d}.zip"
    with requests.Session() as session, ZipFile(ZipRanges(Ranges(url, session))) as archive:
        entries = [archive.getinfo(f"{case.campaign}_images/{r['frame']}.png") for r in rows]
        source = archive.fp.source
        size, tag = source.size, source.etag

    def grab(entry):
        member, row = entry
        path = out / f"{row['frame']}.png"
        if path.exists():
            raw = path.read_bytes()
            if len(raw) != member.file_size or zlib.crc32(raw) != member.CRC:
                raise ValueError(f"Existing image is not the released member: {path}")
        else:
            with requests.Session() as session:
                src = Ranges(url, session)
                src.size, src.etag = size, tag
                raw = frame_bytes(src, member)
            with path.open("xb") as f:
                f.write(raw)
        return dict(row, file=path.name, sha256=sha256(raw).hexdigest())

    with ThreadPoolExecutor(max_workers=5) as threads:
        images = list(threads.map(grab, zip(entries, rows)))
    return {"url": url, "archive_bytes": size, "etag": tag, "frames": images}


def csv_window(source, first_us, last_us):
    """Binary-search a time-sorted CSV; keep complete rows bracketing the interval."""
    head = source.get(0, 4096)
    header = head.splitlines()[0].decode("ascii")
    if header.split(",")[:2] != ["index", "timestamp"]:
        raise ValueError("Unexpected LTC stream header")

    def read_time(row):
        return int(row.split(b",", 2)[1])

    lo, hi = len(header) + 1, source.size - 4096
    while hi - lo > 350_000:
        mid = (lo + hi) // 2
        prefix = source.get(mid, mid + 4096).split(b"\n")
        if len(prefix) < 3:
            raise ValueError("No complete CSV row near byte offset")
        if read_time(prefix[1]) < first_us:
            lo = mid
        else:
            hi = mid
    left = max(0, lo - 4096)
    right = min(source.size, hi + 4_000_000)
    lines = source.get(left, right).splitlines(keepends=True)
    lines = [r for r in lines[1:] if r.endswith(b"\n")]
    times = [read_time(row) for row in lines]
    if not times or not times[0] < first_us <= last_us < times[-1] or any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError("Missing or out-of-order timestamps in LTC pulse window")
    rows = b"".join(row for ts, row in zip(times, lines) if first_us - 15_000 <= ts <= last_us + 15_000)
    return (header.encode("ascii") + b"\n" + rows).decode("ascii")


def imu_window(source, first, last, path):
    names = ["timestamp", *IMU_AXES]
    table = csv.DictReader(StringIO(csv_window(source, first, last)))
    rows = [{k: r[k] for k in names} for r in table if r["imu_status.imu_status"] == "True"
            and r["imu_status.imu_accels_in_range"] == "True" and r["imu_status.imu_gyros_in_range"] == "True"]
    stamps = [int(r["timestamp"]) for r in rows]
    if not stamps[0] <= first < last <= stamps[-1] or max(b-a for a,b in zip(stamps, stamps[1:])) > 10_001:
        raise ValueError("IMU missing around the selected camera timestamps")
    with path.open("x", encoding="ascii", newline="") as f:
        w = csv.DictWriter(f, names, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return {"url": source.url, "source_bytes": source.size, "etag": source.etag, "file": path.name,
            "sha256": fingerprint(path), "samples": len(rows), "first_us": stamps[0], "last_us": stamps[-1],
            "max_step_us": max(b-a for a, b in zip(stamps, stamps[1:]))}


def stage(cache, output, fetch=False, case=ORIGINAL):
    import requests

    if (output / "inputs.json").exists() or (output / "imu.csv").exists():
        raise FileExistsError(output)
    output.mkdir(parents=True, exist_ok=True)
    if fetch:
        cache.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(4) as pool:
            jobs = [pool.submit(fetch_file, case.base + name, cache / Path(name).name, 60_000_000)
                    for name in METADATA]
            for job in jobs:
                job.result()
    rows, minimum = camera_rows(cache, case)
    case.validate_timeline(rows)
    print(f"{case.name}: {len(rows)} query images, minimum CLC {case.terrain.name} share {minimum:.3%}", flush=True)
    with ThreadPoolExecutor(2) as threads, requests.Session() as session:
        images = threads.submit(camera_images, rows, output, case)
        imu = imu_window(Ranges(case.base + "imu.csv", session), rows[0]["timestamp_us"], rows[-1]["timestamp_us"],
                         output / "imu.csv")
        camera = images.result()
    calibrations = {}
    for name in ("camera.json", "extrinsics.json", "imu_noise.json"):
        data = (cache / name).read_bytes()
        with (output / name).open("xb") as f:
            f.write(data)
        calibrations[name] = {"sha256": sha256(data).hexdigest(), "url": case.base + "calibration/" + name}
    land_cover = ({"minimum_forest_share_all_50hz_frames": minimum, "forest_codes": FOREST_CODES}
                  if case.terrain == FOREST else {"primary_terrain": case.terrain.name,
                  "minimum_primary_share_all_50hz_frames": minimum, "primary_codes": case.terrain.codes})
    write_json(output / "inputs.json", {
        "campaign": case.campaign, **({} if case == ORIGINAL else {"case": case.name}),
        "experiment": "ltc-forest-short-replay-v1", "map_crs": MAP_CRS,
        "map_bounds": case.bounds, **land_cover,
        "camera": camera, "imu": imu, "calibrations": calibrations,
        "selection_sha256": {name: fingerprint(cache / name) for name in
                             ("camera.csv", "semantic_coverage.csv", "image_bounding_boxes.csv")},
    })
    print(f"Staged {len(rows)} camera images and {imu['samples']} calibrated IMU samples; no INS position data.", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--case", choices=CASES, default=ORIGINAL.name)
    parser.add_argument("--fetch-metadata", action="store_true")
    args = parser.parse_args()
    stage(args.cache, args.out, args.fetch_metadata, CASES[args.case])
