"""Extract only camera images and raw body IMU from indexed MARS-LVIG ROS1 bags."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import csv
import json
from pathlib import Path
import struct
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from rosbags.rosbag1.reader import Header, Reader, RecordType, decompressors, read_bytes, read_uint32
from rosbags.typesys import Stores, get_typestore


FILES = {
    "AMvalley01": ("1NTecR3tb2-NYZDPH_p94bFy3lYmsQ53b", 27_711_887_094),
    "AMvalley02": ("1g5YQ6Po0gF_HhcJ24A03AJOOrybmSjOJ", 16_616_088_448),
}
CAMERA = "/left_camera/image/compressed"
BODY_IMU = "/dji_osdk_ros/imu"
NS = 10**9
# Modest byte ranges keep the public download and memory use bounded.
MAX_RANGE_BYTES = 8_000_000


def get_range(url, size, start, end):
    value = f"bytes={start}-{end - 1}"
    for attempt in range(3):
        request = Request(f"{url}&range_probe={start}-{end - 1}-{attempt}",
                          headers={"Range": value, "Accept-Encoding": "identity"})
        try:
            with urlopen(request, timeout=40) as response:
                got = response.status, response.headers.get("Content-Range")
                if got != (206, f"bytes {start}-{end - 1}/{size}"):
                    if (response.headers.get_content_type() == "text/html"
                            and b"quota exceeded" in response.read(4096).lower()):
                        raise RuntimeError("Google Drive's download quota was reached; use --bag with a local copy")
                    raise OSError(f"Wrong response for {value}: {got}")
                data = response.read(end - start + 1)
            if len(data) != end - start:
                raise OSError(f"Truncated byte range: {value}")
            return data
        except HTTPError as exc:
            if exc.code < 500 or attempt == 2:
                raise
        except OSError:
            if attempt == 2:
                raise


def index(local, read, size):
    source = BytesIO(read(0, 4096))
    if source.readline() != b"#ROSBAG V2.0\n":
        raise ValueError("Expected a ROS1 V2.0 bag")
    header = Header.read(source, RecordType.BAGHEADER)
    start = header.get_uint64("index_pos")
    if not (4096 < start < size <= start + 20_000_000):
        raise ValueError("Expected a bounded final bag index")
    data = read(start, size)
    reader = Reader(local)
    reader.bio = BytesIO(data)
    connections = [reader.read_connection() for _ in range(header.get_uint32("conn_count"))]
    chunks = [reader.read_chunk_info() for _ in range(header.get_uint32("chunk_count"))]
    end_at = {a.pos: end for a, end in zip(chunks, [x.pos for x in chunks[1:]] + [start], strict=True)}
    return connections, chunks, end_at, sha256(data).hexdigest()


def read_chunk(stream, wanted):
    header = Header.read(stream, RecordType.CHUNK)
    payload = read_bytes(stream, read_uint32(stream))
    flat = decompressors[header.get_string("compression")](payload)
    if len(flat) != header.get_uint32("size"):
        raise ValueError("Chunk uncompressed length does not match metadata")
    record = BytesIO(flat)
    while record.tell() < len(flat):
        meta = Header.read(record)
        length = read_uint32(record)
        if meta.get_uint8("op") == RecordType.MSGDATA and meta.get_uint32("conn") in wanted:
            yield wanted[meta.get_uint32("conn")], meta.get_time("time"), read_bytes(record, length)
        else:
            record.seek(length, 1)
    if record.tell() != len(flat):
        raise ValueError("A ROS record crossed the chunk boundary")


def extract(run, windows, out, *, period_ns=0, camera_only=False, bag=None, workers=4):
    file_id, size = FILES[run]
    url = f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t"
    if bag is None:
        def read(lo, hi):
            return get_range(url, size, lo, hi)
        local, source = Path(__file__), url
    else:
        def read(lo, hi):
            with bag.open("rb") as stream:
                stream.seek(lo)
                return read_bytes(stream, hi - lo)
        local, source = bag, bag.name
        if bag.stat().st_size != size:
            raise ValueError(f"Expected the documented {run} bag, exactly {size} bytes")
    connections, chunks, ends, digest = index(local, read, size)
    topics = {CAMERA} if camera_only else {CAMERA, BODY_IMU}
    wanted = {c.id: c for c in connections if c.topic in topics}
    if topics != {c.topic for c in wanted.values()}:
        raise ValueError("Missing required camera or body IMU topic")
    first = min(c.start_time for c in chunks)
    last = max(c.end_time for c in chunks)
    if not windows or any(not (0 <= lo < hi <= (last - first) / NS) for lo, hi in windows):
        raise ValueError("Each window must be inside the original bag time span")
    spans = sorted((first + round(lo * NS), first + round(hi * NS)) for lo, hi in windows)
    if any(a[1] >= b[0] for a, b in zip(spans, spans[1:])):
        raise ValueError("Use ordered, non-overlapping windows")
    groups = []
    # Keep a one-second fetch margin: receive time and header time are not identical.
    for chunk in chunks:
        if not (chunk.connection_counts.keys() & wanted.keys() and
                any(chunk.start_time <= end + NS and chunk.end_time >= start - NS for start, end in spans)):
            continue
        if (groups and chunk.pos - groups[-1][-1][1] < 1_600_000
                and ends[chunk.pos] - groups[-1][0][0] < MAX_RANGE_BYTES):
            groups[-1].append((chunk.pos, ends[chunk.pos]))
        else:
            groups.append([(chunk.pos, ends[chunk.pos])])
    fetched = sum(g[-1][1] - g[0][0] for g in groups)
    if not groups or fetched > 3_600_000_000:
        raise ValueError("No selected chunks or selection exceeds the 3.6 GB transfer cap; narrow the windows")
    print(f"{run}: {len(groups)} ranges, {fetched / 1e6:.1f} MB before topic extraction", flush=True)
    out.mkdir(parents=True, exist_ok=False)
    (out / "camera").mkdir()
    store = get_typestore(Stores.ROS1_NOETIC)
    cameras, inertial = {}, {}
    next_frame = [lower for lower, _ in spans]

    def fetch_group(group):
        begin, end = group[0][0], group[-1][1]
        data = read(begin, end)
        stream = BytesIO(data)
        result = []
        for lo, hi in group:
            stream.seek(lo - begin)
            result.extend(read_chunk(stream, wanted))
            if stream.tell() > hi - begin:
                raise ValueError("Chunk boundary exceeds the published index")
        return result

    def limited_groups(pool):
        for start in range(0, len(groups), workers):
            yield from pool.map(fetch_group, groups[start:start + workers])

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for number, group in enumerate(limited_groups(pool), 1):
            for connection, receive_ns, raw in group:
                # All whitelisted ROS messages start with a standard Header. Read its
                # stamp before deserializing the JPEG so unselected frames stay cheap.
                seconds, nanos = struct.unpack_from("<II", raw, 4)
                stamp = seconds * NS + nanos
                band = next((i for i, (lo, hi) in enumerate(spans) if lo <= stamp <= hi), None)
                if band is None:
                    continue
                if connection.topic == CAMERA:
                    if stamp < next_frame[band]:
                        continue
                    msg = store.deserialize_ros1(raw, connection.msgtype)
                    image = msg.data.tobytes()
                    if image[:2] != b"\xff\xd8":
                        raise ValueError("Expected the original JPEG payload")
                    name = f"{stamp}.jpg"
                    with (out / "camera" / name).open("xb") as f:
                        f.write(image)
                    cameras[stamp] = [stamp, receive_ns, name, sha256(image).hexdigest()]
                    if period_ns:
                        lo = spans[band][0]
                        next_frame[band] = lo + ((stamp - lo) // period_ns + 1) * period_ns
                else:
                    msg = store.deserialize_ros1(raw, connection.msgtype)
                    g, a = msg.angular_velocity, msg.linear_acceleration
                    # The same message also contains the aircraft's fused attitude.
                    # Do not retain or use it, as it may contain GNSS assistance.
                    if stamp in inertial:
                        continue
                    inertial[stamp] = [stamp, receive_ns, g.x, g.y, g.z, a.x, a.y, a.z]
            if number == len(groups) or number % 20 == 0:
                print(f"{run}: {number}/{len(groups)} ranges, {len(cameras)} images, {len(inertial)} body IMU rows", flush=True)

    for name, fields, values in [
        ("camera.csv", ["stamp_ns", "receive_ns", "file", "sha256"], cameras),
        ("body-imu.csv", ["stamp_ns", "receive_ns", "gx", "gy", "gz", "ax", "ay", "az"], inertial),
    ]:
        if not values:
            if name == "camera.csv" or not camera_only:
                raise ValueError(f"No header-timestamped samples in {name}; inspect the clock domains")
            continue
        with (out / name).open("x", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(fields)
            w.writerows(values[k] for k in sorted(values))
    manifest = {
        "dataset": "MARS-LVIG", "run": run, "license": "CC-BY-NC-SA-4.0",
        "bag": source, "bag_bytes": size, "bag_index_sha256": digest,
        "bag_start_ns": first, "windows_bag_relative_s": windows,
        "topics_decoded": sorted(topics), "camera_sampling_period_ns": period_ns,
        "camera_images": len(cameras), "body_imu_samples": len(inertial),
    }
    for name in ("camera.csv", "body-imu.csv"):
        if (out / name).is_file():
            manifest[f"{name}_sha256"] = sha256((out / name).read_bytes()).hexdigest()
    (out / "extract.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("run", choices=FILES)
    parser.add_argument("--window", nargs=2, action="append", type=float, required=True, metavar=("START_S", "END_S"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--bag", type=Path, help="Use a local copy of the publisher's bag instead of byte ranges")
    parser.add_argument("--camera-hz", type=float, default=0, help="Keep all original frames when zero")
    parser.add_argument("--camera-only", action="store_true")
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    args = parser.parse_args()
    if not 0 <= args.camera_hz <= 10:
        parser.error("--camera-hz must be within 0–10")
    extract(args.run, args.window, args.out, period_ns=round(NS / args.camera_hz) if args.camera_hz else 0,
            camera_only=args.camera_only, bag=args.bag, workers=args.workers)
