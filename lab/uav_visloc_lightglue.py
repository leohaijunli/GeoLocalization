"""Follow up the SIFT baseline with a fixed LightGlue run on v3 flight 18."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
import zipfile

import cv2
import numpy as np

from lab import uav_visloc_check as common
from trailfix import matching


FLIGHT = "18"
SCHEMA = "trailfix-uav-visloc-lightglue-estimates-v1"
WEIGHTS = "raco_aliked_lightglue_pipeline_k512.onnx"
WEIGHTS_BYTES = 64513754
WEIGHTS_SHA256 = "3ad66df4caef716588b3c8666f19f819d31fc13b2756fc2551dc20a8da473a98"
WEIGHTS_URL = f"https://github.com/fabio-sim/LightGlue-ONNX/releases/download/v3.0/{WEIGHTS}"
SIDE, STRIDE = 448, 320
CANVAS, QUERY_EDGE = 320, 192
OUTPUTS = ("keypoints", "matches", "mscores")


@dataclass
class ImageInput:
    tensor: np.ndarray
    wh: np.ndarray
    scale: np.ndarray

    def contains(self, xy):
        return np.isfinite(xy).all(axis=1) & (xy >= 0).all(axis=1) & (xy < self.wh).all(axis=1)

    def native(self, xy):
        return (xy + .5) * self.scale - .5


@dataclass
class Photo:
    name: str
    shape: tuple[int, int]


def prepare(image, edge):
    h, w = image.shape[:2]
    sw, sh = (max(32, round(length * edge / max(h, w) / 32) * 32) for length in (w, h))
    resized = cv2.resize(image, (sw, sh), interpolation=cv2.INTER_AREA)
    tensor = np.zeros((3, CANVAS, CANVAS), dtype=np.float32)
    tensor[:, :sh, :sw] = resized.transpose(2, 0, 1).astype(np.float32) / 255
    return ImageInput(tensor, np.array([sw, sh]), np.float32([w / sw, h / sh]))


def reference_windows(gray):
    last = max(0, gray.shape[1] - SIDE)
    return [(x, prepare(cv2.cvtColor(gray[:, x:x+SIDE], cv2.COLOR_GRAY2RGB), CANVAS))
            for x in [*range(0, last, STRIDE), last]]


def restore_pairs(keypoints, matches, scores, query, reference, x0, valid):
    if not len(matches):
        return np.empty((0, 2), np.float32), np.empty((0, 2), np.float32)
    if not (matches[:, 0] == 0).all() or not ((matches[:, 1:] >= 0) & (matches[:, 1:] < 512)).all():
        raise ValueError("Unexpected LightGlue pair or keypoint index")
    p, q = keypoints[0, matches[:, 1]], keypoints[1, matches[:, 2]]
    keep = query.contains(p) & reference.contains(q) & np.isfinite(scores)
    source, dest = query.native(p[keep]), reference.native(q[keep]) + np.float32([x0, 0])
    xx, yy = np.rint(dest).astype(int).T
    h, w = valid.shape
    covered = (xx >= 0) & (xx < w) & (yy >= 0) & (yy < h)
    covered[covered] &= valid[yy[covered], xx[covered]]
    return source[covered], dest[covered]


def prepare_frame(z, name, member):
    bgr = common.decode(z.read(member), name, (b"\xff\xd8\xff",))
    return Photo(name, bgr.shape[:2]), prepare(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), QUERY_EDGE)


def search_frame(item, refs, valid, grid, session):
    photo, query = item
    fits, max_pairs = [], 0
    cv2.setRNGSeed(common.SEED)
    for x, reference in refs:
        batch = np.stack((query.tensor, reference.tensor))
        keypoints, matches, scores = session.run(list(OUTPUTS), {"images": batch})
        source, dest = restore_pairs(keypoints, matches, scores, query, reference, x, valid)
        max_pairs = max(max_pairs, len(source))
        primary, used = matching._fit(source, dest, photo.shape, valid)
        if primary is not None:
            fits.append(primary)
        if used is not None and (~used).sum() >= matching.MIN_INLIERS:
            secondary, _ = matching._fit(source[~used], dest[~used], photo.shape, valid)
            if secondary is not None:
                fits.append(secondary)
    row = common.estimate_row(photo, fits, valid, grid)
    row.update(verified_fits=len(fits), max_tentative_pairs=max_pairs)
    return row


def estimate(data, model, out, workers):
    if out.exists():
        raise FileExistsError(out)
    if model.stat().st_size != WEIGHTS_BYTES or common.fingerprint(model) != WEIGHTS_SHA256:
        raise ValueError("Unexpected LightGlue model bytes")
    import onnxruntime as ort

    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 3
    opts.inter_op_num_threads = 1
    opts.log_severity_level = 3
    session = ort.InferenceSession(str(model), opts, providers=["CPUExecutionProvider"])
    if [i.name for i in session.get_inputs()] != ["images"] or tuple(o.name for o in session.get_outputs()) != OUTPUTS:
        raise ValueError("Unexpected LightGlue model I/O")
    path, archive = common.verified_archive(data, FLIGHT)
    with zipfile.ZipFile(path) as z, ThreadPoolExecutor(max_workers=workers) as pool:
        files = common.query_members(z, FLIGHT)
        gray, valid, grid, reference = common.load_map(z, FLIGHT)
        refs = reference_windows(gray)
        items = (prepare_frame(z, name, member) for name, member in files.items())
        per_frame = partial(search_frame, refs=refs, valid=valid, grid=grid, session=session)
        reference.update(windows=len(refs), window_x_origins=[x for x, _ in refs])
        rows = []
        for row in pool.map(per_frame, items):
            print(f"{row['frame']}: {row['status']} ({row['verified_fits']} verified fits)", flush=True)
            rows.append(row)
    sources = (Path(__file__), Path(common.__file__), Path(matching.__file__))
    report = {
        "schema": SCHEMA, "dataset": common.DATASET, "flight": FLIGHT, "archive": archive, "reference": reference,
        "method": {
            "name": "RaCo-ALIKED + LightGlue", "model_url": WEIGHTS_URL, "model_sha256": WEIGHTS_SHA256,
            "map_window_px": SIDE, "stride_px": STRIDE, "map_input_edge": CANVAS, "query_input_edge": QUERY_EDGE,
            "known_region_all_windows": True, "same_trailfix_geometry_and_center_gate_as_sift": True,
            "matching_threads": workers, "onnx_intra_op_threads": opts.intra_op_num_threads,
            "onnxruntime": ort.__version__, "provider": "CPUExecutionProvider", "opencv": cv2.__version__,
            "numpy": np.__version__, "code_sha256": {p.name: common.fingerprint(p) for p in sources},
        },
        "rows": rows,
    }
    common.write_json(out, report)
    print(f"Frozen estimates: {out}; SHA-256 {common.fingerprint(out)}", flush=True)


def score(data, estimates, expected_sha256, out):
    if out.exists():
        raise FileExistsError(out)
    from lab import uav_visloc_score as metrics

    raw = estimates.read_bytes()
    digest = sha256(raw).hexdigest()
    if digest != expected_sha256.lower():
        raise ValueError(f"Frozen estimate SHA-256 does not match: {digest}")
    frozen = json.loads(raw)
    if (frozen.get("schema"), frozen.get("dataset"), frozen.get("flight")) != (SCHEMA, common.DATASET, FLIGHT):
        raise ValueError("Expected frozen LightGlue estimates for flight 18")
    path, identity = common.verified_archive(data, FLIGHT)
    if identity != frozen["archive"]:
        raise ValueError("Frozen estimates use a different archive")
    with zipfile.ZipFile(path) as z:
        expected = list(common.query_members(z, FLIGHT))
        rows = frozen["rows"]
        if [row["frame"] for row in rows] != expected:
            raise ValueError("Missing, duplicate, or unordered estimate rows")
        for row in rows:
            status, coord = row["status"], row["estimate_lonlat"]
            coord_ok = metrics.is_lonlat(coord) if status == "candidate" else coord is None
            if status not in common.STATUSES or not coord_ok:
                raise ValueError(f"Invalid estimate: {row['frame']}")
        member = f"{FLIGHT}/{FLIGHT}-UAV-coordinates.csv"
        reference = z.read(member)
    labels = metrics.reference_coordinates(reference, FLIGHT, set(expected))
    scored = metrics.score_rows(rows, labels, frozen["reference"])
    summary = metrics.summarize(scored)
    report = {
        "schema": "trailfix-uav-visloc-lightglue-scores-v1", "dataset": common.DATASET, "flight": FLIGHT,
        "frozen_estimates": {"file": estimates.name, "sha256": digest},
        "reference_labels": {"member": member, "sha256": sha256(reference).hexdigest()},
        "scoring": "WGS84 ellipsoidal horizontal distance to the publisher's frame coordinates",
        "threshold_denominator": "all query frames, including ones with no estimate",
        "pyproj": metrics.pyproj.__version__, "summary": summary, "rows": scored,
    }
    common.write_json(out, report)
    print(summary)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    for command in ("estimate", "score"):
        cmd = commands.add_parser(command)
        cmd.add_argument("--data", type=Path, required=True)
        cmd.add_argument("--out", type=Path, required=True)
        if command == "estimate":
            cmd.add_argument("--model", type=Path, required=True)
            cmd.add_argument("--workers", type=int, default=2)
        else:
            cmd.add_argument("--estimates", type=Path, required=True)
            cmd.add_argument("--expected-sha256", required=True)
    args = parser.parse_args()
    if args.stage == "estimate":
        estimate(args.data, args.model, args.out, args.workers)
    else:
        score(args.data, args.estimates, args.expected_sha256, args.out)
