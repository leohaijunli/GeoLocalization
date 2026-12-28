"""Idempotent profiling harness for the LTC visual-matching hot path.

The full pipeline CLI (``ltc_forest_vision``) refuses to overwrite its frozen
output and takes minutes per case, so it cannot serve as a repeatable
performance workload.  This harness isolates the dominant cost — the
RaCo-ALIKED feature extractor and the LightGlue correspondence matcher running
on CPU via ONNX — and drives them over *real* LTC query frames and *real*
archival-ortho reference tiles.  It is deterministic and overwrites its output,
which makes it suitable for repeated timing (e.g. ``fast-anything scan``).

The harness does not touch the georeferenced PnP/tile-search/fusion stages;
those are cheap relative to ONNX inference and are profiled separately by the
full CLI when needed.
"""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

# Allow invocation by absolute path (e.g. under fast-anything) without relying
# on the repo root being on PYTHONPATH or on a specific working directory.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import cv2
import numpy as np
import rasterio

from trailfix.core.matcher import QUERY_MODEL_PX, TILE_MODEL_PX, RaCoAlikedLightGlueMatcher


def _ortho_tiles(path, count, side):
    """Crop ``count`` real ``side x side`` windows from the archival orthophoto."""
    tiles = []
    with rasterio.open(path) as src:
        rows, cols = src.height, src.width
        if rows <= side or cols <= side:
            raise ValueError(f"ortho {cols}x{rows} smaller than tile side {side}")
        span_r, span_c = rows - side, cols - side
        for i in range(count):
            row = (i * 137) % span_r  # deterministic, spread-out strides
            col = (i * 331) % span_c
            window = ((row, row + side), (col, col + side))
            tiles.append(np.ascontiguousarray(src.read(1, window=window)))
    return tiles


def _queries(data, count):
    frames = sorted(data.glob("*.png"))[:count]
    if not frames:
        raise ValueError(f"no camera frames under {data}")
    out = []
    for frame in frames:
        gray = cv2.imdecode(np.frombuffer(frame.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError(f"unreadable frame {frame.name}")
        out.append(np.ascontiguousarray(gray))
    return out


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="staged LTC case directory")
    parser.add_argument("--models", type=Path, required=True, help="directory with the two ONNX models")
    parser.add_argument("--out", type=Path, required=True, help="result JSON (overwritten each run)")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--queries", type=int, default=3)
    parser.add_argument("--tiles", type=int, default=4)
    parser.add_argument("--reps", type=int, default=2)
    args = parser.parse_args()

    matcher = RaCoAlikedLightGlueMatcher(args.models, args.threads)
    queries = _queries(args.data, args.queries)
    refs = _ortho_tiles(args.data / "ortho.tif", args.tiles, TILE_MODEL_PX)

    digest = sha256()
    n_query_feat = n_ref_feat = n_match = 0
    start = perf_counter()
    for _ in range(args.reps):
        qfeat = [matcher.features(gray, QUERY_MODEL_PX) for gray in queries]
        rfeat = [matcher.features(tile, TILE_MODEL_PX) for tile in refs]
        for q in qfeat:
            for r in rfeat:
                src_xy, ref_xy = matcher.pairs(q, r)
                n_query_feat += len(q.xy)
                n_ref_feat += len(r.xy)
                n_match += len(src_xy)
                digest.update(q.desc.tobytes())
                digest.update(r.desc.tobytes())
                digest.update(src_xy.tobytes())
                digest.update(ref_xy.tobytes())
    elapsed = perf_counter() - start

    result = {
        "schema": "ltc-profile-hotpath-v1",
        "case": args.data.name,
        "queries": len(queries),
        "tiles": len(refs),
        "reps": args.reps,
        "query_keypoints": n_query_feat,
        "ref_keypoints": n_ref_feat,
        "matches": n_match,
        "elapsed_s": round(elapsed, 3),
        "checksum": digest.hexdigest(),
        "model_sha256": matcher.model_sha256,
        "onnxruntime": matcher.runtime,
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()