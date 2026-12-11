"""Check cross-flight RGB retrieval on a sparse set of AMvalley JPEGs."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np


def features(root, row, sift):
    name = row["image"]
    if Path(name).name != name or not name.endswith(".jpg"):
        raise ValueError(f"Unexpected JPEG name: {name}")
    data = (root / row["run"] / name).read_bytes()
    if sha256(data).hexdigest() != row["sha256"]:
        raise ValueError(f"JPEG checksum mismatch: {name}")
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None or image.shape != (2048, 2448):
        raise ValueError(f"Unexpected camera image: {name}")
    image = cv2.resize(image, (1000, 837), interpolation=cv2.INTER_AREA)
    keypoints, desc = sift.detectAndCompute(image, None)
    xy = np.float32([point.pt for point in keypoints]).reshape(-1, 2)
    if desc is None:
        return xy, np.empty((0, 128), np.float32)
    return xy, np.sqrt(desc / np.maximum(desc.sum(axis=1, keepdims=True), 1e-8))


def pairs(matcher, query, reference):
    if len(query[1]) == 0 or len(reference[1]) < 2:
        return query[0][:0], reference[0][:0]
    accepted = sorted((a.distance / b.distance, a.queryIdx, a.trainIdx)
                      for pair in matcher.knnMatch(query[1], k=2) if len(pair) == 2
                      for a, b in [pair] if b.distance > 0 and a.distance < .77 * b.distance)
    left, right = [], []
    used_left, used_right = set(), set()
    for _, a, b in accepted:
        x, y = tuple(np.rint(query[0][a])), tuple(np.rint(reference[0][b]))
        if x not in used_left and y not in used_right:
            used_left.add(x)
            used_right.add(y)
            left.append(a)
            right.append(b)
    return query[0][left], reference[0][right]


def evaluate_geometry(left, right):
    if len(left) < 24:
        return None
    # A homography is a matching check, not a ground plane or pose estimate.
    models = [
        ("homography", cv2.findHomography(left, right, cv2.USAC_MAGSAC, 2.5, maxIters=3000, confidence=.999)),
        ("fundamental", cv2.findFundamentalMat(left, right, cv2.USAC_MAGSAC, 1.5, .999, 3000)),
    ]
    candidates = []
    for name, (matrix, mask) in models:
        if matrix is None or mask is None or not np.isfinite(matrix).all():
            continue
        keep = mask.ravel().astype(bool)
        count = int(keep.sum())
        if count < 24 or count / len(keep) < .50:
            continue
        coverage = tuple(cv2.contourArea(cv2.convexHull(xy[keep])) / (1000 * 837) for xy in (left, right))
        if min(coverage) >= .075:
            candidates.append({"model": name, "inliers": count, "matches": len(keep),
                               "image_coverage": coverage})
    return max(candidates, key=lambda x: x["inliers"], default=None)


def inspect(root, out):
    meta = json.loads((root / "samples.json").read_text(encoding="utf-8"))
    rows = meta["samples"]
    if {row["run"] for row in rows} != {"AMvalley01", "AMvalley02"}:
        raise ValueError("Expected both AMvalley image runs")
    cv2.setNumThreads(2)
    cv2.setRNGSeed(43)
    sift = cv2.SIFT_create(nfeatures=1500, contrastThreshold=.023)
    library = []
    for row in rows:
        if row["run"] == "AMvalley02":
            ref = features(root, row, sift)
            if len(ref[1]) >= 2:
                matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=32))
                matcher.add([ref[1]])
                matcher.train()
                library.append((row["image"], ref, matcher))
    if not library:
        raise ValueError("No usable reference images")
    records = []
    for row in rows:
        if row["run"] != "AMvalley01":
            continue
        query = features(root, row, sift)
        ranked = [(name, *pairs(matcher, query, ref)) for name, ref, matcher in library]
        ranked.sort(key=lambda x: len(x[1]), reverse=True)
        verified = []
        for name, left, right in ranked[:8]:
            if result := evaluate_geometry(left, right):
                verified.append({"reference": name, **result})
        best = max(verified, key=lambda x: x["inliers"], default=None)
        records.append({"image": row["image"], "index": row["index"], "best": best,
                        "verified_candidates": len(verified), "top_tentative_count": len(ranked[0][1])})
        print(row["index"], best or "no_match", flush=True)
    report = {"scope": "Sparse RGB-to-RGB correspondence only; not a pose or continuous coverage result",
              "method": "SIFT/RootSIFT, FLANN ratio test, top 8, MAGSAC homography or fundamental matrix",
              "query_samples": len(records), "references": len(library),
              "query_with_verified_candidate": sum(item["best"] is not None for item in records),
              "opencv": cv2.__version__, "rows": records}
    with out.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print({key: value for key, value in report.items() if key != "rows"})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    options = parser.parse_args()
    inspect(options.samples, options.out)
