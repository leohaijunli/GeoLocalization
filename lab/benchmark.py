"""Compare pinned upstream feature matchers without changing TrailFix's default."""

from argparse import ArgumentParser
from dataclasses import dataclass, replace
import json
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import cv2
import numpy as np
from rasterio.transform import Affine
import torch

from lab.upstreams import verify_local, XFEAT, LIGHTGLUE
from trailfix.geo import Reference, load_frame, load_reference
from trailfix.matching import _distinct, _fit, match_frame, project
from trailfix.replay import read_mp4


ROOT = Path(__file__).resolve().parents[1]
BC = ROOT / "examples" / "bc"
XFEAT_COSINE = .82  # Same as the pinned upstream matching demo.
MIN_FRAME_STD = 1.0  # Reject blank/near-blank decoded frames for every backend.


@dataclass
class Case:
    name: str
    frame: np.ndarray
    ref: Reference
    role: str
    source_transform: Affine | None = None
    controls: list[dict] | None = None
    height: int | None = None


def image_tensor(rgb):
    return torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1)[None].float() / 255


def inside_mask(xy, valid):
    if valid is None:
        return torch.ones(len(xy), dtype=torch.bool)
    h, w = valid.shape
    x, y = np.rint(xy.detach().cpu().numpy()).astype(np.intp).T
    inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    safe = cv2.erode(valid.astype(np.uint8), np.ones((9, 9), dtype=np.uint8))
    inside[inside] &= safe[y[inside], x[inside]].astype(bool)
    return torch.from_numpy(inside)


class XFeatBackend:
    def __init__(self, cache):
        from modules.xfeat import XFeat  # Unmodified, verified upstream source.
        self.extractor = XFeat(weights=str(cache / "xfeat" / "weights" / "xfeat.pt"), top_k=3000).eval()
        self.refs = {}

    def detect(self, rgb, valid=None):
        out = self.extractor.detectAndCompute(image_tensor(rgb))[0]
        mask = inside_mask(out["keypoints"], valid).to(out["keypoints"].device)
        return out["keypoints"][mask], out["descriptors"][mask]

    def pairs(self, frame, ref):
        if id(ref) not in self.refs:
            self.refs[id(ref)] = self.detect(ref.rgb, ref.valid)
        u, d1 = self.detect(frame)
        v, d2 = self.refs[id(ref)]
        if min(len(u), len(v)) == 0:
            return np.empty((0, 2), np.float32), np.empty((0, 2), np.float32)
        i, j = self.extractor.match(d1, d2, min_cossim=XFEAT_COSINE)
        return u[i].cpu().numpy(), v[j].cpu().numpy()


class LightGlueBackend:
    def __init__(self):
        from lightglue.lightglue import LightGlue
        from lightglue.sift import SIFT
        self.extractor = SIFT(max_num_keypoints=1500).eval()
        # features=None selects the upstream local-weight path (no torch.hub).
        self.matcher = LightGlue(features=None, flash=False, **LightGlue.features["sift"]).eval()
        self.refs = {}

    def detect(self, rgb, valid=None):
        out = self.extractor.extract(image_tensor(rgb)[0])
        mask = inside_mask(out["keypoints"][0], valid)
        return {key: (val[:, mask] if key != "image_size" else val) for key, val in out.items()}

    def pairs(self, frame, ref):
        if id(ref) not in self.refs:
            self.refs[id(ref)] = self.detect(ref.rgb, ref.valid)
        left = self.detect(frame)
        right = self.refs[id(ref)]
        if min(left["keypoints"].shape[1], right["keypoints"].shape[1]) == 0:
            return np.empty((0, 2), np.float32), np.empty((0, 2), np.float32)
        indices = self.matcher({"image0": left, "image1": right})["matches"][0]
        return left["keypoints"][0, indices[:, 0]].cpu().numpy(), right["keypoints"][0, indices[:, 1]].cpu().numpy()


def geometry(src, dst, case):
    # Same OpenCV fit, thresholds and runner-up rejection as TrailFix v0.2.
    primary, used = _fit(src, dst, case.frame.shape[:2], case.ref.valid)
    secondary = None
    if used is not None:
        secondary, _ = _fit(src[~used], dst[~used], case.frame.shape[:2], case.ref.valid)
    fits = sorted([x for x in (primary, secondary) if x], key=lambda x: (x.count, x.hull_coverage, -x.rmse_px), reverse=True)
    if not fits:
        return "no_match", None
    best = fits[0]
    if len(fits) > 1 and fits[1].count >= .72 * best.count and _distinct(best, fits[1], case.frame.shape[:2]):
        return "ambiguous", None
    return "candidate", best


def measure(case, status, fit):
    stats = {}
    if fit is not None:
        stats.update(inliers=fit.count, image_support=round(fit.hull_coverage, 4), pixel_rms=round(fit.rmse_px, 3))
    if case.role == "negative":
        return stats, "false_accept" if fit is not None else "correct_reject"
    if case.controls is not None:
        errors = []
        if fit is not None:
            for point in case.controls:
                x, y = point["frame_xy"]
                if cv2.pointPolygonTest(fit.frame_hull, (x, y), False) < 0:
                    continue
                u, v = project(fit.homography, [(x, y)])[0]
                h, w = case.ref.valid.shape
                if not (0 <= u <= w - 1 and 0 <= v <= h - 1 and case.ref.valid[round(v), round(u)]):
                    continue
                a, b = case.ref.transform @ (u + .5, v + .5)
                c, d = case.ref.transform @ tuple(np.array(point["map_xy"]) + .5)
                errors.append(float(np.hypot(a - c, b - d)))
        stats.update(visible_controls=len(case.controls), supported_controls=len(errors), control_errors_m=errors)
        if not errors:
            return stats, "positive_not_located"
        stats["control_p95_m"] = round(float(np.percentile(errors, 95)), 4)
        return stats, "correct_accept" if max(errors) <= 2 else "false_accept"
    if fit is None:
        return stats, "positive_not_located"
    x, y = fit.frame_points.T
    px, py = project(fit.homography, fit.frame_points).T
    u, v = case.source_transform @ (x + .5, y + .5)
    e, n = case.ref.transform @ (px + .5, py + .5)
    errors = np.hypot(e - u, n - v)
    stats["source_map_label_delta_p95_m"] = round(float(np.percentile(errors, 95)), 4)
    return stats, "correct_accept" if stats["source_map_label_delta_p95_m"] <= 5 else "false_accept"


def cases(sim=None):
    botanical = load_reference((BC / "botanical-reference-2025.tif").read_bytes(), "Hakai Botanical Beach 2025")
    quadra = load_reference((BC / "quadra-reference-2021.tif").read_bytes(), "Hakai Quadra Island 2021")
    boulder = load_reference((ROOT / "demo" / "ortho.tif").read_bytes(), "Colorado wrong-region control")
    q1 = load_frame((BC / "botanical-query-2026.jpg").read_bytes())
    q2 = load_frame((BC / "quadra-query-2017.jpg").read_bytes())
    wide = load_frame((BC / "quadra-wide-query-2017.jpg").read_bytes())
    tile = load_frame((BC / "quadra-wide-tile-query-2017.jpg").read_bytes())
    # These two copies have equally valid imagery but incompatible absolute labels.
    duplicate = replace(botanical, rgb=np.concatenate((botanical.rgb, np.zeros_like(botanical.rgb[:, :32]), botanical.rgb), axis=1),
                        valid=np.concatenate((botanical.valid, np.zeros_like(botanical.valid[:, :32]), botanical.valid), axis=1))
    all_cases = [
        Case("botanical-independent", q1, botanical, "baseline_positive", Affine(.1, 0, 1114794, 0, -.1, 391278.5)),
        Case("quadra-standard", q2, quadra, "baseline_positive", Affine(.1, 0, 1055725, 0, -.1, 566972.5)),
        Case("quadra-tile", tile, quadra, "baseline_positive", Affine(.1, 0, 1055748, 0, -.1, 566955)),
        Case("quadra-wide", wide, quadra, "wide_challenge", Affine(.1, 0, 1055712, 0, -.1, 566982)),
        Case("different-bc-location", q1, quadra, "negative"),
        Case("wrong-region-colorado", q2, boulder, "negative"),
        Case("repeated-terrain", q1, duplicate, "negative"),
        Case("no-texture", np.full_like(q1, 48), botanical, "negative"),
    ]
    if sim is not None:
        labels = json.loads((sim / "truth.json").read_text(encoding="utf8"))
        video = read_mp4((sim / "camera-fixture.mp4").read_bytes())
        if len(labels) != len(video.samples) or any(frame.rgb is None for frame in video.samples):
            raise RuntimeError("The Blender fixture cannot be replayed at its ground-truth sample positions")
        for sample in video.samples:
            row = labels[sample.frame_index]
            all_cases.append(Case("blender-" + row["file"], sample.rgb, botanical, "negative" if row["blocked"] else "blender",
                                  controls=row["known_points"], height=row["height_agl_m"]))
    return all_cases


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--sim", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    opts = parser.parse_args()
    if opts.out.exists():
        raise FileExistsError(opts.out)
    verify_local(opts.cache)
    sys.path[:0] = [str(opts.cache / "xfeat"), str(opts.cache / "lightglue")]
    cv2.setNumThreads(2)
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    rows = []
    with patch.object(torch.hub, "load_state_dict_from_url", side_effect=RuntimeError("Network weight fetching is disabled")), torch.inference_mode():
        xfeat, lightglue = XFeatBackend(opts.cache), LightGlueBackend()
        for case in cases(opts.sim):
            for name, backend in (("v0.2", None), ("XFeat", xfeat), ("LightGlue-SIFT", lightglue)):
                start = perf_counter()
                error = None
                try:
                    _, contrast = cv2.meanStdDev(cv2.cvtColor(case.frame, cv2.COLOR_RGB2GRAY))
                    if contrast.item() < MIN_FRAME_STD:
                        status, fit = "no_match", None
                    elif backend is None:
                        match = match_frame(case.frame, case.ref.rgb, case.ref.valid)
                        status, fit = match.status, match.alignment
                    else:
                        src, dst = backend.pairs(case.frame, case.ref)
                        status, fit = geometry(src, dst, case)
                except (cv2.error, ValueError, RuntimeError) as exc:
                    # A backend error also fails closed, but must not count as a correct rejection.
                    status, fit = "backend_error", None
                    error = f"{type(exc).__name__}: {exc}"
                seconds = round(perf_counter() - start, 3)
                stats, assessment = measure(case, status, fit)
                row = {"case": case.name, "role": case.role, "method": name, "status": status,
                       "assessment": assessment, "processing_s": seconds, **stats}
                if error:
                    row.update(assessment="backend_error", error=error)
                if case.height is not None:
                    row["fixture_height_agl_m"] = case.height
                rows.append(row)
                print(json.dumps(row), flush=True)
    result = {"xfeat_commit": XFEAT, "lightglue_commit": LIGHTGLUE, "pytorch": str(torch.__version__),
              "opencv": cv2.__version__, "rows": rows}
    with opts.out.open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
