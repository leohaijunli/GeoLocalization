"""Separate reference coverage from frame size, and expose competing map windows."""

from argparse import ArgumentParser
from dataclasses import replace
import json
from pathlib import Path
import sys
from unittest.mock import patch

import cv2
import numpy as np
from rasterio.transform import Affine
import torch

from lab.benchmark import LightGlueBackend, XFeatBackend, cases, geometry, measure
from lab.upstreams import verify_local
from trailfix.matching import match_frame, project


def crop(ref, x, y, w, h):
    return replace(ref, rgb=np.ascontiguousarray(ref.rgb[y:y+h, x:x+w]), valid=ref.valid[y:y+h, x:x+w].copy(),
                   transform=ref.transform @ Affine.translation(x, y))


def visible_coverage(case):
    """Score map coverage only after projecting the known synthetic ground truth."""
    source = np.asarray([p["frame_xy"] for p in case.controls], dtype=np.float64)
    target = np.asarray([p["map_xy"] for p in case.controls], dtype=np.float64)
    h, _ = cv2.findHomography(source, target, 0)
    qh, qw = case.frame.shape[:2]
    x, y = np.meshgrid(np.linspace(0, qw - 1, 41), np.linspace(0, qh - 1, 41))
    px, py = np.rint(project(h, np.column_stack((x.ravel(), y.ravel())))).astype(np.intp).T
    mh, mw = case.ref.valid.shape
    mask = (px >= 0) & (px < mw) & (py >= 0) & (py < mh)
    mask[mask] &= case.ref.valid[py[mask], px[mask]]
    return round(float(mask.mean()), 4)


def solve(case, backend):
    if backend is None:
        m = match_frame(case.frame, case.ref.rgb, case.ref.valid)
        return m.status, m.alignment
    src, dst = backend.pairs(case.frame, case.ref)
    return geometry(src, dst, case)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--sim", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    verify_local(args.cache)
    sys.path[:0] = [str(args.cache / "xfeat"), str(args.cache / "lightglue")]
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(2)
    inputs = cases(args.sim)
    base = inputs[0].ref
    views = [(230, 160, 700, 700), (130, 60, 900, 900), (0, 0, 1160, 1020)]
    maps = [crop(base, *window) for window in views]
    duplicate = next(c for c in inputs if c.name == "repeated-terrain")
    twin_maps = [crop(duplicate.ref, offset, 0, base.rgb.shape[1], base.rgb.shape[0])
                 for offset in (0, base.rgb.shape[1] + 32)]
    rows, competing = [], []
    with patch.object(torch.hub, "load_state_dict_from_url", side_effect=RuntimeError("Network fetching disabled")), torch.inference_mode():
        backends = [("v0.2", None), ("XFeat", XFeatBackend(args.cache)), ("LightGlue-SIFT", LightGlueBackend())]
        for case in (c for c in inputs if c.role == "blender"):
            for (x, y, w, h), ref in zip(views, maps):
                control = [{**point, "map_xy": [point["map_xy"][0] - x, point["map_xy"][1] - y]} for point in case.controls]
                local = replace(case, ref=ref, controls=control)
                coverage = visible_coverage(local)
                for name, backend in backends:
                    status, fit = solve(local, backend)
                    stats, assessment = measure(local, status, fit)
                    rows.append({"method": name, "frame": case.name, "height_agl_m": case.height,
                                 "reference_m": [w / 10, h / 10], "reference_valid_m2": round(float(ref.valid.sum()) / 100, 1),
                                 "truth_samples_inside_valid_map_fraction": coverage, "status": status,
                                 "assessment": assessment, **stats})
        for name, backend in backends:
            hits = []
            anchor = (duplicate.frame.shape[1] / 2, duplicate.frame.shape[0] / 2)
            for ref in twin_maps:
                status, fit = solve(replace(duplicate, ref=ref), backend)
                if fit is not None:
                    x, y = project(fit.homography, [anchor])[0]
                    e, n = ref.transform @ (x + .5, y + .5)
                    hits.append({"status": status, "common_image_anchor_projected_m": [e, n], "inliers": fit.count})
            separation = (float(np.linalg.norm(np.array(hits[0]["common_image_anchor_projected_m"])
                                               - hits[1]["common_image_anchor_projected_m"])) if len(hits) == 2 else None)
            competing.append({"method": name, "candidates": hits, "separation_m": separation,
                              "assessment": "ambiguous" if len(hits) == 2 and separation > 10 else "not_demonstrated"})
    with args.out.open("x", encoding="utf8") as f:
        json.dump({"coverage_rows": rows, "duplicate_two_known_windows": competing}, f, indent=2)
        f.write("\n")
    for name, _ in backends:
        for _, _, w, h in views:
            subset = [r for r in rows if r["method"] == name and r["reference_m"] == [w / 10, h / 10]]
            passed = [sum(r["assessment"] == "correct_accept" for r in subset if r["height_agl_m"] == alt) for alt in (20, 30, 45)]
            print(f"{name:>14} {w/10:g}x{h/10:g} m: accepts at 20/30/45 m={passed}; min image coverage={min(r['truth_samples_inside_valid_map_fraction'] for r in subset):.1%}")
    print(json.dumps(competing, indent=2))


if __name__ == "__main__":
    main()
