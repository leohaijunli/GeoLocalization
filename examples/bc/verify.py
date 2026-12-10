"""Replay the BC image pairs offline with the existing TrailFix matcher."""

import argparse
import json
import os
from pathlib import Path
import sys

import cv2
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from trailfix.geo import load_frame, load_reference
from trailfix.matching import project
from trailfix.workflow import evaluate, quality


CASES = {
    "quadra": ("Quadra Island, British Columbia", "2017", "2021", "21 AUG 2017 / U0276",
               "27 MAY 2021 / U0844", "40–55 m documented survey height (2017)"),
    "botanical": ("Botanical Beach, British Columbia", "2026", "2025", "12 AUG 2026 / U1547",
                  "25 JUN 2025 / U1364", "Flight heights not confirmed"),
}


def preview(out, case, title, query_label, ref_label, flight_label, frame, ref, fit):
    # Use only the matched data for the figure; no synthetic aerial imagery.
    font_dir = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"

    def font(size, bold=False):
        path = font_dir / ("segoeuib.ttf" if bold else "segoeui.ttf")
        return ImageFont.truetype(str(path), size) if path.is_file() else ImageFont.load_default(size=size)

    paper, ink, muted = "#f3f6f1", "#142d27", "#4e665e"
    canvas = Image.new("RGB", (1600, 1000), paper)
    d = ImageDraw.Draw(canvas)
    d.rounded_rectangle((34, 30, 1566, 194), radius=20, fill="#153d33")
    d.text((61, 49), "TRAILFIX  /  BC FIELD DATA", font=font(19, True), fill="#d9efbb")
    d.text((59, 78), title, font=font(49, True), fill="white")
    d.text((62, 147), "Two independent drone surveys, matched locally from image pixels", font=font(23), fill="#e3efe7")

    def panel(x, subtitle, label, array, shape, pts, color):
        y = 214
        d.rounded_rectangle((x, y, x + 750, y + 619), radius=16, fill="white", outline="#d9e5dc", width=2)
        d.text((x + 20, y + 12), subtitle, font=font(27, True), fill=ink)
        d.text((x + 21, y + 49), label, font=font(17, True), fill=muted)
        d.rectangle((x + 18, y + 80, x + 731, y + 591), fill="#203a35")
        im = Image.fromarray(array)
        w0, h0 = im.size
        im.thumbnail((712, 510), Image.Resampling.LANCZOS)
        sx, sy = im.width / w0, im.height / h0
        px = x + 18 + (714 - im.width) // 2
        py = y + 80 + (512 - im.height) // 2
        canvas.paste(im, (px, py))

        def locate(xy):
            return px + (xy[0] + .5) * sx, py + (xy[1] + .5) * sy

        polygon = [locate(xy) for xy in shape]
        if polygon:
            d.line([*polygon, polygon[0]], fill=color, width=3)
        step = max(1, (len(pts) + 94) // 95)
        for xy in pts[::step]:
            cx, cy = locate(xy)
            d.ellipse((cx - 2, cy - 2, cx + 2, cy + 2), fill="#e5ffab")

    panel(34, "01  Query: orthomosaic crop", query_label, frame, fit.frame_hull, fit.frame_points, "#b2f2da")
    panel(816, "02  Independent reference map", ref_label, ref.rgb,
          project(fit.homography, fit.frame_hull), fit.map_points, "#b2f2da")
    d.text((58, 809), "Outline: feature support in the query", font=font(14), fill=muted)
    d.text((840, 809), "Outline: supported area transferred to the reference", font=font(14), fill=muted)
    d.rounded_rectangle((34, 850, 1566, 923), radius=12, fill="#e4eee2")
    d.text((59, 868), f"{fit.count} inliers  /  {fit.rmse_px:.2f} px RMS  /  {fit.hull_coverage:.1%} support",
           font=font(26, True), fill=ink)
    d.text((828, 870), flight_label, font=font(22, True), fill=ink)
    d.text((37, 931), "Orthomosaics, not raw single frames. Pixel residual is not ground-position accuracy.", font=font(17, True), fill=muted)
    source = ("Data: Hakai Institute / Hakai Geospatial · DOI 10.21966/ebd6-yd93 & 10.21966/mc7v-dx06"
              if case == "quadra" else "Data: W. McInnes, K. Holmes & Hakai Geospatial (Hakai Institute) · DOI 10.21966/mc7v-dx06")
    d.text((37, 960), source + " · CC BY 4.0 · cropped and annotated", font=font(16), fill=muted)
    canvas.save(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    parser.add_argument("--preview", type=Path, help="Write a diagnostic PNG from a successful match")
    args = parser.parse_args()
    title, qyear, ryear, query_label, ref_label, height_label = CASES[args.case]
    cv2.setNumThreads(2)
    frame = load_frame((HERE / f"{args.case}-query-{qyear}.jpg").read_bytes())
    ref = load_reference((HERE / f"{args.case}-reference-{ryear}.tif").read_bytes(), ref_label)
    result = evaluate(frame, ref, None)
    wrong = load_reference((HERE.parents[1] / "demo" / "ortho.tif").read_bytes(), "Colorado negative control")
    wrong_result = evaluate(frame, wrong, None)
    print(json.dumps({"case": args.case, "result": result.match.status, "quality": quality(result),
                      "wrong_region_control": wrong_result.match.status, "verified_single_frame": False}, indent=2))
    if result.match.status != "candidate" or wrong_result.match.status != "no_match":
        return 1
    if args.preview is not None:
        preview(args.preview, args.case, title, query_label, ref_label, height_label, frame, ref, result.match.alignment)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
