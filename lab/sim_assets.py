"""Prepare the previously licensed ortho texture, or encode rendered test frames."""

from argparse import ArgumentParser
import json
from pathlib import Path

import cv2
from PIL import Image

from trailfix.geo import load_reference


REF = Path(__file__).resolve().parents[1] / "examples" / "bc" / "botanical-reference-2025.tif"


def prepare(folder):
    folder.mkdir(parents=True, exist_ok=False)
    ref = load_reference(REF.read_bytes(), "Botanical Beach CC BY 4.0")
    h, w = ref.valid.shape
    Image.fromarray(ref.rgb).save(folder / "ground.png")
    (folder / "input.json").write_text(json.dumps({"width": w, "height": h,
                                                   "extent_m": [w * abs(ref.transform.a), h * abs(ref.transform.e)]}), encoding="utf8")


def encode(folder):
    path = folder / "camera-fixture.mp4"
    if path.exists():
        raise FileExistsError(path)
    frames = json.loads((folder / "truth.json").read_text(encoding="utf8"))
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 1, (896, 672))
    try:
        if not out.isOpened():
            raise RuntimeError("Cannot encode MP4")
        for frame in frames:
            image = cv2.imread(str(folder / frame["file"]))
            if image is None or image.shape[:2] != (672, 896):
                raise ValueError(f"Unexpected rendered frame: {frame['file']}")
            out.write(image)
    finally:
        out.release()
    print(f"Synthetic Blender MP4: {path} ({len(frames)} frames at 1 fps)")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "encode"))
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    {"prepare": prepare, "encode": encode}[a.action](a.folder)
