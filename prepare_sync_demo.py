"""Make a synthetic playback clip from the 2026 Botanical Beach orthomosaic crop."""

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New .mp4 output file")
    args = parser.parse_args()
    if args.output.exists() or args.output.suffix.lower() != ".mp4":
        parser.error("choose a new .mp4 output path")
    with Image.open(ROOT / "examples" / "bc" / "botanical-query-2026.jpg") as src:
        rgb = np.array(src.convert("RGB"))
    width, height, fps, count = 704, 608, 10, 80
    writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    try:
        if not writer.isOpened():
            raise RuntimeError("this OpenCV build cannot write MPEG-4 video")
        blank = np.full((height, width, 3), (34, 42, 40), dtype=np.uint8)
        for frame in range(count):
            if frame >= 29 and not (48 <= frame < 65 or frame >= 75):
                writer.write(blank)  # Deliberate gaps, plus a solitary clear sample near the end.
                continue
            x = round((rgb.shape[1] - width) * frame / (count - 1))
            y = round((rgb.shape[0] - height) * frame / (count - 1))
            writer.write(cv2.cvtColor(rgb[y:y + height, x:x + width], cv2.COLOR_RGB2BGR))
    finally:
        writer.release()
    print(f"Synthetic replay: {args.output.name} / {args.output.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
