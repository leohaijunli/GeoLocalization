from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import numpy as np

from lab.ltc.io_utils import fingerprint
from trailfix.core.map_store import MapStore


@dataclass
class Sequence:
    dataset: str
    camera: dict
    frames: list
    images: list[Path]
    maps: MapStore
    surface_kind: str

    def __post_init__(self):
        self.stamps = np.array([r["timestamp_us"] for r in self.frames], dtype=np.int64)
        if not len(self.frames) or len(self.frames) != len(self.images) or (np.diff(self.stamps) <= 0).any():
            raise ValueError("Empty, duplicated or unordered camera timeline")

    def image(self, i):
        path = self.images[i]
        if "sha256" in self.frames[i] and fingerprint(path) != self.frames[i]["sha256"]:
            raise ValueError(f"Changed image {path}")
        gray = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
        w, h = self.camera["width"], self.camera["height"]
        if gray is None:
            raise ValueError(f"Unreadable image {path}")
        if gray.shape != (h, w):
            if self.dataset != "batvik" or gray.shape[1]*h != gray.shape[0]*w:
                raise ValueError(f"Unexpected image geometry {path}")
            gray = cv2.resize(gray, (w, h), interpolation=cv2.INTER_AREA)
        return gray

    def rotation_at(self, stamp_us):
        raise NotImplementedError


class LTC(Sequence):
    def __init__(self, root):
        def read(name):
            return json.loads((root/name).read_bytes())
        meta, info = read("inputs.json"), read("map.json")
        frames = meta["camera"]["frames"]
        if tuple(meta["map_bounds"]) != tuple(info["bounds_m"]):
            raise ValueError("Map bounds disagree")
        maps = MapStore(root/"ortho.tif", root/"dsm.tif", expected_crs="EPSG:25832",
                        expected_bounds=info["bounds_m"], expected_ortho_sha256=info["ortho"]["sha256"],
                        expected_dsm_sha256=info["dsm"]["sha256"])
        super().__init__("ltc", read("camera.json"), frames,
                         [root/f"{r['frame']}.png" for r in frames], maps, "DSM")
        self.mount = np.array(read("extrinsics.json")["T_bc"], float)

    def rotation_at(self, stamp_us):
        return self.mount[:3, :3].copy()
