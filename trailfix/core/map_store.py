"""Unified MapStore: COG/GeoTIFF + DSM + MBTiles + persistent feature tile cache."""

from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import numpy as np
from .matcher import TILE_MODEL_PX, MatcherBackend, extract_reference_tiles
from .types import Features, Surface


def _sha256_file(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class TileCacheKey:
    map_sha256: str
    model_id: str
    model_sha256: dict[str, str]
    tile_meters: float
    stride_meters: float
    tile_model_px: int

    def digest(self) -> str:
        raw = json.dumps(self.__dict__, sort_keys=True).encode("utf-8")
        return sha256(raw).hexdigest()[:16]


class MapStore:
    def __init__(self, ortho_path: Path, dsm_path: Path | None = None, *,
                 expected_crs: str | None = None, expected_bounds=None,
                 expected_ortho_sha256: str | None = None,
                 expected_dsm_sha256: str | None = None,
                 cache_dir: Path | None = None):
        self.ortho_path = Path(ortho_path)
        self.dsm_path = Path(dsm_path) if dsm_path is not None else None
        self.expected_crs = expected_crs
        self.expected_bounds = expected_bounds
        self.expected_ortho_sha256 = expected_ortho_sha256
        self.expected_dsm_sha256 = expected_dsm_sha256
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self._ortho_sha: str | None = None

    @property
    def ortho_sha256(self) -> str:
        if self._ortho_sha is None:
            self._ortho_sha = _sha256_file(self.ortho_path)
        return self._ortho_sha

    def _verify(self, src, label: str) -> None:
        if self.expected_crs and str(src.crs) != self.expected_crs:
            raise ValueError(f"Unexpected {label} CRS: {src.crs}")
        if self.expected_bounds is not None and not np.allclose(src.bounds, self.expected_bounds, atol=.001, rtol=0):
            raise ValueError(f"Unexpected {label} bounds: {src.bounds}")

    def load_ortho(self):
        import rasterio
        if self.expected_ortho_sha256 and self.ortho_sha256 != self.expected_ortho_sha256:
            raise ValueError("Mismatched ortho SHA256")
        with rasterio.open(self.ortho_path) as src:
            self._verify(src, "ortho")
            return src.read(1), src.transform

    def load_surface(self) -> Surface:
        import rasterio
        if self.dsm_path is None:
            raise ValueError("MapStore has no DSM configured")
        if self.expected_dsm_sha256 and _sha256_file(self.dsm_path) != self.expected_dsm_sha256:
            raise ValueError("Mismatched DSM SHA256")
        with rasterio.open(self.dsm_path) as src:
            self._verify(src, "DSM")
            return Surface(src.read(1), src.read_masks(1) != 0, src.transform)

    def read_mbtiles_tile(self, z: int, x: int, y_xyz: int) -> bytes | None:
        if self.ortho_path.suffix.lower() != ".mbtiles":
            raise ValueError(f"Not an MBTiles file: {self.ortho_path}")
        tms_y = (1 << z) - 1 - y_xyz
        conn = sqlite3.connect(f"{self.ortho_path.resolve().as_uri()}?mode=ro", uri=True)
        try:
            row = conn.execute(
                "SELECT tile_data FROM tiles WHERE zoom_level=? AND tile_column=? AND tile_row=?",
                (z, x, tms_y),
            ).fetchone()
            return None if row is None else bytes(row[0])
        finally:
            conn.close()

    def cache_paths(self, key: TileCacheKey) -> tuple[Path, Path] | None:
        if self.cache_dir is None:
            return None
        stem = f"tiles-{key.model_id}-{key.digest()}"
        return self.cache_dir / f"{stem}.npz", self.cache_dir / f"{stem}.json"

    def load_or_extract_tiles(self, image, affine, matcher: MatcherBackend,
                              tile_meters: float, stride_meters: float,
                              tile_model_px: int = TILE_MODEL_PX) -> tuple[list[Features], bool]:
        key = TileCacheKey(self.ortho_sha256, matcher.model_id, dict(matcher.model_sha256),
                           float(tile_meters), float(stride_meters), int(tile_model_px))
        paths = self.cache_paths(key)
        if paths and paths[0].is_file() and paths[1].is_file():
            meta = json.loads(paths[1].read_text(encoding="utf-8"))
            if (meta.get("schema") == "trailfix-tile-cache-v1" and meta.get("key") == key.digest()
                    and meta.get("map_sha256") == key.map_sha256
                    and meta.get("model_sha256") == key.model_sha256):
                with np.load(paths[0]) as data:
                    n = int(data["count"][0])
                    return [Features(data[f"xy_{i}"], data[f"norm_{i}"], data[f"desc_{i}"]) for i in range(n)], True
        tiles = extract_reference_tiles(image, affine, matcher, tile_meters, stride_meters, tile_model_px)
        if paths:
            paths[0].parent.mkdir(parents=True, exist_ok=True)
            arrays = {f"{k}_{i}": getattr(t, attr) for i, t in enumerate(tiles)
                      for k, attr in (("xy", "xy"), ("norm", "normalized"), ("desc", "desc"))}
            np.savez_compressed(paths[0], count=np.array([len(tiles)], np.int32), **arrays)
            paths[1].write_text(json.dumps({
                "schema": "trailfix-tile-cache-v1", "key": key.digest(),
                "count": len(tiles), **key.__dict__}, sort_keys=True, indent=2), encoding="utf-8")
        return tiles, False
