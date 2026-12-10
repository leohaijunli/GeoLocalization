"""Local raster I/O and pixel-center to WGS84 / DEM transformations."""

from contextlib import contextmanager
from dataclasses import dataclass
from io import BytesIO
import math

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from pyproj import CRS, Geod, Transformer, network
from pyproj.exceptions import ProjError
import rasterio
from rasterio.enums import ColorInterp, Resampling
from rasterio.errors import RasterioError
from rasterio.io import MemoryFile
from rasterio.transform import Affine


network.set_network_enabled(False)
WGS84 = CRS.from_epsg(4326)
GEOD = Geod(ellps="WGS84")
MAX_FRAME_BYTES = 20 * 1024**2
MAX_RASTER_BYTES = 48 * 1024**2
DEM_DATUMS = ("NAVD88", "CGVD2013", "EGM96", "EGM2008", "WGS84 椭球高")


class InputError(ValueError):
    """Invalid or unsupported user-supplied input."""


def load_frame(data: bytes) -> np.ndarray:
    """Decode JPEG/PNG, honoring display orientation but never reading GNSS tags."""
    if not 0 < len(data) <= MAX_FRAME_BYTES:
        raise InputError("航拍照片须为不超过 20 MiB 的 JPG 或 PNG。")
    try:
        with Image.open(BytesIO(data)) as original:
            if original.format not in ("JPEG", "PNG"):
                raise InputError("请使用 JPG 或 PNG 航拍照片。")
            w, h = original.size
            if min(w, h) < 200 or w * h > 36_000_000:
                raise InputError("航拍照片短边至少 200 像素，总像素不得超过 3600 万。")
            image = ImageOps.exif_transpose(original).convert("RGB")
            image.thumbnail((1440, 1440), Image.Resampling.LANCZOS)
            return np.array(image)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise InputError("无法读取航拍照片；请重新导出原图。") from exc


@contextmanager
def local_geotiff(data: bytes, label: str, max_pixels: int):
    if not 0 < len(data) <= MAX_RASTER_BYTES:
        raise InputError(f"{label}须为不超过 48 MiB 的 GeoTIFF。")
    if data[:4] not in (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+"):
        raise InputError(f"{label}必须是本地 GeoTIFF，不支持普通图片或虚拟图层。")
    try:
        with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_PAM_ENABLED="NO"):
            with MemoryFile(data) as mem, mem.open() as ds:
                if ds.driver != "GTiff" or not ds.crs or ds.transform == Affine.identity():
                    raise InputError(f"{label}缺少有效的坐标系或像素地理变换。")
                if ds.width * ds.height > max_pixels:
                    raise InputError(f"{label}像素过多；请先裁剪为徒步区域。")
                affine = ds.transform
                if not all(math.isfinite(v) for v in affine) or abs(affine.determinant) < 1e-24:
                    raise InputError(f"{label}像素地理变换无效。")
                crs = CRS.from_wkt(ds.crs.to_wkt())
                if crs.is_compound:
                    crs = crs.sub_crs_list[0]  # Any vertical datum is handled separately.
                if not (crs.is_geographic or crs.is_projected) or len(crs.axis_info) != 2:
                    raise InputError(f"{label}需使用二维经纬度或投影坐标系。")
                yield ds, crs
    except (RasterioError, ProjError, OSError) as exc:
        raise InputError(f"无法读取{label}的影像或坐标系。") from exc


@dataclass
class Reference:
    rgb: np.ndarray
    valid: np.ndarray
    transform: Affine
    crs: CRS
    label: str

    def wgs84(self, col: float, row: float) -> tuple[float, float]:
        """Return (longitude, latitude); OpenCV indexes the center of each pixel."""
        lon, lat = Transformer.from_crs(self.crs, WGS84, always_xy=True).transform(
            *(self.transform @ (col + 0.5, row + 0.5)), errcheck=True
        )
        if not (-180 <= lon <= 180 and -90 <= lat <= 90):
            raise InputError("底图坐标转换超出 WGS84 范围。")
        return lon, lat

    @property
    def gsd_m(self) -> float:
        h, w = self.valid.shape
        c, r = (w - 1) / 2, (h - 1) / 2
        origin = self.wgs84(c, r)
        return max(GEOD.inv(*origin, *self.wgs84(c + 1, r))[2],
                   GEOD.inv(*origin, *self.wgs84(c, r + 1))[2])


def load_reference(data: bytes, label: str) -> Reference:
    with local_geotiff(data, "正射底图", 40_000_000) as (ds, crs):
        if min(ds.width, ds.height) < 200:
            raise InputError("正射底图的短边须至少 200 像素。")
        scale = min(1.0, 2500 / max(ds.width, ds.height))
        w, h = round(ds.width * scale), round(ds.height * scale)
        rgb_types = (ColorInterp.red, ColorInterp.green, ColorInterp.blue)
        if all(b in ds.colorinterp for b in rgb_types):
            bands = [ds.colorinterp.index(b) + 1 for b in rgb_types]
        elif ds.count in (1, 2) and ds.colorinterp[0] != ColorInterp.palette:
            bands = [1]
        elif ds.count >= 3:
            bands = [1, 2, 3]
        else:
            raise InputError("正射底图须为 8 位 RGB 或灰度，请勿使用调色板或地形图。")
        if any(ds.dtypes[b - 1] != "uint8" for b in bands):
            raise InputError("正射底图须为 8 位 RGB 或灰度 GeoTIFF。")
        image = ds.read(bands, out_shape=(len(bands), h, w), resampling=Resampling.bilinear)
        valid = ds.dataset_mask(out_shape=(h, w), resampling=Resampling.nearest) != 0
        if not valid.any():
            raise InputError("正射底图没有有效覆盖。")
        rgb = np.ascontiguousarray(image.transpose(1, 2, 0))
        if len(bands) == 1:
            rgb = cv2.cvtColor(rgb, cv2.COLOR_GRAY2RGB)
        rgb[~valid] = (19, 35, 37)
        ref = Reference(rgb, valid, ds.transform @ Affine.scale(ds.width / w, ds.height / h), crs, label)
        if not 0 < ref.gsd_m <= 3.0:
            raise InputError("处理后的底图像素间距大于 3 米或无效；请裁剪较小的区域，或换更细的正射底图。")
        return ref


@dataclass
class Terrain:
    values: np.ndarray
    transform: Affine
    crs: CRS
    datum: str
    label: str

    def sample(self, crs: CRS, east, north) -> np.ndarray:
        east, north = np.broadcast_arrays(east, north)
        # Lists keep PROJ on the same vector path even for a single sample.
        x, y = Transformer.from_crs(crs, self.crs, always_xy=True).transform(
            east.ravel().tolist(), north.ravel().tolist()
        )
        col, row = ~self.transform @ (np.asarray(x), np.asarray(y))
        h, w = self.values.shape
        good = np.isfinite(col) & np.isfinite(row) & (col >= 0) & (col < w) & (row >= 0) & (row < h)
        out = np.full(np.shape(col), np.nan)
        out[good] = self.values[row[good].astype(np.intp), col[good].astype(np.intp)]
        return out.reshape(east.shape)

    def sample_in_reference(self, ref: Reference, points: np.ndarray) -> np.ndarray:
        return self.sample(ref.crs, *(ref.transform @ (points[:, 0] + .5, points[:, 1] + .5)))


def load_terrain(data: bytes, datum: str, label: str) -> Terrain:
    if datum not in DEM_DATUMS:
        raise InputError("需要按 DEM 的资料选择高程基准，并确认栅格值单位为米；不确定时请不导入 DEM。")
    with local_geotiff(data, "高程 DEM", 16_000_000) as (ds, crs):
        if ds.count != 1 or np.dtype(ds.dtypes[0]).kind not in "iuf":
            raise InputError("高程 DEM 须为单波段数值 GeoTIFF，而非阴影图或彩色图。")
        if ds.units[0] and ds.units[0].strip().lower() not in ("m", "metre", "meter", "metres", "meters"):
            raise InputError("高程 DEM 必须以米为单位；请先转换单位。")
        values = ds.read(1, masked=True, out_dtype="float32").filled(np.nan)
        values = values * ds.scales[0] + ds.offsets[0]
        return Terrain(values, ds.transform, crs, datum, label)
