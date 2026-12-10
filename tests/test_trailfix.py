from contextlib import closing
from io import BytesIO
import json
from pathlib import Path
import unittest

import numpy as np
from PIL import Image
from pyproj import CRS, Geod
import rasterio
from rasterio.io import MemoryFile
from rasterio.transform import Affine
from werkzeug.test import EnvironBuilder

from run import create_app
from trailfix.geo import Reference, Terrain, load_frame


DATA = Path(__file__).resolve().parents[1] / "demo"


class GeoTests(unittest.TestCase):
    def test_pixel_center_with_geographic_axes(self):
        image = np.zeros((10, 10, 3), dtype=np.uint8)
        transform = Affine(.01, 0, -105, 0, -.01, 40)
        ref = Reference(image, np.ones((10, 10), dtype=bool), transform, CRS.from_epsg(4326), "test")
        lon, lat = ref.wgs84(0, 0)
        self.assertAlmostEqual(lon, -104.995)
        self.assertAlmostEqual(lat, 39.995)

    def test_dem_nodata_and_outside_are_not_zero_elevation(self):
        terrain = Terrain(np.array([[500, 0], [np.nan, 400]]), Affine(.01, 0, -105, 0, -.01, 40),
                          CRS.from_epsg(4326), "NAVD88", "test")
        data = terrain.sample(CRS.from_epsg(4326), [-104.995, -104.985, -104.995, -106.0],
                              [39.995, 39.995, 39.985, 39.995])
        np.testing.assert_array_equal(data, [500, 0, np.nan, np.nan])
        # A DEM can use a different horizontal CRS than the orthoimage.
        self.assertAlmostEqual(terrain.sample(CRS.from_epsg(3857), [-11687989.94], [4865216.57])[0], 500)

    def test_photo_orientation_is_applied(self):
        image = Image.new("RGB", (310, 220), (100, 150, 100))
        orientation = Image.Exif()
        orientation[274] = 6  # Rotate the JPEG presentation by 90 degrees.
        out = BytesIO()
        image.save(out, "JPEG", exif=orientation)
        self.assertEqual(load_frame(out.getvalue()).shape, (310, 220, 3))


class DesktopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_app()
        cls.app.testing = True
        cls.client = cls.app.test_client()
        cls.known = json.loads((DATA / "scenario.json").read_text(encoding="utf-8"))
        cls.frame = (DATA / "frame.jpg").read_bytes()
        cls.ortho = (DATA / "ortho.tif").read_bytes()

    def demo_run(self):
        res = self.client.post("/api/v1/demo")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(data["status"], "candidate", data["message"])
        self.assertNotIn("latitude", data)
        return data["run_id"], data["demo_marker"]

    def upload(self, frame=None, ortho=None, dem=None, datum="NAVD88"):
        data = {
            "frame": (BytesIO(self.frame if frame is None else frame), "frame.jpg"),
            "ortho": (BytesIO(self.ortho if ortho is None else ortho), "ortho.tif"),
        }
        if dem is not None:
            data.update(dem=(BytesIO(dem), "dem.tif"), vertical_datum=datum)
        with closing(EnvironBuilder(path="/api/v1/match", method="POST", data=data)) as form:
            environ = form.get_environ()
            with environ["wsgi.input"]:
                return self.client.open(environ, buffered=True)

    def point(self, run_id, xy, checked=True, kind="self"):
        return self.client.post("/api/v1/point", json={"run_id": run_id, "xy": xy,
                                                      "visually_checked": checked, "point_type": kind})

    def test_public_demo_matches_known_projected_marker(self):
        run, marker = self.demo_run()
        res = self.point(run, marker)
        self.assertEqual(res.status_code, 200)
        got = res.get_json()
        offset = Geod(ellps="WGS84").inv(got["longitude"], got["latitude"], self.known["expected_longitude"],
                                        self.known["expected_latitude"])[2]
        self.assertLess(offset, 1.0, "This allowance is for warped-image regression only, not field accuracy.")
        self.assertTrue(got["demo"])
        self.assertFalse(got["verified_in_field"])
        self.assertIsNone(got["horizontal_accuracy_m"])
        self.assertEqual(got["vertical_datum"], "NAVD88")
        self.assertAlmostEqual(got["ground_elevation_m"], self.known["expected_ground_elevation_m"], delta=.5)

    def test_point_needs_confirmation_and_visible_ground_kind(self):
        run, marker = self.demo_run()
        for checked, kind in ((False, "self"), (True, ""), (True, "image_center"), ("true", "self")):
            with self.subTest(checked=checked, kind=kind):
                res = self.point(run, marker, checked, kind)
                self.assertEqual(res.status_code, 422)
                self.assertNotIn("latitude", res.get_json())

    def test_point_outside_feature_support_is_rejected(self):
        run, _ = self.demo_run()
        for xy in ([0, 0], [-1, 20], [True, 6], [float("nan"), 30]):
            with self.subTest(xy=xy):
                res = self.point(run, xy)
                self.assertEqual(res.status_code, 422)
                self.assertNotIn("latitude", res.get_json())

    def test_uploaded_data_without_dem_omits_elevation(self):
        match = self.upload().get_json()
        self.assertEqual(match["status"], "candidate")
        out = self.point(match["run_id"], self.known["frame_marker_xy"], kind="takeoff").get_json()
        self.assertFalse(out["demo"])
        self.assertEqual(out["point_type"], "takeoff")
        self.assertIsNone(out["ground_elevation_m"])
        self.assertIsNone(out["vertical_datum"])

    def test_unrelated_photo_produces_no_fix(self):
        rng = np.random.default_rng(810)
        out = BytesIO()
        Image.fromarray(rng.integers(0, 256, (520, 720), dtype=np.uint8)).save(out, "JPEG")
        data = self.upload(frame=out.getvalue()).get_json()
        self.assertIn(data["status"], ("no_match", "ambiguous"))
        self.assertIsNone(data["run_id"])
        self.assertNotIn("latitude", data)

    def test_relief_gate_blocks_coordinates_even_when_alignment_fits(self):
        with rasterio.open(DATA / "dem.tif") as ds:
            profile = ds.profile.copy()
        heights = np.tile(np.arange(profile["width"], dtype="float32") * 1.3,
                          (profile["height"], 1))
        with MemoryFile() as mem:
            with mem.open(**profile) as dst:
                dst.write(heights, 1)
            data = self.upload(dem=mem.read()).get_json()
        self.assertEqual(data["status"], "unsupported_terrain")
        self.assertIsNone(data["run_id"])

    def test_bad_or_missing_geospatial_metadata_is_rejected(self):
        invalid = self.upload(ortho=self.frame)
        self.assertEqual(invalid.status_code, 422)
        missing = self.upload(dem=(DATA / "dem.tif").read_bytes(), datum="")
        self.assertEqual(missing.status_code, 422)

    def test_ui_is_reachable_and_run_id_expires(self):
        page = self.client.get("/")
        self.assertEqual(page.status_code, 200)
        self.assertIn(b"TrailFix", page.data)
        page.close()
        script = self.client.get("/assets/app.js")
        self.assertEqual(script.mimetype, "text/javascript")
        self.assertEqual(script.headers.get("X-Content-Type-Options"), "nosniff")
        script.close()
        self.assertEqual(self.point("expired", [0, 0]).status_code, 409)


if __name__ == "__main__":
    unittest.main()
