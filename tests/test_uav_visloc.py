from contextlib import redirect_stdout
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
import unittest
from unittest.mock import Mock, patch
import zipfile

import cv2
import numpy as np

from lab import uav_visloc_check as check, uav_visloc_score as score
from lab import uav_visloc_lightglue as lightglue


class VisLocTests(unittest.TestCase):
    def test_csv_tile_centers_use_pixel_edges(self):
        labels = "patchname,latitude,longitude\n"
        offsets = {(y, x): None for y in (0, 80) for x in (0, 100)}
        for y, x in offsets:
            labels += f"{y}_{x}.jpg,{40 - (y + 40) * .000003},{115 + (x + 50) * .000002}\n"
        grid = check.map_grid(labels, offsets, (80, 100), "10")
        np.testing.assert_allclose(grid.degrees_per_px, [.000002, -.000003], rtol=1e-7)
        np.testing.assert_allclose(grid.center_wgs84(149.5, 119.5), [115.0003, 39.99964], rtol=0, atol=1e-12)
        with self.assertRaisesRegex(ValueError, "disagree"):
            check.map_grid(labels, {(0, 0): None}, (80, 100), "10")

    def test_windows_cover_the_whole_release_extent(self):
        for shape, count in [((4935, 6580), 30), ((405, 3375), 3)]:
            coverage = np.zeros(shape, bool)
            boxes = check.windows(shape)
            self.assertEqual(len(boxes), count)
            for x0, y0, x1, y1 in boxes:
                coverage[y0:y1, x0:x1] = True
            self.assertTrue(coverage.all())

    def test_tile_stitch_preserves_unreleased_pixels_and_checks_overlap(self):
        chips = [np.full((6, 6, 3), value, np.uint8) for value in (85, 110)]
        with zipfile.ZipFile(BytesIO(), "w") as z:
            for name, image in zip(("left", "right"), chips):
                ok, encoded = cv2.imencode(".tif", image)
                self.assertTrue(ok)
                z.writestr(name + ".jpg", encoded.tobytes())
            mosaic, valid = check.assemble_tiles(z, {(0, 0): "left.jpg", (0, 8): "right.jpg"}, (6, 6))
            self.assertEqual(mosaic.shape, (6, 14))
            self.assertTrue(valid[:, :6].all() and valid[:, 8:].all())
            self.assertFalse(valid[:, 6:8].any())
            with self.assertRaisesRegex(ValueError, "overlap"):
                check.assemble_tiles(z, {(0, 0): "left.jpg", (0, 3): "right.jpg"}, (6, 6))

    def test_center_estimate_and_distinct_duplicate_rejection(self):
        cv2.setNumThreads(1)
        rng = np.random.default_rng(15)
        texture = cv2.GaussianBlur(rng.integers(0, 256, size=(360, 440), dtype=np.uint8), (5, 5), 1.3)
        map_image = np.hstack([texture, texture])
        valid = np.ones(map_image.shape, bool)
        mask = valid.astype(np.uint8)
        regions = [(0, 0, 440, 360), (20, 20, 420, 340), (440, 0, 880, 360)]
        refs = [check.index_window(map_image, mask, bounds) for bounds in regions]
        _, encoded = cv2.imencode(".jpg", texture[60:300, 80:360])
        query = check.query_features(("10_0001.JPG", encoded.tobytes()))
        left, overlapping, right = [check.search_window(ref, [query], valid)[0] for ref in refs]
        grid = check.Grid((115., 40.), (.000002, -.000003), 0.)
        estimate = check.estimate_row(query, left, valid, grid)
        self.assertEqual(estimate["status"], "candidate")
        np.testing.assert_allclose(estimate["map_center_xy"], [219.5, 179.5], rtol=0, atol=.5)
        self.assertTrue(overlapping)
        self.assertEqual(check.estimate_row(query, left + overlapping, valid, grid)["status"], "candidate")
        self.assertEqual(check.estimate_row(query, left + right, valid, grid)["status"], "ambiguous")
        valid[178:182, 218:222] = False
        self.assertEqual(check.estimate_row(query, left, valid, grid)["status"], "unsupported_center")

    def test_scoring_includes_missing_frames_in_threshold_denominator(self):
        raw = b"filename,lat,lon\n10_0001,0,0\n10_0002.JPG,0,0\n"
        rows = [{"frame": "10_0001.JPG", "status": "candidate", "estimate_lonlat": [.00005, 0]},
                {"frame": "10_0002.JPG", "status": "no_match", "estimate_lonlat": None}]
        labels = score.reference_coordinates(raw, "10", {r["frame"] for r in rows})
        reference = {"mosaic_wh": [100, 100], "edge_lonlat": [.00001, .001],
                     "degrees_per_px_xy": [.00002, -.00002]}
        result = score.score_rows(rows, labels, reference)
        self.assertFalse(result[0]["label_in_map_extent"])
        self.assertAlmostEqual(result[0]["horizontal_error_m"], 5.56597454, places=6)
        self.assertIsNone(result[1]["horizontal_error_m"])
        summary = score.summarize(result)
        self.assertEqual(summary["within_m_inclusive"]["5"]["count"], 0)
        self.assertEqual(summary["within_m_inclusive"]["10"]["fraction_of_all_frames"], .5)
        self.assertEqual(summary["no_output_fraction"], .5)

    def test_scoring_verifies_freeze_and_rejects_missing_frames(self):
        raw = json.dumps({"schema": check.SCHEMA, "dataset": check.DATASET,
                          "flights": {key: {"rows": []} for key in check.FLIGHTS}}).encode()
        with patch.object(Path, "read_bytes", return_value=raw), patch.object(score, "verified_archive") as verify:
            args = Path("data"), Path("estimates.json")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                score.run(*args, "0" * 64, Path("unused-scores.json"))
            with self.assertRaisesRegex(ValueError, "Missing"):
                score.run(*args, sha256(raw).hexdigest(), Path("unused-scores.json"))
            verify.assert_not_called()

    def test_lightglue_unpads_and_projects_matches_into_the_mosaic(self):
        photo = lightglue.Photo("18_0001.JPG", (384, 384))
        source = lightglue.prepare(np.zeros((384, 384, 3), np.uint8), lightglue.QUERY_EDGE)
        tile = lightglue.prepare(np.zeros((320, 320, 3), np.uint8), lightglue.CANVAS)
        x, y = np.meshgrid(np.arange(32, 170, 27), np.arange(33, 171, 27))
        xy = np.column_stack((x.ravel(), y.ravel())).astype(np.float32)
        xy = np.vstack((xy, [210, 90], [10, 10])).astype(np.float32)
        keypoints = np.stack((xy, xy + np.float32([50, 60])))
        idx = np.arange(len(xy), dtype=np.int64)
        pairs = np.column_stack((np.zeros_like(idx), idx, idx))
        confidence = np.ones(idx.shape, np.float32)
        valid = np.ones((320, 760), bool)
        valid[70, 460] = False  # Point in the map mask, independent of query padding.
        left, right = lightglue.restore_pairs(keypoints, pairs, confidence, source, tile, 400, valid)
        self.assertEqual(len(left), len(x.ravel()))
        np.testing.assert_allclose(right[0], [482, 93])
        np.testing.assert_allclose(left[0], [64.5, 66.5])
        model = Mock()
        model.run.return_value = keypoints, pairs, confidence
        grid = check.Grid((115., 40.), (.000002, -.000003), 0.)
        result = lightglue.search_frame((photo, source), [(400, tile)], valid, grid, model)
        self.assertEqual(result["status"], "candidate")
        self.assertEqual(result["best_fit"]["inliers"], len(left))
        np.testing.assert_allclose(result["map_center_xy"], [545.5, 155.5], rtol=0, atol=1e-3)
        model.run.return_value = keypoints, pairs[:0], confidence[:0]
        empty = lightglue.search_frame((photo, source), [(400, tile)], valid, grid, model)
        self.assertEqual(empty["status"], "no_match")
        self.assertIsNone(empty["estimate_lonlat"])

    def test_lightglue_score_rejects_unfrozen_bytes_before_accessing_zip(self):
        args = Path("data"), Path("lightglue-estimates.json"), "0" * 64, Path("unused-scores.json")
        with patch.object(Path, "read_bytes", return_value=b"{}"), patch.object(check, "verified_archive") as verify:
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                lightglue.score(*args)
            verify.assert_not_called()

    def test_lightglue_score_keeps_both_missed_and_large_error_frames(self):
        labels = "filename,lat,lon\n"
        rows = []
        archive = {"file": "18.zip", "bytes": 0, "sha256": "fixture"}
        buffer = BytesIO()
        with zipfile.ZipFile(buffer, "w") as z:
            for i in range(1, 31):
                name = f"18_{i:04d}.JPG"
                z.writestr(f"18/UAV-image/{name}", b"")
                labels += f"{name},0,0\n"
                coord = {1: [0., 0.], 2: [.001, 0.]}.get(i)
                rows.append({"frame": name, "status": "candidate" if coord else "no_match", "estimate_lonlat": coord})
            z.writestr("18/18-UAV-coordinates.csv", labels)
        frozen = json.dumps({
            "schema": lightglue.SCHEMA, "dataset": check.DATASET, "flight": "18", "archive": archive,
            "reference": {"mosaic_wh": [100, 100], "edge_lonlat": [-.01, .01],
                          "degrees_per_px_xy": [.0002, -.0002]},
            "rows": rows,
        }).encode()
        with (patch.object(Path, "read_bytes", return_value=frozen),
              patch.object(check, "verified_archive", return_value=(buffer, archive)),
              patch.object(check, "write_json") as write, redirect_stdout(StringIO())):
            lightglue.score(Path("data"), Path("lightglue-estimates.json"), sha256(frozen).hexdigest(),
                            Path("unused-scores.json"))
        report = write.call_args.args[1]
        summary = report["summary"]
        self.assertEqual(len(report["rows"]), 30)
        self.assertEqual(summary["outputs_over_50m"], 1)
        self.assertEqual(summary["status_counts"]["no_match"], 28)
        self.assertEqual(summary["within_m_inclusive"]["50"]["fraction_of_all_frames"], 1 / 30)
        self.assertAlmostEqual(summary["horizontal_error_m_on_outputs"]["max"], 111.319491, places=5)


if __name__ == "__main__":
    unittest.main()
