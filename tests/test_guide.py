import csv
from hashlib import sha256
from io import StringIO
import json
from math import dist
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from lab.guide_history_overlay import observed_ground_paths
from lab.guide_map_overlay import compose_map, map_grid
from run import create_app
from trailfix.guide import CLIPS, load_guide, read_json, visual_csv


ROOT = Path(__file__).resolve().parents[1] / "examples" / "bc"


class GuideTests(unittest.TestCase):
    def setUp(self):
        self.client = create_app().test_client()

    def test_full_timeline_uses_measured_positions_not_reference(self):
        for scene, clip in CLIPS.items():
            with self.subTest(scene=scene):
                response = self.client.get(f"/api/v1/guide/{scene}")
                self.assertEqual(response.status_code, 200)
                run = response.get_json()
                recorded = read_json(ROOT / clip.folder / "guide-observations.json")
                samples = run["samples"]
                self.assertEqual([s["frame_index"] for s in samples], list(range(0, 720, 24)))
                self.assertEqual([s["time_s"] for s in samples], list(range(30)))
                self.assertEqual(run["summary"]["accepted"], recorded["successful_visual_observations"])
                self.assertEqual(run["summary"]["rms_3d_m"], recorded["rms_camera_error_m_on_accepted_synthetic_frames"])
                self.assertEqual(run["summary"]["p95_3d_m"], recorded["p95_camera_error_m_on_accepted_synthetic_frames"])
                for sample, obs in zip(samples, recorded["observations"], strict=True):
                    self.assertEqual(sample["visual_local_m"], obs["camera_center_local_m"])
                    self.assertNotEqual(sample["visual_local_m"], sample["reference_local_m"])
                digest = sha256((ROOT / clip.folder / clip.video).read_bytes()).hexdigest()
                self.assertEqual(run["alignment"]["video_sha256"], digest)
                self.assertEqual(recorded["source_video_sha256"], digest)
                self.assertEqual(run["video_filename"], clip.video)
                self.assertEqual(run["camera_mount"], "rigid_downward")
                rig = read_json(ROOT / clip.folder / "rig-check.json")
                self.assertEqual(rig["checked_blender_frames"], 720)
                self.assertLess(rig["max_mount_matrix_change"], 1e-5)
                self.assertNotIn("fused", run)

    def test_figure_eight_crossing_is_same_reference_not_same_observation(self):
        run = load_guide(ROOT, "figure-eight")
        self.assertEqual(run["crossing_times_s"], [8, 23])
        a, b = (run["samples"][i] for i in run["crossing_times_s"])
        self.assertLess(dist(a["reference_local_m"], b["reference_local_m"]), 1e-6)
        heading_delta = (a["reference_heading_grid_deg"] - b["reference_heading_grid_deg"] + 180) % 360 - 180
        self.assertAlmostEqual(abs(heading_delta), 77.32, places=2)
        self.assertLess(dist(a["visual_local_m"], b["visual_local_m"]), .25)

    def test_match_pairs_are_bound_to_all_replayed_observations(self):
        for scene, clip in CLIPS.items():
            with self.subTest(scene=scene):
                folder = ROOT / clip.folder
                evidence = read_json(folder / "guide-match-pairs.json")
                run = load_guide(ROOT, scene)
                self.assertEqual(evidence["observations_sha256"], sha256((folder / "guide-observations.json").read_bytes()).hexdigest())
                self.assertEqual(evidence["source_video_sha256"], run["alignment"]["video_sha256"])
                self.assertEqual(evidence["reference_image_sha256"], sha256((folder / "ground.png").read_bytes()).hexdigest())
                for sample, record in zip(run["samples"], evidence["samples"], strict=True):
                    self.assertEqual((sample["time_s"], sample["frame_index"]), (record["time_s"], record["frame_index"]))
                    self.assertEqual(sample["match_pairs"], record["pairs"])
                    self.assertEqual(len(sample["match_pairs"]), 8)
                    self.assertLess(len(sample["match_pairs"]), sample["quality"]["inliers"])
                    self.assertEqual(len({tuple(p["frame_xy_px"]) for p in sample["match_pairs"]}), 8)

    def test_wrong_clip_match_pairs_are_hidden_without_discarding_poses(self):
        evidence = read_json(ROOT / CLIPS["linear"].folder / "guide-match-pairs.json")
        with patch("trailfix.guide.read_json", side_effect=lambda p: evidence if p.name == "guide-match-pairs.json" else read_json(p)):
            run = load_guide(ROOT, "figure-eight")
        self.assertEqual(run["summary"]["accepted"], 30)
        self.assertTrue(all(sample["match_pairs"] == [] for sample in run["samples"]))

    def test_playback_tracks_cover_the_intervening_video_frames(self):
        for scene, clip in CLIPS.items():
            with self.subTest(scene=scene):
                folder = ROOT / clip.folder
                packed = read_json(folder / "guide-match-tracks.json")
                run = load_guide(ROOT, scene)
                tracks = run["match_tracks"]
                self.assertEqual(packed["match_pairs_sha256"], sha256((folder / "guide-match-pairs.json").read_bytes()).hexdigest())
                self.assertEqual(packed["source_video_sha256"], run["alignment"]["video_sha256"])
                self.assertEqual(len(tracks), 720)
                self.assertEqual(len(run["samples"]), 30)
                self.assertTrue(all(track is None for track in tracks[::24]))
                for i, track in enumerate(tracks):
                    if i % 24:
                        self.assertEqual(track, packed["frames"][i])
                        self.assertGreaterEqual(len(track["points"]), 5)
                self.assertNotEqual(tracks[12]["points"][0][1:], run["samples"][0]["match_pairs"][0]["frame_xy_px"])

    def test_tracks_from_another_recording_are_not_used(self):
        wrong = read_json(ROOT / CLIPS["linear"].folder / "guide-match-tracks.json")
        with patch("trailfix.guide.read_json", side_effect=lambda path: wrong if path.name == "guide-match-tracks.json" else read_json(path)):
            run = load_guide(ROOT, "figure-eight")
        self.assertEqual(run["match_tracks"], [])
        self.assertEqual(len(run["samples"][8]["match_pairs"]), 8)

    def test_projected_history_uses_the_active_clip_and_never_shows_future(self):
        for scene, clip in CLIPS.items():
            with self.subTest(scene=scene):
                data = load_guide(ROOT, scene)
                manifest = read_json(ROOT / clip.folder / "guide-history-overlay.json")
                self.assertEqual(len(data["history_overlay"]), 720)
                self.assertEqual(data["history_overlay"][:24], [[]] * 24)
                self.assertEqual(data["history_overlay"], manifest["frames"])
                self.assertGreater(sum(bool(row) for row in data["history_overlay"]), 650)
        wrong = read_json(ROOT / CLIPS["linear"].folder / "guide-history-overlay.json")
        with patch("trailfix.guide.read_json", side_effect=lambda p: wrong if p.name == "guide-history-overlay.json" else read_json(p)):
            self.assertEqual(load_guide(ROOT, "figure-eight")["history_overlay"], [])

    def test_ground_history_does_not_join_over_missing_observation(self):
        samples = [{"visual_local_m": point} for point in ([0, 0, 20], [1, 0, 21], None, [3, 0, 25], [4, 0, 24])]
        heights = np.full((3, 3), 2, dtype=np.float32)
        self.assertEqual(observed_ground_paths(samples, 0, [10, 10], heights), [])
        split = observed_ground_paths(samples, 4, [10, 10], heights)
        self.assertEqual(len(split), 2)
        np.testing.assert_allclose(split[0][-1], [1, 0, 2])
        np.testing.assert_allclose(split[1][0], [3, 0, 2])
        before_last = observed_ground_paths(samples, 3, [10, 10], heights)
        self.assertEqual(len(before_last), 1)
        np.testing.assert_allclose(before_last[0][-1], [1, 0, 2])

    def test_map_overlay_video_is_bound_to_the_active_clip(self):
        for scene, clip in CLIPS.items():
            with self.subTest(scene=scene):
                overlay = load_guide(ROOT, scene)["map_overlay"]
                self.assertEqual(overlay["file"], clip.overlay_video)
                self.assertEqual((overlay["fps"], overlay["frames"], overlay["frame_size"]), (24, 720, [896, 960]))
                self.assertEqual(overlay["registered_frames"] + len(overlay["gap_frames"]), 720)
                self.assertEqual(overlay["sha256"], sha256((ROOT / clip.folder / clip.overlay_video).read_bytes()).hexdigest())
                with self.client.get(f"/guide-media/{scene}/map-overlay.mp4", headers={"Range": "bytes=0-99"}) as response:
                    self.assertEqual(response.status_code, 206)
                    self.assertEqual(response.mimetype, "video/mp4")
                    self.assertEqual(response.data[4:8], b"ftyp")

    def test_no_pose_does_not_composite_the_previous_image(self):
        base = np.full((40, 40, 3), 45, dtype=np.uint8)
        camera = np.array([[50., 0, 31.5], [0, 50., 31.5], [0, 0, 1.]])
        frame = np.full((64, 64, 3), [25, 200, 80], dtype=np.uint8)
        grid = map_grid((40, 40), [20., 20.], np.zeros((3, 3), dtype=np.float32))
        valid = np.ones((40, 40), dtype=bool)
        pose = np.array([np.pi, 0., 0.]), np.array([0., 0., 20.]), 0.
        fused, coverage = compose_map(base, frame, grid, valid, camera, pose)
        self.assertGreater(coverage, .9)
        self.assertGreater(fused[20, 20, 1], 180)
        gap, coverage = compose_map(base, frame, grid, valid, camera, None)
        self.assertEqual(coverage, 0)
        np.testing.assert_array_equal(gap, base)

    def test_straight_clip_translates_without_rotating(self):
        run = load_guide(ROOT, "linear")
        folder = ROOT / CLIPS["linear"].folder
        rig = read_json(folder / "rig-check.json")
        self.assertEqual(rig["max_screen_rotation_from_start_deg"], 0)
        self.assertLess(rig["max_cross_track_m"], 1e-5)
        self.assertEqual(rig["camera_local_height_span_m"], 0)
        self.assertEqual(len({s["reference_heading_grid_deg"] for s in run["samples"]}), 1)
        decoded = read_json(folder / "decoded-pose-check.json")
        self.assertEqual(decoded["video_sha256"], run["alignment"]["video_sha256"])
        self.assertEqual(decoded["checked_decoded_frames"][-1]["frame_index"], 719)
        self.assertGreater(decoded["horizontal_end_to_end_m"], 40)
        self.assertLess(decoded["max_apparent_screen_rotation_deg"], .5)

    def test_wrong_video_bytes_are_rejected_even_with_correct_metadata(self):
        new_video = ROOT / CLIPS["linear"].folder / CLIPS["linear"].video
        old_video = ROOT / "guide-morice-continuous" / "morice-continuous-30s.mp4"
        read_bytes = Path.read_bytes
        with patch.object(Path, "read_bytes", lambda p: read_bytes(old_video) if p == new_video else read_bytes(p)):
            self.assertEqual(self.client.get("/api/v1/guide/linear").status_code, 503)

    def test_rejected_sample_has_no_position_in_api_or_csv(self):
        # Simulate a rejected row with stale coordinates attached; neither those nor truth may leak into the output.
        rows = read_json(ROOT / CLIPS["figure-eight"].folder / "guide-observations.json")
        rows["observations"][9].update(status="no_observation", reason="quality_gate")
        with patch("trailfix.guide.read_json", side_effect=lambda p: rows if p.name == "guide-observations.json" else read_json(p)):
            run = self.client.get("/api/v1/guide/figure-eight").get_json()
        sample = run["samples"][9]
        self.assertEqual(run["summary"]["accepted"], 29)
        self.assertEqual(sample["frame_index"], 216)
        self.assertIsNone(sample["visual_local_m"])
        self.assertIsNone(sample["synthetic_3d_error_m"])
        self.assertEqual(sample["match_pairs"], [])
        self.assertEqual(run["match_tracks"][216:240], [None] * 24)
        self.assertEqual(run["history_overlay"], [])
        self.assertIsNotNone(sample["reference_local_m"])
        exported = list(csv.DictReader(StringIO(visual_csv(run))))
        self.assertEqual([exported[9][field] for field in ("visual_e_m", "visual_n_m", "visual_local_z_m", "synthetic_3d_error_m")], [""] * 4)
        self.assertEqual(exported[9]["status"], "no_observation")

    def test_mispaired_clip_report_is_rejected(self):
        report = read_json(ROOT / CLIPS["linear"].folder / "guide-observations.json")
        with patch("trailfix.guide.read_json", side_effect=lambda p: report if p.name == "guide-observations.json" else read_json(p)):
            with self.assertRaisesRegex(ValueError, "do not match the source video"):
                load_guide(ROOT, "figure-eight")

    def test_mp4_supports_seeking_and_only_known_assets_are_served(self):
        with self.client.get("/guide") as response:
            self.assertIn(b"/assets/guide.js", response.data)
        with self.client.get("/guide-media/figure-eight/video.mp4", headers={"Range": "bytes=0-99"}) as response:
            self.assertEqual(response.status_code, 206)
            self.assertEqual(response.mimetype, "video/mp4")
            self.assertTrue(response.headers["Content-Range"].startswith("bytes 0-99/"))
            self.assertEqual(len(response.data), 100)
            self.assertEqual(response.data[4:8], b"ftyp")
        with self.client.get("/guide-media/linear/video.mp4") as response:
            expected = load_guide(ROOT, "linear")["alignment"]["video_sha256"]
            self.assertEqual(sha256(response.data).hexdigest(), expected)
        for url in ("/api/v1/guide/unknown", "/guide-media/figure-eight/truth.json", "/guide-media/unknown/video.mp4"):
            self.assertEqual(self.client.get(url).status_code, 404)
        self.assertEqual(self.client.post("/api/v1/guide/figure-eight", data=json.dumps({})).status_code, 405)

    def test_csv_covers_whole_flight(self):
        response = self.client.get("/api/v1/guide/figure-eight/visual.csv")
        self.assertEqual(response.mimetype, "text/csv")
        self.assertIn("attachment", response.headers["Content-Disposition"])
        samples = list(csv.DictReader(StringIO(response.get_data(as_text=True))))
        self.assertEqual([int(s["time_s"]) for s in samples], list(range(30)))
        self.assertEqual([s["status"] for s in samples], ["visual_observation"] * 30)
        self.assertEqual((samples[8]["frame_index"], samples[23]["frame_index"]), ("192", "552"))
