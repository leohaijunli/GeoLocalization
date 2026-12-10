"""Check the bundled Blender clip through the unchanged Sync Lite and Ace API."""

from contextlib import closing
from io import BytesIO
import json
from pathlib import Path

from pyproj import Geod
from werkzeug.test import EnvironBuilder

from run import create_app
from trailfix.geo import load_reference


BC = Path(__file__).resolve().parents[1] / "examples" / "bc"


def main():
    folder = BC / "blender-validation"
    base = (BC / "botanical-reference-2025.tif").read_bytes()
    ref = load_reference(base, "Hakai Botanical Beach 2025")
    truth = json.loads((folder / "truth.json").read_text(encoding="utf8"))
    geodesic = Geod(ellps="WGS84")
    with create_app().test_client() as client:
        data = {"clip": (BytesIO((folder / "camera-fixture.mp4").read_bytes()), "synthetic-blender-fixture.mp4"),
                "ortho": (BytesIO(base), "botanical-2025.tif")}
        with closing(EnvironBuilder(path="/api/v1/sync", method="POST", data=data)) as form:
            env = form.get_environ()
            with env["wsgi.input"]:
                reply = client.open(env, buffered=True)
        if reply.status_code != 200:
            raise RuntimeError(reply.get_json())
        payload = reply.get_json()
        samples = payload["samples"]
        if len(samples) != len(truth) or any(s["run_id"] or s["status"] != "no_match"
                                               for s in samples if truth[s["frame_index"]]["blocked"]):
            raise AssertionError("The deliberately blocked frame must not receive a point token")
        errors = []
        for sample in samples:
            if not sample["run_id"]:
                continue
            for point in truth[sample["frame_index"]]["known_points"]:
                result = client.post("/api/v1/point", json={"run_id": sample["run_id"], "xy": point["frame_xy"],
                                                           "point_type": "self", "visually_checked": True})
                if result.status_code != 200:
                    continue
                loc = result.get_json()
                if loc["input_mode"] != "sync_sampled_video":
                    raise AssertionError("Point provenance is missing")
                lon, lat = ref.wgs84(*point["map_xy"])
                error = geodesic.inv(lon, lat, loc["longitude"], loc["latitude"])[2]
                errors.append(error)
                break
        if not errors or max(errors) > 2:
            raise AssertionError("No supported synthetic point or error above 2 m")
    print(json.dumps({"synthetic_fixture": True, "confirmed_samples": payload["confirmed_samples"],
                      "frames": len(samples), "supported_known_point_frames": len(errors),
                      "max_simulated_error_m": round(max(errors), 3), "blocked_frame_rejected": True}, indent=2))


if __name__ == "__main__":
    main()
