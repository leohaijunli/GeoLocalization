"""Local-only desktop launcher and HTTP adapter for the TrailFix core."""

import argparse
from base64 import b64encode
from collections import OrderedDict
from io import BytesIO
import json
from pathlib import Path
from secrets import token_urlsafe
import webbrowser

import cv2
from flask import Flask, Response, abort, jsonify, request, send_from_directory
import numpy as np
from PIL import Image
from pyproj.exceptions import ProjError
from werkzeug.serving import make_server

from trailfix.geo import InputError, MAX_FRAME_BYTES, MAX_RASTER_BYTES, load_frame, load_reference, load_terrain
from trailfix.guide import CLIPS, load_guide, visual_csv
from trailfix.matching import project
from trailfix.replay import MAX_CLIP_BYTES, check_replay, read_mp4
from trailfix.workflow import coordinate, evaluate, quality


ROOT = Path(__file__).resolve().parent
ASSETS = {"app.js": "text/javascript", "style.css": "text/css", "mark.svg": "image/svg+xml",
          "guide.js": "text/javascript", "guide.css": "text/css"}
GUIDE_ROOT = ROOT / "examples" / "bc"
cv2.setNumThreads(2)


def preview(rgb) -> dict:
    image = Image.fromarray(rgb)
    w, h = image.size
    image.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
    out = BytesIO()
    image.save(out, "JPEG", quality=87, optimize=True)
    return {"width": w, "height": h, "src": "data:image/jpeg;base64," + b64encode(out.getvalue()).decode()}


def background(ref, terrain):
    return {"ortho": preview(ref.rgb), "reference_name": ref.label,
            "terrain_name": terrain.label if terrain else None, "raster_spacing_m": round(ref.gsd_m, 2)}


def outline(run):
    a = run.match.alignment if run else None
    if a is None:
        return None
    step = max(1, (a.count + 74) // 75)
    return {
        "frame_hull": a.frame_hull.round(2).tolist(),
        "map_footprint": a.footprint.round(2).tolist(),
        "frame_points": a.frame_points[::step].round(2).tolist(),
        "map_points": a.map_points[::step].round(2).tolist(),
    }


def create_app() -> Flask:
    app = Flask(__name__, static_folder=None)
    app.config.update(MAX_CONTENT_LENGTH=MAX_CLIP_BYTES + 2 * MAX_RASTER_BYTES + 65536,
                      MAX_FORM_PARTS=8, TRUSTED_HOSTS=["127.0.0.1", "localhost"])
    app.json.ensure_ascii = False
    runs = OrderedDict()
    replay_points = {}  # Only the most recent clip; all of its confirmed samples share the same map.

    @app.before_request
    def local_post_only():
        if request.method == "POST" and request.headers.get("Origin") not in (None, request.host_url.rstrip("/")):
            return jsonify(error="只接受本地应用页面的请求。"), 403

    @app.after_request
    def local_headers(response):
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Content-Security-Policy"] = "default-src 'self'; img-src 'self' data:; frame-ancestors 'none'; form-action 'self'; base-uri 'none'"
        return response

    @app.errorhandler(InputError)
    def invalid_input(exc):
        return jsonify(error=str(exc)), 422

    @app.errorhandler(ProjError)
    def invalid_crs(exc):
        return jsonify(error="无法在本地转换坐标；请检查底图和 DEM 的坐标系。"), 422

    @app.errorhandler(413)
    def too_large(exc):
        return jsonify(error="导入的文件太大；请裁剪录像、底图或 DEM 后重试。"), 413

    @app.get("/")
    def index():
        return send_from_directory(ROOT / "web", "index.html", mimetype="text/html")

    @app.get("/guide")
    def guide():
        return send_from_directory(ROOT / "web", "guide.html", mimetype="text/html")

    def guide_data(scene):
        if scene not in CLIPS:
            abort(404)
        try:
            return load_guide(GUIDE_ROOT, scene)
        except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
            app.logger.warning("Guide fixture %s unavailable: %s", scene, exc)
            abort(503, description="Guide 示例文件缺失或时间轴校验失败。")

    @app.get("/api/v1/guide/<scene>")
    def guide_replay(scene):
        return jsonify(guide_data(scene))

    @app.get("/api/v1/guide/<scene>/visual.csv")
    def guide_export(scene):
        return Response(visual_csv(guide_data(scene)), mimetype="text/csv",
                        headers={"Content-Disposition": f'attachment; filename="morice-{scene}-visual-positions.csv"'})

    @app.get("/guide-media/<scene>/<name>")
    def guide_media(scene, name):
        clip = CLIPS.get(scene)
        if clip is None:
            abort(404)
        media = {"video.mp4": (clip.video, "video/mp4"), "map.png": ("ground.png", "image/png"),
                 "map-overlay.mp4": (clip.overlay_video, "video/mp4"),
                 "guide-observations.json": ("guide-observations.json", "application/json"),
                 "terrain-source.json": ("terrain-source.json", "application/json")}
        if name not in media:
            abort(404)
        file, mimetype = media[name]
        return send_from_directory(GUIDE_ROOT / clip.folder, file, mimetype=mimetype, conditional=True)

    @app.get("/assets/<name>")
    def static_asset(name):
        if name not in ASSETS:
            abort(404)
        # Windows may register .js as text/plain, which browsers correctly reject with nosniff.
        return send_from_directory(ROOT / "web", name, mimetype=ASSETS[name])

    def run_match(frame, ref, terrain, demo=False, demo_marker=None):
        run = evaluate(frame, ref, terrain, demo)
        run_id = None
        if run.match.status == "candidate":
            run_id = token_urlsafe(18)
            runs[run_id] = run
            if len(runs) > 2:
                runs.popitem(last=False)
        return jsonify(run_id=run_id, demo=demo, demo_marker=demo_marker, status=run.match.status,
                       message=run.match.message, quality=quality(run), overlays=outline(run),
                       frame=preview(frame), **background(ref, terrain))

    @app.post("/api/v1/demo")
    def demo():
        data = ROOT / "demo"
        scenario = json.loads((data / "scenario.json").read_text(encoding="utf-8"))
        ref = load_reference((data / "ortho.tif").read_bytes(), scenario["ortho_credit"])
        terrain = load_terrain((data / "dem.tif").read_bytes(), scenario["vertical_datum"], scenario["dem_credit"])
        return run_match(load_frame((data / "frame.jpg").read_bytes()), ref, terrain, True, scenario["frame_marker_xy"])

    def uploaded(key, limit, required=True):
        part = request.files.get(key)
        if not part or not part.filename:
            if required:
                raise InputError("请选择航拍照片或录像，以及正射 GeoTIFF 底图。")
            return None, None
        data = part.read(limit + 1)
        label = part.filename.replace("\\", "/").rsplit("/", 1)[-1][:160]
        return data, label

    def uploaded_map():
        ortho, label = uploaded("ortho", MAX_RASTER_BYTES)
        dem, dem_label = uploaded("dem", MAX_RASTER_BYTES, required=False)
        ref = load_reference(ortho, label)
        terrain = load_terrain(dem, request.form.get("vertical_datum", ""), dem_label) if dem is not None else None
        return ref, terrain

    @app.post("/api/v1/match")
    def match():
        frame, _ = uploaded("frame", MAX_FRAME_BYTES)
        ref, terrain = uploaded_map()
        return run_match(load_frame(frame), ref, terrain)

    def replay_payload(clip, label, ref, terrain, *, is_demo=False):
        replay = check_replay(read_mp4(clip), ref, terrain, is_demo)
        output, allowed = [], {}
        for sample in replay.samples:
            run, status = sample.run, sample.status
            layers = outline(run)
            run_id, demo_marker = None, None
            time_s = round(sample.time_s, 3)
            neighbors = [{"index": link.neighbor, "inliers": link.inliers} for link in sample.links]
            if status == "candidate":
                # Every accepted frame has at least one neighboring consensus polygon.
                inverse = np.linalg.inv(run.match.alignment.homography)
                regions = [link.map_region for link in sample.links]
                layers["frame_regions"] = [project(inverse, poly).round(2).tolist() for poly in regions]
                layers["map_regions"] = [poly.round(2).tolist() for poly in regions]
                run_id = token_urlsafe(18)
                allowed[run_id] = (run, regions, {"input_mode": "sync_sampled_video", "sample_time_s": time_s,
                                                   "source_frame_index": sample.frame_index})
                if is_demo:
                    # Use a consensus landmark as a labeled practice point, not as a person's location.
                    a = run.match.alignment
                    points = a.frame_points.round(2)
                    for pixel, (x, y) in zip(points, project(a.homography, points)):
                        if (0 <= x <= ref.rgb.shape[1] - 1 and 0 <= y <= ref.rgb.shape[0] - 1
                                and ref.valid[round(y), round(x)]
                                and any(cv2.pointPolygonTest(poly, (float(x), float(y)), True) > 2 for poly in regions)):
                            demo_marker = pixel.tolist()
                            break
                message = "相邻抽样帧在底图上互相印证。只在绿色共同支撑区内选点，仍须人工核对。"
            elif status == "uncorroborated":
                message = "单帧找到了候选，但没有相邻抽样帧的支持；此处不输出坐标。"
            elif run is None:
                message = "无法解码该抽样帧；这里留空，不用前后帧代替。"
            else:
                message = run.match.message
            output.append({
                "run_id": run_id, "demo_marker": demo_marker, "status": status, "message": message,
                "time_s": time_s, "frame_index": sample.frame_index, "neighbors": neighbors,
                "quality": quality(run) if run is not None else None,
                "overlays": layers, "frame": preview(sample.rgb) if sample.rgb is not None else None,
            })
        replay_points.clear()
        replay_points.update(allowed)
        return jsonify(demo=is_demo, clip_name=label, duration_s=round(replay.duration_s, 3),
                       samples=output, confirmed_samples=len(allowed), **background(ref, terrain))

    @app.post("/api/v1/sync")
    def sync():
        clip, label = uploaded("clip", MAX_CLIP_BYTES)
        ref, terrain = uploaded_map()
        return replay_payload(clip, label, ref, terrain)

    @app.post("/api/v1/sync-demo")
    def sync_demo():
        ref = load_reference((ROOT / "examples" / "bc" / "botanical-reference-2025.tif").read_bytes(),
                             "Botanical Beach 2025 · Hakai Institute (CC BY 4.0)")
        return replay_payload((ROOT / "demo" / "sync-simulated-playback.mp4").read_bytes(),
                              "Botanical Beach · 模拟回放（非实飞）", ref, None, is_demo=True)

    @app.post("/api/v1/point")
    def point():
        body = request.get_json(silent=True)
        if not isinstance(body, dict) or not isinstance(body.get("run_id"), str):
            raise InputError("缺少匹配会话；请重新匹配。")
        key = body["run_id"]
        args = body.get("xy"), body.get("point_type"), body.get("visually_checked")
        if key in replay_points:
            run, regions, source = replay_points[key]
            return jsonify({**coordinate(run, *args, map_support=regions), **source})
        if key in runs:
            return jsonify(coordinate(runs[key], *args))
        return jsonify(error="匹配会话已失效，请重新匹配。"), 409

    return app


def main():
    parser = argparse.ArgumentParser(description="Start the offline TrailFix desktop prototype")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--browser", action="store_true", help="Open the system browser after binding")
    args = parser.parse_args()
    with make_server("127.0.0.1", args.port, create_app()) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"TrailFix Desktop: {url}  (Ctrl+C to close)", flush=True)
        if args.browser:
            webbrowser.open(url)
        server.serve_forever()


if __name__ == "__main__":
    main()
