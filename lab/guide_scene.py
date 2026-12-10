"""Render a private, simulated camera fixture in an isolated Blender scene."""

import json
import math
from pathlib import Path
import sys

import bpy
from mathutils import Vector


def select(obj, field, value):
    available = {entry.identifier for entry in obj.bl_rna.properties[field].enum_items}
    if value not in available:
        raise RuntimeError(f"Blender does not offer {value} for {field}")
    setattr(obj, field, value)


def rigid_camera_check(scene, camera, *, figure_eight):
    """Inspect every rendered pose, including the relative camera-to-airframe transform."""
    body = camera.parent
    if body is None or camera.animation_data or camera.constraints or camera.data.animation_data:
        raise ValueError("The rigid camera must have a body parent and no independent animation")
    scene.frame_set(scene.frame_start)
    mount = body.matrix_world.inverted() @ camera.matrix_world
    if (camera.matrix_world.to_quaternion() @ Vector((0, 0, -1)) - Vector((0, 0, -1))).length > 1e-6:
        raise ValueError("The fixed camera must look straight down on the level body")
    positions, axes = [], []
    mount_delta = 0.
    for frame in range(scene.frame_start, scene.frame_end + 1):
        scene.frame_set(frame)
        relative = body.matrix_world.inverted() @ camera.matrix_world
        mount_delta = max(mount_delta, max(abs(relative[r][c] - mount[r][c]) for r in range(4) for c in range(4)))
        positions.append(camera.matrix_world.translation.copy())
        right = camera.matrix_world.to_quaternion() @ Vector((1, 0, 0))
        axes.append(math.atan2(right.y, right.x))
    rotations = [abs(math.degrees((theta - axes[0] + math.pi) % math.tau - math.pi)) for theta in axes]
    result = {"checked_blender_frames": len(positions), "rigid_parent": body.name,
              "max_mount_matrix_change": round(mount_delta, 8),
              "max_screen_rotation_from_start_deg": round(max(rotations), 6)}
    if mount_delta > 1e-5:
        raise ValueError("Camera-to-body transform changed")
    if not figure_eight:
        end = positions[-1] - positions[0]
        distance = end.xy.length
        if distance <= 0:
            raise ValueError("The straight rig did not move")
        cross_track = max(abs(end.x * (p.y - positions[0].y) - end.y * (p.x - positions[0].x)) / distance for p in positions)
        height_span = max(p.z for p in positions) - min(p.z for p in positions)
        steps = [(b - a).length for a, b in zip(positions, positions[1:])]
        step_span = max(steps) - min(steps)
        if max(rotations) > 1e-4 or cross_track > 1e-5 or height_span > 1e-5 or step_span > 1e-5:
            raise ValueError(f"The straight control must translate at constant heading, height and speed: "
                             f"rotation={max(rotations):g} deg, cross-track={cross_track:g} m, "
                             f"height span={height_span:g} m, step span={step_span:g} m")
        result.update(horizontal_end_to_end_m=round(distance, 4), max_cross_track_m=round(cross_track, 7),
                      camera_local_height_span_m=round(height_span, 7), frame_step_span_m=round(step_span, 7))
    return result


def continuous_capture(folder, scene, camera, texture, *, figure_eight=False, rigid=False):
    """Animate an uninterrupted simulated camera pass and render every video frame."""
    fps, duration = 24, 30
    count = fps * duration
    stem = "morice-figure-eight-30s" if figure_eight else "morice-continuous-30s"
    scene_name = "morice-figure-eight.blend" if figure_eight else "morice-terrain.blend"
    if rigid:
        base = "morice-rigid-figure-eight" if figure_eight else "morice-rigid-linear"
        stem, scene_name = base + "-30s", base + ".blend"
    destination = folder / (stem + ".mp4")
    if list(folder.glob(stem + "*.mp4")) or (folder / scene_name).exists():
        raise FileExistsError("Use a new fixture directory for continuous rendering")
    scene.frame_start, scene.frame_end, scene.render.fps = 1, count, fps
    scene.render.fps_base = 1
    scene.render.use_persistent_data = True
    # One direct hit on the emissive texture is sufficient for this test scene.
    scene.cycles.samples = 1
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = False
    scene.cycles.max_bounces = 0
    options = bpy.context.preferences.edit
    select(options, "keyframe_new_interpolation_type", "LINEAR" if rigid and not figure_eight else "BEZIER")
    select(options, "keyframe_new_handle_type", "AUTO_CLAMPED")
    frames = range(0, count + 1, fps // 2) if figure_eight else [round(j * (count - 1) / 5) for j in range(6)]
    if rigid:
        body = bpy.data.objects.new("UAV airframe", None)
        scene.collection.objects.link(body)
        select(body, "empty_display_type", "ARROWS")
        body.empty_display_size = 2
        camera.parent = body
        # Body +X is forward; image top (+Y in camera space) points forward and the optical axis points down.
        camera.location = (0, 0, -.12)
        camera.rotation_euler = (0, 0, -math.pi / 2)
        previous_heading = None
        if not figure_eight:
            frames = (0, count - 1)
    for frame_index in frames:
        frame = frame_index + 1
        if figure_eight:
            # Synthetic camera motion only: one loop, with the same crossing at 8 s and 23 s.
            phase = math.pi + math.tau * (frame_index / fps - 8) / duration
            x = 16 * math.sin(phase)
            y = 10 * math.sin(2 * phase)
            z = 31.8 + math.sin(2 * phase)
            yaw = 17 * math.cos(phase) + 6 * math.sin(phase)
            heading = math.atan2(20 * math.cos(2 * phase), 16 * math.cos(phase))
        else:
            t = frame_index / (count - 1)
            x = -17 + 33 * t
            y = -12 + 24 * t + 2 * math.sin(math.pi * t)
            z = 31 + 2.5 * math.sin(math.pi * t)
            yaw = -13 + 25 * t
            heading = math.atan2(24, 33)
            if rigid:
                y, z = -12 + 24 * t, 31.8
        if rigid:
            if previous_heading is not None:
                heading = previous_heading + (heading - previous_heading + math.pi) % math.tau - math.pi
            previous_heading = heading
            body.location = (x, y, z - camera.location.z)
            body.rotation_euler = (0, 0, heading)
            body.keyframe_insert(data_path="location", frame=frame)
            body.keyframe_insert(data_path="rotation_euler", frame=frame)
            continue
        camera.location = (x, y, z)
        tilt = Vector((-.18 * x, 2.8 - .15 * y, -z)).to_track_quat("-Z", "Y").to_euler()
        tilt.rotate_axis("Z", math.radians(yaw))
        camera.rotation_euler = tilt
        camera.keyframe_insert(data_path="location", frame=frame)
        camera.keyframe_insert(data_path="rotation_euler", frame=frame)
    if rigid and not figure_eight:
        # Explicitly set the action's curves: keyframe insertion need not honor the UI preference.
        animation = body.animation_data
        for layer in animation.action.layers:
            for strip in layer.strips:
                for curve in strip.channelbag(animation.action_slot).fcurves:
                    for key in curve.keyframe_points:
                        select(key, "interpolation", "LINEAR")
                    curve.update()

    truth = []
    for second in range(duration):
        frame_index = second * fps
        scene.frame_set(frame_index + 1)
        row = {"frame_index": frame_index, "sample_time_s": second, "blocked": False,
               "camera_center_local_m": list(camera.matrix_world.translation if rigid else camera.location),
               "camera_yaw_deg": math.degrees((camera.matrix_world.to_euler() if rigid else camera.rotation_euler).z)}
        if rigid:
            row["airframe_heading_grid_deg"] = (90 - math.degrees(body.rotation_euler.z)) % 360
        truth.append(row)
    rig_check = rigid_camera_check(scene, camera, figure_eight=figure_eight) if rigid else None
    select(scene.render.image_settings, "file_format", "FFMPEG")
    select(scene.render.ffmpeg, "format", "MPEG4")
    select(scene.render.ffmpeg, "codec", "H264")
    select(scene.render.ffmpeg, "constant_rate_factor", "HIGH")
    select(scene.render.ffmpeg, "audio_codec", "NONE")
    scene.frame_set(1)
    texture.image.pack()
    scene.render.filepath = "//" + stem
    bpy.ops.wm.save_as_mainfile(filepath=str(folder / scene_name))
    scene.render.filepath = str(folder / stem)
    bpy.ops.render.render(animation=True)
    videos = list(folder.glob(stem + "*.mp4"))
    if len(videos) != 1:
        raise RuntimeError("Expected exactly one finished MP4 from Blender")
    if videos[0] != destination:
        videos[0].rename(destination)
    timing = {"video": destination.name, "fps": fps,
        "duration_s": duration, "rendered_frame_count": count, "guide_sample_period_s": 1,
        "camera_path": "figure_eight" if figure_eight else "linear", "crossing_times_s": [8, 23] if figure_eight else [],
        "camera_motion": "Continuous Blender keyframes; no deliberate blank frames"}
    if rigid:
        timing.update(camera_mount="rigid_downward", image_top="airframe_forward", airframe_attitude="level_heading_follows_path")
        (folder / "rig-check.json").write_text(json.dumps(rig_check, indent=2) + "\n", encoding="utf8")
    (folder / "timing.json").write_text(json.dumps(timing, indent=2) + "\n", encoding="utf8")
    (folder / "truth.json").write_text(json.dumps(truth, indent=2) + "\n", encoding="utf8")
    print(f"Continuous video: {destination} / {count} frames, {duration} s at {fps} fps", flush=True)


def main():
    if not bpy.app.background:
        raise RuntimeError("Run only in a fresh Blender --background --factory-startup process.")
    args = sys.argv[sys.argv.index("--") + 1:]
    folder = Path(args[0])
    flags = args[1:]
    if flags and flags not in (["--continuous"], ["--figure-eight"], ["--rigid-linear"], ["--rigid-figure-eight"]):
        raise ValueError("Expected a fixture directory with optional --continuous, --figure-eight, --rigid-linear or --rigid-figure-eight")
    figure_eight = flags in (["--figure-eight"], ["--rigid-figure-eight"])
    rigid = flags in (["--rigid-linear"], ["--rigid-figure-eight"])
    continuous = bool(flags)
    meta = json.loads((folder / "fixture.json").read_text(encoding="utf8"))
    if meta["schema"] != "trailfix-guide-synthetic-v1" or (folder / "truth.json").exists():
        raise ValueError("Expected a new synthetic Guide fixture")
    view_w, view_h = meta["frame_size"]
    ground_w, ground_h = meta["extent_m"]
    elevations = json.loads((folder / "terrain.json").read_text(encoding="utf8"))
    nrows, ncols = len(elevations), len(elevations[0])
    vertices = [((c / (ncols - 1) - .5) * ground_w, (.5 - r / (nrows - 1)) * ground_h, elevations[r][c])
                for r in range(nrows) for c in range(ncols)]
    faces = []
    for r in range(nrows - 1):
        for c in range(ncols - 1):
            a = r * ncols + c
            faces.extend([(a, a + ncols, a + 1), (a + 1, a + ncols, a + ncols + 1)])

    scene = bpy.context.scene
    for obj in list(scene.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    try:
        scene.render.engine = "CYCLES"
    except TypeError as exc:
        raise RuntimeError(f"This isolated fixture requires the Cycles render engine: {exc}") from exc
    scene.cycles.samples = 2
    scene.render.resolution_x, scene.render.resolution_y = view_w, view_h
    scene.render.resolution_percentage = 100
    settings = scene.render.image_settings
    if "PNG" not in {item.identifier for item in settings.bl_rna.properties["file_format"].enum_items}:
        raise RuntimeError("PNG not available in Blender")
    settings.file_format = "PNG"

    measured = (folder / "terrain-source.json").is_file()
    mesh = bpy.data.meshes.new("Relative DTM relief" if measured else "Synthetic local relief")
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    uv = mesh.uv_layers.new()
    for loop in mesh.loops:
        r, c = divmod(loop.vertex_index, ncols)
        uv.data[loop.index].uv = (c / (ncols - 1), 1 - r / (nrows - 1))
    terrain = bpy.data.objects.new("Morice River ortho + DTM" if measured else "Textured synthetic relief", mesh)
    scene.collection.objects.link(terrain)

    mat = bpy.data.materials.new("Orthophoto used as a texture only")
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    nodes.clear()
    texture = nodes.new("ShaderNodeTexImage")
    texture.image = bpy.data.images.load(str(folder / "ground.png"))
    emitter = nodes.new("ShaderNodeEmission")
    surface = nodes.new("ShaderNodeOutputMaterial")
    links.new(texture.outputs["Color"], emitter.inputs["Color"])
    links.new(emitter.outputs[0], surface.inputs[0])
    mesh.materials.append(mat)
    scene.world.use_nodes = True
    background = next(n for n in scene.world.node_tree.nodes if n.type == "BACKGROUND")
    background.inputs["Color"].default_value = (0.014, 0.014, 0.014, 1)

    lens = bpy.data.cameras.new("Calibrated virtual camera")
    lens.lens, lens.sensor_width = meta["lens_mm"], meta["sensor_width_mm"]
    camera = bpy.data.objects.new("Guide lab camera", lens)
    scene.collection.objects.link(camera)
    scene.camera = camera
    if continuous:
        if not measured:
            raise ValueError("The continuous shot is scoped to the fixed Morice lab scene")
        emitter.inputs["Strength"].default_value = 1.05
        continuous_capture(folder, scene, camera, texture, figure_eight=figure_eight, rigid=rigid)
        return
    scene.frame_start, scene.frame_end, scene.render.fps = 1, 12, 1

    labels = []
    for second in range(12):
        scene.frame_set(second + 1)
        x, y, z = (-11 + 2 * second, 3 * math.sin(second * .38), 32 + .9 * math.sin(second * .43))
        camera.location = (x, y, z)
        look = Vector((2.8, -2.1, -z)).to_track_quat("-Z", "Y").to_euler()
        look.rotate_axis("Z", math.radians(-9 + 1.7 * second))
        camera.rotation_euler = look
        emitter.inputs["Strength"].default_value = .96 + .10 * math.sin(second * .55)
        blocked = second in (4, 5)
        terrain.hide_render = blocked
        camera.keyframe_insert(data_path="location")
        camera.keyframe_insert(data_path="rotation_euler")
        terrain.keyframe_insert(data_path="hide_render")
        emitter.inputs["Strength"].keyframe_insert(data_path="default_value")
        name = f"frame-{second:02d}.png"
        scene.render.filepath = str(folder / name)
        bpy.context.view_layer.update()
        bpy.ops.render.render(write_still=True)
        labels.append({"file": name, "sample_time_s": second, "blocked": blocked,
                       "camera_center_local_m": [x, y, z]})

    scene.frame_set(1)
    if measured:
        overview_data = bpy.data.cameras.new("Terrain overview camera")
        overview_data.lens = 38
        overview = bpy.data.objects.new("Terrain overview camera", overview_data)
        scene.collection.objects.link(overview)
        overview.location = (88, -111, 95)
        overview.rotation_euler = (-overview.location).to_track_quat("-Z", "Y").to_euler()
        scene.camera = overview
        scene.render.filepath = str(folder / "terrain-preview.png")
        bpy.ops.render.render(write_still=True)
        scene.camera = camera
        texture.image.pack()
        scene.render.filepath = "//guide-frame-"
        bpy.ops.wm.save_as_mainfile(filepath=str(folder / "morice-terrain.blend"))
    (folder / "truth.json").write_text(json.dumps(labels, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
