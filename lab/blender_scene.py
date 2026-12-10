"""Render an isolated known-ground-truth camera fixture in Blender background mode."""

import json
import math
from pathlib import Path
import sys

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector


def main():
    if not bpy.app.background:
        raise RuntimeError("Use an isolated Blender --background --factory-startup process.")
    folder = Path(sys.argv[sys.argv.index("--") + 1])
    spec = json.loads((folder / "input.json").read_text(encoding="utf8"))
    scene = bpy.context.scene
    for obj in list(scene.objects):
        bpy.data.objects.remove(obj, do_unlink=True)

    # Use Cycles on CPU; report Blender's own available engines if unsupported.
    try:
        scene.render.engine = "CYCLES"
    except TypeError as exc:
        raise RuntimeError(f"Portable Blender needs its CPU Cycles engine: {exc}") from exc
    scene.cycles.samples = 2
    scene.render.resolution_x, scene.render.resolution_y = 896, 672
    scene.render.resolution_percentage = 100
    image_settings = scene.render.image_settings
    formats = {item.identifier for item in image_settings.bl_rna.properties["file_format"].enum_items}
    if "PNG" not in formats:
        raise RuntimeError(f"PNG is not available ({formats})")
    image_settings.file_format = "PNG"

    w, h = spec["extent_m"]
    mesh = bpy.data.meshes.new("Local metric plane")
    mesh.from_pydata([(-w / 2, -h / 2, 0), (w / 2, -h / 2, 0), (w / 2, h / 2, 0), (-w / 2, h / 2, 0)], [], [(0, 1, 2, 3)])
    uv = mesh.uv_layers.new()
    coords = [(0, 0), (1, 0), (1, 1), (0, 1)]
    for loop in mesh.loops:
        uv.data[loop.index].uv = coords[loop.vertex_index]
    plane = bpy.data.objects.new("Orthophoto plane", mesh)
    scene.collection.objects.link(plane)
    mat = bpy.data.materials.new("Textured ground")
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
    background.inputs["Color"].default_value = (0.016, 0.021, 0.018, 1)

    lens = bpy.data.cameras.new("Perspective camera")
    lens.lens = 25.7  # Approx. 70 degree horizontal FOV for a 36 mm sensor; not a flight-control model.
    lens.sensor_width = 36
    camera = bpy.data.objects.new("Validation camera", lens)
    scene.collection.objects.link(camera)
    scene.camera = camera
    labels = []
    poses = [(*xy, height, tilt, yaw, light) for height in (20, 30, 45)
             for xy, tilt, yaw, light in [((-4, 1), 0, -8, .9), ((-1, 3), 2, 5, 1.0), ((3, -2), -2, 12, 1.12)]]
    truth = [(-6, -6), (-5, 4), (-1, 0), (0, 6), (4, -4), (5, 2), (8, 4)]
    for i, (x, y, z, tilt, yaw, light) in enumerate(poses + [(0, 0, 30, 0, 0, 1)], start=1):
        blocked = i == len(poses) + 1
        plane.hide_render = blocked
        emitter.inputs["Strength"].default_value = light
        camera.location = (x, y, z)
        direction = Vector((tilt, 0, -z)).to_track_quat("-Z", "Y").to_euler()
        direction.rotate_axis("Z", math.radians(yaw))
        camera.rotation_euler = direction
        bpy.context.view_layer.update()
        points = []
        if not blocked:
            for e, n in truth:
                pixel = world_to_camera_view(scene, camera, Vector((e, n, 0)))
                if .08 < pixel.x < .92 and .08 < pixel.y < .92:
                    points.append({"frame_xy": [pixel.x * 896 - .5, (1 - pixel.y) * 672 - .5],
                                   "map_xy": [(e / w + .5) * spec["width"] - .5, (.5 - n / h) * spec["height"] - .5]})
        name = f"frame-{i:02}.png"
        scene.render.filepath = str(folder / name)
        bpy.ops.render.render(write_still=True)
        labels.append({"file": name, "height_agl_m": z, "blocked": blocked, "known_points": points})
    (folder / "truth.json").write_text(json.dumps(labels, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
