"""Blender scene for the GLM-5.4 hero text (run inside Blender via exec).

Shot A (scene 1 name reveal) and Shot B (scene 5 final reveal) share one scene; each has its own
camera and baked per-frame camera animation. Output: build/blend/<shot>/frame_####.png (RGBA).
"""
import math
import os
import time

import bpy
from mathutils import Vector

ROOT = r"C:\Users\bobyr\Documents\GLM 5.4\glm54_film"
BLEND = os.path.join(ROOT, "build", "blend")
FONT = os.path.join(ROOT, "assets", "fonts", "InterDisplay-ExtraBold.static.ttf")
LIGHTMAP = os.path.join(ROOT, "assets", "studio_lightmap.png")

SHOTS = {"shotA": dict(frames=225, cam="CamA"),
         "shotB": dict(frames=255, cam="CamB")}


def clamp01(x):
    return max(0.0, min(1.0, x))


def ease_in_out(x):
    x = clamp01(x)
    return 0.5 - 0.5 * math.cos(math.pi * x)


def ease_out(x):
    x = clamp01(x)
    return 1 - (1 - x) ** 3


def lerp(a, b, t):
    return a + (b - a) * t


def look_at(ob, target):
    d = Vector(target) - ob.location
    ob.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()


def orbit(cam, dist, yaw_deg, pitch_deg, target):
    yaw, pitch = math.radians(yaw_deg), math.radians(pitch_deg)
    cam.location = Vector(target) + Vector((math.sin(yaw) * math.cos(pitch) * dist,
                                            -math.cos(yaw) * math.cos(pitch) * dist,
                                            math.sin(pitch) * dist))
    look_at(cam, target)


def build():
    scene = bpy.context.scene
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)

    r = scene.render
    r.engine = "BLENDER_EEVEE"
    r.resolution_x, r.resolution_y, r.resolution_percentage = 3840, 2160, 100
    r.fps = 30
    r.film_transparent = True
    r.use_motion_blur = True
    r.motion_blur_shutter = 0.4
    r.image_settings.file_format = "PNG"
    r.image_settings.color_mode = "RGBA"
    r.image_settings.color_depth = "8"
    r.image_settings.compression = 30
    scene.eevee.taa_render_samples = 64
    scene.eevee.use_shadows = True
    scene.eevee.use_raytracing = False
    for name in ("AgX", "Filmic", "Standard"):
        try:
            scene.view_settings.view_transform = name
            break
        except Exception:
            continue
    print("view transform:", scene.view_settings.view_transform)

    # --- world: baked studio light map (keeps background transparent, lights the glossy text)
    world = bpy.data.worlds.get("Studio") or bpy.data.worlds.new("Studio")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    env = nt.nodes.new("ShaderNodeTexEnvironment")
    img = bpy.data.images.load(LIGHTMAP, check_existing=True)
    img.reload()                       # pick up a rebaked map when the file already exists
    img.colorspace_settings.name = "Non-Color"
    env.image = img
    mul = nt.nodes.new("ShaderNodeVectorMath")
    mul.operation = "MULTIPLY"
    nt.links.new(env.outputs["Color"], mul.inputs[0])
    mul.inputs[1].default_value = (24.0, 24.0, 24.0)   # undo the 16-bit PNG headroom
    nt.links.new(mul.outputs["Vector"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
    bg.inputs["Strength"].default_value = 1.0

    # --- text
    font = bpy.data.fonts.load(FONT, check_existing=True)
    cu = bpy.data.curves.new("GLM54_text", "FONT")
    cu.body = "GLM-5.4"
    cu.font = font
    cu.size = 1.0
    cu.extrude = 0.05
    cu.bevel_depth = 0.011
    cu.bevel_resolution = 5
    cu.resolution_u = 24
    cu.align_x = "CENTER"
    cu.align_y = "BOTTOM_BASELINE"
    cu.space_character = 0.94
    ob = bpy.data.objects.new("GLM54", cu)
    scene.collection.objects.link(ob)
    ob.rotation_euler = (math.pi / 2, 0, 0)   # stand it up: face toward -Y (camera side)
    with bpy.context.temp_override(active_object=ob, selected_objects=[ob], selected_editable_objects=[ob]):
        bpy.ops.object.convert(target="MESH")

    me = ob.data
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(me)
    for f in bm.faces:
        f.smooth = True
    for e in bm.edges:
        if len(e.link_faces) == 2 and e.calc_face_angle(0.0) > math.radians(32):
            e.smooth = False
    bm.to_mesh(me)
    bm.free()

    mat = bpy.data.materials.new("Graphite")
    mat.use_nodes = True
    b = mat.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (0.075, 0.078, 0.082, 1.0)
    b.inputs["Metallic"].default_value = 0.9
    b.inputs["Roughness"].default_value = 0.13
    b.inputs["Coat Weight"].default_value = 1.0
    b.inputs["Coat Roughness"].default_value = 0.05
    me.materials.append(mat)

    # center the mesh on the origin and report its true size from the vertices
    bpy.context.view_layer.update()
    xs = [v.co.x for v in me.vertices]
    ys = [v.co.y for v in me.vertices]
    zs = [v.co.z for v in me.vertices]
    cx, cy, cz = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, (min(zs) + max(zs)) / 2
    width, height, depth = max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs)
    ob.location = Vector((-cx, -cy, -cz))
    bpy.context.view_layer.update()
    print("text size: width %.3f height %.3f depth %.3f" % (width, height, depth))
    return scene, ob, width, height


def add_area(scene, name, loc, target, size, size_y, power, color):
    ld = bpy.data.lights.new(name, "AREA")
    ld.shape = "RECTANGLE"
    ld.size, ld.size_y = size, size_y
    ld.energy = power
    ld.color = color
    ob = bpy.data.objects.new(name, ld)
    scene.collection.objects.link(ob)
    ob.location = loc
    look_at(ob, target)
    return ob


def add_lights(scene):
    add_area(scene, "KeyStrip", (1.2, -5.0, 3.4), (0, 0, 0), 7.0, 0.5, 420, (1.0, 1.0, 1.0))
    add_area(scene, "RimGreenL", (-4.2, 2.4, 1.2), (0, 0, 0), 0.6, 4.0, 500, (0.36, 1.0, 0.0))
    add_area(scene, "RimGreenR", (4.2, 2.4, 1.0), (0, 0, 0), 0.6, 4.0, 500, (0.36, 1.0, 0.0))
    add_area(scene, "Fill", (-4.0, -4.0, -1.5), (0, 0, 0), 4.0, 4.0, 60, (0.7, 0.75, 0.8))
    flash = bpy.data.lights.new("Flash", "POINT")
    flash.energy = 0.0
    flash.color = (0.8, 1.0, 0.6)
    flash.shadow_soft_size = 0.5
    fob = bpy.data.objects.new("Flash", flash)
    scene.collection.objects.link(fob)
    fob.location = (0, -6.0, 0.5)
    return fob


def make_camera(scene, name, lens):
    cd = bpy.data.cameras.new(name)
    cd.lens = lens
    cd.sensor_width = 36
    cd.dof.use_dof = True
    cd.dof.aperture_fstop = 8.0
    cam = bpy.data.objects.new(name, cd)
    scene.collection.objects.link(cam)
    return cam


def key_camera(cam, f):
    cam.keyframe_insert("location", frame=f)
    cam.keyframe_insert("rotation_euler", frame=f)
    cam.data.dof.keyframe_insert("focus_distance", frame=f)


def bake_shot_a(cam, D):
    """Oblique low angle easing to a frontal hero, then a very slow push-in."""
    n = SHOTS["shotA"]["frames"]
    for i in range(n):
        f = i + 1
        t = i / (n - 1)
        e = ease_in_out(min(1.0, t / 0.62))
        yaw = lerp(46.0, 0.0, e)
        pitch = lerp(-7.0, 0.0, e)
        dist = lerp(D * 1.07, D, e) - 0.012 * D * max(0.0, (t - 0.62) / 0.38)
        orbit(cam, dist, yaw, pitch, (0, 0, 0))
        cam.data.dof.focus_distance = dist
        key_camera(cam, f)


def bake_shot_b(cam, D, flash):
    """Wide arc that swings in from the side, settling frontal as the name lands."""
    n = SHOTS["shotB"]["frames"]
    for i in range(n):
        f = i + 1
        t = i / (n - 1)
        e = ease_in_out(min(1.0, t / 0.42))
        yaw = lerp(-62.0, 0.0, e)
        pitch = lerp(9.0, 0.0, e)
        dist = lerp(D * 1.55, D, e) - 0.035 * D * max(0.0, (t - 0.42) / 0.58)
        orbit(cam, dist, yaw, pitch, (0, 0, 0))
        cam.data.dof.focus_distance = dist * lerp(1.35, 1.0, ease_out(min(1.0, t / 0.3)))
        key_camera(cam, f)
    # flash burst on the reveal
    for f, en in ((1, 0.0), (2, 9000.0), (5, 2600.0), (14, 300.0), (30, 0.0)):
        flash.data.energy = en
        flash.data.keyframe_insert("energy", frame=f)


def setup():
    scene, ob, width, height = build()
    D = width / 0.78 * 85.0 / 36.0   # 85 mm product lens; the name spans ~78% of frame width when frontal
    flash = add_lights(scene)
    cam_a = make_camera(scene, "CamA", 85)
    cam_b = make_camera(scene, "CamB", 85)
    bpy.context.preferences.edit.keyframe_new_interpolation_type = "LINEAR"
    bake_shot_a(cam_a, D)
    bake_shot_b(cam_b, D, flash)
    scene.camera = cam_a
    scene.frame_start = 1
    scene.frame_end = SHOTS["shotA"]["frames"]
    bpy.context.view_layer.update()
    print("built: distance %.2f" % D)
    return scene, cam_a, cam_b


def render_still(cam_name, frame, path, samples=64, pct=100):
    scene = bpy.context.scene
    scene.camera = bpy.data.objects[cam_name]
    scene.frame_set(frame)
    scene.eevee.taa_render_samples = samples
    scene.render.resolution_percentage = pct
    scene.render.filepath = path
    t0 = time.time()
    bpy.ops.render.render(write_still=True)
    print("rendered %s in %.2fs (%dx%d, %d spp)" % (
        path, time.time() - t0, int(scene.render.resolution_x * pct / 100),
        int(scene.render.resolution_y * pct / 100), samples))


def start_shot(shot):
    """Background render of one shot; call via bpy.app.timers so the MCP call returns first."""
    def run():
        scene = bpy.context.scene
        out = os.path.join(BLEND, shot)
        os.makedirs(out, exist_ok=True)
        scene.camera = bpy.data.objects[SHOTS[shot]["cam"]]
        scene.eevee.taa_render_samples = 64
        scene.render.resolution_percentage = 100
        scene.frame_start, scene.frame_end = 1, SHOTS[shot]["frames"]
        scene.render.filepath = os.path.join(out, "frame_")
        scene.render.use_file_extension = True
        scene.render.image_settings.file_format = "PNG"
        t0 = time.time()
        bpy.ops.render.render(animation=True)
        with open(os.path.join(out, "DONE"), "w") as f:
            f.write("%.1f" % (time.time() - t0))
        return None
    bpy.app.timers.register(run, first_interval=0.5)
    return "scheduled " + shot
