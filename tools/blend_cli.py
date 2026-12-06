"""Command-line driver for the Blender hero scene (background mode, no UI needed).

  blender -b --python tools/blend_cli.py -- still <cam> <frame> <out.png> [pct] [samples]
  blender -b --python tools/blend_cli.py -- anim <shot> <first> <last> <outdir> [pct] [samples]
"""
import os
import sys
import time

import bpy

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "build", "blend"))


def load_scene():
    import hero  # noqa: E402  (build/blend is on sys.path)
    hero.setup()
    return hero


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    cmd = argv[0] if argv else "still"
    hero = load_scene()
    t0 = time.time()
    if cmd == "still":
        _, cam, frame, out = argv[:4]
        pct = int(argv[4]) if len(argv) > 4 else 100
        samples = int(argv[5]) if len(argv) > 5 else 64
        hero.render_still(cam, int(frame), out, samples=samples, pct=pct)
    elif cmd == "anim":
        _, shot, first, last, outdir = argv[:5]
        pct = int(argv[5]) if len(argv) > 5 else 100
        samples = int(argv[6]) if len(argv) > 6 else 64
        os.makedirs(outdir, exist_ok=True)
        scene = bpy.context.scene
        scene.camera = bpy.data.objects[hero.SHOTS[shot]["cam"]]
        scene.eevee.taa_render_samples = samples
        scene.render.resolution_percentage = pct
        scene.frame_start, scene.frame_end = int(first), int(last)
        scene.render.filepath = os.path.join(outdir, "frame_")
        scene.render.image_settings.file_format = "PNG"
        bpy.ops.render.render(animation=True)
    print("BLEND_CLI_DONE %s in %.2fs" % (cmd, time.time() - t0))
    sys.exit(0)


main()
