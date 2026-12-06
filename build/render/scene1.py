"""Scene 1 - THE INTRODUCTION.

0.0 - 4.6   black; a single point of light breathes and splits into a loose cloud of particles
4.6 - 9.4   "Intelligence isn't only about scale. It's about depth."  the cloud drifts, deep in space
9.4 - 11.5  "I am GLM-5.4"  the particles converge onto the wordmark's face and the solid metal
            reveals left-to-right behind them
17.3 - 22.8 "I don't just answer. I think things through, then I act."  slow orbit, light sweep
"""
import json
import math
import os

import numpy as np

from .engine import W0, H0, GREEN, WHITE, Cam, clamp01, lerp, seg, ease_io, ease_in, ease_out, ease_out5, smooth, pulse
from .common import draw_caption, dust, key_light, hash_arr, vsmooth, draw_scene_captions

with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "timeline.json"),
          encoding="utf-8") as _f:
    CUES = json.load(_f)["cues"]

_cloud_cache = {}


def cloud_points(hero, n=5200, seed=11):
    if "pts" not in _cloud_cache:
        rng = np.random.default_rng(seed)
        start = np.column_stack([rng.uniform(-19, 19, n), rng.uniform(-10, 10, n), rng.uniform(-16, 4, n)])
        target = hero.sample_points(n, np.random.default_rng(4), edge_bias=0.55)
        _cloud_cache["pts"] = (start, hero.to_world(target[:, 0], target[:, 1], True))
    return _cloud_cache["pts"]


def scene1(c, t, hero):
    q1a, q1b, q1c, q1d = (CUES[k] for k in ("1a", "1b", "1c", "1d"))

    # --- camera: a slow approach that settles front-on for the reveal, then a gentle orbit
    approach = ease_io(seg(t, 0.0, 9.4))
    settle = ease_io(seg(t, 9.4, 12.4))
    orbit = ease_io(seg(t, 13.0, 22.8))
    yaw = lerp(lerp(-26.0, -8.0, approach), 0.0, settle) + 9.0 * orbit
    pitch = lerp(14.0, 5.0, settle) - 2.0 * orbit
    dist = lerp(lerp(40.0, 27.0, approach), 22.0, settle) - 1.4 * orbit
    cam = Cam(c, yaw=yaw, pitch=pitch, dist=dist, target=(0.0, 0.0, 0.0))

    # --- light: a dark studio; one soft key from above and a faint green floor bounce
    key_light(c, W0 / 2, 240, 1500, 0.07, (84, 92, 78))
    key_light(c, W0 / 2, 1420, 1250, 0.06 + 0.05 * settle, (60, 96, 12))

    # --- the first light: a single point that breathes, already on screen at frame 0 (fade <= 0.3 s),
    # so the film opens on a composed image instead of on black
    birth = 0.8 + 0.2 * smooth(seg(t, 0.0, 0.3))        # fully on screen at frame 0 (the poster frame)
    if birth > 0 and t < 6.0:
        a = (0.75 + 0.25 * math.sin(t * 2.2)) * birth * (1.0 - smooth(seg(t, 4.4, 6.0)))
        c.glow_disc(W0 / 2, 1010, 12 + 6 * a, GREEN, 1.25 * a, softness=0.5)

    # --- the particle cloud
    start, target = cloud_points(hero)
    n = len(start)
    converge = ease_in(seg(t, 6.2, 9.9))
    P = start * (1.0 - converge) + target * converge
    # expansion from the single point at the very start
    spread = ease_out(seg(t, 0.8, 5.0))
    P = P * spread + np.array([0.0, 0.0, -4.0]) * (1.0 - spread)
    turb = (1.0 - converge) * 1.4
    P = P + np.column_stack([np.sin(t * 1.1 + start[:, 1] * 0.9) * turb,
                             np.cos(t * 0.9 + start[:, 0] * 0.7) * turb,
                             np.sin(t * 0.7 + start[:, 2] * 0.5) * turb * 0.6])
    p, z = cam.project(P)
    i = np.arange(n)
    wt = (0.45 + 0.55 * hash_arr(i, 11, 2) ** 1.5) * (0.7 + 0.3 * np.sin(t * 2.2 + hash_arr(i, 11, 3) * 6.28))
    depth_w = np.clip(1.9 - z / 26.0, 0.35, 1.6)
    # every particle is visible within 0.2 s of frame 0; while they are still gathered in the point
    # they are dim, and reach full weight as the cloud expands
    appear = vsmooth((t + 0.02 - hash_arr(i, 11, 7) * 0.2) / 0.2)
    core_dim = 0.18 + 0.82 * ease_out(seg(t, 0.8, 5.0))
    # The particles converge ONTO the glyph face and then dissolve into it as the solid wordmark is
    # revealed, so they must fade to zero. Leaving them at a floor (the old 1.0 - 0.75) parked ~5000
    # green sparks on the face for the rest of the scene and read as a mottled, dirty surface.
    fade = (1.0 - smooth(seg(t, q1c["start"] + 0.2, q1c["start"] + 1.9))) * appear
    c.splat(p[:, 0], p[:, 1], wt * depth_w * fade * core_dim, GREEN, 2.6, core=0.45, glow=0.30, glow_sigma=4.5,
            glow2=0.10)

    # --- the solid wordmark reveals behind the converging particles on "I am GLM-5.4"
    rev = ease_io(seg(t, q1c["start"] + 0.25, q1c["start"] + 1.5))
    if rev > 0.0:
        # light sweep travelling across the face right after the reveal
        sw = seg(t, q1c["start"] + 1.6, q1c["start"] + 3.4)
        sweep = (lerp(-0.25, 1.25, sw), 190.0, 18.0, 0.85 * math.sin(math.pi * clamp01(sw))) if 0 < sw < 1 else None
        hero.draw(c, cam, 1.0, sweep=sweep, reveal=rev if rev < 1.0 else None, rim=0.0)

    # --- impact flash when the name lands
    fl = pulse(t, q1c["start"] + 1.45, 0.06, 0.35)
    if fl > 0.01:
        c.glow_disc(W0 / 2, 1080, 1700, (120, 150, 60), 0.35 * fl, softness=0.7)

    # --- dust in the upper region only (keeps the caption band clean)
    dust(c, t, (0, 0, W0, 1720), n=380, seed=5.0, amount=0.30 * (1.0 - converge * 0.6))

    # --- captions
    draw_scene_captions(c, (q1a, q1b, q1c, q1d), t)
    return cam
