"""Scene 5 - THE FINAL REVEAL.

146.7 - 150.1  the camera swings round as the wordmark assembles out of light
150.1 - 154.0  "GLM-5.4. Think deeper. Build further."  the name lands with an impact and a light sweep
154.0 - 158.1  hold, then fade to black
"""
import json
import math
import os

import numpy as np

from .engine import W0, H0, GREEN, WHITE, GRAY, Cam, clamp01, lerp, seg, ease_io, smooth, pulse
from .common import hash_arr, key_light

_HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(os.path.dirname(_HERE), "timeline.json"), encoding="utf-8") as _f:
    _tl = json.load(_f)
CUES = _tl["cues"]
SC = _tl["scenes"]


# ----------------------------------------------------------------------------- scene 5
def scene5(c, t, hero):
    """THE FINAL REVEAL: the wordmark returns in 3D with a light sweep and an impact."""
    q5 = CUES["5a"]
    S = SC["s5"]

    lt = t - S["start"]
    # camera swings from a low three-quarter view to front-on as the name lands
    land = ease_io(seg(t, q5["start"] - 0.2, q5["start"] + 1.9))
    cam = Cam(c, yaw=lerp(-34.0, 0.0, land), pitch=lerp(-9.0, 4.0, land), dist=lerp(30.0, 22.5, land))
    key_light(c, W0 / 2, 1080, 1500, 0.05 + 0.06 * land, (70, 100, 20))
    # slow drifting particles gathered around the wordmark
    n = 900
    i = np.arange(n)
    px = W0 / 2 + (hash_arr(i, 31, 1) - 0.5) * 3600 + np.sin(t * 0.3 + i) * 20
    py = 380 + hash_arr(i, 31, 2) * 1300 + np.cos(t * 0.27 + i * 0.7) * 20
    wt = (0.3 + 0.7 * hash_arr(i, 31, 3) ** 2) * (0.6 + 0.4 * np.sin(t * 1.8 + hash_arr(i, 31, 4) * 6.28))
    c.splat(px, py, wt * smooth(seg(t, S["start"], S["start"] + 0.35)), GREEN, 0.7, core=0.6, glow=0.3, glow_sigma=5.0)

    rev = ease_io(seg(t, S["start"] + 0.1, q5["start"] + 0.2))
    sw = seg(t, q5["start"] + 0.3, q5["start"] + 2.2)
    sweep = (lerp(-0.3, 1.3, ease_io(sw)), 220.0, 16.0, 1.0 * math.sin(math.pi * clamp01(sw))) if 0 < sw < 1 else None
    hero.draw(c, cam, 1.0, sweep=sweep, reveal=rev if rev < 1.0 else None, rim=0.0)
    # impact when the name lands
    fl = pulse(t, q5["start"] + 0.25, 0.05, 0.45)
    if fl > 0.01:
        c.glow_disc(W0 / 2, 1080, 1800, (120, 150, 60), 0.42 * fl, softness=0.7)
    # the line lands word by word beneath the name
    line = "Think deeper. Build further."
    words = line.split(" ")
    timed = q5["words"][2:]
    widths = [c.sprite_len(w, 76) for w in words]
    sp = c.sprite_len(" ", 76) * 1.3
    x = (W0 - (sum(widths) + sp * (len(words) - 1))) / 2
    for k, (w, wd) in enumerate(zip(words, widths)):
        tw = timed[k][0] if k < len(timed) else 0
        a = smooth((t - q5["start"] - tw + 0.1) / 0.3) * (1.0 - smooth(seg(t, S["end"] - 0.6, S["end"] - 0.1)))
        colr = GREEN if w.startswith(("deeper", "further")) else WHITE
        c.sprite(w.rstrip("."), x, 1580, 76, colr, "display", 600, -0.02, anchor="ls", opacity=a)
        x += wd + sp
    # fade to black at the very end
    fade = smooth(seg(t, S["end"] - 0.5, S["end"]))
    if fade > 0:
        c.rect(0, 0, W0, H0, (5, 5, 5), fade)
    return cam
