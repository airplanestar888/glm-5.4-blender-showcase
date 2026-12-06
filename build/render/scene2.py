"""Scene 2 - MODEL SPECIFICATIONS.

22.8 - 26.3  "So, what am I made of?"            the Loop Transformer schematic assembles
26.3 - 36.0  "A Loop Transformer: 28 layers..."   28 layer bars light up; a pulse runs the stack twice
36.6 - 46.6  "A context window of 1M tokens..."    a 1M-token ruler fills; input / output chips
47.3 - 52.9  "thinking mode, tools, streaming..." four capability tiles
53.9 - 62.4  "I'm honest about my limits..."       two limitation cards

Every figure is from docs.z.ai/guides/llm/glm-5.4.
"""
import json
import math
import os

import numpy as np

from .engine import (W0, H0, GREEN, WHITE, GRAY, DIM, clamp01, lerp, seg, ease_io, ease_out, smooth, pulse)
from .common import draw_caption, dust, key_light, source_line, hud_panel, hash_arr, draw_scene_captions

_HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(os.path.dirname(_HERE), "timeline.json"), encoding="utf-8") as _f:
    _tl = json.load(_f)
CUES = _tl["cues"]
SC = _tl["scenes"]

L = 760.0          # left edge of the content column
R = 3080.0         # right edge


def _enter(t, t0, dur=0.8):
    """Rise-and-fade-in for HUD elements: returns (alpha, vertical offset)."""
    u = ease_out(seg(t, t0, t0 + dur))
    return u, (1.0 - u) * 36.0


def _phase(t, t_in, t_out, fin=0.8, fout=0.6):
    """Alpha of a phase that fades in at t_in and out at t_out."""
    return smooth(seg(t, t_in, t_in + fin)) * (1.0 - smooth(seg(t, t_out - fout, t_out)))


def _kicker(c, text, x, y, alpha):
    c.sprite(text.upper(), x, y, 28, GREEN, "grotesk", 500, 0.16, anchor="ls", opacity=alpha)


def _chip(c, x, y, label, alpha, lit=False):
    w = c.sprite_len(label, 34, weight=600) + 64
    c.rrect(x, y, x + w, y + 68, 14, (22, 26, 20), 0.92 * alpha)
    c.rrect(x, y, x + w, y + 68, 14, GREEN if lit else (74, 84, 66), alpha, fill=False, width=2)
    c.sprite(label, x + 32, y + 48, 34, WHITE if lit else GRAY, "text", 600, anchor="ls", opacity=alpha)


def scene2(c, t, hero):
    q = {k: CUES[k] for k in ("2a", "2b", "2c", "2d", "2e")}
    S = SC["s2"]

    key_light(c, W0 / 2, 980, 1500, 0.045, (78, 92, 70))
    dust(c, t, (0, 0, W0, 1700), n=260, seed=9.0, amount=0.20)

    a_loop = _phase(t, q["2a"]["start"] + 0.1, q["2c"]["start"] - 0.2)
    a_ctx = _phase(t, q["2c"]["start"] - 0.4, q["2d"]["start"] - 0.2)
    a_cap = _phase(t, q["2d"]["start"] - 0.4, q["2e"]["start"] - 0.2)
    a_lim = _phase(t, q["2e"]["start"] - 0.4, S["end"] + 1.0, fout=0.8)   # held through the cut, no dip to black

    if a_loop > 0.004:
        _loop_diagram(c, t, q["2a"], q["2b"], a_loop)
    if a_ctx > 0.004:
        _context(c, t, q["2c"], a_ctx)
    if a_cap > 0.004:
        _capabilities(c, t, q["2d"], a_cap)
    if a_lim > 0.004:
        _limits(c, t, q["2e"], a_lim)

    source_line(c, max(a_ctx, a_cap, a_lim) * 0.9)
    draw_scene_captions(c, q.values(), t)
    return None


# ----------------------------------------------------------------------------- A. the loop
def _loop_diagram(c, t, q2a, q2b, alpha):
    a0, dy = _enter(t, SC["s2"]["start"] + 0.05, dur=0.55)   # composed from the scene's first frames, not after the question
    hud_panel(c, L, 500 + dy, R, 1640 + dy, alpha * a0, accent=0.35 * a0)
    _kicker(c, "Architecture", L + 70, 600 + dy, alpha * a0)
    c.sprite("Loop Transformer", L + 70, 710 + dy, 72, WHITE, "display", 700, -0.022, anchor="ls", opacity=alpha * a0)

    # 28 layer bars in two columns of 14; a bar turns green as the stack lights up
    n, per = 28, 14
    cols = (L + 90, L + 1210)
    y_top, step, bw = 840.0, 50.0, 1000.0
    lit = ease_io(seg(t, q2b["start"] + 0.9, q2b["start"] + 3.0))
    for i in range(n):
        col, row = divmod(i, per)
        x, y = cols[col], y_top + row * step + dy
        on = clamp01(lit * n - i)
        # the stack itself is a quiet steel track; green is reserved for the pulse that runs through it
        c.rect(x, y, x + bw, y + 26, (34, 40, 32), alpha * 0.95)
        if on > 0.002:
            c.rect(x, y, x + bw * on, y + 26, (118, 146, 52), alpha * 0.95)
        c.sprite(f"{i + 1:02d}", x - 22, y + 24, 22, DIM, "mono", 400, anchor="rs", opacity=alpha * a0 * 0.9)

    # the loop path: out of the last layer, back to the first
    xa, xb = cols[0] + bw, cols[1] + bw
    y_bot = y_top + (per - 1) * step + 13 + dy
    y_first = y_top + 13 + dy
    loop_a = alpha * a0 * smooth(seg(t, q2b["start"] + 3.2, q2b["start"] + 3.8))
    if loop_a > 0.004:
        c.line((xb, y_bot), (xb + 110, y_bot), (74, 84, 66), 2, loop_a)
        c.line((xb + 110, y_bot), (xb + 110, y_first - 60), (74, 84, 66), 2, loop_a)
        c.line((xb + 110, y_first - 60), (cols[0] + bw / 2, y_first - 60), (74, 84, 66), 2, loop_a)
        c.line((cols[0] + bw / 2, y_first - 60), (cols[0] + bw / 2, y_first - 14), (74, 84, 66), 2, loop_a)
        c.poly([(cols[0] + bw / 2, y_first - 8), (cols[0] + bw / 2 - 9, y_first - 22), (cols[0] + bw / 2 + 9, y_first - 22)],
               GREEN, loop_a)
        c.sprite("second pass  -  same weights", cols[0] + bw / 2 + 26, y_first - 72, 24, GREEN, "mono", 400, anchor="ls",
                 opacity=loop_a)

    # a pulse of light runs through the stack: pass 1 then pass 2
    for p0, p1 in ((q2b["start"] + 0.9, q2b["start"] + 3.0), (q2b["start"] + 3.4, q2b["start"] + 5.4)):
        u = seg(t, p0, p1)
        if 0.0 <= u <= 1.0:
            i = min(n - 1, int(round(u * (n - 1))))
            col, row = divmod(i, per)
            x, y = cols[col], y_top + row * step + dy
            # only the pulse is bright green: the layer it is on now, plus a soft trailing glow
            c.rect(x, y, x + bw, y + 26, GREEN, alpha * 0.95, glow=0.35)
            c.glow_disc(x + bw / 2, y + 13, 360, GREEN, 0.22 * alpha, softness=0.75)
            # a short trail of dimmer green on the layers just passed
            for k in range(1, 4):
                j = i - k
                if j >= 0:
                    cj, rj = divmod(j, per)
                    c.rect(cols[cj], y_top + rj * step + dy, cols[cj] + bw, y_top + rj * step + dy + 26,
                           (118, 146, 52), alpha * (0.9 - 0.22 * k))

    # what it means, in one line
    note_a = alpha * a0 * smooth(seg(t, q2b["start"] + 6.4, q2b["start"] + 7.0))
    c.sprite("28 layers of the GLM-5 base model, run twice.", cols[0], 1600 + dy, 30, GRAY, "text", 500, anchor="ls",
             opacity=note_a)
    c.sprite("Deeper reasoning. No extra parameters.", cols[1], 1600 + dy, 30, WHITE, "text", 600, anchor="ls",
             opacity=note_a)


# ----------------------------------------------------------------------------- B. context and modalities
def _context(c, t, q2c, alpha):
    a0, dy = _enter(t, q2c["start"] - 0.4)
    _kicker(c, "Context window", L, 600 + dy, alpha * a0)
    c.sprite("1M", L - 14, 1010 + dy, 440, WHITE, "display", 700, -0.045, anchor="ls", opacity=alpha * a0)
    c.sprite("tokens", L + 640, 1010 + dy, 56, GREEN, "display", 500, -0.01, anchor="ls", opacity=alpha * a0)

    # the ruler: 1,000,000 tokens, filled as the number is spoken
    rx0, rx1, ry = L, R, 1130.0
    c.line((rx0, ry), (rx1, ry), (62, 68, 58), 2, alpha * a0)
    for k in range(11):
        x = lerp(rx0, rx1, k / 10.0)
        c.line((x, ry - 12), (x, ry + 12), (92, 98, 86), 2, alpha * a0)
        c.sprite(f"{k * 100}K", x, ry + 58, 22, DIM, "mono", 400, anchor="cm", opacity=alpha * a0)
    fill = ease_io(seg(t, q2c["start"] + 1.2, q2c["start"] + 2.4))
    if fill > 0.002:
        c.rect(rx0, ry - 6, rx0 + (rx1 - rx0) * fill, ry + 6, GREEN, alpha * 0.95, glow=0.3)
        c.sprite("1,000,000 tokens", min(lerp(rx0, rx1, fill) + 24, R - 420), ry - 26, 28, WHITE, "text", 600, anchor="ls",
                 opacity=alpha * a0)

    # inputs and outputs
    iy = 1300.0 + dy
    _kicker(c, "Input", L, iy, alpha * a0)
    for i, name in enumerate(("Video", "Image", "Text", "File")):
        u = ease_out(seg(t, q2c["start"] + 2.6 + i * 0.7, q2c["start"] + 3.1 + i * 0.7))
        _chip(c, L + i * 240, iy + 40 + (1 - u) * 16, name, alpha * u)
    ox = L + 1120
    _kicker(c, "Output", ox, iy, alpha * a0)
    _chip(c, ox, iy + 40, "Text", alpha * ease_out(seg(t, q2c["start"] + 5.8, q2c["start"] + 6.3)))
    c.sprite("up to 128K tokens", ox + 190, iy + 86, 28, GRAY, "text", 500, anchor="ls",
             opacity=alpha * smooth(seg(t, q2c["start"] + 8.0, q2c["start"] + 8.5)))


# ----------------------------------------------------------------------------- C. capabilities
def _capabilities(c, t, q2d, alpha):
    a0, dy = _enter(t, q2d["start"] - 0.4)
    _kicker(c, "Built in", L, 600 + dy, alpha * a0)
    c.sprite("Reasoning, tools, streaming, structure.", L, 720 + dy, 64, WHITE, "display", 700, -0.02, anchor="ls",
             opacity=alpha * a0)
    tiles = (("Thinking mode", "reasons before it answers", 0.2),
            ("Function calling", "uses external tools", 1.7),
            ("Streaming", "up to 200 tokens / second", 2.9),
            ("Structured output", "JSON and other formats", 4.1))
    for i, (title, sub, delay) in enumerate(tiles):
        u = ease_out(seg(t, q2d["start"] + delay, q2d["start"] + delay + 0.7))
        x = L + i * 600
        y = 880 + dy + (1 - u) * 36
        hud_panel(c, x, y, x + 560, y + 380, alpha * u, accent=0.3 * u)
        c.sprite(f"0{i + 1}", x + 44, y + 86, 28, GREEN, "mono", 400, anchor="ls", opacity=alpha * u)
        c.sprite(title, x + 44, y + 250, 44, WHITE, "display", 700, -0.012, anchor="ls", opacity=alpha * u)
        c.sprite(sub, x + 44, y + 312, 26, GRAY, "text", 500, anchor="ls", opacity=alpha * u)
    c.sprite("Off-peak throughput; 70-80 tokens / second at peak load.", L, 1400 + dy, 26, DIM, "text", 500, anchor="ls",
             opacity=alpha * smooth(seg(t, q2d["start"] + 3.4, q2d["start"] + 3.9)))


# ----------------------------------------------------------------------------- D. limits
def _limits(c, t, q2e, alpha):
    a0, dy = _enter(t, q2e["start"] - 0.4)
    _kicker(c, "Known limitations", L, 600 + dy, alpha * a0)
    c.sprite("What you should know.", L, 720 + dy, 64, WHITE, "display", 700, -0.02, anchor="ls", opacity=alpha * a0)
    # Only limitations the source states: the docs name one, "overly long marathon thinking loops",
    # whose prolonged reflection "does consistently improve accuracy". Nothing else is claimed.
    # Each card lands as its sentence is spoken ("thinking loops" at 3.7 s, "reflection" at 4.9 s).
    cards = (("Marathon thinking", "I can get caught in overly long\nthinking loops.", 3.5),
             ("Deeper reflection", "The prolonged reflection improves accuracy.\nIt just takes time.", 4.9))
    for i, (title, body, delay) in enumerate(cards):
        u = ease_out(seg(t, q2e["start"] + delay, q2e["start"] + delay + 0.8))
        x = L + i * 1200
        y = 880 + dy + (1 - u) * 30
        hud_panel(c, x, y, x + 1120, y + 440, alpha * u)
        c.sprite(title, x + 60, y + 130, 52, WHITE, "display", 700, -0.015, anchor="ls", opacity=alpha * u)
        for j, line in enumerate(body.split("\n")):
            c.sprite(line, x + 60, y + 210 + j * 48, 30, GRAY, "text", 500, anchor="ls", opacity=alpha * u)
