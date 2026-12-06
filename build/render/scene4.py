"""Scene 4 - WHY THIS MODEL? Practical reasons, shown with real workflow examples.

122.6  "So, why choose me?"                      the question, on its own
124.4  "...the hardest problems reward deeper thinking"   a long chain of steps is held in view
129.4  "...one conversation can move from research, to code, to a finished result"
                                                       a single thread through three stages
134.5  "...accuracy matters more than speed"       two bars: a fast shallow answer vs. a checked one
137.6  "If you build software, work with complex information, or create for a living..."
                                                       three kinds of work, three types of makers
"""
import json
import math
import os

import numpy as np

from .engine import W0, H0, GREEN, WHITE, GRAY, DIM, Cam, clamp01, lerp, seg, ease_io, ease_out, ease_out5, smooth, pulse
from .common import draw_caption, dust, key_light, source_line, hud_panel, hash_arr, draw_scene_captions

_HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(os.path.dirname(_HERE), "timeline.json"), encoding="utf-8") as _f:
    _tl = json.load(_f)
CUES = _tl["cues"]
SC = _tl["scenes"]

L = 760.0
R = 3080.0
CX = W0 / 2


def _phase(t, t_in, t_out, fin=0.7, fout=0.6):
    return smooth(seg(t, t_in, t_in + fin)) * (1.0 - smooth(seg(t, t_out - fout, t_out)))


def scene4(c, t, hero):
    q = {k: CUES[k] for k in ("4a", "4b", "4c", "4d", "4e")}
    S = SC["s4"]
    key_light(c, CX, 1000, 1500, 0.04, (78, 92, 70))
    dust(c, t, (0, 0, W0, 1700), n=200, seed=17.0, amount=0.14)

    a_q = _phase(t, S["start"], q["4b"]["start"] - 0.3, fin=0.45)        # on screen from the scene's first frame
    a_deep = _phase(t, q["4b"]["start"] - 0.4, q["4c"]["start"] - 0.3)
    a_flow = _phase(t, q["4c"]["start"] - 0.4, q["4d"]["start"] - 0.3)
    a_acc = _phase(t, q["4d"]["start"] - 0.4, q["4e"]["start"] - 0.3)
    a_who = _phase(t, q["4e"]["start"] - 0.4, S["end"] + 1.0, fout=0.8)   # held through the cut, no dip to black

    if a_q > 0.004:
        _question(c, a_q)
    if a_deep > 0.004:
        _depth(c, t, q["4b"], a_deep)
    if a_flow > 0.004:
        _thread(c, t, q["4c"], a_flow)
    if a_acc > 0.004:
        _accuracy(c, t, q["4d"], a_acc)
    if a_who > 0.004:
        _who(c, t, q["4e"], a_who)

    draw_scene_captions(c, q.values(), t)
    return None


def _question(c, alpha):
    """The question, large and alone, centred."""
    c.sprite("WHY THIS MODEL", CX, 860, 30, GREEN, "grotesk", 500, 0.30, anchor="cm", opacity=alpha)
    c.sprite("Why choose me?", CX, 1080, 150, WHITE, "display", 700, -0.035, anchor="cm", opacity=alpha)


# ----------------------------------------------------------------------------- B. depth
def _depth(c, t, q, alpha):
    u = ease_out(seg(t, q["start"] - 0.4, q["start"] + 0.4))
    dy = (1 - u) * 30
    c.sprite("Deeper thinking", L, 700 + dy, 92, WHITE, "display", 700, -0.03, anchor="ls", opacity=alpha)
    wx = L + c.sprite_len("Deeper thinking", 92, key="display", weight=700) + c.sprite_len(" ", 92, key="display", weight=700)
    c.sprite("for the hardest problems", wx, 700 + dy, 92, GREEN, "display", 700, -0.03, anchor="ls", opacity=alpha)

    # a long chain of dependent steps; each later step depends on all the ones before it
    n = 14
    x0, y0 = L, 930 + dy
    gap = 22.0
    w = (R - L - gap * (n - 1)) / n          # boxes sized so the chain ends exactly at the right margin
    h = 150.0
    lit = ease_io(seg(t, q["start"] + 0.4, q["start"] + 2.6))
    for i in range(n):
        x = x0 + i * (w + gap)
        on = clamp01(lit * n - i)
        c.rrect(x, y0, x + w, y0 + h, 12, (22, 26, 21), alpha * (0.5 + 0.5 * on))
        c.rrect(x, y0, x + w, y0 + h, 12, (74, 84, 66) if on < 0.5 else (120, 150, 50), alpha, fill=False, width=2)
        if on > 0.5:
            c.rect(x + w / 2 - 26, y0 + h - 46, x + w / 2 + 26, y0 + h - 40, GREEN, alpha * (on - 0.5) * 2)
        if i < n - 1:
            c.line((x + w, y0 + h / 2), (x + w + gap, y0 + h / 2), (70, 80, 62), 2, alpha)
    c.sprite("each step depends on the one before  -  the whole chain has to hold together", x0, y0 + h + 60, 28, GRAY,
             "text", 500, anchor="ls", opacity=alpha * smooth(seg(t, q["start"] + 2.0, q["start"] + 2.5)))
    c.sprite("a long chain of reasoning, not a longer answer", x0, y0 + h + 110, 28, WHITE, "text", 600, anchor="ls",
             opacity=alpha * smooth(seg(t, q["start"] + 3.2, q["start"] + 3.7)))


# ----------------------------------------------------------------------------- C. one thread
def _thread(c, t, q, alpha):
    u = ease_out(seg(t, q["start"] - 0.4, q["start"] + 0.4))
    dy = (1 - u) * 30
    c.sprite("One conversation", L, 700 + dy, 92, WHITE, "display", 700, -0.03, anchor="ls", opacity=alpha)
    stages = (("Research", "read the sources", "find what is true"),
              ("Code", "write the program", "make it work"),
              ("Result", "ship the output", "a finished thing"))
    # three cards connected by a single line that lights up in turn
    cw, ch = 680.0, 420.0
    xs = [L + i * 800.0 for i in range(3)]
    y = 960 + dy
    c.line((xs[0] + cw, y + ch / 2), (xs[2], y + ch / 2), (60, 66, 58), 2, alpha)
    for i, (title, a, b) in enumerate(stages):
        uu = ease_out(seg(t, q["start"] + 1.0 + i * 1.25, q["start"] + 1.6 + i * 1.25))
        x = xs[i]
        hud_panel(c, x, y, x + cw, y + ch, alpha * uu, accent=0.3 * uu)
        c.sprite(f"0{i + 1}", x + 50, y + 84, 28, GREEN, "mono", 400, anchor="ls", opacity=alpha * uu)
        c.sprite(title, x + 50, y + 200, 56, WHITE, "display", 700, -0.02, anchor="ls", opacity=alpha * uu)
        c.sprite(a, x + 50, y + 280, 28, GRAY, "text", 500, anchor="ls", opacity=alpha * uu)
        c.sprite(b, x + 50, y + 324, 28, GRAY, "text", 500, anchor="ls", opacity=alpha * uu)
        # a pulse travels along the connector to the next stage
        if i < 2:
            pu = ease_io(seg(t, q["start"] + 1.7 + i * 1.25, q["start"] + 2.2 + i * 1.25))
            if 0 < pu < 1:
                px = lerp(x + cw, xs[i + 1], pu)
                c.circle(px, y + ch / 2, 10, GREEN, alpha)
                c.glow_disc(px, y + ch / 2, 120, GREEN, 0.25 * alpha, softness=0.6)
                c.line((x + cw, y + ch / 2), (px, y + ch / 2), GREEN, 2, alpha)


# ----------------------------------------------------------------------------- D. accuracy
def _accuracy(c, t, q, alpha):
    u = ease_out(seg(t, q["start"] - 0.4, q["start"] + 0.4))
    dy = (1 - u) * 30
    c.sprite("Accuracy first", L, 700 + dy, 92, WHITE, "display", 700, -0.03, anchor="ls", opacity=alpha)
    # What Z.ai actually says, quoted: no invented bar chart, no benchmark that was not run.
    from .engine import wrap
    quote = ("The model still has some limitations. Most notably, it tends to get caught in overly long "
             "marathon thinking loops, though this prolonged reflection and self-correction does consistently "
             "improve accuracy beyond its parameter count.")
    lines = wrap(quote, "text", 40, R - L - 70, 1.0)      # wrapped to the safe width, so it cannot run off the frame
    n_lines = len(lines)
    y = 880 + dy
    bar_a = smooth(seg(t, q["start"] + 0.6, q["start"] + 1.1))
    c.rect(L, y - 64, L + 6, y + (n_lines - 1) * 68 + 14, GREEN, alpha * bar_a)
    for k, line in enumerate(lines):
        a = alpha * smooth(seg(t, q["start"] + 0.7 + k * 0.45, q["start"] + 1.2 + k * 0.45))
        shown = ("\u201c" if k == 0 else "") + line + ("\u201d" if k == n_lines - 1 else "")
        c.sprite(shown, L + 60, y + k * 68, 40, WHITE, "text", 500, anchor="ls", opacity=a)
    c.sprite("Z.ai, GLM-5.4 model documentation", L + 60, y + n_lines * 68 + 24, 26, GRAY, "mono", 400, anchor="ls",
             opacity=alpha * smooth(seg(t, q["start"] + 2.3, q["start"] + 2.8)))
    c.sprite("It thinks things through, and it shows its work.", L, 1560 + dy, 34, GREEN, "text", 600, anchor="ls",
             opacity=alpha * smooth(seg(t, q["start"] + 3.0, q["start"] + 3.5)))


# ----------------------------------------------------------------------------- E. who it is for
def _who(c, t, q, alpha):
    u = ease_out(seg(t, q["start"] - 0.4, q["start"] + 0.4))
    dy = (1 - u) * 30
    c.sprite("Built for the work you actually do.", L, 700 + dy, 84, WHITE, "display", 700, -0.03, anchor="ls", opacity=alpha)
    groups = (("Build software", "engineers, and anyone who ships code"),
              ("Work with complex information", "researchers, analysts, writers"),
              ("Create", "designers, film-makers, story-tellers"))
    for i, (title, sub) in enumerate(groups):
        uu = ease_out(seg(t, q["start"] + 1.2 + i * 1.5, q["start"] + 1.8 + i * 1.5))
        y = 900 + i * 230 + dy + (1 - uu) * 24
        c.line((L, y), (L + 60, y), GREEN, 3, alpha * uu)
        c.sprite(f"0{i + 1}", L + 90, y + 2, 26, GREEN, "mono", 400, anchor="ls", opacity=alpha * uu)
        c.sprite(title, L + 170, y + 6, 48, WHITE, "display", 700, -0.015, anchor="ls", opacity=alpha * uu)
        c.sprite(sub, L + 170 + c.sprite_len(title + " ", 48, key="display", weight=700), y + 6, 32, GRAY, "text", 500,
                 anchor="ls", opacity=alpha * uu)
