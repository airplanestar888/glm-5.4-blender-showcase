"""Scene 3 - CORE CAPABILITIES. Each capability is demonstrated, not listed.

63.7  Reasoning   a problem is broken into steps; each step is tested; the answer is refined
71.3  Coding      code types itself, a test fails, the fix lands, the test passes
84.8  Vision      a document is scanned line by line and its structure is extracted
91.7  Writing     rough notes are rewritten into structured copy
100.5 Analysis    a noisy scatter reveals a trend line
106.8 Action       a tool loop: plan -> run -> check -> done
"""
import json
import math
import os

import numpy as np

from .engine import (W0, H0, GREEN, WHITE, GRAY, DIM, clamp01, lerp, seg, ease_io, ease_out, ease_out5, smooth, pulse,
                     hash01)
from .common import draw_caption, dust, key_light, source_line, hud_panel, hash_arr, fbm, draw_scene_captions

_HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(os.path.dirname(_HERE), "timeline.json"), encoding="utf-8") as _f:
    _tl = json.load(_f)
CUES = _tl["cues"]
SC = _tl["scenes"]

L = 760.0
PANEL_X0, PANEL_X1 = 1760.0, 3080.0     # the demo window (right column)
PANEL_Y0, PANEL_Y1 = 560.0, 1600.0
HEAD_X = L
HEAD_Y = 820.0


def _phase(t, t_in, t_out, fin=0.7, fout=0.6):
    return smooth(seg(t, t_in, t_in + fin)) * (1.0 - smooth(seg(t, t_out - fout, t_out)))


def _headline(c, index, title, lead, alpha, dy):
    """Left column: index, title, and a one-line lead."""
    c.sprite(f"0{index}", HEAD_X, HEAD_Y - 150 + dy, 30, GREEN, "mono", 400, anchor="ls", opacity=alpha)
    c.sprite(title, HEAD_X, HEAD_Y + dy, 128, WHITE, "display", 700, -0.035, anchor="ls", opacity=alpha)
    c.sprite(lead, HEAD_X, HEAD_Y + 96 + dy, 36, GRAY, "text", 500, anchor="ls", opacity=alpha)


def _demo_frame(c, alpha, title):
    hud_panel(c, PANEL_X0, PANEL_Y0, PANEL_X1, PANEL_Y1, alpha, r=22)
    # window chrome: three small dots + a title
    for k in range(3):
        c.circle(PANEL_X0 + 44 + k * 26, PANEL_Y0 + 44, 6, (60, 66, 58), alpha)
    c.sprite(title, PANEL_X0 + 150, PANEL_Y0 + 55, 24, GRAY, "mono", 400, anchor="ls", opacity=alpha)
    c.line((PANEL_X0, PANEL_Y0 + 88), (PANEL_X1, PANEL_Y0 + 88), (44, 48, 42), 2, alpha)


def _typed(text, t, t0, cps=34.0):
    """Characters of `text` visible at time t after typing starts at t0."""
    n = int(clamp01((t - t0) * cps / len(text) + 0.0) * len(text) + 0.999) if len(text) else 0
    return text[:max(0, min(len(text), n))]


def scene3(c, t, hero):
    q = {k: CUES[k] for k in ("3a", "3b", "3c", "3d", "3e", "3f")}
    S = SC["s3"]
    key_light(c, W0 / 2, 1000, 1500, 0.04, (78, 92, 70))
    dust(c, t, (0, 0, W0, 1700), n=220, seed=13.0, amount=0.16)

    ends = [q["3b"]["start"], q["3c"]["start"], q["3d"]["start"], q["3e"]["start"], q["3f"]["start"], S["end"]]
    starts = [S["start"]] + [e - 0.5 for e in ends[:-1]]
    # the first demo is on screen from the scene's first frame; the last is held through the cut
    phases = [_phase(t, starts[0], ends[0], fin=0.45)] + [_phase(t, a, b) for a, b in zip(starts[1:], ends[1:-1])]
    phases.append(_phase(t, starts[-1], S["end"] + 1.0))

    if phases[0] > 0.004:
        _demo_reasoning(c, t, q["3a"], phases[0])
    if phases[1] > 0.004:
        _demo_coding(c, t, q["3b"], phases[1])
    if phases[2] > 0.004:
        _demo_vision(c, t, q["3c"], phases[2])
    if phases[3] > 0.004:
        _demo_writing(c, t, q["3d"], phases[3])
    if phases[4] > 0.004:
        _demo_analysis(c, t, q["3e"], phases[4])
    if phases[5] > 0.004:
        _demo_action(c, t, q["3f"], phases[5])

    draw_scene_captions(c, q.values(), t)
    return None


# ----------------------------------------------------------------------------- 1. reasoning
def _demo_reasoning(c, t, q, alpha):
    dy = (1.0 - ease_out(seg(t, q["start"] - 0.5, q["start"] + 0.3))) * 30
    _headline(c, 1, "Reasoning", "Break it down. Test each step. Refine.", alpha, dy)
    _demo_frame(c, alpha, "reasoning / step-by-step")

    t0 = q["start"] + 0.6
    steps = ("Read the problem", "List what is known", "Choose an approach", "Test the result", "Refine and answer")
    for i, s in enumerate(steps):
        u = ease_out(seg(t, t0 + i * 0.95, t0 + i * 0.95 + 0.5))
        y = PANEL_Y0 + 150 + i * 180 + (1 - u) * 20
        x = PANEL_X0 + 70
        c.rrect(x, y, PANEL_X1 - 60, y + 120, 14, (20, 23, 20), alpha * u)
        # step number in a ring
        c.arc(x + 62, y + 60, 30, 0, 360, (70, 78, 64), 3, alpha * u)
        c.sprite(f"{i + 1}", x + 62, y + 60 + 2, 28, WHITE, "mono", 400, anchor="cm", opacity=alpha * u)
        c.sprite(s, x + 120, y + 74, 34, WHITE if i % 2 == 0 else GRAY, "text", 500, anchor="ls", opacity=alpha * u)
        # the check arrives a beat after the step
        done = ease_out_back(seg(t, t0 + i * 0.95 + 0.55, t0 + i * 0.95 + 0.9))
        if done > 0.05:
            cx, cy = PANEL_X1 - 110, y + 60
            r = 22 * done
            c.circle(cx, cy, r, GREEN, alpha, fill=False, width=3)
            c.line((cx - 10, cy + 1), (cx - 2, cy + 9), GREEN, 4, alpha)
            c.line((cx - 2, cy + 9), (cx + 12, cy - 9), GREEN, 4, alpha)


def ease_out_back(x, s=1.2):
    x = clamp01(x)
    return 1 + (s + 1) * (x - 1) ** 3 + s * (x - 1) ** 2


# ----------------------------------------------------------------------------- 2. coding
CODE_A = [
    ("def", " median(xs):"),
    ("    ", "if not xs:"),
    ("        ", "return None"),
    ("    ", "s = sorted(xs)"),
    ("    ", "n = len(s)"),
    ("    ", "return s[n // 2]"),
]
CODE_B = [
    ("    ", "m = n // 2"),
    ("    ", "return (s[m - 1] + s[m]) / 2"),
]


def _demo_coding(c, t, q, alpha):
    dy = (1.0 - ease_out(seg(t, q["start"] - 0.5, q["start"] + 0.3))) * 30
    _headline(c, 2, "Coding", "Write it. Break it. Fix it. Ship it.", alpha, dy)
    _demo_frame(c, alpha, "median.py  -  python")

    t0 = q["start"] + 0.7
    x = PANEL_X0 + 70
    y = PANEL_Y0 + 150
    kw, plain, green = (190, 200, 180), (150, 156, 148), GREEN
    # a bug: the median of an even-length list is wrong
    lines = CODE_A
    typed = int(clamp01((t - t0) / 4.6) * sum(len(a) + len(b) for a, b in lines))
    cx, cy = x, y
    for a, b in lines:
        n = len(a) + len(b)
        shown = min(n, typed)
        typed -= n
        if shown <= 0:
            break
        if shown >= len(a):
            c.sprite(a, cx, cy, 30, kw, "mono", 400, anchor="ls", opacity=alpha)
            c.sprite(b[: shown - len(a)], cx + c.sprite_len(a, 30, key="mono"), cy, 30, plain, "mono", 400, anchor="ls",
                     opacity=alpha)
        else:
            c.sprite(a[:shown], cx, cy, 30, kw, "mono", 400, anchor="ls", opacity=alpha)
        cy += 46

    # the test runs and fails
    ty = PANEL_Y0 + 520
    test_a = alpha * smooth(seg(t, t0 + 5.2, t0 + 5.6))
    if test_a > 0.004:
        c.line((x, ty - 30), (PANEL_X1 - 60, ty - 30), (44, 48, 42), 2, test_a)
        c.sprite("pytest  test_median.py", x, ty + 20, 26, GRAY, "mono", 400, anchor="ls", opacity=test_a)
        fail = smooth(seg(t, t0 + 5.8, t0 + 6.2)) * (1.0 - smooth(seg(t, t0 + 8.6, t0 + 9.0)))
        if fail > 0.004:
            c.sprite("FAILED", x, ty + 66, 26, (255, 120, 90), "mono", 700, anchor="ls", opacity=alpha * fail)
            c.sprite("median([1, 2, 3, 4]) == 2.5   # got 3", x + 150, ty + 66, 26, (255, 160, 130), "mono", 400, anchor="ls",
                     opacity=alpha * fail)

    # the fix replaces the last line
    fix_t = t0 + 8.9
    fixed = seg(t, fix_t, fix_t + 0.4)
    if fixed > 0:
        # cover the old last line, then type the new two lines
        cy = y + 46 * 5
        c.rect(x - 6, cy - 34, PANEL_X1 - 50, cy + 14, (13, 14, 13), alpha)
        shown2 = int(clamp01((t - fix_t - 0.3) / 1.4) * sum(len(a) + len(b) for a, b in CODE_B))
        cy2 = cy
        for a, b in CODE_B:
            n = len(a) + len(b)
            s2 = min(n, shown2)
            shown2 -= n
            if s2 >= len(a):
                c.sprite(a, cx, cy2, 30, kw, "mono", 400, anchor="ls", opacity=alpha)
                c.sprite(b[: s2 - len(a)], cx + c.sprite_len(a, 30, key="mono"), cy2, 30, green, "mono", 400, anchor="ls",
                         opacity=alpha)
            else:
                c.sprite(a[:s2], cx, cy2, 30, kw, "mono", 400, anchor="ls", opacity=alpha)
            cy2 += 46

    # the test passes
    ok = smooth(seg(t, t0 + 12.2, t0 + 12.7))
    if ok > 0.004:
        c.rect(x - 6, ty + 36, PANEL_X1 - 50, ty + 86, (13, 14, 13), alpha)
        c.sprite("PASSED", x, ty + 66, 26, GREEN, "mono", 700, anchor="ls", opacity=alpha * ok)
        c.sprite("median([1, 2, 3, 4]) == 2.5", x + 150, ty + 66, 26, (170, 210, 80), "mono", 400, anchor="ls", opacity=alpha * ok)


# ----------------------------------------------------------------------------- 3. vision
DOC = ("INVOICE  4821", "Billed to: Northwind Studio", "Item            Qty      Amount",
       "Design system      1     4,800.00", "Implementation     1     6,200.00",
       "Support, 12 mo      1     1,500.00", "TOTAL                   12,500.00")


def _demo_vision(c, t, q, alpha):
    dy = (1.0 - ease_out(seg(t, q["start"] - 0.5, q["start"] + 0.3))) * 30
    _headline(c, 3, "Vision", "Read images, video and documents.", alpha, dy)
    _demo_frame(c, alpha, "document  -  scanned")

    t0 = q["start"] + 0.5
    # a document card
    dx0, dy0 = PANEL_X0 + 90, PANEL_Y0 + 130
    dx1, dy1 = dx0 + 640, dy0 + 700
    c.rrect(dx0, dy0, dx1, dy1, 10, (28, 30, 28), alpha)
    c.rrect(dx0, dy0, dx1, dy1, 10, (70, 76, 68), alpha, fill=False, width=2)
    for i, line in enumerate(DOC):
        c.sprite(line, dx0 + 44, dy0 + 84 + i * 84, 26, (196, 200, 194), "mono", 400 if i else 700, anchor="ls",
                 opacity=alpha)
    # the scan line travels down the page
    u = ease_io(seg(t, t0 + 0.2, t0 + 3.2))
    sy = lerp(dy0 + 10, dy1 - 10, u)
    c.line((dx0 + 12, sy), (dx1 - 12, sy), GREEN, 3, alpha, glow=0.35)
    # a tight glow that stays inside the document card (the light layer is occluded by the card)
    c.glow_disc((dx0 + dx1) / 2, sy, 170, GREEN, 0.16 * alpha, softness=0.7)
    # detected rows light up as the scan passes them
    for i in range(len(DOC)):
        row_y = dy0 + 84 + i * 84
        if sy > row_y - 30:
            c.rrect(dx0 + 20, row_y - 34, dx1 - 20, row_y + 12, 6, GREEN, alpha * 0.9, fill=False, width=2)

    # extracted structure appears on the right as JSON
    jx = dx1 + 60
    out = (("type", "invoice"), ("number", "4821"), ("client", "Northwind Studio"), ("items", 3), ("total", "12,500.00"))
    c.sprite("{", jx, PANEL_Y0 + 200, 30, GRAY, "mono", 400, anchor="ls", opacity=alpha * smooth(seg(t, t0 + 1.0, t0 + 1.4)))
    for i, (k, v) in enumerate(out):
        uu = ease_out(seg(t, t0 + 1.2 + i * 0.62, t0 + 1.6 + i * 0.62))
        y = PANEL_Y0 + 252 + i * 52
        c.sprite(f'"{k}":', jx + 34, y + (1 - uu) * 10, 28, (150, 200, 120), "mono", 400, anchor="ls", opacity=alpha * uu)
        vs = f'"{v}"' if isinstance(v, str) else str(v)
        c.sprite(vs, jx + 250, y + (1 - uu) * 10, 28, WHITE, "mono", 400, anchor="ls", opacity=alpha * uu)
    c.sprite("}", jx, PANEL_Y0 + 252 + len(out) * 52 + 4, 30, GRAY, "mono", 400, anchor="ls",
             opacity=alpha * smooth(seg(t, t0 + 1.2 + len(out) * 0.62, t0 + 1.6 + len(out) * 0.62)))


# ----------------------------------------------------------------------------- 4. writing
ROUGH = ("launch next week -", "glm 5.4 - loop transformer", "1M context, sees video -", "honest about limits,",
         "for builders + creators")
FINAL = ("GLM-5.4 arrives next week.", "Built on the Loop Transformer, with a one-million-token context and the",
         "ability to read video, it thinks before it answers, and it is honest about where it falls short.",
         "Made for the people who build.")


def _demo_writing(c, t, q, alpha):
    dy = (1.0 - ease_out(seg(t, q["start"] - 0.5, q["start"] + 0.3))) * 30
    _headline(c, 4, "Writing", "Rough ideas in. Clear copy out.", alpha, dy)
    _demo_frame(c, alpha, "draft.txt  -  rewrite")

    t0 = q["start"] + 0.6
    x = PANEL_X0 + 70
    # the rough notes, top half
    c.sprite("NOTES", x, PANEL_Y0 + 140, 24, DIM, "grotesk", 500, 0.16, anchor="ls", opacity=alpha)
    for i, line in enumerate(ROUGH):
        u = smooth(seg(t, t0 + i * 0.35, t0 + i * 0.35 + 0.4))
        c.sprite(line, x, PANEL_Y0 + 196 + i * 48, 28, (150, 156, 148), "mono", 400, anchor="ls", opacity=alpha * u)

    # a divider with an arrow: the rewrite
    dy_ = PANEL_Y0 + 470
    c.line((x, dy_), (PANEL_X1 - 60, dy_), (44, 48, 42), 2, alpha)
    ar = alpha * smooth(seg(t, t0 + 2.4, t0 + 2.9))
    if ar > 0.004:
        c.sprite("DRAFT", x, dy_ + 60, 24, GREEN, "grotesk", 500, 0.16, anchor="ls", opacity=ar)

    # the polished copy fades in line by line, replacing the notes
    for i, line in enumerate(FINAL):
        u = ease_out(seg(t, t0 + 2.9 + i * 0.75, t0 + 2.9 + i * 0.75 + 0.6))
        y = dy_ + 130 + i * 76 + (1 - u) * 14
        # wrap the long lines
        c.sprite(line, x, y, 34, WHITE if i in (0, 3) else GRAY, "text", 600 if i in (0, 3) else 500, anchor="ls",
                 opacity=alpha * u, clip=(x, y - 60, PANEL_X1 - 60, y + 30))


# ----------------------------------------------------------------------------- 5. analysis
def _demo_analysis(c, t, q, alpha):
    dy = (1.0 - ease_out(seg(t, q["start"] - 0.5, q["start"] + 0.3))) * 30
    _headline(c, 5, "Analysis", "Question the data. Find the signal.", alpha, dy)
    _demo_frame(c, alpha, "sample series  -  noisy, trending")   # illustrative data, labelled as such

    t0 = q["start"] + 0.5
    gx0, gy0 = PANEL_X0 + 110, PANEL_Y0 + 150
    gx1, gy1 = PANEL_X1 - 90, PANEL_Y1 - 130
    # axes
    c.line((gx0, gy0), (gx0, gy1), (60, 66, 58), 2, alpha)
    c.line((gx0, gy1), (gx1, gy1), (60, 66, 58), 2, alpha)
    for k in range(5):
        yy = lerp(gy1, gy0, k / 4.0)
        c.line((gx0, yy), (gx1, yy), (30, 34, 28), 1.5, alpha * 0.8)

    n = 46
    i = np.arange(n)
    xs = i / (n - 1.0)
    rng = np.random.default_rng(21)
    # a rising series with noise and a few outliers; `signal` is the shape actually drawn on screen
    signal = 0.22 + 0.46 * (np.exp(1.9 * xs) - 1.0) / (math.exp(1.9) - 1.0)
    noise = rng.normal(0, 0.045, n)
    ys = signal + noise
    # three deliberate outliers (a data-quality problem the demo "questions")
    ys[[9, 23, 37]] += np.array([0.17, -0.15, 0.19])
    appear = vseg(t, t0, t0 + 2.0)
    keep = i < appear * n
    px = gx0 + (gx1 - gx0) * xs
    py = gy1 - (gy1 - gy0) * ys
    for k in range(n):
        if keep[k]:
            c.circle(px[k], py[k], 9, (120, 150, 60), alpha * 0.85)
    # outliers are circled and questioned first
    for j, k in enumerate((9, 23, 37)):
        u = ease_out_back(seg(t, t0 + 2.3 + j * 0.4, t0 + 2.7 + j * 0.4))
        if u > 0.05:
            c.circle(px[k], py[k], 26 * u, (255, 150, 110), alpha, fill=False, width=3)
    # then the fitted curve is drawn through the clean points
    tu = ease_io(seg(t, t0 + 3.6, t0 + 4.9))
    if tu > 0.002:
        m = int(2 + tu * (n - 2))
        c.poly(np.stack([px[:m], gy1 - (gy1 - gy0) * signal[:m]], axis=1), GREEN, alpha, fill=False, width=5, closed=False)
    lab = alpha * smooth(seg(t, t0 + 4.4, t0 + 4.9))
    # the label is computed from the curve that is actually drawn, from its first to its last point
    mult = signal[-1] / signal[0]
    c.sprite(f"fitted trend: {mult:.1f}x across the series", gx1 - 20, gy0 + 40, 26, GREEN, "mono", 400, anchor="rs", opacity=lab)


def vseg(t, a, b):
    return float(np.clip((t - a) / (b - a), 0.0, 1.0))


# ----------------------------------------------------------------------------- 6. action
def _demo_action(c, t, q, alpha):
    dy = (1.0 - ease_out(seg(t, q["start"] - 0.5, q["start"] + 0.3))) * 30
    _headline(c, 6, "Action", "Plan. Run. Check. Finish.", alpha, dy)
    _demo_frame(c, alpha, "agent  -  tool loop")

    t0 = q["start"] + 0.6
    steps = (("plan", "list the files that need updating"),
             ("run", "python build.py"),
             ("check", "9 tests passed, 0 failed"),
             ("edit", "render/hero.py  +64  -12"),
             ("finish", "film.mp4  written to output/"))
    for i, (tool, detail) in enumerate(steps):
        u = ease_out(seg(t, t0 + i * 1.55, t0 + i * 1.55 + 0.5))
        y = PANEL_Y0 + 150 + i * 176 + (1 - u) * 18
        x = PANEL_X0 + 70
        # connector to the previous step
        if i:
            c.line((x + 60, y - 56), (x + 60, y - 6), (60, 66, 58), 2, alpha * u)
        # tool badge
        c.rrect(x, y, x + 190, y + 50, 10, (24, 28, 22), alpha * u)
        c.sprite(tool, x + 95, y + 34, 26, GREEN, "mono", 500, anchor="cm", opacity=alpha * u)
        c.sprite(detail, x + 220, y + 36, 30, WHITE if i == len(steps) - 1 else GRAY, "mono", 400, anchor="ls",
                 opacity=alpha * u)
        # a spinner that resolves into a tick
        spin_t = t0 + i * 1.55 + 0.5
        done = ease_out_back(seg(t, spin_t + 0.7, spin_t + 1.0))
        if done < 0.95 and t > spin_t:
            ang = (t - spin_t) * 420
            c.arc(PANEL_X1 - 110, y + 25, 16, ang, ang + 90, GREEN, 3, alpha)
        elif done > 0.05:
            cx, cy = PANEL_X1 - 110, y + 25
            c.circle(cx, cy, 20, GREEN, alpha, fill=False, width=3)
            c.line((cx - 9, cy + 1), (cx - 2, cy + 8), GREEN, 3.5, alpha)
            c.line((cx - 2, cy + 8), (cx + 10, cy - 8), GREEN, 3.5, alpha)
