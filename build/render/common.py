"""Shared building blocks for the film: captions, titles, particles, camera paths."""
import functools
import math
import os

import cv2
import numpy as np

from .engine import (ROOT, W0, H0, GREEN, WHITE, GRAY, DIM, FAINT, clamp01, lerp, seg, ease_io, ease_out,
                     ease_out5, ease_in, smooth, hash01)

SOURCE = "Source: docs.z.ai/guides/llm/glm-5.4"
CAPTION_Y = 1952.0          # baseline of the caption band
SAFE = 240.0               # left / right safe margin
TOP = 250.0                # top safe margin


# ----------------------------------------------------------------------------- deterministic noise
def hash_arr(idx, seed, k=0):
    """Vectorised deterministic hash -> float array in 0..1."""
    x = (idx.astype(np.uint64) * np.uint64(2654435761)
         + np.uint64(int(seed * 1000) + 0x9E3779B9) * np.uint64(k + 1)) | np.uint64(0)
    x = (x ^ (x >> 13)) * np.uint64(0x5BD1E995)
    x = x ^ (x >> 15)
    return (x & np.uint64(0xFFFFFF)).astype(np.float64) / float(0x1000000)


def fbm(t, seed=0.0, speed=1.0):
    """Smooth 1-D pseudo-noise in -1..1 (sum of incommensurate sines)."""
    return (math.sin(t * 1.7 * speed + seed) * 0.5 + math.sin(t * 2.9 * speed + seed * 1.7) * 0.3
            + math.sin(t * 4.3 * speed + seed * 2.3) * 0.2)


def vsmooth(x):
    """Vectorised smoothstep for numpy arrays (the engine's easing helpers are scalar only)."""
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def vseg(t, a, b):
    """Vectorised 0..1 progress of scalar t across [a, b]."""
    if b <= a:
        return 1.0 if t >= b else 0.0
    return np.clip((t - a) / (b - a), 0.0, 1.0)


# ----------------------------------------------------------------------------- text
def _caption_words(show):
    """'I am {GLM-5.4}, the flagship' -> [('I',0),('am',0),('GLM-5.4,',1),...].

    One entry per *displayed* word; punctuation that follows a keyword is glued to the word before
    it. Where the voice spells a name out loud ('G.L.M. 5.4'), several spoken words back a single
    displayed word - see SPOKEN_GROUPS.
    """
    raw, key = [], False
    for part in show.split("{"):
        if "}" in part:
            k, rest = part.split("}", 1)
            raw += [(w, True) for w in k.split(" ") if w]
            raw += [(w, False) for w in rest.split(" ") if w]
        else:
            raw += [(w, False) for w in part.split(" ") if w]
    out = []
    for w, k in raw:
        if out and w and not w[0].isalnum() and w[0] not in "$£€":
            out[-1] = (out[-1][0] + w, out[-1][1])
        else:
            out.append((w, k))
    return out


# Spoken words (voice track) that back ONE displayed word. Key = spoken words joined by spaces.
SPOKEN_GROUPS = (
    "G.L.M. 5.4",                      # "GLM-5.4"
    "G.L.M.",                          # "GLM"
    "Z dot A.I.",                      # "Z.ai"
    "twenty eight",                    # "28"
    "one hundred and twenty eight",    # "128"
)


def _align(words, timed):
    """Map each displayed word to the index of the spoken word where it starts.

    Walks both lists in order. When the upcoming spoken words form one of the known phrases
    (a name the voice spells out, or a number it says in words), that whole group of spoken
    words backs the next single displayed word - which therefore starts at the group's first word.
    """
    spoken = [w[2] for w in timed]
    starts, j = [], 0
    for _w, _k in words:
        starts.append(min(j, max(0, len(spoken) - 1)))
        step = 1
        for phrase in SPOKEN_GROUPS:
            toks = phrase.split(" ")
            if spoken[j: j + len(toks)] == toks:
                step = len(toks)
                break
        j += step
    return starts


def draw_caption(c, cue, t, alpha=1.0, size=52, y=CAPTION_Y):
    """Caption that tracks the narration: each word fades in as it is spoken, keywords in green."""
    if alpha <= 0.004:
        return
    words = _caption_words(cue["show"])
    timed = cue["words"]
    local = t - cue["start"]
    starts = _align(words, timed)
    widths = [c.sprite_len(w, size) for w, _ in words]
    space = c.sprite_len(" ", size) * 1.35
    total = sum(widths) + space * max(0, len(words) - 1)
    maxw = W0 - 2.0 * SAFE
    if total > maxw:
        # Too wide for one line: never shrink (the type would be unreadable on a phone) and never
        # let it run off the frame. Break it into two one-line captions at a word gap - at a sentence
        # end where one fits - and hand over from the first to the second when the voice reaches that
        # word (short crossfade), so the screen always carries a single line like every other caption.
        prefix = np.concatenate(([0.0], np.cumsum(widths) + space * np.arange(len(words))))
        full = prefix[-1] - space
        best_i, best_w = len(words) // 2, float("inf")
        for i in range(1, len(words)):
            w1 = prefix[i] - space                 # width of words[0:i]
            w2 = full - prefix[i]                  # width of words[i:]
            end = words[i - 1][0][-1]
            bonus = maxw if end in ".!?" else (0.5 * maxw if end in ":," else 0.0)
            if w1 <= maxw and w2 <= maxw and max(w1, w2) - bonus < best_w:
                best_w, best_i = max(w1, w2) - bonus, i
        t_hand = timed[starts[best_i]][0] if starts[best_i] < len(timed) else local
        lines = ((0, best_i, y, t_hand - 0.32), (best_i, len(words), y, None))
    else:
        lines = ((0, len(words), y, None),)
    for i0, i1, ly, t_out in lines:
        la = 1.0 if t_out is None else 1.0 - smooth((local - t_out) / 0.28)      # line alpha
        if la <= 0.004:
            continue
        total = sum(widths[i0:i1]) + space * max(0, i1 - i0 - 1)
        x = (W0 - total) / 2.0
        for i in range(i0, i1):
            w, key = words[i]
            tw = timed[starts[i]][0] if starts[i] < len(timed) else 0.0
            a = smooth((local - tw + 0.10) / 0.22)
            if a > 0.004:
                c.sprite(w, x, ly, size, GREEN if key else GRAY, "text", 500, anchor="ls", opacity=a * alpha * la)
            x += widths[i] + space

def caption_gate(cue, t, next_start=None):
    """Alpha envelope of a caption: holds to 0.35 s after the cue, clears in ~0.55 s, and always clears
    before the next cue's first word (0.06 s ahead), so two captions never share the screen."""
    end = cue["start"] + cue["dur"]
    hold, gone = end + 0.35, end + 0.9
    if next_start is not None:
        gone = min(gone, next_start - 0.12)
        hold = min(hold, gone - 0.3)
    return 1.0 - smooth(seg(t, hold, gone))


def draw_scene_captions(c, cues, t):
    """All captions of a scene with their gates; each clears before the following cue starts."""
    cues = list(cues)
    for cue, nxt in zip(cues, cues[1:] + [None]):
        draw_caption(c, cue, t, caption_gate(cue, t, nxt["start"] if nxt else None))


# ----------------------------------------------------------------------------- chapter marker and progress
HEADER_Y = 150.0             # baseline of the chapter label
RULE_Y = 196.0               # hairline under it
PROGRESS_Y = 2122.0          # film progress line, under the caption band


def scene_header(c, t, t_scene, index, title, alpha=1.0):
    """Chapter marker, top-left: on screen from the first frame of a scene (fade <= 0.25 s) with a rule
    that draws in from the left, so a hard cut lands on a composed, moving frame instead of black."""
    a = (0.7 + 0.3 * smooth((t - t_scene) / 0.25)) * alpha       # present at the cut, settled within 0.25 s
    if a <= 0.004:
        return
    u = ease_out(seg(t, t_scene, t_scene + 0.7))
    c.line((SAFE, RULE_Y), (SAFE + (W0 - 2.0 * SAFE) * u, RULE_Y), (58, 62, 56), 2, a)
    label = f"{index:02d}"
    c.sprite(label, SAFE, HEADER_Y, 28, GREEN, "mono", 500, 0.08, anchor="ls", opacity=a)
    x = SAFE + c.sprite_len(label, 28, key="mono", weight=500, tracking=0.08) + 28.0
    c.sprite(title.upper(), x, HEADER_Y, 26, GRAY, "mono", 500, 0.18, anchor="ls", opacity=a)


def film_progress(c, t, duration, alpha=1.0):
    """Thin line under the captions that fills across the whole film."""
    if alpha <= 0.004:
        return
    x0, x1 = SAFE, W0 - SAFE
    c.line((x0, PROGRESS_Y), (x1, PROGRESS_Y), (40, 44, 38), 2, alpha)
    u = clamp01(t / max(duration, 1e-6))
    if u > 0.002:
        c.line((x0, PROGRESS_Y), (x0 + (x1 - x0) * u, PROGRESS_Y), GREEN, 3, alpha * 0.85)


# ----------------------------------------------------------------------------- provider mark
PROVIDER_FILE = os.path.join(ROOT, "assets", "provider_logo.png")   # coverage mask from tools/make_provider_logo.py
PROVIDER_H = 72.0            # height of the mark, design px
PROVIDER_CY = 140.0          # vertical centre of the mark: the chapter label's line in the header band
PROVIDER_OPACITY = 1.0


@functools.lru_cache(maxsize=1)
def _provider_src():
    src = cv2.imread(PROVIDER_FILE, cv2.IMREAD_GRAYSCALE)
    if src is None:
        raise FileNotFoundError(f"provider logo missing: {PROVIDER_FILE} (built by tools/make_provider_logo.py)")
    return src


@functools.lru_cache(maxsize=4)
def _provider_mask(w, h):
    """Coverage mask of the provider mark resampled to (w, h) output px."""
    interp = cv2.INTER_AREA if w <= _provider_src().shape[1] else cv2.INTER_CUBIC
    return cv2.resize(_provider_src(), (w, h), interpolation=interp)


def provider_mark(c, alpha=1.0):
    """Provider logo in the header band, top-right: its right edge lines up with the end of the
    header rule and the progress line, and it is centred on the chapter label's line.

    The mark belongs to the provider of GLM-5.4; the model's developer is Z.ai."""
    if alpha <= 0.004:
        return
    src = _provider_src()
    h = max(1, int(round(PROVIDER_H * c.s)))
    w = max(1, int(round(h * src.shape[1] / src.shape[0])))
    x = W0 - SAFE - w / c.s
    y = PROVIDER_CY - PROVIDER_H / 2.0
    c.mask(_provider_mask(w, h), x, y, WHITE, PROVIDER_OPACITY * alpha, opaque=True)


def source_line(c, alpha, y=2058.0, text=SOURCE):
    if alpha > 0.004:
        c.sprite(text, SAFE, y, 26, DIM, "mono", 400, anchor="ls", opacity=alpha)


def scene_title(c, kicker, title, alpha, x=SAFE, y=470.0):
    """Green kicker above a large white title, left aligned."""
    if alpha <= 0.004:
        return
    c.sprite(kicker.upper(), x, y - 92, 28, GREEN, "grotesk", 500, 0.16, anchor="ls", opacity=alpha)
    c.sprite(title, x, y + 60, 92, WHITE, "display", 700, -0.022, anchor="ls", opacity=alpha)


# ----------------------------------------------------------------------------- light and particles
def dust(c, t, area, n=420, seed=5.0, amount=0.55, color=GREEN, speed=1.0, drift=(0.0, -10.0)):
    """Ambient drifting motes confined to `area` = (x0, y0, x1, y1). Never call over the caption band."""
    x0, y0, x1, y1 = area
    i = np.arange(n)
    w, h = x1 - x0, y1 - y0
    px = x0 + (w * hash_arr(i, seed, 1) + drift[0] * t * speed) % w
    py = y0 + (h * hash_arr(i, seed, 2) + drift[1] * t * speed) % h
    px = px + np.sin(t * 0.5 + hash_arr(i, seed, 3) * 6.28) * 14.0
    wt = (0.25 + 0.75 * hash_arr(i, seed, 4) ** 2) * (0.55 + 0.45 * np.sin(t * 1.6 + hash_arr(i, seed, 5) * 6.28))
    c.splat(px, py, wt, color, amount, core=0.6, glow=0.35, glow_sigma=4.5, glow2=0.10)


def key_light(c, cx, cy, r, amount, color=(70, 92, 14)):
    c.glow_disc(cx, cy, r, color, amount, softness=0.62)


def floor_grid(c, cam, alpha, color=(64, 84, 26), extent=34.0, step=2.0):
    """Receding perspective floor; brightest near the camera, fading with distance."""
    if alpha <= 0.004:
        return
    lim = np.arange(-extent, extent + step * 0.5, step)
    for x in lim:
        p, z = cam.project(np.array([[x, 0.0, -extent], [x, 0.0, extent]]))
        if p[1][1] > cam.cy:
            c.line(p[0], p[1], color, 1.6, alpha * 0.85)
    for z in lim:
        p, zz = cam.project(np.array([[-extent, 0.0, z], [extent, 0.0, z]]))
        if p[1][1] > cam.cy:
            c.line(p[0], p[1], color, 1.4, alpha * 0.55)


# ----------------------------------------------------------------------------- HUD widgets
def hud_panel(c, x0, y0, x1, y1, alpha, r=18, accent=0.0):
    """Dark glass card with a hairline border and a lit top edge (accent = fraction lit)."""
    if alpha <= 0.004:
        return
    c.rrect(x0, y0, x1, y1, r, (13, 14, 13), 0.80 * alpha)
    c.rrect(x0, y0, x1, y1, r, (52, 56, 50), alpha, fill=False, width=2)
    if accent > 0.01:
        w = (x1 - x0 - 2 * r) * clamp01(accent)
        c.rect(x0 + r, y0, x0 + r + w, y0 + 4, GREEN, alpha)


def ring_gauge(c, cx, cy, r, frac, alpha, label="", sub="", width=10.0, color=GREEN):
    """Circular progress ring with a big number inside."""
    if alpha <= 0.004:
        return
    c.arc(cx, cy, r, 0, 360, (46, 50, 44), width, alpha)
    if frac > 0.002:
        c.arc(cx, cy, r, 90, 90 + 360 * clamp01(frac), color, width, alpha, glow=0.5)
    if label:
        c.sprite(label, cx, cy + 8, 110, WHITE, "display", 700, -0.03, anchor="cm", opacity=alpha)
    if sub:
        c.sprite(sub, cx, cy + 78, 26, GRAY, "text", 500, 0.12, anchor="cm", opacity=alpha)


def spec_row(c, x, y, label, value, alpha, unit="", w=760, value_color=WHITE):
    """Label on the left, value on the right, hairline underneath."""
    if alpha <= 0.004:
        return
    c.sprite(label, x, y, 34, GRAY, "text", 500, anchor="ls", opacity=alpha)
    vw = c.sprite(value, x + w, y + 10, 58, value_color, "display", 700, -0.02, anchor="rs", opacity=alpha)
    if unit:
        c.sprite(unit, x + w - vw - 14, y, 28, GRAY, "text", 500, anchor="rs", opacity=alpha)
    c.rect(x, y + 34, x + w, y + 36, (48, 52, 46), alpha)
