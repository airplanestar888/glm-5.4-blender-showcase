"""Rendering engine for the GLM-5.4 showcase film.

Everything is authored in a 3840 x 2160 "design space" and scaled to the output size, so a 1080p
preview and the final 4K master come from exactly the same code.

Frame model
  canvas.img   uint8 RGB  - sharp layer: type, HUD, charts, panels
  canvas.fx   float32    - light behind the sharp layer (quarter resolution): haze, glows, particles
  canvas.fg   float32    - light in front of the sharp layer (dust, foreground bokeh)
  canvas.occ  uint8      - marks where the sharp layer is opaque, so light behind it is hidden
The two light layers are upsampled in float and added at the end, so soft gradients stay smooth.

Every frame is a pure function of time, so frames can be rendered in any order and in parallel.
"""
import functools
import math
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

cv2.setNumThreads(1)

W0, H0 = 3840, 2160
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FONT_DIR = os.path.join(ROOT, "assets", "fonts")
FONT_FILES = {
    # name: (file, default variation axes)
    "display": ("Inter-Variable.ttf", (32.0, 800.0)),   # (optical size, weight)
    "text": ("Inter-Variable.ttf", (14.0, 500.0)),
    "mono": ("JetBrainsMono-Variable.ttf", (400.0,)),
    "grotesk": ("SpaceGrotesk-Variable.ttf", (300.0,)),
}

# Palette, RGB 0-255
BLACK = (5, 5, 5)
GREEN = (182, 255, 0)
WHITE = (255, 255, 255)
GRAY = (150, 153, 150)
DIM = (104, 107, 104)
FAINT = (58, 60, 58)
PANEL = (12, 13, 12)
_LS = 255.0 * 256.0          # float light 1.0 -> 16-bit accumulator value


# ----------------------------------------------------------------------------- math helpers
def clamp01(x):
    return max(0.0, min(1.0, x))


def lerp(a, b, t):
    return a + (b - a) * t


def seg(t, a, b):
    """0..1 progress of t across the interval [a, b], clamped."""
    if b <= a:
        return 1.0 if t >= b else 0.0
    return clamp01((t - a) / (b - a))


def ease_io(x):
    x = clamp01(x)
    return 0.5 - 0.5 * math.cos(math.pi * x)


def ease_out(x):
    x = clamp01(x)
    return 1 - (1 - x) ** 3


def ease_out5(x):
    x = clamp01(x)
    return 1 - (1 - x) ** 5


def ease_in(x):
    x = clamp01(x)
    return x * x * x


def ease_out_back(x, s=1.2):
    x = clamp01(x)
    return 1 + (s + 1) * (x - 1) ** 3 + s * (x - 1) ** 2


def smooth(x):
    x = clamp01(x)
    return x * x * (3 - 2 * x)


def pulse(t, t0, attack, decay):
    """0 -> 1 -> 0 envelope starting at t0."""
    u = t - t0
    if u < 0:
        return 0.0
    if u < attack:
        return ease_out(u / attack)
    return math.exp(-(u - attack) / decay)


def col(c, alpha=1.0):
    """RGB tuple (0-255) scaled to 0..1 floats (the canvas stores channels in RGB order)."""
    return (float(c[0]) * alpha / 255.0, float(c[1]) * alpha / 255.0, float(c[2]) * alpha / 255.0)


def mixc(a, b, t):
    return tuple(int(round(lerp(a[i], b[i], t))) for i in range(3))


def hash01(*args):
    """Deterministic pseudo-random 0..1 from the given numbers (stateless, per frame)."""
    x = 0x9E3779B1
    for a in args:
        h = int(a * 1000.0) & 0xFFFFFFFF if isinstance(a, float) else int(a) & 0xFFFFFFFF
        x ^= ((x << 5) ^ (x >> 7) ^ (h * 0x85EBCA6B)) & 0xFFFFFFFF
        x &= 0xFFFFFFFF
    x ^= x >> 16
    x = (x * 0x7FEB352D) & 0xFFFFFFFF
    x ^= x >> 15
    return (x & 0xFFFFFF) / float(0x1000000)


# ----------------------------------------------------------------------------- fonts and sprites
class Sprite:
    """Pre-multiplied RGB + alpha sprite.
    (ox, oy) locate the left end of the baseline inside the sprite; adv is the advance width,
    cap the cap height (all in output pixels)."""

    __slots__ = ("rgb", "a", "w", "h", "ox", "oy", "adv", "cap")

    def __init__(self, rgb, a, ox, oy, adv, cap):
        self.rgb, self.a, self.ox, self.oy, self.adv, self.cap = rgb, a, ox, oy, adv, cap
        self.h, self.w = a.shape[:2]

    def recolor(self, color):
        """Copy of the sprite in a solid colour (same coverage)."""
        rgb = cv2.multiply(cv2.cvtColor(self.a, cv2.COLOR_GRAY2RGB), np.array(col(color), np.float32))
        return Sprite(np.clip(rgb + 0.5, 0, 255).astype(np.uint8), self.a, self.ox, self.oy, self.adv, self.cap)


def from_mask(a, color):
    """Coverage mask (uint8) + colour -> pre-multiplied sprite with a top-left anchor."""
    sp = Sprite(None, a, 0, a.shape[0], a.shape[1], a.shape[0])
    return sp.recolor(color)


@functools.lru_cache(maxsize=96)
def get_font(key, px, weight=None):
    fname, axes = FONT_FILES[key]
    font = ImageFont.truetype(os.path.join(FONT_DIR, fname), int(px))
    if weight is not None:
        if key in ("display", "text"):
            font.set_variation_by_axes([axes[0], weight])
        else:
            font.set_variation_by_axes([weight])
    return font


def layout_text(text, font, tracking):
    """Place glyphs one by one (PIL has no letter-spacing). Returns [(ch, pen_x)], total width."""
    items, pen = [], 0.0
    for ch in text:
        items.append((ch, pen))
        pen += font.getlength(ch) + tracking
    return items, (pen - tracking if items else 0.0)


@functools.lru_cache(maxsize=900)
def _text_sprite(text, key, px, color, weight, tracking):
    px = max(4, int(round(px)))
    ss = 2 if px < 160 else 1
    weight = weight if weight is not None else FONT_FILES[key][1][-1]
    font = get_font(key, px * ss, weight)
    items, width = layout_text(text, font, tracking * px * ss)
    asc, desc = font.getmetrics()
    cap = asc * 0.727 * ss
    pad = max(2, int(px * ss * 0.10))
    w = int(math.ceil(width)) + pad * 2 + 2
    h = asc + desc + pad * 2
    im = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(im)
    base = pad + asc
    for ch, x in items:
        if ch != " ":
            d.text((x + pad, base), ch, font=font, fill=255, anchor="ls")
    if ss == 2:
        w2, h2 = max(1, round(w / 2)), max(1, round(h / 2))
        im = im.resize((w2, h2), Image.LANCZOS)
        pad, base, width, cap = pad / 2.0, base / 2.0, width / 2.0, cap / 2.0
    a = np.ascontiguousarray(np.asarray(im, dtype=np.uint8))
    sp = Sprite(None, a, pad, base, width, cap)
    return sp.recolor(color)


def text_sprite(text, key, px, color=WHITE, weight=None, tracking=0.0):
    return _text_sprite(text, key, int(round(px)), tuple(int(c) for c in color), weight, round(tracking, 4))


def measure(text, key, px, tracking=0.0, weight=None):
    """Advance width of `text` set at px device pixels."""
    font = get_font(key, int(round(px)), weight)
    return layout_text(text, font, tracking * px)[1]


def wrap(text, key, size, max_w, scale, tracking=0.0, weight=None):
    """Greedy word wrap; sizes are design px, max_w is design px."""
    lines, cur = [], ""
    for word in text.split(" "):
        trial = (cur + " " + word) if cur else word
        if cur and measure(trial, key, size * scale, tracking, weight) / scale > max_w:
            lines.append(cur)
            cur = word
        else:
            cur = trial
    if cur:
        lines.append(cur)
    return lines


# ----------------------------------------------------------------------------- camera
class Cam:
    """Perspective camera orbiting a target. World: x right, y up, z towards the viewer."""

    def __init__(self, canvas, yaw=0.0, pitch=0.0, dist=20.0, target=(0.0, 0.0, 0.0), fov_deg=24.0,
                 cx=W0 / 2, cy=H0 / 2, roll=0.0):
        self.c = canvas
        self.yaw, self.pitch, self.dist = math.radians(yaw), math.radians(pitch), dist
        self.target = np.array(target, np.float64)
        self.cx, self.cy = cx, cy
        self.f = (W0 / 2) / math.tan(math.radians(fov_deg) / 2)   # focal length in design px
        view = np.array([math.sin(self.yaw) * math.cos(self.pitch), math.sin(self.pitch),
                         math.cos(self.yaw) * math.cos(self.pitch)])   # target -> camera (unit)
        fwd = -view
        right = np.cross(fwd, np.array([0.0, 1.0, 0.0]))
        right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        if roll:
            a = math.radians(roll)
            right, up = right * math.cos(a) + up * math.sin(a), -right * math.sin(a) + up * math.cos(a)
        self.R = np.stack([right, up, fwd])          # rows: camera axes in world space
        self.view, self.pos = view, self.target + self.dist * view

    def project(self, P):
        """(N,3) world points -> (N,2) design-space screen points and camera-space depth."""
        pc = (np.asarray(P, np.float64).reshape(-1, 3) - self.pos) @ self.R.T
        z = np.maximum(pc[:, 2], 1e-6)
        return np.stack([self.cx + self.f * pc[:, 0] / z, self.cy - self.f * pc[:, 1] / z], axis=1), z

    def px_per_unit(self, dist=None):
        return self.f / (self.dist if dist is None else dist)

    def line3(self, a, b, color, width=2.0, opacity=1.0, glow=0.0):
        """Straight world-space segment drawn as a screen line."""
        p, _ = self.project(np.stack([a, b]))
        self.c.line(p[0], p[1], color, width, opacity, glow)


# ----------------------------------------------------------------------------- canvas
class Canvas:
    def __init__(self, w, h, bg=BLACK, fx_div=None):
        self.w, self.h = int(w), int(h)
        self.s = self.h / float(H0)
        self.img = np.empty((self.h, self.w, 3), np.uint8)
        self.img[:] = bg
        self.d = fx_div or (4 if self.h >= 1080 else 2)
        self.fw, self.fh = self.w // self.d, self.h // self.d
        # light layers are 16-bit accumulators (1.0 = 255 * 256): integer adds are fast at 4K and the
        # extra 8 bits keep faint haze and gradients free of banding
        self.fx = np.zeros((self.fh, self.fw, 3), np.uint16)
        self.fg = np.zeros((self.fh, self.fw, 3), np.uint16)
        self.occ = None

    def _add_light(self, lay, f, tint):
        """Add a float field f (h, w) 0..1 tinted by RGB floats tint to a whole light layer."""
        v = (np.clip(f[..., None] * np.asarray(tint, np.float32) * _LS, 0, 65535.0) + 0.5).astype(np.uint16)
        cv2.add(lay, v, dst=lay)

    def _add_light_roi(self, lay, y0, y1, x0, x1, f, tint):
        roi = lay[y0:y1, x0:x1]
        v = (np.clip(f[..., None] * np.asarray(tint, np.float32) * _LS, 0, 65535.0) + 0.5).astype(np.uint16)
        cv2.add(roi, v, dst=roi)

    # -- low level blending (all uint8, all OpenCV so it stays fast at 4K)
    def _blend(self, x0, y0, m, color, opacity=1.0, opaque=False):
        """Blend coverage mask m (uint8, top-left at output px x0,y0) with a solid RGB colour."""
        x0, y0 = int(x0), int(y0)
        mh, mw = m.shape[:2]
        x1, y1 = min(self.w, x0 + mw), min(self.h, y0 + mh)
        x0c, y0c = max(0, x0), max(0, y0)
        if x1 <= x0c or y1 <= y0c or opacity <= 0.002:
            return
        m = m[y0c - y0: y1 - y0, x0c - x0: x1 - x0]
        if opacity < 1.0:
            m = cv2.multiply(m, opacity)
        roi = self.img[y0c:y1, x0c:x1]
        if opaque and opacity > 0.5:
            self._occlude(x0c, y0c, x1, y1, m)
        m3 = cv2.merge((m, m, m))
        inv = cv2.bitwise_not(m3)
        tmp = cv2.multiply(roi, inv, scale=1.0 / 255.0)
        cv2.multiply(m3, np.array(col(color), np.float32), dst=m3)
        cv2.add(tmp, m3, dst=roi)

    def _occlude(self, x0, y0, x1, y1, m):
        d = self.d
        if self.occ is None:
            self.occ = np.zeros((self.fh, self.fw), np.uint8)
        x0i, y0i, x1i, y1i = x0 // d, y0 // d, min(self.fw, -(-x1 // d)), min(self.fh, -(-y1 // d))
        if x1i <= x0i or y1i <= y0i:
            return
        small = cv2.resize(m, (x1i - x0i, y1i - y0i), interpolation=cv2.INTER_AREA)
        np.maximum(self.occ[y0i:y1i, x0i:x1i], small, out=self.occ[y0i:y1i, x0i:x1i])

    def mask(self, m, x, y, color, opacity=1.0, opaque=False):
        """Coverage mask (uint8, output px) with its top-left at design (x, y)."""
        self._blend(round(x * self.s), round(y * self.s), m, color, opacity, opaque)

    def _shape(self, bbox, draw, color, opacity, glow=0.0, opaque=False):
        x0, y0, x1, y1 = [int(round(v * self.s)) for v in bbox]
        x1, y1 = min(x1, self.w), min(y1, self.h)
        x0c, y0c = max(0, x0), max(0, y0)
        if x1 <= x0c or y1 <= y0c or opacity <= 0.002:
            return
        m = np.zeros((y1 - y0, x1 - x0), np.uint8)
        draw(m, x0, y0)
        self._blend(x0, y0, m, color, opacity, opaque)
        if glow > 0:
            self._glow_add(m, x0, y0, color, glow)

    # -- vector primitives (design units)
    def line(self, p0, p1, color, width=2.0, opacity=1.0, glow=0.0):
        w = max(1, int(round(width * self.s)))
        pad = width / 2 + 3
        bb = (min(p0[0], p1[0]) - pad, min(p0[1], p1[1]) - pad, max(p0[0], p1[0]) + pad, max(p0[1], p1[1]) + pad)

        def draw(img, ox, oy, scale=16):
            a = (int(round((p0[0] * self.s - ox) * scale)), int(round((p0[1] * self.s - oy) * scale)))
            b = (int(round((p1[0] * self.s - ox) * scale)), int(round((p1[1] * self.s - oy) * scale)))
            cv2.line(img, a, b, 255, max(1, int(round(w * scale / 16))), cv2.LINE_AA, shift=int(math.log2(scale)))

        self._shape(bb, draw, color, opacity, glow)

    def polyline(self, pts, color, width=2.0, opacity=1.0, closed=False, glow=0.0):
        pts = np.asarray(pts, np.float64).reshape(-1, 2)
        if len(pts) < 2:
            return
        self.poly(pts, color, opacity, False, width, glow, closed)

    def poly(self, pts, color, opacity=1.0, fill=True, width=2.0, glow=0.0, closed=True, opaque=False):
        pts = np.asarray(pts, np.float64).reshape(-1, 2)
        if len(pts) < 2:
            return
        w = max(1, int(round(width * self.s)))
        pad = (3 if fill else width / 2 + 3)
        lo, hi = pts.min(axis=0) - pad, pts.max(axis=0) + pad

        def draw(img, ox, oy, scale=16):
            p = np.round((pts * self.s - (ox, oy)) * scale).astype(np.int32)
            if fill:
                cv2.fillPoly(img, [p], 255, cv2.LINE_AA, shift=int(math.log2(scale)))
            else:
                cv2.polylines(img, [p], closed, 255, max(1, int(round(w * scale / 16))), cv2.LINE_AA,
                              shift=int(math.log2(scale)))

        self._shape((lo[0], lo[1], hi[0], hi[1]), draw, color, opacity, glow, opaque)

    def rect(self, x0, y0, x1, y1, color, opacity=1.0, fill=True, width=2.0, glow=0.0, opaque=False):
        self.poly([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], color, opacity, fill, width, glow, True, opaque)

    def circle(self, cx, cy, r, color, opacity=1.0, fill=True, width=2.0, glow=0.0):
        rr = r if fill else r + width / 2 + 3

        def draw(img, ox, oy, scale=16):
            cv2.circle(img, (int(round((cx * self.s - ox) * scale)), int(round((cy * self.s - oy) * scale))),
                       int(round(r * self.s * scale)), 255,
                       -1 if fill else max(1, int(round(width * self.s * scale / 16))), cv2.LINE_AA,
                       shift=int(math.log2(scale)))

        self._shape((cx - rr, cy - rr, cx + rr, cy + rr), draw, color, opacity, glow)
        if glow > 0:
            self.glow_disc(cx, cy, r * 1.5, color, glow)

    def arc(self, cx, cy, r, a0, a1, color, width=2.0, opacity=1.0, glow=0.0, steps=None):
        """Arc from a0 to a1 in degrees, counter-clockwise from +x (screen y is down)."""
        n = steps or max(8, int(abs(a1 - a0) / 3) + 1)
        ang = np.radians(np.linspace(a0, a1, n))
        self.poly(np.stack([cx + r * np.cos(ang), cy - r * np.sin(ang)], axis=1), color, opacity, False, width,
                  glow, False)

    def dashed(self, p0, p1, color, width=2.0, dash=14.0, gap=10.0, opacity=1.0, offset=0.0):
        p0, p1 = np.asarray(p0, np.float64), np.asarray(p1, np.float64)
        ln = float(np.linalg.norm(p1 - p0))
        if ln < 1e-6:
            return
        u = (p1 - p0) / ln
        pos = -offset % (dash + gap) - (dash + gap)
        while pos < ln:
            a, b = max(0.0, pos), min(ln, pos + dash)
            if b > a:
                self.line(p0 + u * a, p0 + u * b, color, width, opacity)
            pos += dash + gap

    @staticmethod
    def rrect_pts(x0, y0, x1, y1, r, n=10):
        r = max(0.0, min(r, (x1 - x0) / 2, (y1 - y0) / 2))
        pts = []
        for (cx, cy, a0) in ((x1 - r, y0 + r, -90), (x1 - r, y1 - r, 0), (x0 + r, y1 - r, 90), (x0 + r, y0 + r, 180)):
            for a in np.linspace(a0, a0 + 90, n, endpoint=False):
                pts.append((cx + r * math.cos(math.radians(a)), cy + r * math.sin(math.radians(a))))
        return pts

    def rrect(self, x0, y0, x1, y1, r, color, opacity=1.0, fill=True, width=2.0, glow=0.0, opaque=False):
        self.poly(self.rrect_pts(x0, y0, x1, y1, r), color, opacity, fill, width, glow, True, opaque)

    def panel(self, x0, y0, x1, y1, r=20, fill=PANEL, opacity=0.72, border=FAINT, bw=2.0, accent=None, glow=0.0):
        """Dark glass card with a hairline border. accent=(color, frac) draws a lit top edge."""
        self.rrect(x0, y0, x1, y1, r, fill, opacity)
        self.rrect(x0, y0, x1, y1, r, border, 1.0, fill=False, width=bw, glow=glow)
        if accent is not None and accent[1] > 0.001:
            w = (x1 - x0 - 2 * r) * clamp01(accent[1])
            self.rect(x0 + r, y0, x0 + r + w, y0 + max(3.0, bw), accent[0], 1.0)

    def brackets(self, x0, y0, x1, y1, length, color, width=2.0, opacity=1.0):
        """L-shaped corner ticks around a rectangle (viewfinder style)."""
        l = length
        for (cx, cy, sx, sy) in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
            self.line((cx, cy), (cx + sx * l, cy), color, width, opacity)
            self.line((cx, cy), (cx, cy + sy * l), color, width, opacity)

    def arrow_head(self, tip, direction, size, color, opacity=1.0):
        d = np.asarray(direction, np.float64)
        d /= np.linalg.norm(d) + 1e-9
        n = np.array([-d[1], d[0]])
        tip = np.asarray(tip, np.float64)
        self.poly([tip, tip - d * size + n * size * 0.5, tip - d * size - n * size * 0.5], color, opacity, True)

    def bar(self, x, y, w, h, frac, color, track=FAINT, opacity=1.0, glow=0.0):
        """Horizontal progress bar."""
        self.rect(x, y, x + w, y + h, track, opacity * 0.8)
        f = clamp01(frac)
        if f > 0:
            self.rect(x, y, x + max(h, w * f), y + h, color, opacity, glow=glow)

    # -- light layer (quarter resolution float)
    def _glow_add(self, m, x0, y0, color, amount):
        """Blurred coverage mask (output px at x0,y0) added to the light layer behind the sharp layer."""
        d = self.d
        x0i, y0i = x0 // d, y0 // d
        x1i, y1i = min(self.fw, -(-(x0 + m.shape[1]) // d)), min(self.fh, -(-(y0 + m.shape[0]) // d))
        if x1i <= x0i or y1i <= y0i or amount <= 0:
            return
        pad_y, pad_x = y0i * d - y0, x0i * d - x0
        mm = np.zeros((m.shape[0] - pad_y + d, m.shape[1] - pad_x + d), np.uint8)
        mm[-pad_y: m.shape[0] - pad_y, -pad_x: m.shape[1] - pad_x] = m
        small = cv2.resize(mm, (mm.shape[1] // d, mm.shape[0] // d), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        small = cv2.GaussianBlur(small, (0, 0), 1.0)[: y1i - y0i, : x1i - x0i]
        self._add_light_roi(self.fx, y0i, y1i, x0i, x1i, small, col(color, amount))

    def glow_disc(self, cx, cy, r, color, amount, softness=0.45, layer=None, power=2.0):
        """Soft radial light. r is the radius of the bright core; softness its falloff width."""
        lay = self.fx if layer is None else layer
        d = self.d
        cxp, cyp, rp = cx * self.s / d, cy * self.s / d, max(0.5, r * self.s / d)
        ext = 3.0 if power == 2.0 else 2.2
        x0, y0 = int(max(0, math.floor(cxp - rp * ext))), int(max(0, math.floor(cyp - rp * ext)))
        x1, y1 = int(min(self.fw, math.ceil(cxp + rp * ext))), int(min(self.fh, math.ceil(cyp + rp * ext)))
        if x1 <= x0 or y1 <= y0 or amount <= 0:
            return
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        rr = np.sqrt((xx + 0.5 - cxp) ** 2 + (yy + 0.5 - cyp) ** 2) / rp
        self._add_light_roi(lay, y0, y1, x0, x1, np.exp(-0.5 * (rr / softness) ** power), col(color, amount))

    def bokeh(self, cx, cy, r, color, amount, layer=None):
        """Out-of-focus highlight: flat disc, soft edge, slightly brighter rim."""
        lay = self.fg if layer is None else layer
        d = self.d
        cxp, cyp, rp = cx * self.s / d, cy * self.s / d, max(1.0, r * self.s / d)
        x0, y0 = int(max(0, math.floor(cxp - rp))), int(max(0, math.floor(cyp - rp)))
        x1, y1 = int(min(self.fw, math.ceil(cxp + rp) + 1)), int(min(self.fh, math.ceil(cyp + rp) + 1))
        if x1 <= x0 or y1 <= y0 or amount <= 0 or rp < 1.2:
            return
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        rr = np.sqrt((xx + 0.5 - cxp) ** 2 + (yy + 0.5 - cyp) ** 2) / rp
        prof = np.clip((1.0 - rr) / 0.35, 0, 1)
        prof = prof * prof * (3 - 2 * prof) * (0.55 + 0.6 * rr ** 3)
        self._add_light_roi(lay, y0, y1, x0, x1, prof, col(color, amount))

    def splat(self, px, py, w, color, amount=1.0, layer=None, core=0.7, glow=0.0, glow_sigma=5.0, glow2=0.0):
        """Additive splat of points given in design-space coordinates.

        Each point lands as a small round dot (core sigma in light-layer cells). `glow` adds a wider
        halo (sigma glow_sigma) and `glow2` a very wide haze, all in proportion to the dot weight."""
        lay = self.fx if layer is None else layer
        d = self.d
        x = px * self.s / d - 0.5
        y = py * self.s / d - 0.5
        ok = (x >= 0) & (y >= 0) & (x <= self.fw - 1.01) & (y <= self.fh - 1.01) & (w > 0)
        if not ok.any() or amount <= 0:
            return
        x, y, w = x[ok], y[ok], w[ok]
        xi, yi = x.astype(np.int32), y.astype(np.int32)
        fx, fy = (x - xi).astype(np.float32), (y - yi).astype(np.float32)
        idx = yi * self.fw + xi
        n = self.fw * self.fh
        f = (np.bincount(idx, weights=w * (1 - fx) * (1 - fy), minlength=n)
             + np.bincount(idx + 1, weights=w * fx * (1 - fy), minlength=n)
             + np.bincount(idx + self.fw, weights=w * (1 - fx) * fy, minlength=n)
             + np.bincount(idx + self.fw + 1, weights=w * fx * fy, minlength=n)).reshape(self.fh, self.fw).astype(np.float32)
        if core > 0.05:
            f = cv2.GaussianBlur(f, (0, 0), core)
        rgb = col(color, amount)
        self._add_light(lay, f, rgb)
        if glow > 0:
            self._add_light(lay, cv2.GaussianBlur(f, (0, 0), glow_sigma), tuple(v * glow for v in rgb))
        if glow2 > 0:
            self._add_light(lay, cv2.GaussianBlur(f, (0, 0), glow_sigma * 4), tuple(v * glow2 for v in rgb))

    def beam(self, p0, p1, w0, w1, color, amount, layer=None):
        """Soft volumetric shaft from p0 (width w0) to p1 (width w1)."""
        d = self.d
        dirv = np.array(p1) - np.array(p0)
        ln = np.hypot(*dirv) + 1e-6
        nrm = np.array([-dirv[1], dirv[0]]) / ln
        quad = np.array([np.array(p0) - nrm * w0 / 2, np.array(p1) - nrm * w1 / 2,
                         np.array(p1) + nrm * w1 / 2, np.array(p0) + nrm * w0 / 2]) * self.s / d
        x0, y0 = np.floor(quad.min(axis=0) - 2).astype(int)
        x1, y1 = np.ceil(quad.max(axis=0) + 2).astype(int)
        x0c, y0c, x1c, y1c = max(0, x0), max(0, y0), min(self.fw, x1), min(self.fh, y1)
        if x1c <= x0c or y1c <= y0c:
            return
        m = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillPoly(m, [np.round((quad - (x0, y0)) * 16).astype(np.int32)], 255, cv2.LINE_AA, shift=4)
        f = cv2.GaussianBlur(m.astype(np.float32) / 255.0, (0, 0), max(0.8, max(w0, w1) * self.s / d * 0.25))
        f = f[y0c - y0: y1c - y0, x0c - x0: x1c - x0]
        lay = self.fx if layer is None else layer
        self._add_light_roi(lay, y0c, y1c, x0c, x1c, f, col(color, amount))

    # -- sprites
    def paste(self, sp, x, y, opacity=1.0, anchor="ls", glow=0.0, clip=None, opaque=False):
        """Composite a Sprite at design (x, y) and return its advance width in design px.

        anchor: horizontal l/c/r + vertical s (baseline), t (top of cap), m (middle of cap),
        b (bottom of the glyph box).
        """
        if opacity <= 0.003:
            return sp.adv / self.s
        s = self.s
        adv = sp.adv / s
        if anchor[0] == "c":
            x -= adv / 2
        elif anchor[0] == "r":
            x -= adv
        cap = sp.cap / s
        if anchor[1] == "t":
            y += cap
        elif anchor[1] == "m":
            y += cap / 2
        elif anchor[1] == "b":
            y += (sp.h - sp.oy) / s
        px = int(round(x * s)) - int(round(sp.ox))
        py = int(round(y * s)) - int(round(sp.oy))
        return self.paste_px(sp, px, py, opacity, glow, clip, opaque)

    def paste_px(self, sp, px, py, opacity=1.0, glow=0.0, clip=None, opaque=False):
        """Composite a Sprite with its top-left at output pixel (px, py)."""
        px, py = int(px), int(py)
        x0c, y0c, x1c, y1c = max(0, px), max(0, py), min(self.w, px + sp.w), min(self.h, py + sp.h)
        if clip is not None:
            x0c, x1c = max(x0c, int(round(clip[0] * self.s))), min(x1c, int(round(clip[2] * self.s)))
            y0c, y1c = max(y0c, int(round(clip[1] * self.s))), min(y1c, int(round(clip[3] * self.s)))
        if x1c <= x0c or y1c <= y0c or opacity <= 0.003:
            return sp.adv / self.s
        a = sp.a[y0c - py: y1c - py, x0c - px: x1c - px]
        rgb = sp.rgb[y0c - py: y1c - py, x0c - px: x1c - px]
        if opacity < 1.0:
            a = cv2.multiply(a, opacity)
            rgb = cv2.multiply(rgb, opacity)
        roi = self.img[y0c:y1c, x0c:x1c]
        a3 = cv2.merge((a, a, a))
        tmp = cv2.multiply(roi, cv2.bitwise_not(a3), scale=1.0 / 255.0)
        cv2.add(tmp, rgb, dst=roi)
        if opaque and opacity > 0.5:
            self._occlude(x0c, y0c, x1c, y1c, a)
        if glow > 0:
            d = self.d
            x0, y0 = x0c // d, y0c // d
            x1, y1 = min(self.fw, (x1c + d - 1) // d), min(self.fh, (y1c + d - 1) // d)
            if x1 > x0 and y1 > y0:
                sub = rgb[max(0, y0 * d - y0c): max(0, y1 * d - y0c), max(0, x0 * d - x0c): max(0, x1 * d - x0c)]
                small = cv2.resize(sub, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
                self._add_light_roi(self.fx, y0, y1, x0, x1, cv2.GaussianBlur(small, (0, 0), 1.0), col(WHITE, glow))
        return sp.adv / self.s

    def sprite(self, text, x, y, size, color=WHITE, key="text", weight=None, tracking=0.0, opacity=1.0,
               anchor="ls", glow=0.0, clip=None, opaque=False):
        """Draw a line of text (size in design px). Returns its advance width in design px."""
        if opacity <= 0.003 or not text:
            return 0.0
        sp = text_sprite(text, key, size * self.s, color, weight, tracking)
        return self.paste(sp, x, y, opacity, anchor, glow, clip, opaque)

    def sprite_len(self, text, size, weight=None, key="text", tracking=0.0):
        """Advance width of `text` set at `size` design px (no drawing)."""
        if not text:
            return 0.0
        return measure(text, key, size * self.s, weight=weight, tracking=tracking) / self.s

    # -- finishing
    def vignette_map(self, strength=0.42, power=1.6):
        return _vignette(self.w, self.h, round(strength, 3), power)

    def composite(self, grain=2, frame=0, vignette=0.42):
        """Upsample both light layers, add them to the sharp layer, apply vignette and grain."""
        if self.occ is not None:
            k = 255 - self.occ
            self.fx = cv2.multiply(self.fx, cv2.merge((k, k, k)), dtype=cv2.CV_16U, scale=1.0 / 255.0)
        up = cv2.resize(self.fx, (self.w, self.h), interpolation=cv2.INTER_CUBIC)
        cv2.add(up, cv2.resize(self.fg, (self.w, self.h), interpolation=cv2.INTER_CUBIC), dst=up)
        cv2.add(self.img, cv2.convertScaleAbs(up, alpha=1.0 / 256.0), dst=self.img)
        del up
        if vignette > 0:
            cv2.multiply(self.img, _vignette(self.w, self.h, round(vignette, 3), 1.6), dst=self.img,
                         scale=1.0 / 255.0)
        if grain:
            pos, neg, oh, ow = _grain_bank(self.w, self.h, grain)
            i = frame % pos.shape[0]
            ox, oy = int(hash01(frame, 11) * ow), int(hash01(frame, 12) * oh)
            sl = (slice(oy, oy + self.h // 2), slice(ox, ox + self.w // 2))
            p3 = cv2.merge((pos[i][sl], pos[i][sl], pos[i][sl]))
            n3 = cv2.merge((neg[i][sl], neg[i][sl], neg[i][sl]))
            p3 = cv2.resize(p3, (self.w, self.h), interpolation=cv2.INTER_LINEAR)
            n3 = cv2.resize(n3, (self.w, self.h), interpolation=cv2.INTER_LINEAR)
            cv2.add(self.img, p3, dst=self.img)
            cv2.subtract(self.img, n3, dst=self.img)
        return self.img


@functools.lru_cache(maxsize=6)
def _vignette(w, h, strength, power):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx / w - 0.5) * 2
    ny = (yy / h - 0.5) * 2
    r = np.sqrt(nx * nx * (0.62 + 0.38 * ny * ny) + ny * ny) / math.sqrt(2.0)
    v = 1.0 - strength * np.clip(r, 0, 1) ** power
    return np.ascontiguousarray(np.repeat((v * 255 + 0.5).astype(np.uint8)[:, :, None], 3, axis=2))


@functools.lru_cache(maxsize=2)
def _grain_bank(w, h, amp, n=8, margin=8):
    """n pre-rolled signed film-grain tiles at half resolution, split into + and - planes."""
    rng = np.random.default_rng(99)
    H2, W2 = h // 2 + margin, w // 2 + margin
    pos = np.empty((n, H2, W2), np.uint8)
    neg = np.empty((n, H2, W2), np.uint8)
    for i in range(n):
        g = rng.integers(-amp, amp + 1, size=(H2, W2))
        pos[i] = np.maximum(g, 0)
        neg[i] = np.maximum(-g, 0)
    return pos, neg, margin, margin


# ----------------------------------------------------------------------------- procedural noise
@functools.lru_cache(maxsize=4)
def noise_tile(size=512, seed=7):
    """Tileable fractal value noise in 0..1 (sum of random-phase integer-frequency waves)."""
    rng = np.random.default_rng(seed)
    u = (np.arange(size) + 0.5) / size
    U, V = np.meshgrid(u, u)
    out = np.zeros((size, size), np.float32)
    amp = 1.0
    for octave in range(1, 8):
        k = 2 ** octave
        for _ in range(3):
            p, q = int(rng.integers(-k, k + 1)), int(rng.integers(1, k + 1))
            out += amp * np.sin(2 * math.pi * (p * U + q * V) + rng.random() * 6.283)
        amp *= 0.55
    out -= out.min()
    return out / out.max()


def noise_field(w, h, scale, ox, oy, rot=0.0, seed=7):
    """Sample the noise tile over a w x h grid with pixel scale, offset and rotation."""
    tile = noise_tile(512, seed)
    n = tile.shape[0]
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    c, s_ = math.cos(rot), math.sin(rot)
    u = (xs - w / 2) * c - (ys - h / 2) * s_
    v = (xs - w / 2) * s_ + (ys - h / 2) * c
    iu = (np.floor(u / scale + ox).astype(np.int64) % n)
    iv = (np.floor(v / scale + oy).astype(np.int64) % n)
    return tile[iv, iu]
