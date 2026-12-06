"""Render stills from any scene at given times into one contact sheet.

Usage:
  python tools/stills.py scene1 2 5 8 11 15 19 22 --out build/preview/s1.png [--w 1280]
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "build"))

from render import engine as E  # noqa: E402
from render.hero import Hero  # noqa: E402

_hero = None


def render_frame(scene_fn, t, w, h):
    global _hero
    if _hero is None:
        _hero = Hero()
    c = E.Canvas(w, h)
    scene_fn(c, t, _hero)
    return c.composite(grain=2, frame=int(t * 30))


def sheet(frames, cols=3, tile_w=1280):
    imgs = []
    for label, img in frames:
        th = int(round(tile_w * img.shape[0] / img.shape[1]))
        im = cv2.resize(img, (tile_w, th), interpolation=cv2.INTER_AREA)
        cv2.putText(im, label, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 1, cv2.LINE_AA)
        imgs.append(im)
    rows = []
    for i in range(0, len(imgs), cols):
        row = imgs[i:i + cols]
        while len(row) < cols:
            row.append(np.zeros_like(imgs[0]))
        rows.append(np.concatenate(row, axis=1))
    return np.concatenate(rows, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("times", nargs="+", type=float)
    ap.add_argument("--out", required=True)
    ap.add_argument("--w", type=int, default=1280)
    ap.add_argument("--cols", type=int, default=3)
    a = ap.parse_args()
    mod = __import__("render." + a.scene, fromlist=[a.scene])
    fn = getattr(mod, a.scene)
    h = int(round(a.w * 9 / 16))
    frames = []
    for t in a.times:
        t0 = time.time()
        img = render_frame(fn, t, a.w, h)
        frames.append((f"t={t:.1f}s  ({(time.time() - t0) * 1000:.0f} ms)", img[:, :, ::-1]))
        print(f"t={t:.1f} ok")
    out = sheet(frames, a.cols, a.w)
    os.makedirs(os.path.dirname(os.path.join(ROOT, a.out)), exist_ok=True)
    cv2.imwrite(os.path.join(ROOT, a.out), out)
    print("wrote", a.out, out.shape)


if __name__ == "__main__":
    main()
