"""Hero wordmark look-dev: one 1080p sheet with four camera angles.

Usage: python tools/hero_test.py [out.png]
"""
import os
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "build"))
from render import engine as E  # noqa: E402
from render.hero import Hero  # noqa: E402

h = Hero()
print("text space", h.mask.shape, "contours", len(h.contours), "pts", sum(len(c) for c in h.contours),
      "cap", h.cap, "e", round(h.e, 3), "glyph bounds", [round(b) for b in h.glyph_bounds])
tiles = []
for yaw, pitch, dist, sweep, reveal in ((0, 6, 25.0, None, None), (30, 10, 25.0, None, None),
                                        (0, 6, 25.0, (0.5, 160, 25, 0.6), None), (-22, 14, 20.0, None, 0.62)):
    t0 = time.time()
    c = E.Canvas(1920, 1080)
    cam = E.Cam(c, yaw=yaw, pitch=pitch, dist=dist)
    t1 = time.time()
    bb = h.draw(c, cam, 1.0, sweep=sweep, reveal=reveal)
    t2 = time.time()
    img = c.composite(grain=2, frame=1)
    tiles.append(img[:, :, ::-1])
    print(f"yaw {yaw:+d} pitch {pitch}: hero {(t2 - t1) * 1000:.0f} ms, frame {(time.time() - t0) * 1000:.0f} ms, bbox",
          [round(v) for v in bb] if bb else None)
out = np.concatenate([np.concatenate(tiles[:2], axis=1), np.concatenate(tiles[2:], axis=1)], axis=0)
out = cv2.resize(out, (1920, 1080), interpolation=cv2.INTER_AREA)
cv2.imwrite(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "build", "preview", "hero_test.png"), out)
