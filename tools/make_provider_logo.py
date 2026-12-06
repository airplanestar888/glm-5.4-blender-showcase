"""Cut the provider logo out of its black background into a coverage mask.

The supplied picture is a white logo on a plain black square. This keeps its luminance as an
8-bit coverage mask (0 = transparent, 255 = solid) cropped to the mark, so the film can place
it at any size and tint it like any other sprite.

Usage: python tools/make_provider_logo.py <logo.jpeg>  -> assets/provider_logo.png
"""
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "build"))
import config  # noqa: E402


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    gray = cv2.imread(sys.argv[1], cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise SystemExit(f"cannot read {sys.argv[1]}")
    # JPEG ringing around the edges stays below about 16 levels of pure black and white: pull
    # those to the floor and the ceiling so only the real edge ramp is left.
    a = np.clip((gray.astype(np.float32) - 20.0) * (255.0 / 215.0), 0.0, 255.0)
    a = (a + 0.5).astype(np.uint8)
    ys, xs = np.where(a > 0)
    mask = np.ascontiguousarray(a[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1])
    path = os.path.join(config.ASSETS, "provider_logo.png")
    cv2.imwrite(path, mask)
    print(f"wrote {path}  {mask.shape[1]}x{mask.shape[0]} px, cropped from {gray.shape[1]}x{gray.shape[0]} "
          f"at x {xs.min()}, y {ys.min()}")


if __name__ == "__main__":
    main()
