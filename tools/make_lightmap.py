"""Bake an equirectangular HDR 'studio' light map for the Blender hero shots.

Dark room + a few soft-box panels: a white key softbox in front, neon-green strips at the sides
and a faint glow behind. Only the glossy text reflects it, so the background stays matte black.

Usage: python make_lightmap.py -> assets/studio_lightmap.exr
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "build"))
import config  # noqa: E402

EW, EH = 2048, 1024
HEADROOM = 24  # PNG stores value / HEADROOM; the shader multiplies it back
GREEN = np.array([0.36, 1.0, 0.0])  # linear neon green (slightly purer than #B6FF00 so highlights stay green)


def panel(phi, theta, c_phi, c_theta, half_phi, half_theta, soft, intensity):
    """Soft-edged rectangular panel in angular coordinates (degrees in, 0..1 out)."""
    d_phi = np.abs(((phi - c_phi + 180.0) % 360.0) - 180.0)
    d_theta = np.abs(theta - c_theta)
    e_phi = np.clip((half_phi + soft - d_phi) / soft, 0, 1)
    e_theta = np.clip((half_theta + soft - d_theta) / soft, 0, 1)
    return e_phi * e_phi * (3 - 2 * e_phi) * e_theta * e_theta * (3 - 2 * e_theta) * intensity


def main():
    # Blender equirect mapping: u = 0.5 - atan2(y, x)/(2pi), v = 0.5 + asin(z)/pi, row 0 = top.
    u = (np.arange(EW) + 0.5) / EW
    v = 1.0 - (np.arange(EH) + 0.5) / EH
    phi = (0.5 - u) * 360.0           # azimuth: 0 = +X, 90 = +Y (behind text), -90 = -Y (camera side)
    theta = (v - 0.5) * 180.0         # elevation
    P, T = np.meshgrid(phi, theta)

    img = np.zeros((EH, EW, 3), np.float32)
    img += 0.004 + 0.008 * np.clip(T / 90.0, 0, 1)[..., None]                     # dim room gradient
    white = np.array([1.0, 1.0, 1.0], np.float32)
    # studio "horizon" behind the camera: near-black below, soft gray sky above, brighter to the right
    ramp = np.clip((P + 150.0) / 120.0, 0, 1) * 0.6 + 0.4
    front = panel(P, T, -90, 0, 70, 70, 30, 1.0)
    sky = np.clip((T - 3.0) / 6.0, 0, 1) * 0.5 + 0.045
    img += (front * sky * ramp)[..., None] * white
    strip = panel(P, T, -90, 2.0, 66, 0.7, 1.5, 1.0) * ramp                        # bright horizon line
    img += strip[..., None] * white * 6.0
    key = panel(P, T, -90, 36, 34, 4.5, 7, 1.0)                                    # white key softbox (catches top bevels)
    img += key[..., None] * white * 14.0
    fill = panel(P, T, -38, 2, 9, 26, 14, 1.0)                                    # tall soft fill (front-right)
    img += fill[..., None] * white * 0.9
    right = panel(P, T, 4, 10, 6, 30, 9, 1.0)                                     # neon green strip, right
    left = panel(P, T, 179, 8, 6, 30, 9, 1.0)                                     # neon green strip, left
    img += (right + left)[..., None] * GREEN * 4.0
    back = panel(P, T, 90, 16, 44, 20, 30, 1.0)                                    # green wash behind
    img += back[..., None] * GREEN * 1.4
    top = panel(P, T, 0, 84, 180, 5, 10, 1.0)                                      # faint ceiling
    img += top[..., None] * white * 0.5

    path = os.path.join(config.ASSETS, "studio_lightmap.png")
    # 16-bit linear PNG; the world shader multiplies it back by HEADROOM (keeps HDR range).
    p16 = np.clip(img / HEADROOM, 0, 1) * 65535.0
    cv2.imwrite(path, p16[..., ::-1].astype(np.uint16))
    print("wrote", path, os.path.getsize(path), "bytes; max %.2f (headroom %d)" % (img.max(), HEADROOM))


if __name__ == "__main__":
    main()
