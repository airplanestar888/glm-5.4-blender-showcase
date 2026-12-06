"""Create static font instances (variable fonts can't set weight inside Blender).

Usage: python make_static_fonts.py
"""
import os
import sys

from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "build"))
import config  # noqa: E402

TARGETS = [("Inter-Variable.ttf", "InterDisplay-ExtraBold.static.ttf", {"wght": 800, "opsz": 32}),
           ("Inter-Variable.ttf", "InterDisplay-Bold.static.ttf", {"wght": 700, "opsz": 32})]


def main():
    for src, dst, axes in TARGETS:
        src_path = os.path.join(config.FONT_DIR, src)
        font = TTFont(src_path)
        available = {a.axisTag: (a.minValue, a.defaultValue, a.maxValue) for a in font["fvar"].axes}
        chosen = {k: v for k, v in axes.items() if k in available}
        print(src, "axes:", available, "-> instantiating", chosen)
        inst = instantiateVariableFont(font, chosen, inplace=False)
        out_path = os.path.join(config.FONT_DIR, dst)
        inst.save(out_path)
        print("  wrote", out_path, os.path.getsize(out_path), "bytes")


if __name__ == "__main__":
    main()
