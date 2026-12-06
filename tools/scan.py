"""Scan every frame of the film for empty or frozen pictures, without encoding.

Usage: python tools/scan.py            (renders all frames at 384x216 with a pool of workers)

The design space is scaled to the output size, so a low-resolution render is the composed picture.
Reports, from the same numbers the encoded-file QA uses (luma 0-255):
  * near-empty frames          (max luma < 12)                 - the picture must never be blank
  * luminance around each scene cut                            - no dip to black through a cut
  * static runs (>= 2 s with ~no change)                       - the picture must keep moving
  * caption overlap             (two captions on screen at once) - checked analytically per frame
Exit code is non-zero if any of the first three checks fail.
"""
import os
import sys
from multiprocessing import Pool

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "build"))

W, H = 384, 216


def _luma(frame):
    from render import film
    return film.render(frame, W, H)[..., 1].astype(np.uint8)      # green channel: luma for a white/green palette


def _caption_count(t):
    """How many captions are visible at time t (any word with alpha > 0.12)."""
    from render import film
    from render.engine import Canvas
    from render.common import draw_caption, caption_gate
    TL = film.TL
    seen = []
    original = Canvas.sprite

    def spy(self, text, x, y, size, *a, **k):
        if size == 52 and 1900 < y < 2000 and k.get("opacity", 1.0) > 0.12:
            seen.append(text)
        return original(self, text, x, y, size, *a, **k)

    Canvas.sprite = spy
    try:
        c = Canvas(1920, 1080)
        cues = sorted(TL["cues"].values(), key=lambda q: q["start"])
        for cue, nxt in zip(cues, cues[1:] + [None]):
            g = caption_gate(cue, t, nxt["start"] if nxt else None)
            if g > 0.004:
                draw_caption(c, cue, t, g)
    finally:
        Canvas.sprite = original
    return seen


def _captions(args):
    return args[0], _caption_count(args[1])


if __name__ == "__main__":
    import numpy as np
    from render import film
    from render.common import caption_gate
    TL = film.TL
    fps, N = film.FPS, film.N_FRAMES
    step = int(os.environ.get("SCAN_STEP", "1"))

    with Pool(int(os.environ.get("SCAN_WORKERS", "3"))) as pool:
        v = np.stack(pool.map(_luma, range(0, N, step), chunksize=48)).astype(int)
    mx, mean = v.max(axis=(1, 2)), v.mean(axis=(1, 2))

    def runs(idx):
        out = []
        for i in idx:
            if out and i - out[-1][1] <= 1:
                out[-1][1] = i
            else:
                out.append([i, i])
        return out

    fails = []
    empty = [(round(a * step / fps, 2), round((b + 1) * step / fps, 2)) for a, b in runs(np.flatnonzero(mx < 12))]
    print(f"frames scanned: {len(v)} of {N} (every {step})")
    print(f"[{'PASS' if not empty else 'FAIL'}] near-empty frames (max luma < 12/255): {empty or 'none'}")
    fails += [f"empty frames {e}" for e in empty]

    for key, s in TL["scenes"].items():
        b = int(round(s["start"] * fps / step))
        prof = [int(mx[i]) for i in range(max(0, b - 15 // step), min(len(mx), b + 31 // step), max(1, 3 // step))]
        dip = min(prof)
        print(f"[{'PASS' if dip >= 12 else 'FAIL'}] cut into {key} at {s['start']:.2f}s: max luma -0.5 s .. +1.0 s = {prof}")
        if dip < 12:
            fails.append(f"dip to black at cut into {key}")
    print(f"[info] first second, max luma every 0.1 s: {[int(mx[i]) for i in range(0, min(len(mx), 31 // step), max(1, 3 // step))]}"
          f"  (frame 0: {int(mx[0])})")

    diff = np.abs(np.diff(v, axis=0)).mean(axis=(1, 2))
    still = np.flatnonzero(diff < 0.02)
    long = [(round(a * step / fps, 2), round((b + 1) * step / fps, 2)) for a, b in runs(still) if (b - a) * step >= 2.0 * fps]
    print(f"[{'PASS' if not long else 'FAIL'}] static runs >= 2 s: {long or 'none'}   (frames with < 0.02 change: {(diff < 0.02).mean():.1%})")
    fails += [f"static run {s}" for s in long]

    # captions: one line at a time, at every 1/10 s
    times = [(i / 10.0, i / 10.0) for i in range(int(TL["duration"] * 10) + 1)]
    with Pool(3) as pool:
        res = pool.map(_captions, times, chunksize=200)
    overlaps = [(t, len(words)) for t, words in res if len(words) > 24]
    # more than 24 word sprites in the caption band means two captions at once (longest single line is 23 words)
    print(f"[{'PASS' if not overlaps else 'FAIL'}] captions: two on screen at once: {overlaps[:6] or 'none'}")
    fails += [f"caption overlap at {t}s" for t, _ in overlaps[:6]]
    on_screen = dict(res)
    none_in_cue = []
    for key, q in sorted(TL["cues"].items()):
        t_end = q["start"] + q["dur"] - 0.25                      # still shown just before the cue ends
        if not on_screen.get(round(t_end, 1), []):
            none_in_cue.append(key)
    print(f"[{'PASS' if not none_in_cue else 'WARN'}] caption present near the end of every cue: {'all' if not none_in_cue else none_in_cue}")

    print(f"\n{len(fails)} FAIL")
    for f in fails:
        print("  FAIL:", f)
    raise SystemExit(1 if fails else 0)
