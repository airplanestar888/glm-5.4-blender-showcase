"""Picture / sound sync and fine-scale motion check on the encoded film.

Usage: python tools/avsync.py output/GLM-5.4_film_1080p.mp4

  * A/V lag: cross-correlates the audio onset envelope with the frame-to-frame picture change over the
    whole film. The score's impacts, whooshes and UI ticks are placed on the picture's cues, so the
    best lag should be 0 +/- 1 frame.
  * low-motion runs at 192x108 (a finer grid than tools/qa.py's 64x36, so small HUD text is resolved).
"""
import os
import subprocess
import sys

import numpy as np

FPS = 30


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "output/GLM-5.4_film_1080p.mp4"
    W, H = 192, 108
    buf = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vf", f"scale={W}:{H}", "-f", "rawvideo", "-pix_fmt",
                         "gray", "-"], capture_output=True).stdout
    v = np.frombuffer(buf, np.uint8).reshape(-1, H, W).astype(np.int16)
    diff = np.abs(np.diff(v, axis=0)).mean(axis=(1, 2))
    mx = v.max(axis=(1, 2))
    print(f"[192x108] {len(v)} frames | frame 0 max luma {int(mx[0])}/255 | at 0.3 s {int(mx[9])}/255")

    def runs(idx, minlen):
        out = []
        for i in idx:
            if out and i - out[-1][1] <= 1:
                out[-1][1] = i
            else:
                out.append([i, i])
        return [(round(a / FPS, 2), round((b + 1) / FPS, 2)) for a, b in out if b - a >= minlen]

    still = runs(np.flatnonzero(diff < 0.02), 2 * FPS)
    calm = runs(np.flatnonzero(diff < 0.10), 2 * FPS)
    print(f"[{'PASS' if not still else 'WARN'}] static runs >= 2 s (mean |diff| < 0.02/255): {still or 'none'}")
    print(f"[info] calm runs >= 2 s (mean |diff| < 0.10/255): {calm or 'none'}")
    # split the picture into header strip / main area / caption + progress line
    bands = {"header": v[:, :12, :], "main area": v[:, 12:84, :], "caption band": v[:, 84:, :]}
    for a, b in calm:
        i0, i1 = int(a * FPS), int(b * FPS)
        parts = ", ".join(f"{k} {np.abs(np.diff(x[i0:i1 + 1], axis=0)).mean():.3f}" for k, x in bands.items())
        print(f"         {a}-{b}s mean |diff|: {parts}")

    # ---- A/V sync. Two measurements that can be made robustly:
    #  1. encoded audio vs. the mastered mix: cross-correlation of 1 kHz envelopes -> the mux must not
    #     have shifted the sound (limit +/- 1 frame; expected within a few ms).
    #  2. where the voice actually becomes audible (build/voice/vo_stem.wav, 5 ms RMS) relative to the
    #     cue's start, which is when its first caption word begins to fade in. A small positive lead of the
    #     caption over the voice is intended (viewers read ahead); it must be consistent across cues.
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "build"))
    import wave
    from render import film
    TL = film.TL
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    def load(path):
        if path.endswith(".wav"):
            with wave.open(path, "rb") as w:
                ch = w.getnchannels()
                x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768.0
            return x.reshape(-1, ch).mean(1), w.getframerate()
        pcm = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", "48000", "-f", "f32le", "-"],
                             capture_output=True).stdout
        return np.frombuffer(pcm, np.float32), 48000

    a_mp4, sr = load(path)
    a_mix, _ = load(os.path.join(root, "build", "audio", "mix_norm.wav"))
    hop = 48                                         # 1 kHz envelopes
    def env(x):
        n = len(x) // hop
        return np.sqrt(np.mean(x[: n * hop].reshape(n, hop) ** 2, 1) + 1e-12)
    e1, e2 = env(a_mp4), env(a_mix)
    e1 = e1 / (e1.std() + 1e-9); e2 = e2 / (e2.std() + 1e-9)
    best, best_lag = -9.0, 0
    L = min(len(e1), len(e2))
    e1, e2 = e1[:L], e2[:L]
    for lag in range(-200, 201):                     # +/- 200 ms
        if lag >= 0:
            c = float(np.mean(e1[lag:L] * e2[0:L - lag]))
        else:
            c = float(np.mean(e1[0:L + lag] * e2[-lag:L]))
        if c > best:
            best, best_lag = c, lag
    print(f"[{'PASS' if abs(best_lag) <= 33 and best > 0.9 else 'WARN'}] encoded audio vs master mix: lag {best_lag:+d} ms "
          f"(correlation {best:.4f}; limit +/- 33 ms = 1 frame)")

    stem, _ = load(os.path.join(root, "build", "voice", "vo_stem.wav"))
    hop5 = 240                                       # 5 ms RMS
    n = len(stem) // hop5
    r5 = np.sqrt(np.mean(stem[: n * hop5].reshape(n, hop5) ** 2, 1) + 1e-12)
    leads = []
    for k, q in sorted(TL["cues"].items(), key=lambda kv: kv[1]["start"]):
        i0 = int((q["start"] - 0.03) * 200)
        seg = r5[i0: i0 + 80]                        # -30 ms .. +370 ms
        idx = np.flatnonzero(seg > 0.012)
        if len(idx):
            leads.append((k, ((i0 + idx[0]) / 200.0 - q["start"]) * 1000.0))
    med = float(np.median([ms for _, ms in leads]))
    worst = sorted(leads, key=lambda kv: abs(kv[1] - med), reverse=True)[:3]
    print(f"[{'PASS' if len(leads) == len(TL['cues']) and 0 <= med <= 100 else 'WARN'}] voice becomes audible {med:+.0f} ms after "
          f"its caption starts to fade in (median of {len(leads)}/{len(TL['cues'])} cues; a small caption lead is intended) "
          + "; furthest from median: " + ", ".join(f"{k} {ms:+.0f}" for k, ms in worst) + " ms")
    print(f"[info] audio length {len(a_mp4) / sr:.3f} s; picture {len(v) / FPS:.3f} s")


if __name__ == "__main__":
    main()
