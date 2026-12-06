"""Render the film: frames are rendered by a pool of workers and piped into ffmpeg.

Usage:
  python tools/render.py --w 3840 --out output/GLM-5.4_film_4K.mp4 [--workers 4] [--crf 16]
  python tools/render.py --w 1920 --out build/preview.mp4 [--t0 0 --t1 12]   # a short preview

Every frame is a pure function of its index, so workers can render in any order; the writer
re-assembles them in order and streams raw frames to the encoder.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from multiprocessing import Process, Queue

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "build"))


def worker(w, h, q_jobs, q_out):
    import numpy as np
    from render import film
    while True:
        job = q_jobs.get()
        if job is None:
            break
        f = job
        img = film.render(f, w, h)             # RGB uint8, (h, w, 3) - the canvas keeps channels in RGB order
        # Raw bytes only. The encoder reads rawvideo rgb24, so a PNG here would corrupt the stream
        # silently: ffmpeg has no header to check and would splice several PNGs into one "frame".
        q_out.put((f, np.ascontiguousarray(img).tobytes()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--w", type=int, default=3840)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 0))
    ap.add_argument("--crf", type=int, default=16)
    ap.add_argument("--t0", type=float, default=0.0)
    ap.add_argument("--t1", type=float, default=None)
    ap.add_argument("--audio", default=os.path.join(ROOT, "build", "audio", "mix_norm.wav"))
    ap.add_argument("--chunk", type=int, default=24)
    a = ap.parse_args()

    from render import film
    h = int(round(a.w * 9 / 16))
    f0 = int(round(a.t0 * film.FPS))
    f1 = film.N_FRAMES if a.t1 is None else int(round(a.t1 * film.FPS))
    n = f1 - f0
    os.makedirs(os.path.dirname(os.path.join(ROOT, a.out)) or ".", exist_ok=True)
    out_path = a.out if os.path.isabs(a.out) else os.path.join(ROOT, a.out)

    # The canvas stores channels in RGB order (see engine.py), so the encoder must be told rgb24.
    # Declaring bgr24 here silently swaps red and blue: #B6FF00 comes out as teal #00FFB6.
    cmd = ["ffmpeg", "-y", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{a.w}x{h}", "-r", str(film.FPS), "-i", "-",
           "-i", a.audio,
           "-map", "0:v:0", "-map", "1:a:0",
           "-c:v", "libx264", "-preset", "slow", "-crf", str(a.crf), "-pix_fmt", "yuv420p",
           "-x264-params", "keyint=60:min-keyint=30:scenecut=40",
           "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
           "-c:a", "aac", "-b:a", "320k", "-ar", "48000",
           "-shortest", "-movflags", "+faststart", out_path]
    enc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    q_jobs, q_out = Queue(), Queue()
    procs = [Process(target=worker, args=(a.w, h, q_jobs, q_out)) for _ in range(a.workers)]
    for p in procs:
        p.start()

    t_start = time.time()
    last_report = 0.0
    frame_bytes = a.w * h * 3
    next_out = f0
    pending = {}
    inflight = 0
    max_inflight = a.workers * 3
    jobs = iter(range(f0, f1))
    done = 0

    def submit():
        nonlocal inflight
        for f in jobs:
            q_jobs.put(f)
            inflight += 1
            if inflight >= max_inflight:
                break

    submit()
    while done < n:
        f, buf = q_out.get()
        inflight -= 1
        if len(buf) != frame_bytes:
            raise SystemExit(f"frame {f}: got {len(buf)} bytes, expected {frame_bytes} (raw RGB {a.w}x{h})")
        pending[f] = buf
        while next_out in pending:
            enc.stdin.write(pending.pop(next_out))
            next_out += 1
            done += 1
        submit()
        now = time.time()
        if now - last_report >= 5.0 or done == n:
            last_report = now
            el = now - t_start
            rate = done / el
            eta = (n - done) / max(rate, 1e-9)
            sys.stdout.write(f"\r{done}/{n} frames  {rate:.2f} f/s  elapsed {el / 60:.1f} min  eta {eta / 60:.1f} min   ")
            sys.stdout.flush()
    for _ in procs:
        q_jobs.put(None)
    for p in procs:
        p.join()
    enc.stdin.close()
    rc = enc.wait()
    print()
    if rc != 0:
        raise SystemExit(f"ffmpeg failed with code {rc}")
    print(f"wrote {out_path}  ({n} frames, {(time.time() - t_start) / 60:.1f} min)")


if __name__ == "__main__":
    main()
