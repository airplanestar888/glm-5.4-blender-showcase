"""Throughput test for the render pool (no encoder). Windows spawn needs a real file with a guard."""
import os
import sys
import time
from multiprocessing import Process, Queue

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "build"))


def worker(w, h, q_jobs, q_out):
    from render import film
    cv2 = __import__("cv2")
    while True:
        f = q_jobs.get()
        if f is None:
            break
        img = film.render(f, w, h)
        ok, buf = cv2.imencode(".png", img, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        q_out.put((f, len(buf.tobytes()) if ok else None))


def run(nw, frames, w=1920, h=1080):
    qj, qo = Queue(), Queue()
    ps = [Process(target=worker, args=(w, h, qj, qo)) for _ in range(nw)]
    for p in ps:
        p.start()
    t0 = time.time()
    for f in frames:
        qj.put(f)
    for _ in ps:
        qj.put(None)
    got = [qo.get()[0] for _ in frames]
    dt = time.time() - t0
    for p in ps:
        p.join()
    ok = sorted(got) == list(frames)
    print(f"workers={nw}: {len(frames)} frames in {dt:.1f}s = {len(frames) / dt:.2f} f/s  all received: {ok}")
    return len(frames) / dt


if __name__ == "__main__":
    frames = list(range(150, 270))
    for nw in (1, 2, 3):
        run(nw, frames)
