"""Engine smoke test: one 1080p frame exercising every primitive."""
import os, sys, time, math
import numpy as np, cv2
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "build"))
from render import engine as E

t0 = time.time()
c = E.Canvas(1920, 1080)
c.glow_disc(1920, 1000, 700, E.GREEN, 0.5, softness=0.6)
cam = E.Cam(c, yaw=30, pitch=18, dist=14, target=(0, 0, 0))
th = np.linspace(0, 2 * math.pi, 60, endpoint=False)
ring = np.stack([3.2 * np.cos(th), 3.2 * np.sin(th), np.zeros_like(th)], 1)
ring2 = ring + [0, 0, -1.2]
for a, b in zip(ring[:-1], ring[1:]):
    p, _ = cam.project(np.stack([a, b])); c.line(p[0], p[1], E.GREEN, 3, 1.0, glow=0.6)
for a, b in zip(ring2[:-1], ring2[1:]):
    p, _ = cam.project(np.stack([a, b])); c.line(p[0], p[1], (90, 126, 0), 2, 0.9)
rng = np.random.default_rng(3)
pts = rng.normal(size=(6000, 3)) * [3, 3, 3]
p, z = cam.project(pts)
c.splat(p[:, 0], p[:, 1], np.clip(2.2 - z / 14, 0.05, 1.0), E.GREEN, 0.9, glow_sigma=5, glow_gain=2.0)
c.beam((300, 0), (1500, 1080), 120, 520, (120, 200, 0), 0.25, noise=E.noise_field(c.fw, c.fh, 9, 3.0, 1.0))
c.sprite("GLM-5.4", 1920, 560, 300, E.WHITE, "display", 800, -0.02, anchor="ms", glow=0.25)
c.sprite("Intelligence isn't only about scale.", 240, 1900, 54, E.GRAY, "text", 500, anchor="ls")
c.sprite("128K", 240, 300, 96, E.GREEN, "grotesk", 300, anchor="ls")
c.sprite("def project(self, P):", 240, 420, 34, (190, 193, 190), "mono", 400, anchor="ls")
c.rrect(2300, 300, 3400, 900, 24, (14, 15, 14), 1.0)
c.rrect(2300, 300, 3400, 900, 24, (70, 72, 70), 1.0, fill=False, width=2)
c.rect(2300, 300, 2300 + 28, 300 + 6, E.GREEN, 1.0)
c.arc(2850, 600, 180, 0, 250, E.GREEN, 10)
c.arc(2850, 600, 180, 250, 360, (60, 62, 60), 3)
c.circle(2850, 600, 14, E.WHITE)
img = c.composite(grain=(2, np.random.default_rng(1)))
print("frame in %.0f ms" % ((time.time() - t0) * 1000))
cv2.imwrite(os.path.join(ROOT, "build", "preview", "smoke.png"), img[:, :, ::-1])
