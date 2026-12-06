"""The 3D hero wordmark ("GLM-5.4").

The glyphs are real extruded geometry: front and back outlines are projected through the film's
camera, the side walls are shaded per wall, and the front face is lit from a bevel normal map
with a small analytic "studio" (a soft overhead light, a dark floor, neon-green tubes at the
sides). Because the wordmark shares the camera with the particle systems, particles can fly to
exact points on its front face.
"""
import math

import cv2
import numpy as np

from .engine import W0, H0, GREEN, WHITE, get_font, layout_text, Sprite, clamp01

GREEN_F = np.array(GREEN, np.float32) / 255.0


class Hero:
    def __init__(self, text="GLM-5.4", font_px=760, weight=800, tracking=-0.028, world_w=7.86,
                 depth_rel=0.115, bevel_rel=0.20):
        from PIL import Image, ImageDraw
        font = get_font("display", font_px, weight)
        items, width = layout_text(text, font, tracking * font_px)
        asc, desc = font.getmetrics()
        pad = int(font_px * 0.12)
        w = int(math.ceil(width)) + pad * 2
        h = asc + desc + pad * 2
        im = Image.new("L", (w, h), 0)
        d = ImageDraw.Draw(im)
        base = pad + asc
        for ch, x in items:
            if ch != " ":
                d.text((x + pad, base), ch, font=font, fill=255, anchor="ls")
        mask = np.ascontiguousarray(np.asarray(im, dtype=np.uint8))
        ys, xs = np.nonzero(mask > 8)
        m = 6
        x0, x1, y0, y1 = xs.min() - m, xs.max() + m + 1, ys.min() - m, ys.max() + m + 1
        self.mask = np.ascontiguousarray(mask[y0:y1, x0:x1])
        self.bin = (self.mask > 127).astype(np.uint8)
        self.th, self.tw = self.mask.shape[:2]
        self.bevel_wide = 0.42
        self.cap = float(ys.max() - ys.min() + 1)              # glyph height incl. descender-less digits

        # glyph boundaries along x (text px): midpoints between neighbouring glyph advances
        bounds = [0.0]
        for (ch_a, xa), (ch_b, xb) in zip(items[:-1], items[1:]):
            bounds.append((xa + font.getlength(ch_a) + xb) / 2.0)
        bounds.append(float(width))
        self.glyph_bounds = [max(0.0, b + pad - x0) for b in bounds]

        # --- contours (outer + holes)
        contours, _ = cv2.findContours(self.bin, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        self.contours = []
        for c in contours:
            c = cv2.approxPolyDP(c, 1.0, True).reshape(-1, 2).astype(np.float64)
            if len(c) >= 3:
                self.contours.append(c)

        # --- surface normal map (text space, y up)
        # The front face is a flat plateau surrounded by a wide rounded bevel. The bevel is derived
        # from a SMOOTH height field: the glyph coverage blurred with a radius of ~the bevel width.
        # Distance fields cannot do this: at square corners and stroke junctions the nearest-boundary
        # distance ramps diagonally, which paints black wedges and diamonds into the letter and makes
        # the shading snap across the medial axis. A blurred coverage field has none of those
        # discontinuities: falloffs at a junction add up, so corners round off and mitres blend.
        # The blur radius is tied to the STROKE width, not the cap height: with a 114 px stroke a
        # blur of 0.20 * cap (= 114 px) swallows the whole face and the letters turn into tubes.
        dist0 = cv2.distanceTransform(self.bin, cv2.DIST_L2, 5)
        stroke_half = float(np.percentile(dist0[self.bin > 0], 99)) * 0.5
        bw = min(bevel_rel * self.cap, 0.86 * stroke_half)      # bevel width in text px
        self.bevel_w = bw
        sig = bw * 0.42
        hgt = cv2.GaussianBlur(self.bin.astype(np.float32), (0, 0), sig)
        # Normalise by the interior level of a wide stroke so the plateau sits at exactly 1.0.
        interior = float(np.percentile(hgt[self.bin > 0], 99.5))
        hgt = np.clip(hgt / max(interior, 1e-6), 0.0, 1.0)
        # Height above the silhouette edge, shaped so the plateau is flat and the rim curls over
        # a quarter circle: h = q^2 style ease gives a rounded, continuous roll-off.
        h = hgt * hgt * (3.0 - 2.0 * hgt)                           # smoothstep: flat ends, steep middle
        # Surface slope from the height field (central differences, sub-pixel accurate).
        gx = cv2.Sobel(h, cv2.CV_32F, 1, 0, ksize=3) / 8.0
        gy = cv2.Sobel(h, cv2.CV_32F, 0, 1, ksize=3) / 8.0
        # Scale the slope so the steepest point of the rim reaches the designed bevel angle.
        slope = np.sqrt(gx * gx + gy * gy)
        peak = float(np.percentile(slope[self.bin > 0], 99.9)) + 1e-9
        gain = math.tan(math.radians(62.0)) / peak                   # steepest rim tilt ~62 deg
        nx = -gx * gain
        ny = -gy * gain
        l = np.sqrt(nx * nx + ny * ny + 1.0)
        self.nx = np.ascontiguousarray((nx / l).astype(np.float32))
        self.ny = np.ascontiguousarray((-ny / l).astype(np.float32))   # flip: world y is up
        self.tilt = np.ascontiguousarray(np.clip(np.sqrt(nx * nx + ny * ny) / math.tan(math.radians(62.0)), 0.0, 1.0).astype(np.float32))
        # keep the exact distance for callers that need "how far inside" (particle placement)
        self.dist = dist0
    # --- text space -> world
        self.k = world_w / float(self.tw)
        self.e = depth_rel * self.cap * self.k                 # half the extrusion depth, world units
        self.cx_tex = self.tw / 2.0
        self.cy_tex = (ys.min() - y0) + self.cap / 2.0         # middle of the cap height

    def to_world(self, u, v, front=True):
        """Text-space pixel coords -> world points on the front (True) or back face."""
        u = np.asarray(u, np.float64)
        v = np.asarray(v, np.float64)
        z = self.e if front else -self.e
        return np.stack([(u - self.cx_tex) * self.k, (self.cy_tex - v) * self.k, np.full(u.shape, z)], axis=-1)

    def sample_points(self, n, rng, edge_bias=0.6):
        """n points on the front face (text px), biased towards glyph edges so outlines read clearly."""
        ys, xs = np.nonzero(self.bin)
        dist = cv2.distanceTransform(self.bin, cv2.DIST_L2, 5)
        near = dist[ys, xs] < max(4.0, 0.07 * self.cap)
        idx_e, idx_i = np.nonzero(near)[0], np.nonzero(~near)[0]
        ne = min(int(n * edge_bias), len(idx_e))
        ni = min(n - ne, len(idx_i))
        pick = np.concatenate([rng.choice(idx_e, size=ne, replace=False), rng.choice(idx_i, size=ni, replace=False)])
        rng.shuffle(pick)
        return np.stack([xs[pick] + rng.random(len(pick)) - 0.5, ys[pick] + rng.random(len(pick)) - 0.5], axis=1)

    # --------------------------------------------------------------------------------- drawing
    def draw(self, c, cam, opacity=1.0, sweep=None, energy=1.0, origin=(0.0, 0.0, 0.0), rim=1.0,
             reveal=None, glow=0.0):
        """Render the wordmark.

        sweep=(centre_frac, width_px, angle_deg, amount) adds a moving highlight band across the face.
        reveal=0..1 wipes the solid face on from the left; the wipe front carries a bright edge.
        Returns the on-screen bbox in design px (or None when fully off-screen).
        """
        if opacity <= 0.003 or (reveal is not None and reveal <= 0.0):
            return None
        org = np.asarray(origin, np.float64)
        s = c.s
        corners = np.array([[0, 0], [self.tw, 0], [self.tw, self.th], [0, self.th]], np.float64)
        pf, _ = cam.project(self.to_world(corners[:, 0], corners[:, 1], True) + org)
        M = cv2.getPerspectiveTransform(corners.astype(np.float32), (pf * s).astype(np.float32))
        lo = np.floor(pf.min(axis=0) * s).astype(int) - 6
        hi = np.ceil(pf.max(axis=0) * s).astype(int) + 6
        x0, y0, x1, y1 = max(0, lo[0]), max(0, lo[1]), min(c.w, hi[0]), min(c.h, hi[1])
        if x1 <= x0 or y1 <= y0:
            return None
        view = cam.view

        # --- side walls (only the ones facing the camera)
        light = np.array([-0.45, 0.75, 0.5])
        light /= np.linalg.norm(light)
        buckets, front_lines, back_lines = {}, [], []
        for ct in self.contours:
            wf = self.to_world(ct[:, 0], ct[:, 1], True) + org
            wb = self.to_world(ct[:, 0], ct[:, 1], False) + org
            fp, _ = cam.project(wf)
            bp, _ = cam.project(wb)
            du = np.roll(ct, -1, axis=0) - ct
            nrm = np.stack([du[:, 1], -du[:, 0]], axis=1)
            nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-9
            # orientation: the outward normal must point at a pixel outside the glyph
            mid = (np.roll(ct, -1, axis=0) + ct) / 2.0
            probe = np.round(mid + nrm * 4.0).astype(int)
            inside = self.bin[np.clip(probe[:, 1], 0, self.th - 1), np.clip(probe[:, 0], 0, self.tw - 1)] > 0
            nrm[inside] *= -1.0
            facing = nrm[:, 0] * view[0] + nrm[:, 1] * view[1]
            vis = facing > 0.02
            if not vis.any():
                continue
            key = np.clip(nrm[:, 0] * light[0] + nrm[:, 1] * light[1], 0.0, 1.0)
            green = (np.abs(nrm[:, 0]) ** 1.6) * (0.45 + 0.55 * np.clip(facing, 0, 1))
            idx = np.nonzero(vis)[0]
            gq = np.clip(np.round(green[idx] * 4), 0, 4).astype(int)
            kq = np.clip(np.round(key[idx] * 2), 0, 2).astype(int)
            q = np.round(np.stack([fp[idx], fp[(idx + 1) % len(ct)], bp[(idx + 1) % len(ct)], bp[idx]], axis=1)
                         * s).astype(np.int32)
            for bkey, gi in zip(zip(gq, kq), range(len(idx))):
                buckets.setdefault(int(bkey[0]) * 3 + int(bkey[1]), []).append(q[gi])
            fp_i, bp_i = np.round(fp * s).astype(np.int32), np.round(bp * s).astype(np.int32)
            front_lines.append(fp_i)
            back_lines.append(bp_i)
        if buckets:
            # One opaque pass for all walls: an index mask (bucket per wall shade) is coloured through a
            # lookup table, so the whole wall layer is blended in a single pass instead of once per shade.
            # Walls are dark brushed metal: near-black away from the lights, lifted to cool steel where the
            # overhead key light rakes them, with a faint green bounce from the side tubes.
            lut = np.zeros((256, 3), np.uint8)
            for bkey in buckets:
                g = min(1.0, (bkey // 3) / 4.0 * energy)
                k = (bkey % 3) / 2.0 * energy
                base = 0.016 + 0.030 * k
                rgb = np.array([base * 0.82 + 0.26 * k + 0.10 * g, base * 0.88 + 0.31 * k + 0.17 * g,
                                base * 0.98 + 0.38 * k + 0.05 * g])
                lut[bkey + 1] = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
            idx = np.zeros((y1 - y0, x1 - x0), np.uint8)
            for bkey, qs in buckets.items():
                fill_quads(idx, qs, x0, y0, value=bkey + 1)
            cov = np.zeros_like(idx)
            fill_quads(cov, [q for qs in buckets.values() for q in qs], x0, y0)
            cv2.dilate(idx, np.ones((3, 3), np.uint8), dst=idx)          # colour bleeds into AA edge pixels
            walls = np.ascontiguousarray(lut[idx])
            roi = c.img[y0:y1, x0:x1]
            tmp = cv2.multiply(roi, cv2.bitwise_not(cv2.merge((cov, cov, cov))), scale=1.0 / 255.0)
            colr = cv2.multiply(walls, opacity)
            cv2.add(tmp, cv2.multiply(colr, cv2.merge((cov, cov, cov)), scale=1.0 / 255.0), dst=roi)

        # (no outline stroke: the silhouette is defined by the lit walls and the dark studio)

        # --- front face
        rw, rh = x1 - x0, y1 - y0
        Mr = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], np.float64) @ M
        alpha = cv2.warpPerspective(self.mask, Mr, (rw, rh), flags=cv2.INTER_LINEAR, borderValue=0)
        hs = 0.5 if max(rw, rh) > 1500 else 1.0
        Mh = np.diag([hs, hs, 1.0]) @ Mr
        sw, sh = int(math.ceil(rw * hs)), int(math.ceil(rh * hs))
        nx = cv2.warpPerspective(self.nx, Mh, (sw, sh), flags=cv2.INTER_LINEAR, borderValue=0)
        ny = cv2.warpPerspective(self.ny, Mh, (sw, sh), flags=cv2.INTER_LINEAR, borderValue=0)
        V = view
        nz = np.sqrt(np.clip(1.0 - nx * nx - ny * ny, 0.0, 1.0))
        ndv = nx * V[0] + ny * V[1] + nz * V[2]
        Rx = 2.0 * ndv * nx - V[0]
        Ry = 2.0 * ndv * ny - V[1]
        Rz = 2.0 * ndv * nz - V[2]
        # Normalise the normals and reflect the view vector to get the reflected direction R.
        gl = np.sqrt(np.clip(nx * nx + ny * ny, 0.0, None))
        sc = np.minimum(1.0, 1.0 / (gl + 1e-6))
        nx, ny = nx * sc, ny * sc
        nz = np.sqrt(np.clip(1.0 - nx * nx - ny * ny, 0.0, 1.0))
        ndv = nx * V[0] + ny * V[1] + nz * V[2]
        Rx = 2.0 * ndv * nx - V[0]
        Ry = 2.0 * ndv * ny - V[1]
        Rz = 2.0 * ndv * nz - V[2]
        front = np.clip(Rz / 0.25, 0.0, 1.0)
        up = Ry
        # The studio, sampled by the reflected direction R:
        #   black floor below the horizon, a crisp bright horizon line just above centre, a soft grey sky
        #   above it, a large white overhead softbox, and two neon-green tube lights far left and right.
        horizon = np.exp(-((up - 0.10) / 0.16) ** 2)
        horizon2 = np.exp(-((up - 0.10) / 0.42) ** 2)
        sky = np.clip(0.50 + 0.62 * up, 0.0, 1.0)
        bevel_lum = 0.10 + 0.42 * sky * sky + 1.15 * horizon + 0.40 * horizon2
        bevel_lum += 0.60 * np.exp(-((up - 0.62) / 0.20) ** 2) * (1.0 - 0.45 * np.clip(np.abs(Rx), 0, 1))
        # green tube lights sit low in the studio (to the sides, near the floor): they light the
        # bevel only where it tilts strongly sideways AND down, so green reads as a side light, not an edge
        rg = np.exp(-((np.abs(Rx) - 0.90) / 0.10) ** 2) * np.clip((0.25 - up) / 0.55, 0, 1) ** 1.5
        rg = np.clip(rg, 0, 1)
        # The plateau is dark polished glass: it mirrors the black studio, lifted only by a faint sheen.
        tilt = cv2.warpPerspective(self.tilt, Mh, (sw, sh), flags=cv2.INTER_LINEAR, borderValue=0)
        plateau = 0.07 + 0.10 * np.clip(V[2], 0.0, 1.0)
        # Hand the plateau over to the chrome rim smoothly across the whole bevel. The tilt falls off
        # gradually from the silhouette inwards, so a hard threshold would keep only the outermost
        # couple of pixels as chrome and the rim would collapse into a thin bright outline.
        # A square root lifts the shallow inner part of the bevel so the chrome reaches most of the way
        # in, and a smoothstep keeps the join to the flat face free of a visible seam.
        t = np.sqrt(np.clip(tilt, 0.0, 1.0))
        t = np.clip((t - 0.10) / 0.75, 0.0, 1.0)
        t = t * t * (3.0 - 2.0 * t)
        lum = plateau * (1.0 - t) + bevel_lum * t
        rg = rg * t * energy * 0.9
        lum = np.clip(lum, 0.0, 1.7) * front
        rgb = np.empty((sh, sw, 3), np.float32)
        rgb[..., 0] = lum * 0.90 + rg * GREEN_F[0] * 0.95
        rgb[..., 1] = lum * 0.925 + rg * GREEN_F[1] * 0.95
        rgb[..., 2] = lum * 0.95 + rg * GREEN_F[2] * 0.95
        if sweep is not None:
            cf, wpx, ang, amt = sweep
            yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
            a = math.radians(ang)
            pr = ((xx + x0 / hs) * math.cos(a) + (yy + y0 / hs) * math.sin(a)) / hs
            centre = (x0 + cf * rw) / hs
            rgb += (amt * np.exp(-((pr - centre) / (wpx / hs)) ** 2))[..., None] * np.array([1.0, 1.0, 1.0], np.float32)
        if reveal is not None:
            # bright edge along the wipe front (half-res grid) ...
            yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
            edge = (x0 + reveal * rw) * hs
            rgb += (1.6 * np.exp(-((xx - edge) / (10.0 * hs)) ** 2))[..., None]
            # ... and the coverage mask cut at the same place (full-res grid)
            edge = x0 + reveal * rw
            cols = np.arange(rw, dtype=np.float32) + 0.5
            alpha = (alpha * np.clip((edge - cols) / 6.0, 0.0, 1.0)[None, :]).astype(np.uint8)
        if hs < 1.0:
            rgb = cv2.resize(rgb, (rw, rh), interpolation=cv2.INTER_CUBIC)
        rgb8 = cv2.convertScaleAbs(np.clip(rgb, 0.0, 1.0), alpha=255.0)
        a3 = cv2.merge((alpha, alpha, alpha))
        prem = cv2.multiply(rgb8, a3, scale=1.0 / 255.0)
        sp = Sprite(prem, alpha, 0, rh, rw, rh)
        # opaque: once the face is solid it must hide the light layer behind it. The converging
        # particles are additive light; without occlusion they keep shining through the face.
        c.paste_px(sp, x0, y0, opacity, glow=glow, opaque=True)
        return (x0 / s, y0 / s, x1 / s, y1 / s)


def fill_quads(img, quads, ox, oy, value=255):
    pts = np.array(quads, dtype=np.int32).reshape(-1, 4, 2) - np.array([ox, oy], np.int32)
    cv2.fillPoly(img, pts, value, cv2.LINE_AA)
