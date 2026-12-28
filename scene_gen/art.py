"""Paints original decorative pictures (wall panels, friezes, a ceiling, a carpet) in the grotesque style of old Paris dining rooms.

    python -m scene_gen.art            paints whatever is missing into the asset cache, folder `art`

Nothing is copied from photos: every scroll, flower and figure is drawn here, so the pictures are free to use.
"""

import math
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ART = Path(os.environ.get("BLENDER_ASSET_CACHE", Path.home() / ".cache" / "blender_rl_assets")) / "art"
TAU, PI = 2 * math.pi, math.pi
GOLD, DEEP, LIGHT = (190, 135, 45), (110, 66, 22), (242, 208, 118)
GREEN, OLIVE, RED, ROSE, BLUE = (62, 88, 48), (120, 122, 56), (170, 34, 32), (206, 104, 112), (52, 92, 158)
IVORY = (232, 228, 212)


def shade(c, k):
    return tuple(max(0, min(255, int(v * k))) for v in c)


def smooth(pts, n=10, closed=False):
    """Catmull-Rom curve through the points."""
    p = [np.array(q, float) for q in pts]
    p = [p[-1], *p, p[0], p[1]] if closed else [2 * p[0] - p[1], *p, 2 * p[-1] - p[-2]]
    out = []
    for a, b, c, d in zip(p, p[1:], p[2:], p[3:]):
        for i in range(n):
            t = i / n
            out.append(tuple(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t**3)))
    return out if closed else [*out, tuple(p[-2])]


class Paint:
    """Canvas measured in its own units (centimetres), y down."""

    def __init__(self, w, h, px, ground, seed):
        self.w, self.h, self.k, self.rng = w, h, px * 2, random.Random(seed)
        self.im = Image.new("RGB", (round(w * self.k), round(h * self.k)), ground)
        self.d = ImageDraw.Draw(self.im)

    def poly(self, pts, c):
        self.d.polygon([(x * self.k, y * self.k) for x, y in pts], fill=c)

    def oval(self, x, y, rx, ry, c):
        self.d.ellipse([(x - rx) * self.k, (y - ry) * self.k, (x + rx) * self.k, (y + ry) * self.k], fill=c)

    def ribbon(self, pts, w, c, w1=None):
        """Brush stroke that may run from width `w` to `w1`."""
        n, l, r = len(pts), [], []
        for i, (x, y) in enumerate(pts):
            a, b = pts[max(i - 1, 0)], pts[min(i + 1, n - 1)]
            dx, dy = b[0] - a[0], b[1] - a[1]
            q = math.hypot(dx, dy) or 1
            t = (w + ((w if w1 is None else w1) - w) * i / max(1, n - 1)) / 2
            l.append((x - dy / q * t, y + dx / q * t))
            r.append((x + dy / q * t, y - dx / q * t))
        self.poly(l + r[::-1], c)

    def relief(self, pts, w, c, w1=None):
        """Stroke painted to look round: dark below, light above."""
        o = w * 0.18
        self.ribbon([(x + o, y + o) for x, y in pts], w, shade(c, 0.5), w1)
        self.ribbon(pts, w * 0.9, c, None if w1 is None else w1 * 0.9)
        self.ribbon([(x - o * 0.8, y - o * 0.8) for x, y in pts], w * 0.3, shade(c, 1.45), None if w1 is None else w1 * 0.3)

    def leaf(self, x, y, a, size, c, wide=0.34):
        t, s = (math.cos(a), math.sin(a)), (-math.sin(a), math.cos(a))
        at = lambda u, v: (x + size * (t[0] * u + s[0] * v), y + size * (t[1] * u + s[1] * v))
        up = [at(0, 0), at(0.25, wide * 0.42), at(0.55, wide * 0.42), at(1, 0.03)]
        dn = [at(0, 0), at(0.25, -wide * 0.42), at(0.55, -wide * 0.42), at(1, 0.03)]
        mid = [at(1, 0.03), at(0.5, 0.02), at(0, 0)]
        k = self.rng.uniform(0.8, 1.2)
        self.poly(smooth(up, 6) + mid, shade(c, 0.72 * k))
        self.poly(smooth(dn, 6) + mid, shade(c, 1.2 * k))
        self.ribbon([at(0, 0), at(0.9, 0.02)], size * 0.03, shade(c, 1.7))

    def flower(self, x, y, r, c, petals=6):
        rot = self.rng.uniform(0, TAU)
        for ring, n in ((1.0, petals), (0.68, petals), (0.4, max(4, petals - 2))):
            for i in range(n):
                a = rot + TAU * i / n + ring * 2
                lit = 0.78 + 0.32 * (0.5 - 0.5 * math.sin(a + 0.7)) + (1 - ring) * 0.25
                self.oval(x + math.cos(a) * r * 0.55 * ring, y + math.sin(a) * r * 0.55 * ring, r * 0.46 * ring, r * 0.46 * ring, shade(c, lit * self.rng.uniform(0.92, 1.08)))
        self.oval(x, y, r * 0.17, r * 0.17, shade(LIGHT, 0.85))

    def daisy(self, x, y, r, c):
        for i in range(10):
            a = TAU * i / 10
            self.leaf(x, y, a, r, c, 0.4)
        self.oval(x, y, r * 0.28, r * 0.28, LIGHT)

    def bouquet(self, x, y, r, colours=(RED, ROSE, (236, 196, 178), (150, 40, 60), (224, 150, 70), (120, 130, 180)), n=9):
        g = self.rng
        for _ in range(n * 4):
            a, q = g.uniform(0, TAU), g.uniform(0.3, 0.9) * r
            self.leaf(x + math.cos(a) * q * 0.7, y + math.sin(a) * q * 0.6, a + g.uniform(-0.5, 0.5), r * g.uniform(0.35, 0.6), g.choice((GREEN, OLIVE, shade(GREEN, 0.6))))
        for i in range(n):
            a, q = i * 2.4, r * 0.75 * math.sqrt((i + 0.3) / n)
            self.flower(x + math.cos(a) * q, y + math.sin(a) * q * 0.85, r * g.uniform(0.2, 0.34), g.choice(colours), g.choice((5, 6, 7)))

    def scroll(self, x, y, r, start, turns, w, c, leaves=True, eye=None):
        """Spiral stem that begins at the outside and winds in; `turns` may be negative."""
        n = 44
        pts = []
        for i in range(n + 1):
            t = i / n
            a, q = start + TAU * turns * t, r * (1 - 0.86 * t)
            pts.append((x + q * math.cos(a), y + q * math.sin(a)))
        if leaves:
            for i in range(2, n - 8, 3):
                a = start + TAU * turns * i / n
                away = a + (0.9 if turns > 0 else -0.9)
                self.leaf(*pts[i], away, r * 0.5 * (1 - 0.5 * i / n), c if self.rng.random() < 0.6 else GREEN)
        self.relief(pts, w, c, w * 0.35)
        if eye:
            self.flower(x, y, r * 0.36, eye)
        return pts

    def mirrored(self, draw):
        """Run `draw(side)` for the left and right half about the vertical middle."""
        for s in (-1, 1):
            draw(s)

    def wreath(self, x, y, rx, ry, c, n=40, size=None, berries=None):
        for i in range(n):
            a = TAU * i / n
            p, along = (x + rx * math.cos(a), y + ry * math.sin(a)), math.atan2(ry * math.cos(a), -rx * math.sin(a))
            for s in (-0.6, 0.6):
                self.leaf(*p, along + s, size or rx * 0.2, c)
            if berries and i % 3 == 0:
                self.oval(p[0], p[1], rx * 0.018, rx * 0.018, berries)

    def cameo(self, x, y, rx, ry, seed=0, ground=BLUE):
        """Oval in a gilt bead frame with a pale carved figure."""
        for q, c in ((1.24, DEEP), (1.2, GOLD), (1.07, DEEP), (1.03, LIGHT), (1.0, shade(ground, 0.7)), (0.94, ground)):
            self.oval(x, y, rx * q, ry * q, c)
        n = 34
        for i in range(n):
            a = TAU * i / n
            self.oval(x + rx * 1.135 * math.cos(a), y + ry * 1.135 * math.sin(a), rx * 0.05, rx * 0.05, LIGHT if math.sin(a) < 0.3 else shade(GOLD, 1.1))
        self.figure(x, y - ry * 0.72, ry * 1.42, seed, carved=True)
        self.poly([(x - rx * 0.6, y + ry * 0.7), (x + rx * 0.6, y + ry * 0.7), (x + rx * 0.45, y + ry * 0.8), (x - rx * 0.45, y + ry * 0.8)], (214, 216, 220))

    def blend(self, box, before, r):
        """Soften what was painted inside `box` since `before` was copied, like wet brushwork; the ground stays as it was."""
        now = self.im.crop(box)
        a, b = np.asarray(now, np.int16), np.asarray(before, np.int16)
        mask = Image.fromarray((np.abs(a - b).max(2) > 3).astype(np.uint8) * 255)
        soft = ImageFilter.GaussianBlur(r)
        weight = np.asarray(mask.filter(soft), np.float32)[..., None] / 255  # blur only among painted pixels
        paint = np.asarray(Image.fromarray(np.where(np.asarray(mask)[..., None] > 0, a, 0).astype(np.uint8)).filter(soft), np.float32) / np.maximum(weight, 0.02)
        self.im.paste(Image.fromarray(paint.clip(0, 255).astype(np.uint8)), box[:2], mask)

    def figure(self, x, y, h, seed, carved=False):
        """Standing woman in a long draped dress, arms raised to a basket or holding a horn; `y` is the top of the head, `h` her height."""
        g, f = random.Random(seed), (-1 if seed % 2 else 1)
        dress, shawl = [((112, 28, 46), (74, 92, 132)), ((44, 78, 140), (196, 150, 58)), ((92, 104, 62), (168, 62, 54)), ((150, 88, 98), (76, 104, 76)), ((190, 150, 80), (64, 58, 110)), ((70, 96, 120), (178, 82, 60))][seed % 6]
        skin, hair = (222, 172, 134), (64, 38, 24)
        if carved:
            dress, shawl, skin, hair = (226, 228, 232), (204, 208, 216), (238, 238, 240), (214, 216, 222)
        P = lambda pts: [(x + f * u * h, y + v * h) for u, v in pts]
        sway, k = g.uniform(-0.02, 0.02), self.k
        box = (int((x - 0.32 * h) * k), int((y - 0.06 * h) * k), int((x + 0.32 * h) * k), int((y + 1.02 * h) * k))
        before = self.im.crop(box)
        back = smooth(P([(-0.05, 0.17), (-0.16, 0.2), (-0.2, 0.34), (-0.15, 0.5), (-0.19, 0.66), (-0.1, 0.72), (-0.04, 0.5), (0.0, 0.3)]), 8, True)  # shawl flying behind
        self.poly(back, shade(shawl, 0.75))
        for i in range(5):
            self.ribbon(smooth(P([(-0.05 - 0.02 * i, 0.2), (-0.12 - 0.015 * i, 0.36), (-0.09 - 0.018 * i, 0.55 + 0.02 * i)]), 6), h * 0.012, shade(shawl, 1.25 if i % 2 else 0.5), h * 0.003)
        skirt = smooth(P([(-0.055, 0.4), (-0.1, 0.52), (-0.12, 0.72), (-0.15, 0.95), (-0.05, 0.975), (0.05, 0.965), (0.13, 0.95), (0.1 + sway, 0.74), (0.095, 0.54), (0.06, 0.4)]), 8, True)
        self.poly(skirt, dress)
        for i in range(13):  # folds fall from the waist
            t = i / 12
            top, low = -0.045 + 0.095 * t, -0.13 + 0.25 * t
            lit = [0.55, 1.2, 0.8, 1.45, 0.62, 1.3, 0.75][i % 7]
            self.ribbon(smooth(P([(top, 0.41), ((top + low) / 2 + 0.02 * math.sin(i * 2.1), 0.62), (low + 0.012 * math.sin(i), 0.945)]), 8), h * 0.007, shade(dress, lit), h * 0.021)
        for u in (-0.035, 0.055):
            self.oval(*P([(u, 0.982)])[0], h * 0.03, h * 0.011, skin)
        torso = smooth(P([(-0.045, 0.165), (-0.075, 0.2), (-0.055, 0.3), (-0.058, 0.41), (0.06, 0.41), (0.05, 0.3), (0.075, 0.21), (0.04, 0.165)]), 8, True)
        self.poly(torso, shade(dress, 1.1) if carved else (226, 212, 188))
        for i in range(6):
            self.ribbon(smooth(P([(-0.05 + 0.02 * i, 0.2), (-0.035 + 0.014 * i, 0.3), (-0.045 + 0.018 * i, 0.4)]), 6), h * 0.004, shade((226, 212, 188), 0.7 if i % 2 else 1.1), h * 0.008)
        self.poly(smooth(P([(-0.06, 0.22), (0.065, 0.34), (0.075, 0.42), (0.02, 0.46), (-0.065, 0.38)]), 8, True), shawl)
        for i in range(4):
            self.ribbon(smooth(P([(-0.055, 0.25 + 0.035 * i), (0.01, 0.31 + 0.032 * i), (0.065, 0.36 + 0.022 * i)]), 6), h * 0.007, shade(shawl, 0.6 if i % 2 else 1.35), h * 0.004)
        self.blend(box, before, h * k * 0.0065)
        before = self.im.crop(box)
        self.poly(P([(-0.018, 0.12), (0.022, 0.12), (0.03, 0.18), (-0.03, 0.18)]), shade(skin, 0.85))  # neck and shoulders
        self.poly(smooth(P([(-0.06, 0.18), (0.0, 0.165), (0.06, 0.18), (0.035, 0.215), (-0.035, 0.215)]), 6, True), skin)
        up = seed % 3 != 1
        for s in (-1, 1):  # arms
            path = [(0.06 * s, 0.19), (0.13 * s, 0.12), (0.085 * s, 0.0)] if up else ([(0.06, 0.19), (0.1, 0.3), (0.15, 0.22)] if s > 0 else [(-0.06, 0.19), (-0.1, 0.3), (-0.06, 0.4)])
            arm = smooth(P(path), 8)
            self.ribbon([(a + h * 0.004, b + h * 0.004) for a, b in arm], h * 0.04, shade(skin, 0.68), h * 0.024)
            self.ribbon(arm, h * 0.034, skin, h * 0.02)
            self.ribbon([(a - h * 0.004, b - h * 0.004) for a, b in arm], h * 0.01, shade(skin, 1.12), h * 0.006)
            self.oval(*arm[-1], h * 0.014, h * 0.016, skin)
        self.blend(box, before, h * k * 0.005)
        before = self.im.crop(box)
        self.oval(*P([(-0.012, 0.055)])[0], h * 0.045, h * 0.052, hair)  # head in three-quarter view
        self.oval(*P([(-0.05, 0.075)])[0], h * 0.024, h * 0.022, shade(hair, 1.2))
        self.poly(smooth(P([(-0.012, 0.035), (0.026, 0.035), (0.034, 0.066), (0.041, 0.078), (0.031, 0.09), (0.026, 0.112), (0.004, 0.118), (-0.016, 0.09)]), 6, True), skin)
        self.poly(smooth(P([(-0.014, 0.05), (0.0, 0.06), (0.004, 0.09), (0.004, 0.118), (-0.016, 0.09)]), 6, True), shade(skin, 0.8))
        self.blend(box, before, h * k * 0.0025)
        if not carved:
            self.ribbon(P([(0.014, 0.064), (0.029, 0.063)]), h * 0.004, (52, 32, 26))
            self.ribbon(P([(0.013, 0.057), (0.03, 0.056)]), h * 0.0025, shade(hair, 1.1))
            self.ribbon(P([(0.019, 0.097), (0.032, 0.097)]), h * 0.004, (170, 62, 56))
            self.oval(*P([(0.016, 0.084)])[0], h * 0.007, h * 0.005, (230, 156, 126))
            self.ribbon(smooth(P([(-0.05, 0.03), (-0.01, 0.014), (0.03, 0.03)]), 6), h * 0.008, GOLD)
        if up:  # basket on her head
            c = GOLD if not carved else dress
            self.poly(smooth(P([(-0.12, -0.035), (0.12, -0.035), (0.075, 0.012), (-0.075, 0.012)]), 5, True), shade(c, 0.85))
            for i in range(9):
                u = -0.1 + 0.025 * i
                self.ribbon(P([(u, -0.032), (u * 0.7, 0.01)]), h * 0.006, shade(c, 0.55 if i % 2 else 1.3))
            self.relief(P([(-0.13, -0.037), (0.13, -0.037)]), h * 0.014, c)
        elif not carved:
            self.relief(smooth(P([(0.15, 0.22), (0.18, 0.12), (0.12, 0.05)]), 8), h * 0.03, GOLD, h * 0.008)

    def plaque(self, x, y, w, h):
        for q, c in ((1.0, DEEP), (0.94, GOLD), (0.86, shade(GOLD, 0.7)), (0.82, shade(GOLD, 0.95))):
            a, b = w * q / 2, h / 2 - w * (1 - q) / 2
            self.poly([(x - a, y - b), (x + a, y - b), (x + a, y + b), (x - a, y + b)], c)
        for s in (-1, 1):
            self.scroll(x + s * w * 0.27, y, h * 0.24, 0 if s > 0 else PI, s * 1.3, h * 0.05, LIGHT, False)
            self.leaf(x + s * w * 0.12, y, 0 if s > 0 else PI, w * 0.12, LIGHT)
        self.oval(x, y, h * 0.24, h * 0.27, DEEP)
        self.oval(x, y, h * 0.2, h * 0.23, shade(GOLD, 1.15))
        self.oval(x + h * 0.02, y, h * 0.1, h * 0.14, shade(GOLD, 1.4))

    def griffin(self, x, y, h, s):
        """Winged beast sitting, facing outward to side `s`."""
        c = (196, 118, 52)
        P = lambda pts: [(x + s * u * h, y + v * h) for u, v in pts]
        self.poly(smooth(P([(-0.1, 0.45), (0.02, 0.1), (-0.12, -0.3), (-0.34, -0.42), (-0.28, -0.1), (-0.3, 0.2)]), 8, True), (222, 206, 170))
        for i in range(6):
            self.ribbon(smooth(P([(-0.02 - 0.02 * i, 0.12 + 0.05 * i), (-0.14 - 0.02 * i, -0.08 + 0.06 * i), (-0.3, -0.34 + 0.1 * i)]), 5), h * 0.02, shade(GOLD, 0.8 if i % 2 else 1.4), h * 0.01)
        self.poly(smooth(P([(0.12, -0.42), (0.26, -0.46), (0.38, -0.36), (0.3, -0.28), (0.24, -0.24), (0.24, 0.0), (0.2, 0.2), (0.24, 0.47), (0.12, 0.47), (0.08, 0.26), (-0.05, 0.47), (-0.3, 0.47), (-0.26, 0.16), (-0.05, 0.02), (0.08, -0.2)]), 8, True), c)
        self.ribbon(smooth(P([(0.17, -0.34), (0.15, -0.1), (0.02, 0.1), (-0.14, 0.26)]), 8), h * 0.05, shade(c, 1.35), h * 0.02)
        self.ribbon(smooth(P([(0.24, -0.2), (0.21, 0.1), (0.2, 0.44)]), 8), h * 0.03, shade(c, 0.6), h * 0.02)
        self.oval(*P([(0.27, -0.38)])[0], h * 0.014, h * 0.014, (30, 16, 10))
        self.relief(smooth(P([(-0.28, 0.4), (-0.42, 0.3), (-0.4, 0.08), (-0.3, 0.12)]), 8), h * 0.05, c, h * 0.02)

    def finish(self, name, age=1.0):
        """Shrink, soften and age like an old painting under varnish."""
        im = self.im.resize((self.im.width // 2, self.im.height // 2), Image.LANCZOS).filter(ImageFilter.GaussianBlur(0.6))
        a, g = np.asarray(im, np.float32), np.random.default_rng(len(name) * 7 + self.rng.randrange(1000))
        h, w = a.shape[:2]

        def cloud(cells):
            s = g.random((max(2, h * cells // max(h, w) + 2), max(2, w * cells // max(h, w) + 2)), np.float32)
            return np.asarray(Image.fromarray((s * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC), np.float32)[..., None] / 255
        dirt = 1 - age * (0.1 * cloud(5) + 0.05 * cloud(30) + 0.06 * cloud(260))
        a = a * dirt * np.array([1.0, 1 - 0.03 * age, 1 - 0.1 * age], np.float32) + g.normal(0, 2.2 * age, (h, w, 1))
        ART.mkdir(parents=True, exist_ok=True)
        Image.fromarray(a.clip(0, 255).astype(np.uint8)).save(ART / f"{name}.jpg", quality=93)


def panel(seed):
    """Tall wall panel, 36 x 190 cm: vase, cameo, scrolls, fruit, a figure on a plaque, griffins."""
    p = Paint(36, 190, 17, IVORY, seed)
    x, g = 18, p.rng
    for q, c in ((0.9, GOLD), (1.25, IVORY), (1.7, shade(RED, 0.8)), (1.85, IVORY)):
        p.poly([(q, q), (36 - q, q), (36 - q, 190 - q), (q, 190 - q)], c)
    for yy in (22, 60, 84):
        p.ribbon([(x, yy - 14), (x, yy + 14)], 0.5, OLIVE)
    p.mirrored(lambda s: (p.scroll(x + s * 8.5, 14, 4.4, PI / 2, s * -1.3, 0.55, (128, 150, 160)), p.leaf(x + s * 3, 24, PI / 2 - s * 2.3, 8, OLIVE), p.leaf(x + s * 4, 26, PI / 2 - s * 2.0, 9, GOLD)))
    p.poly(smooth([(x - 3, 13), (x + 3, 13), (x + 2.4, 18), (x + 0.6, 21), (x - 0.6, 21), (x - 2.4, 18)], 6, True), (120, 146, 168))
    p.bouquet(x, 9, 5.5, n=7)
    p.cameo(x, 36, 7.2, 9, seed + 1)
    p.mirrored(lambda s: [p.leaf(x + s * 9.6, 30 + 5 * i, PI / 2 - s * (1.9 + 0.1 * i), 6, (OLIVE, GREEN, GOLD)[i % 3]) for i in range(4)])
    p.mirrored(lambda s: (p.scroll(x + s * 8.6, 57, 5.4, -PI / 2, s * 1.5, 0.7, GOLD, True, RED), p.scroll(x + s * 9.5, 70, 4.2, PI / 2, s * -1.5, 0.55, OLIVE, True, (70, 100, 170)), p.scroll(x + s * 11.5, 81, 3.0, -PI / 2, s * 1.3, 0.45, GOLD)))
    p.flower(x, 50.5, 2.6, RED)
    for i in range(26):  # sheaf of corn
        a = -PI / 2 + (i - 12.5) * 0.085
        p.ribbon([(x, 78), (x + 13 * math.cos(a), 78 + 13 * math.sin(a))], 0.28, shade(GOLD, g.uniform(0.7, 1.3)))
        p.leaf(x + 11 * math.cos(a), 78 + 11 * math.sin(a), a, 4, shade(LIGHT, g.uniform(0.7, 0.95)), 0.3)
    fy, fh = 94, 60
    p.figure(x, fy, fh, seed)
    if seed % 3 != 1:
        p.bouquet(x, fy - 6, 7, n=11)
    else:
        p.bouquet(x, fy - 7, 6.4, n=9)
    p.mirrored(lambda s: [p.leaf(x + s * (13.2 + 1.2 * math.sin(i)), fy + 20 + 5.6 * i, -PI / 2 + s * (0.5 if i % 2 else -0.6), 5, (OLIVE, GREEN)[i % 2]) for i in range(7)])
    p.mirrored(lambda s: p.ribbon(smooth([(x + s * 13.4, fy + 18), (x + s * 14.4, fy + 34), (x + s * 13, fy + 57)], 8), 0.25, GOLD))
    p.plaque(x, 160.5, 29, 11.5)
    p.mirrored(lambda s: p.griffin(x + s * 6.4, 176, 15, s))
    p.poly([(4, 183.8), (32, 183.8), (32, 185.6), (4, 185.6)], GOLD)
    p.leaf(x, 182, -PI / 2, 12, RED, 0.3)
    for _ in range(5):  # butterflies and birds in the gaps
        bx, by = x + g.choice((-1, 1)) * g.uniform(11, 14), g.choice((4.5, 47, 89, 92))
        c = g.choice(((200, 120, 40), RED, BLUE))
        for s in (-1, 1):
            p.leaf(bx, by, -PI / 2 + s * 0.9, 2.2, c, 0.8)
    p.finish(f"panel_{seed}")


def frieze():
    """Band 140 x 20 cm that repeats: garland rolls, urns and scrolls on white."""
    p = Paint(140, 20, 13, IVORY, 5)
    for a in (0.9, 18.4):
        p.poly([(0, a), (140, a), (140, a + 0.7), (0, a + 0.7)], GOLD)
    for k in range(2):
        o = 70 * k
        for i in range(24):  # roll of leaves and flowers
            cx = o + 20 + i * 1.3
            c = (GREEN, shade(GREEN, 0.7), RED if 9 < i < 13 else GREEN, LIGHT if i in (8, 14) else OLIVE)[i % 4]
            for j in range(7):
                p.leaf(cx, 6.6 + j * 1.1, g_angle(j), 2.6, c, 0.5)
        for s, cx in ((1, o + 19), (-1, o + 53)):
            p.poly(smooth([(cx, 6), (cx - s * 4, 8), (cx - s * 6, 10), (cx - s * 4, 12), (cx, 14)], 6, True), GOLD)
            p.relief([(cx, 5.8), (cx, 14.2)], 1.0, GOLD)
            for t in (-1, 1):
                p.scroll(cx - s * 9, 10 + t * 4.2, 2.6, 0 if s < 0 else PI, s * t * 1.3, 0.4, (128, 60, 50), True, ROSE)
        p.poly(smooth([(o + 1 - 3.2, 6), (o + 1 + 3.2, 6), (o + 1 + 2.8, 11), (o + 1 + 0.8, 14.6), (o + 1 - 0.8, 14.6), (o + 1 - 2.8, 11)], 6, True), (170, 96, 40))
        p.flower(o + 1, 5, 2.4, RED)
        p.relief([(o - 1.6, 15.4), (o + 3.6, 15.4)], 1.0, GOLD)
    p.finish("frieze")


def g_angle(j):
    return -PI * 0.5 + (j - 3) * 0.35 + (PI if j % 2 else 0)


def medal():
    """Square 20 x 20 cm: small portrait between gilt scrolls."""
    p = Paint(20, 20, 20, IVORY, 9)
    for sx in (-1, 1):
        for sy in (-1, 1):
            p.scroll(10 + sx * 6.2, 10 + sy * 6.2, 2.9, 0 if sx < 0 else PI, sx * sy * 1.4, 0.6, GOLD, True, (150, 60, 40))
    for q, c in ((6.6, DEEP), (6.3, GOLD), (5.6, DEEP), (5.4, (120, 24, 28))):
        p.oval(10, 10, q, q, c)
    p.oval(9.4, 8.7, 2.8, 3.2, (70, 40, 24))
    p.poly(smooth([(8.6, 6.6), (11.2, 6.6), (12, 9), (11.4, 11.4), (10.4, 12.4), (8.8, 11)], 6, True), (222, 172, 134))
    p.poly(smooth([(6, 15), (8.4, 12.4), (11, 12.4), (13.8, 15)], 6, True), (190, 140, 60))
    p.poly(smooth([(8.7, 7), (9.7, 7.4), (9.6, 10), (9.8, 12), (8.8, 11)], 6, True), (176, 122, 90))
    for ex in (9.8, 11.2):
        p.ribbon([(ex - 0.4, 8.6), (ex + 0.4, 8.6)], 0.28, (48, 28, 22))
        p.ribbon([(ex - 0.5, 8.1), (ex + 0.4, 8.0)], 0.16, (80, 46, 30))
    p.ribbon([(10.6, 8.8), (10.9, 9.8), (10.4, 9.9)], 0.18, (170, 112, 84))
    p.ribbon([(10.1, 10.9), (11.1, 10.9)], 0.3, (172, 56, 50))
    p.relief(smooth([(7, 7.4), (9.4, 5.8), (12, 6.6)], 6), 0.7, GOLD)
    p.finish("medal")


def sign():
    """Etched glass 78 x 64 cm for the reception: a rose in a gilt ring, a wreath of flowers, sprays in the corners."""
    ground = (226, 222, 204)
    p = Paint(78, 64, 22, ground, 21)
    cut, low, high = (190, 184, 160), (164, 157, 132), (246, 243, 230)

    def etched(draw):  # every shape three times: shadow, light edge, matt fill
        for d, c in ((0.22, low), (-0.18, high), (0.0, cut)):
            draw(d, c)
    for q, c in ((1.6, low), (1.9, ground), (2.5, cut), (2.75, ground)):
        p.poly([(q, q), (78 - q, q), (78 - q, 64 - q), (q, 64 - q)], c)
    n = 22
    for i in range(n):
        a = TAU * i / n
        x, y, along = 39 + 17.5 * math.cos(a), 32 + 17.5 * math.sin(a), a + PI / 2
        for s, size in ((-0.75, 5.0), (0.75, 5.0), (0.0, 5.6)):
            etched(lambda d, c: p.leaf(x + d, y + d, along + s, size, c, 0.42))
    for i in range(n // 2):
        a = TAU * (i + 0.25) / (n // 2)
        x, y, r = 39 + 17.5 * math.cos(a), 32 + 17.5 * math.sin(a), 2.5 if i % 2 else 1.9
        etched(lambda d, c: p.oval(x + d, y + d, r, r, c))
        for q, c in ((0.78, high), (0.68, cut), (0.42, low), (0.34, high)):
            p.oval(x, y, r * q, r * q, c)
    for sx, cx in ((1, 6.5), (-1, 71.5)):  # corners
        for sy, cy in ((1, 6.5), (-1, 57.5)):
            for da in (-0.75, 0.0, 0.75):
                etched(lambda d, c: p.leaf(cx + d, cy + d, math.atan2(sy, sx) + da, 5.2, c, 0.4))
            etched(lambda d, c: p.oval(cx + d, cy + d, 1.7, 1.7, c))
            p.oval(cx, cy, 0.9, 0.9, high)
    for q, c in ((11.2, DEEP), (11.0, GOLD), (10.4, DEEP), (10.2, ground)):
        p.oval(39, 32, q, q, c)
    p.ribbon(smooth([(39, 33), (39.4, 37), (38.4, 41)], 6), 0.55, GOLD)
    for a, y in ((0.35, 38.6), (PI - 0.35, 37)):
        p.leaf(39, y, a - (0.7 if a < 1 else -0.7), 4.4, GOLD, 0.5)
    for ring, (k, r, c) in enumerate(((6, 5.0, DEEP), (6, 4.7, GOLD), (5, 3.5, DEEP), (5, 3.2, LIGHT), (4, 2.1, DEEP), (4, 1.85, GOLD))):  # rose: petals turning inwards
        for i in range(k):
            a = TAU * i / k + (ring // 2) * 0.5
            p.oval(39 + r * 0.5 * math.cos(a), 29 + r * 0.5 * math.sin(a), r * 0.56, r * 0.56, c)
    p.ribbon(smooth([(38.2, 29.2), (39, 28.2), (39.9, 29), (39.2, 29.9)], 6), 0.3, DEEP)
    p.finish("sign", 0.15)


def spandrel_fill(p, inside, n, colour):
    g = p.rng
    for i in range(n * n):
        x, y = (i % n + 0.5) * p.w / n + g.uniform(-3, 3), (i // n + 0.5) * p.h / n + g.uniform(-3, 3)
        if inside(x, y):
            p.scroll(x, y, g.uniform(9, 12), g.uniform(0, TAU), g.choice((-1, 1)) * 1.5, 1.3, colour, True, g.choice((None, ROSE, (150, 70, 50))))


def ceiling():
    """Square 420 x 420 cm: garlands round a six-sided rosette with a laurel ring and stars, scrolls in the corners."""
    p, c = Paint(420, 420, 4.9, (206, 176, 116), 21), 210
    g = p.rng
    spandrel_fill(p, lambda x, y: math.hypot(x - c, y - c) > 216, 19, (122, 84, 34))
    for r, k in ((209, DEEP), (207, (226, 210, 172))):
        p.oval(c, c, r, r, k)
    for i in range(48):  # scroll border inside the rim
        a = TAU * i / 48
        p.scroll(c + 194 * math.cos(a), c + 194 * math.sin(a), 10, a, 1.4 if i % 2 else -1.4, 1.1, (118, 134, 134), True)
    for r, k in ((183, (150, 96, 40)), (182, (232, 218, 186))):
        p.oval(c, c, r, r, k)
    at = lambda r, a: (c + r * math.cos(a), c + r * math.sin(a))
    for k in range(6):
        a = TAU * k / 6
        x, y = at(150, a)
        p.wreath(x, y, 15, 19, GREEN, 22, 7)
        p.cameo(x, y, 9, 12, k)
        p.ribbon([at(100, a), at(128, a)], 1.6, (120, 150, 170))
        for s in (-1, 1):  # ribbon and garland to the next cameo
            pts = [at(118 + 26 * math.sin(PI * t / 12) + 3 * math.sin(t * 1.9), a + s * PI / 6 * t / 12) for t in range(13)]
            p.relief(smooth(pts, 6), 3.2, (128, 158, 176))
            for t, r in ((3, 10), (6, 14), (9.5, 17), (12, 19)):
                q = pts[int(t)]
                p.bouquet(*q, r * 0.9, n=8 if r < 14 else 12)
        b = at(135 + 8 * (k % 2), a + PI / 6 * 0.62)  # bird
        body = g.choice(((196, 110, 40), (90, 110, 70), (150, 60, 50)))
        for s in (-1, 1):
            p.leaf(*b, a + s * 1.0, 11, body, 0.5)
        p.leaf(*b, a + PI, 8, shade(body, 0.7), 0.4)
        p.oval(*b, 2.6, 2.6, shade(body, 1.2))
        for t in range(9):  # arabesque along each side of the hexagon
            u, v = at(103, a), at(103, a + TAU / 6)
            q = (u[0] + (v[0] - u[0]) * (t + 0.5) / 9, u[1] + (v[1] - u[1]) * (t + 0.5) / 9)
            along = math.atan2(v[1] - u[1], v[0] - u[0])
            for s in (-1, 1):
                p.leaf(*q, along + (0 if s > 0 else PI), 6, (RED, OLIVE, GOLD)[t % 3], 0.45)
            p.flower(*q, 2.4, (176, 70, 40))
    hexa = lambda r: [at(r, TAU * k / 6) for k in range(6)]
    p.poly(hexa(96), DEEP)
    p.poly(hexa(93), (236, 232, 222))
    for k in range(6):
        u, v = at(80, TAU * k / 6), at(80, TAU * (k + 1) / 6)
        for t in range(6):
            q = (u[0] + (v[0] - u[0]) * (t + 0.5) / 6, u[1] + (v[1] - u[1]) * (t + 0.5) / 6)
            p.scroll(*q, 6, TAU * k / 6, 1.4 if t % 2 else -1.4, 0.9, (150, 156, 178), True)
        p.daisy(*at(83, TAU * k / 6), 6, (206, 130, 40))
    p.poly(hexa(71), GOLD)
    p.poly(hexa(69), (128, 50, 34))
    for q, k in ((60.5, GOLD), (59, (238, 234, 222))):
        p.oval(c, c, q, q, k)
    p.wreath(c, c, 51, 51, GREEN, 46, 10, RED)
    for q, k in ((43, GOLD), (41.6, (232, 230, 220))):
        p.oval(c, c, q, q, k)
    for i in range(10):
        x, y = at(29, TAU * i / 10)
        p.poly([(x + (3.4 if j % 2 == 0 else 1.4) * math.cos(TAU * j / 10 + i), y + (3.4 if j % 2 == 0 else 1.4) * math.sin(TAU * j / 10 + i)) for j in range(10)], (214, 160, 50))
    p.finish("ceiling", 1.5)


def scrollwork():
    """Dark green and gold scrolls, 120 x 30 cm, for the coving."""
    p = Paint(120, 30, 12, (46, 50, 36), 33)
    for i in range(8):
        p.scroll(7.5 + 15 * i, 15, 7, 0 if i % 2 else PI, 1.6 if i % 2 else -1.6, 1.1, (150, 130, 66), True, (140, 70, 50))
    p.finish("scrollwork", 1.4)


def carpet():
    """Repeat of 120 x 120 cm: rose rings round gold flowers, joined by leafy garlands with bows, on near-black blue."""
    ink, p = (13, 15, 21), Paint(120, 120, 12, (13, 15, 21), 41)
    band, moss, straw, sky, rose = (168, 78, 80), (84, 98, 68), (182, 150, 78), (78, 108, 118), (182, 88, 94)

    def bloom(x, y, r, turn):
        """Open flower seen from above: broad notched petals round a blue-grey heart."""
        for q, c, k in ((r, straw, 0.0), (r * 0.66, shade(straw, 0.8), PI / 8), (r * 0.4, sky, 0.0)):
            for i in range(8):
                a = turn + k + TAU * i / 8
                at = lambda u, w: (x + q * u * math.cos(a + w), y + q * u * math.sin(a + w))
                for grow, tone in ((1.0, 0.45), (0.92, 0.95), (0.7, 1.2)):  # dark edge, petal, lighter middle
                    p.poly(smooth([at(0.1, 0), *(at(u * grow, w * grow) for u, w in ((0.6, -0.33), (0.93, -0.3), (1.0, -0.13), (0.9, 0), (1.0, 0.13), (0.93, 0.3), (0.6, 0.33)))], 6, True), shade(c, tone))
        p.oval(x, y, r * 0.13, r * 0.13, rose)

    def garland(x0, y0, x1, y1):
        a, L = math.atan2(y1 - y0, x1 - x0), math.hypot(x1 - x0, y1 - y0)
        at = lambda t: (x0 + (x1 - x0) * t, y0 + (y1 - y0) * t)
        for i in range(7):  # broad curled leaves, growing from both ends towards the rose in the middle
            t = 0.12 + 0.32 * i / 6
            for q, d in ((t, a), (1 - t, a + PI)):
                for s in (-1, 1):
                    p.leaf(*at(q), d + s * (0.75 - 0.35 * i / 6), L * (0.17 - 0.008 * i), (moss, shade(straw, 0.8), shade(moss, 1.35))[i % 3], 0.5)
        for s in (-1, 1):
            p.flower(*at(0.5 + 0.062 * s), 2.3, shade(rose, 0.8))
        p.flower(*at(0.5), 3.1, rose, 7)

    for ox in range(0, 121, 60):
        for oy in range(0, 121, 60):
            for q, c in ((17.6, shade(straw, 0.75)), (17.0, shade(band, 0.7)), (16.4, band), (13.9, shade(band, 0.7)), (13.4, shade(straw, 0.75)), (12.9, ink)):
                p.oval(ox, oy, q, q, c)
            bloom(ox, oy, 10.5, 0.0)
            bloom(ox + 30, oy + 30, 8.6, PI / 8)
            for sx in (-1, 1):
                for sy in (-1, 1):
                    garland(ox + 30 * sx, oy, ox, oy + 30 * sy)
    for ox in range(0, 121, 30):
        for oy in range(0, 121, 30):
            if (ox + oy) // 30 % 2:  # bows where the garlands cross
                for i in range(4):
                    a = PI / 2 * i
                    loop = [(ox + q * math.cos(a + w), oy + q * math.sin(a + w)) for q, w in ((0.5, 0), (4.5, -0.42), (7.4, -0.22), (7.6, 0.16), (4.6, 0.3), (0.5, 0))]
                    p.relief(smooth(loop, 8), 1.0, sky)
                    p.leaf(ox, oy, a + PI / 4, 5.2, band, 0.5)
                p.oval(ox, oy, 1.3, 1.3, straw)
    p.im = p.im.filter(ImageFilter.GaussianBlur(3))  # edges melt into the pile
    p.finish("carpet", 0.8)


JOBS = {**{f"panel_{i}": (panel, i) for i in range(6)}, "frieze": (frieze,), "medal": (medal,), "sign": (sign,), "ceiling": (ceiling,), "scrollwork": (scrollwork,), "carpet": (carpet,)}


def job(name):
    f, *a = JOBS[name]
    f(*a)
    return name


def ensure(again=()):
    """Paint every picture that is not in the cache yet."""
    todo = [k for k in JOBS if k in again or not (ART / f"{k}.jpg").exists()]
    if todo:
        with ProcessPoolExecutor(min(6, len(todo))) as pool:
            for name in pool.map(job, todo):
                print("painted", name)


if __name__ == "__main__":
    ensure(sys.argv[1:])
