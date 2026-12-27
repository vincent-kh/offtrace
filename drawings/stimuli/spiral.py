"""Pilot 0: re-implementation of the anchor's Swirl task (2605.15672 v2, App. D.1).

From the paper: 640 x 640 px canvas; one spiral with "S" at the start and "E" at the
end; exactly 8 dots in unique colours from {red, orange, yellow, green, blue,
purple, pink, brown}; density set by turns (Low 1.4-1.8, Moderate 1.8-2.2,
High 2.2-2.7) at fixed path length, line width, dot count and resolution; dots at
8/T angular directions, i.e. 360 deg * T / 8 apart; random rotation.

Not reported, so taken from our measurement of the paper's Fig. 13
(gonogo/RULES.md, section G): Archimedean spiral centred on the canvas, ring
spacing 41.7 px at High density, line width ~3.7 px, outer radius 107-120 px.
That fits path length L = 1000 px with inner radius r0 = 15 px. Dot size, label
placement, prompt wording and rotation direction are our choices.
"""
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont

CANVAS = 640
PATH_LEN = 1000.0
R0 = 15.0
LINE_W = 3.7
DOT_R = 7.0
FONT_PX = 20
DENSITY_TURNS = {"Low": (1.4, 1.8), "Moderate": (1.8, 2.2), "High": (2.2, 2.7)}
COLORS = {"red": (230, 25, 25), "orange": (255, 140, 0), "yellow": (235, 205, 0), "green": (30, 160, 50),
          "blue": (30, 80, 230), "purple": (140, 50, 180), "pink": (255, 105, 180), "brown": (140, 80, 30)}

PROMPT = ("The image shows one line that starts at S and ends at E, with 8 colored dots on it. "
          "Follow the line from S to E and list the colors of the dots in the order you pass them, "
          "separated by commas, then write \"end\". Answer with the list only.")


def _arclen(b, turns, r0=R0, m=6000):
    th = np.linspace(0, 2 * math.pi * turns, m)
    ds = np.sqrt((r0 + b * th) ** 2 + b ** 2)
    return float(np.sum((ds[1:] + ds[:-1]) / 2 * np.diff(th)))


def solve_b(turns, length=PATH_LEN, r0=R0):
    lo, hi = 1e-4, 200.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if _arclen(mid, turns, r0) < length:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


class Spiral:
    def __init__(self, density, rng):
        lo, hi = DENSITY_TURNS[density]
        self.density = density
        self.turns = float(rng.uniform(lo, hi))
        self.b = solve_b(self.turns)
        self.ring_spacing = 2 * math.pi * self.b
        self.rot = float(rng.uniform(0, 2 * math.pi))
        self.sign = 1 if rng.random() < 0.5 else -1          # rotation direction
        self.colors = [str(c) for c in rng.permutation(list(COLORS))]
        tmax = 2 * math.pi * self.turns
        th = np.linspace(0, tmax, 4000)
        self.path = self._xy(th)
        self.dot_theta = [(i + 0.5) * tmax / 8 for i in range(8)]
        self.dots = self._xy(np.array(self.dot_theta))

    def _xy(self, th):
        r = R0 + self.b * th
        a = self.rot + self.sign * th
        c = CANVAS / 2
        return np.c_[c + r * np.cos(a), c + r * np.sin(a)]

    def render(self, scale=1.0, ss=4):
        W = int(round(CANVAS * scale))
        img = Image.new("RGB", (W * ss, W * ss), (255, 255, 255))
        d = ImageDraw.Draw(img)
        k = scale * ss
        d.line([tuple(p) for p in self.path * k], fill=(0, 0, 0), width=max(1, int(round(LINE_W * k))),
               joint="curve")
        r = DOT_R * k
        for (x, y), cname in zip(self.dots * k, self.colors):
            d.ellipse([x - r, y - r, x + r, y + r], fill=COLORS[cname], outline=(0, 0, 0), width=max(1, int(k)))
        font = ImageFont.load_default(size=max(6, int(round(FONT_PX * k))))
        p0, p1 = self.path[0], self.path[12]
        t0 = (p0 - p1) / (np.linalg.norm(p0 - p1) + 1e-9)
        q0, q1 = self.path[-1], self.path[-13]
        t1 = (q0 - q1) / (np.linalg.norm(q0 - q1) + 1e-9)
        d.text(tuple((p0 + 13 * t0) * k), "S", fill=(0, 0, 0), font=font, anchor="mm")
        d.text(tuple((q0 + 13 * t1) * k), "E", fill=(0, 0, 0), font=font, anchor="mm")
        return img.reduce(ss)


def parse_colors(text):
    """Colour words in the order they appear (exact-match scoring uses the first 8)."""
    import re
    names = "|".join(COLORS)
    return [m.group(0).lower() for m in re.finditer(rf"\b({names})\b", text, flags=re.I)]
