"""Single-curve images (arm SC): one line, coloured dots along it, and their true order.

One line per image, from a boxed S to a boxed E, with 8 coloured dots on it. The truth
is the order in which the line passes the 8 colours (`Item.order`). Only the images and
their ground truth live here; prompts, models and scoring of replies are left to the
evaluation code.

Dots follow the anchor paper's Swirl task (arXiv 2605.15672): its 8 colours, each used
once per image (red, orange, yellow, green, blue, purple, pink, brown; RGB values from
stimuli/spiral.py), plain filled circles with no outline, drawn on top of the line. The
paper gives no dot size; DOT_R = 7 px (14 px across) is close to the dots in its
figures scaled to our 448 px canvas (about 13 px). The paper does not box S and E; we
do, so the two ends are not mistaken for each other or for the line.

The line: a random Hamiltonian path on a `grid` x `grid` lattice of `cell` px cells
(backbite moves from a boustrophedon start), corners rounded by Chaikin cutting, then
bent by a smooth random displacement field (3 plane waves per axis, max gradient about
WARP_GMAX), so runs are neither straight nor axis-aligned and there is no grid to copy
out. The figure is about grid x cell px wide (384 px by default) at a random place on
the 448 px canvas. Neighbouring runs of the line are about one cell apart.

Markers: S at the start, E at the end, 8 dots at even arc-length steps with +-25 %
jitter. Each item records, without any model:
- `clear_min`, `clear_med`: distance from the line to itself, over pairs of points more
  than 2 cells apart along it (min, and median of each point's nearest such point);
- the order four shortcuts give (`baselines`), which read only dot positions:
  nn      start at S, always step to the nearest unused dot;
  dist_S  sort by straight-line distance from S;
  angle   sort by angle around the dots' centroid starting at S (either direction);
  reading row by row, rows one cell tall (any of the 8 page rotations/flips).
  angle and reading take, per item, the direction with the most dots right before
  the first mistake (`prefix`), ties broken by pairs. So they are an upper bound on
  what an answer using that cue could get.
No item is rejected on its baselines (the baselines are reported, not filtered on).
The only redraws are validity checks: the line must stay at least CLEAR_MIN_FRAC cells
from itself, fit on the canvas, and every dot and box must stay clear of other parts
of the line and of each other (the clearance radius is set by the S/E boxes).
"""
import math
from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import scene as S
from . import spiral as SP

BASE = S.BASE
LINE_W = S.LINE_W
K = 8                                   # dots between S and E
COLORS = SP.COLORS                      # the anchor's 8 colours, name -> RGB
assert len(COLORS) == K
DOT_R = SP.DOT_R                        # 7 px
BOX, FONT_PX = 12.0, S.FONT_PX          # S and E boxes, 18 px letters as in the main scenes
EDGE = 22.0                             # canvas margin for dots and boxes
WARP_GMAX = 0.35
CLEAR_MIN_FRAC = 0.6
JITTER = 0.25
BASELINES = ["nn", "dist_S", "angle", "reading"]


@dataclass
class Item:
    P: np.ndarray                       # the line, ~1 px steps, S end first
    pts: np.ndarray                     # (K + 2, 2): S, the K dots in line order, E
    names: list                         # "S", K colour names, "E"
    meta: dict = field(default_factory=dict)

    @property
    def order(self):
        return self.names[1:-1]


# ---------------------------------------------------------------- geometry

def backbite(n, rng, moves):
    """Random Hamiltonian path on an n x n grid: backbite moves from a boustrophedon."""
    path = [(x if y % 2 == 0 else n - 1 - x, y) for y in range(n) for x in range(n)]
    for _ in range(moves):
        if rng.random() < 0.5:
            path.reverse()
        x, y = path[0]
        nb = [(x + dx, y + dy) for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))
              if 0 <= x + dx < n and 0 <= y + dy < n]
        pos = {c: i for i, c in enumerate(path)}
        j = pos[nb[rng.integers(len(nb))]]
        if j > 1:
            path = path[:j][::-1] + path[j:]
    return path


def chaikin(P, it=4):
    for _ in range(it):
        Q = [P[0]]
        for a, b in zip(P[:-1], P[1:]):
            Q += [0.75 * a + 0.25 * b, 0.25 * a + 0.75 * b]
        Q.append(P[-1])
        P = np.array(Q)
    return P


def resample(P, step=1.0):
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    t = np.arange(0, d[-1], step)
    return np.c_[np.interp(t, d, P[:, 0]), np.interp(t, d, P[:, 1])], float(d[-1])


def warp_field(rng, F, gmax=WARP_GMAX):
    """Smooth displacement: 3 plane waves per axis, scaled so the gradient stays below gmax."""
    comps = []
    for _ in range(2):
        f = rng.uniform(0.8, 1.6, 3)                 # cycles across the figure
        th = rng.uniform(0, 2 * math.pi, 3)
        ph = rng.uniform(0, 2 * math.pi, 3)
        a = rng.uniform(0.5, 1.0, 3)
        k = 2 * math.pi * f[:, None] * np.c_[np.cos(th), np.sin(th)] / F
        a *= gmax / np.sum(a * np.linalg.norm(k, axis=1))
        comps.append((k, a, ph))

    def fn(P):
        out = P.copy()
        for ax, (k, a, ph) in enumerate(comps):
            out[:, ax] += np.sum(a * np.sin(P @ k.T + ph), axis=1)
        return out
    return fn


def self_distance(P, sep, every=3):
    """For points of P (every `every`-th), the distance to the nearest point more than
    `sep` px away along the line. Returns (arc positions, distances)."""
    Q = P[::every]
    t = np.arange(len(Q)) * float(every)
    d = np.linalg.norm(Q[:, None] - Q[None], axis=2)
    d[np.abs(t[:, None] - t[None]) <= sep] = np.inf
    return t, d.min(1)


def make_line(rng, cell, grid):
    for _ in range(200):
        cells = np.array(backbite(grid, rng, 20 * grid * grid), float)
        P, _ = resample(chaikin(cells * cell + cell / 2))
        P, L = resample(warp_field(rng, grid * cell)(P))
        lo, hi = P.min(0), P.max(0)
        room = BASE - 2 * EDGE - (hi - lo)
        if (room < 0).any():
            continue
        P = P - lo + EDGE + rng.uniform(0, 1, 2) * room
        _, near = self_distance(P, 2 * cell)
        if near.min() >= CLEAR_MIN_FRAC * cell:
            return P, L, float(near.min()), float(np.median(near))
    raise RuntimeError("no valid line in 200 draws")


def place(P, L, rng):
    """Arc positions (px) of S, the K dots and E."""
    step = L / (K + 1)
    t = step * (np.arange(K + 2) + np.r_[0, rng.uniform(-JITTER, JITTER, K), 0])
    t[0], t[-1] = 0, L - 1
    return np.clip(np.round(t).astype(int), 0, len(P) - 1)


def discs_clear(P, idx, cell):
    """Every dot/box is clear of the others and of parts of the line not its own. The
    radius is the S/E box's, the larger of the two markers."""
    pts = P[idx]
    r = max(DOT_R, BOX * math.sqrt(2))
    dd = np.linalg.norm(pts[:, None] - pts[None], axis=2) + np.eye(len(pts)) * 1e9
    if dd.min() < 2 * r + 2:
        return False
    t = np.arange(len(P))
    for i in idx:
        far = np.abs(t - i) > 2 * cell
        if np.linalg.norm(P[far] - P[i], axis=1).min() < r + LINE_W + 2:
            return False
    return True


def make_item(rng, cell=64.0, grid=6):
    for _ in range(100):
        P, L, cmin, cmed = make_line(rng, cell, grid)
        idx = place(P, L, rng)
        if discs_clear(P, idx, cell):
            break
    else:
        raise RuntimeError("no valid dot placement in 100 lines")
    colours = [str(c) for c in rng.permutation(list(COLORS))]
    it = Item(P=P, pts=P[idx], names=["S"] + colours + ["E"])
    it.meta.update(cell=cell, grid=grid, line_len=round(L, 1), clear_min=round(cmin, 2),
                   clear_med=round(cmed, 2), arc=[int(i) for i in idx])
    it.meta["baselines"] = baselines(it)
    return it


# ---------------------------------------------------------------- baselines and scoring

def score(pred, truth):
    """pred, truth: colour lists. exact; pairs = share of truth's pairs that pred keeps
    in order (a missing colour loses its pairs); prefix = leading colours right."""
    rank = {v: i for i, v in enumerate(pred)}
    pairs = np.mean([a in rank and b in rank and rank[a] < rank[b] for a, b in combinations(truth, 2)])
    prefix = 0
    for x, y in zip(pred, truth):
        if x != y:
            break
        prefix += 1
    return dict(exact=int(list(pred[:len(truth)]) == list(truth) and len(pred) >= len(truth)),
                pairs=float(pairs), prefix=prefix)


def _nn(Sp, X):
    left, cur, out = list(range(len(X))), Sp, []
    while left:
        i = min(left, key=lambda j: np.linalg.norm(X[j] - cur))
        out.append(i)
        left.remove(i)
        cur = X[i]
    return [out]


def _dist(Sp, X):
    return [list(np.argsort(np.linalg.norm(X - Sp, axis=1), kind="stable"))]


def _angle(Sp, X):
    c = X.mean(0)
    a0 = math.atan2(Sp[1] - c[1], Sp[0] - c[0])
    a = (np.arctan2(X[:, 1] - c[1], X[:, 0] - c[0]) - a0) % (2 * math.pi)
    return [list(np.argsort(a, kind="stable")), list(np.argsort(-a, kind="stable"))]


def _reading(X, cell):
    outs = []
    for k in range(4):
        for flip in (False, True):
            R = np.linalg.matrix_power(np.array([[0, -1], [1, 0]], float), k)
            Y = (X - BASE / 2) @ R.T
            if flip:
                Y[:, 0] = -Y[:, 0]
            outs.append(list(np.lexsort((Y[:, 0], np.floor(Y[:, 1] / cell)))))
    return outs


def baselines(it):
    """Each shortcut's order of the K dots (for angle and reading, the direction with
    the highest prefix, then pairs)."""
    Sp, X, truth = it.pts[0], it.pts[1:-1], it.order
    cands = {"nn": _nn(Sp, X), "dist_S": _dist(Sp, X), "angle": _angle(Sp, X),
             "reading": _reading(X, it.meta["cell"])}
    out = {}
    for b, os_ in cands.items():
        orders = [[truth[j] for j in o] for o in os_]
        out[b] = max(orders, key=lambda o: (score(o, truth)["prefix"], score(o, truth)["pairs"]))
    return out


# ---------------------------------------------------------------- rendering

def render(it, scale=1.0, ss=4):
    W = int(round(BASE * scale))
    k = scale * ss
    img = Image.new("RGB", (W * ss, W * ss), (255, 255, 255))
    d = ImageDraw.Draw(img)
    d.line([tuple(p) for p in it.P[::2] * k], fill=(0, 0, 0), width=max(1, int(round(LINE_W * k))),
           joint="curve")
    font = ImageFont.load_default(size=FONT_PX * k)
    for i, (p, t) in enumerate(zip(it.pts * k, it.names)):
        if i in (0, len(it.names) - 1):          # S and E: boxed, so they read as the two ends
            r = BOX * k
            d.rectangle([p[0] - r, p[1] - r, p[0] + r, p[1] + r], fill=(255, 255, 255), outline=(0, 0, 0),
                        width=int(2 * k))
            d.text(tuple(p), t, fill=(0, 0, 0), font=font, anchor="mm")
        else:                                    # plain filled dot on top of the line, no outline
            r = DOT_R * k
            d.ellipse([p[0] - r, p[1] - r, p[0] + r, p[1] + r], fill=COLORS[t])
    return img.reduce(ss)
