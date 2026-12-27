#!/usr/bin/env python3
"""Varied line-tracing items (arm MX) to train the LoRA on, in place of SC's single drawing style.

    python -m fix.mix build --out data/mix_train --seed 0 --n 1000        # training items
    python -m fix.mix build --out data/mix_test --seed 1 --n 100          # fresh items of the same mix
    python -m fix.lora_sc train --model Qwen3-VL-8B --layers 12-19 --train-set data/mix_train --out ...
    python -m fix.old_tests run --test mix --model Qwen3-VL-8B --adapter ... --out ...
    python -m fix.old_tests report --test mix a.csv b.csv
    python -m fix.mix shrink --src data/mix_train --out data/mix_train_448 --size 448

Why. The adapters trained on SC solve SC and carry over to our other line tasks, but not to
TraversalBench (fix/SUMMARY_2026-12-15.md). Either 1,000 items of one drawing style taught them that
style, or this kind of adapter does not learn to trace at all. Training on varied items, same number,
same adapter, and testing on TraversalBench again separates the two.

What varies, each drawn independently per item:
  line      grid    SC's wandering curve (stimuli/single_curve.make_line), never crosses itself
            smooth  a spline through random points
            poly    straight stretches with corners
  crossings smooth and poly: 0, 1-3 or 4-8 self-crossings
  markers   dots named by colour (5-9), coloured shapes named by colour and shape (6-17), or lettered
            discs (6-17); on poly lines at every corner or spread along the line
  ends      boxed S and E, or no boxes and the start marker named in the question (then the answer
            begins with it)
  drawing   canvas 448, 576 or 672 px; line width, line colour, background, marker size, outline
  question  four wordings

TraversalBench stays unseen: none of its geometry, images or wording is used here. The mix does cover
what it consists of (straight stretches, crossings, coloured shapes, a named start, up to 17 markers),
so a gain there shows transfer to another group's items, not to an unfamiliar kind of task. Differences
kept on purpose: our colours and shape drawings (triangle points up, not left; no plus), our wording.

Checks on every item, on the finished line; an item that fails is drawn again:
  - crossings meet at 30 degrees or more, and away from them the line keeps clear of itself;
  - no marker lies on a part of the line that does not stop at it; markers keep clear of each other;
  - all names in an image differ.

Report: exact order, positions right (a named start does not count), invalid replies, by crossings and
by marker kind, then every pair of models. `nearest` always goes to the closest marker not yet visited.
"""
import argparse
import csv
import hashlib
import math
import os
import re

import numpy as np

COLOURS = dict(red=(214, 39, 40), orange=(255, 127, 14), yellow=(240, 205, 30), green=(44, 150, 60), blue=(40, 90, 215),
               purple=(140, 70, 190), pink=(250, 120, 185), brown=(135, 85, 45), cyan=(60, 200, 215))
SHAPES = ["circle", "square", "triangle", "diamond", "star", "cross"]
LETTERS = [c for c in "ABCDFGHJKLMNPQRTUVWXYZ"]            # without S, E (the ends), I and O
LINES = [(0, 0, 0)] * 4 + [(70, 70, 70), (125, 125, 125), (25, 40, 110), (110, 25, 35), (15, 80, 60)]
GROUNDS = [(255, 255, 255)] * 4 + [(246, 244, 236), (236, 242, 248), (240, 240, 240)]
LEVELS = {"0": (0, 0), "1-3": (1, 3), "4-8": (4, 8)}
CODE = 21                                                  # rng stream
MIN_ANGLE, BACK = 30.0, 70.0
FIELDS = ["arm", "seed", "scene_id", "item_id", "image", "prompt", "prompt_kind", "answer_seq", "token_grid", "scale",
          "canvas_px", "line_width_px", "line", "marks", "ends", "n_markers", "level", "n_cross", "nearest"]


# ---------------------------------------------------------------- geometry

def seg_cross(a, b, C, D):
    """points where segment a-b crosses the segments C[i]-D[i], and the angle (degrees) there."""
    r, s = b - a, D - C
    den = r[0] * s[:, 1] - r[1] * s[:, 0]
    q = C - a
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (q[:, 0] * s[:, 1] - q[:, 1] * s[:, 0]) / den
        u = (q[:, 0] * r[1] - q[:, 1] * r[0]) / den
        ok = (np.abs(den) > 1e-9) & (t > 0) & (t < 1) & (u > 0) & (u < 1)
        ang = np.degrees(np.arcsin(np.clip(np.abs(den) / (np.linalg.norm(r) * np.linalg.norm(s, axis=1)), 0, 1)))
    return a + t[ok, None] * r, ang[ok]


def to_seg(p, a, b):
    """distance of the points p to the segment a-b."""
    v = b - a
    t = np.clip(((p - a) @ v) / (v @ v), 0, 1)
    return np.linalg.norm(p - a - t[:, None] * v, axis=1)


def grow(rng, n, size, clear, lo, hi):
    """n corner points joined in order, with lo to hi crossings; None if it gets stuck."""
    m = clear + 8
    P, total = [rng.uniform(m, size - m, 2)], 0
    while len(P) < n:
        want_more = total < lo or (total < hi and rng.random() < 0.5)
        best = None
        for _ in range(60):
            th, d = rng.uniform(0, 2 * math.pi), size * rng.uniform(0.10, 0.60)
            q = P[-1] + d * np.array([math.cos(th), math.sin(th)])
            if (q < m).any() or (q > size - m).any():
                continue
            A = np.array(P)
            if np.linalg.norm(A - q, axis=1).min() < 2 * clear:
                continue
            c = 0
            if len(P) > 1:
                u, v = P[-2] - P[-1], q - P[-1]
                if (u @ v) / (np.linalg.norm(u) * np.linalg.norm(v)) > math.cos(math.radians(MIN_ANGLE + 5)):
                    continue
                if to_seg(A[:-1], A[-1], q).min() < clear:
                    continue
                if min(to_seg(q[None], A[i], A[i + 1])[0] for i in range(len(A) - 1)) < clear:
                    continue
                x, ang = seg_cross(A[-1], q, A[:-2], A[1:-1]) if len(P) > 2 else ([], np.zeros(0))
                c = len(x)
                if total + c > hi or (c and ang.min() < MIN_ANGLE + 2):
                    continue
            if best is None or (want_more and c > 0):
                best = (q, c)
            if not want_more or c > 0:
                break
        if best is None:
            return None
        P.append(best[0])
        total += best[1]
    return np.array(P) if total >= lo else None


def spline(P, step=1.0):
    """centripetal Catmull-Rom curve through P."""
    Q = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    out = []
    for p0, p1, p2, p3 in zip(Q[:-3], Q[1:-2], Q[2:-1], Q[3:]):
        k = [0.0]
        for a, b in ((p0, p1), (p1, p2), (p2, p3)):
            k.append(k[-1] + math.sqrt(np.linalg.norm(b - a)))
        t = np.linspace(k[1], k[2], 60, endpoint=False)[:, None]
        a1 = (k[1] - t) / (k[1] - k[0]) * p0 + (t - k[0]) / (k[1] - k[0]) * p1
        a2 = (k[2] - t) / (k[2] - k[1]) * p1 + (t - k[1]) / (k[2] - k[1]) * p2
        a3 = (k[3] - t) / (k[3] - k[2]) * p2 + (t - k[2]) / (k[3] - k[2]) * p3
        b1 = (k[2] - t) / (k[2] - k[0]) * a1 + (t - k[0]) / (k[2] - k[0]) * a2
        b2 = (k[3] - t) / (k[3] - k[1]) * a2 + (t - k[1]) / (k[3] - k[1]) * a3
        out.append((k[2] - t) / (k[2] - k[1]) * b1 + (t - k[1]) / (k[2] - k[1]) * b2)
    return np.vstack(out + [P[-1:]])


def arc(L):
    return np.r_[0, np.cumsum(np.linalg.norm(np.diff(L, axis=0), axis=1))]


def at(L, s, t):
    return np.c_[np.interp(t, s, L[:, 0]), np.interp(t, s, L[:, 1])]


def check_line(L, width):
    """the crossings' positions if the finished line is readable, else None."""
    s = arc(L)
    q = at(L, s, np.arange(0, s[-1], 4.0))
    X, worst = [], 90.0
    for i in range(len(L) - 3):
        x, ang = seg_cross(L[i], L[i + 1], L[i + 2:-1], L[i + 3:])
        if len(x):
            X.append(x)
            worst = min(worst, ang.min())
    X = np.vstack(X) if X else np.zeros((0, 2))
    if worst < MIN_ANGLE:
        return None
    if len(X) > 1 and (np.linalg.norm(X[:, None] - X[None], axis=2) + np.eye(len(X)) * 1e9).min() < 16 + width:
        return None
    d = np.linalg.norm(q[:, None] - q[None], axis=2)
    i, j = np.nonzero(d < width + 9)
    far = (j - i) * 4.0 > BACK
    i, j = i[far], j[far]
    if len(i) and (not len(X) or np.linalg.norm((q[i] + q[j])[:, None] / 2 - X[None], axis=2).min(1).max() > 34):
        return None
    return X


def marks_clear(L, t, radii, width):
    s = arc(L)
    M, u = at(L, s, t), np.arange(0, s[-1], 3.0)
    q = at(L, s, u)
    d = np.linalg.norm(M[:, None] - M[None], axis=2) + np.eye(len(M)) * 1e9
    if (d < radii[:, None] + radii[None] + 5).any():
        return None
    for p, ti, r in zip(M, t, radii):
        off = np.abs(u - ti) > 2.5 * r + 6
        if np.linalg.norm(q[off] - p, axis=1).min() < r + width / 2 + 4:
            return None
    return M


def make(rng, line, level, marks, ends):
    """one item's geometry: line, marker points (the boxed ends included), crossings per stretch."""
    from stimuli import single_curve as SC
    lo, hi = LEVELS[level]
    for _ in range(4000):
        size = int(rng.choice([448, 576, 672]))
        k = size / 448
        width = float(rng.uniform(1.5, 5.0) * k ** 0.5)
        r = float(rng.uniform(6.5, 9.5) * k)
        n = int(rng.integers(5, 10)) if marks == "colour" else int(rng.integers(6, 18))
        total = n + 2 if ends == "box" else n
        radii = np.full(total, r)
        if ends == "box":
            radii[[0, -1]] = 12 * k * math.sqrt(2)
        corner = line == "poly" and rng.random() < 0.7        # a marker at every corner
        if line == "grid":
            P = SC.make_line(rng, 64.0, 6)[0][::2] * k
        else:
            m = total if corner else int(rng.integers(5, 12))
            P = grow(rng, m, size, radii.max() + width / 2 + 6, lo, hi)
            if P is None:
                continue
            if line == "smooth":
                P = spline(P)
                if P.min() < radii.max() + 2 or P.max() > size - radii.max() - 2:
                    continue
        X = check_line(P, width)
        if X is None or not lo <= len(X) <= hi:
            continue
        s = arc(P)
        for _ in range(20):
            if corner:
                t = s.copy()
            else:
                t = s[-1] / (total - 1) * (np.arange(total) + np.r_[0, rng.uniform(-0.35, 0.35, total - 2), 0])
            M = marks_clear(P, t, radii, width)
            if M is not None or corner:
                break
        if M is not None:
            return dict(P=P, M=M, X=len(X), size=size, width=width, r=r, n=n, k=k)
    raise RuntimeError(f"no valid item for {line}, {level}, {marks}, {ends}")


# ---------------------------------------------------------------- drawing

def shape_points(shape, x, y, r):
    if shape == "square":
        h = 0.86 * r
        u = [(-h, -h), (h, -h), (h, h), (-h, h)]
    elif shape == "triangle":
        u = [(0, -1.1 * r), (r, 0.75 * r), (-r, 0.75 * r)]
    elif shape == "diamond":
        u = [(0, -1.15 * r), (0.85 * r, 0), (0, 1.15 * r), (-0.85 * r, 0)]
    elif shape == "star":
        u = [((1.15 if j % 2 == 0 else 0.5) * r * math.sin(j * math.pi / 5),
              -(1.15 if j % 2 == 0 else 0.5) * r * math.cos(j * math.pi / 5)) for j in range(10)]
    else:                                                   # cross: an x
        a, b = 0.36 * r, 1.1 * r
        c = math.sqrt(0.5)
        u = [(-a, -b), (a, -b), (a, -a), (b, -a), (b, a), (a, a), (a, b), (-a, b), (-a, a), (-b, a), (-b, -a), (-a, -a)]
        u = [((p - q) * c, (p + q) * c) for p, q in u]
    return [(x + p, y + q) for p, q in u]


def draw(g, names, marks, ends, rng, ss=4):
    from PIL import Image, ImageDraw, ImageFont
    ground = GROUNDS[rng.integers(len(GROUNDS))]
    ink = LINES[rng.integers(len(LINES))]
    outline = round(float(rng.uniform(0.8, 1.8)) * g["k"] * ss) if rng.random() < 0.5 else 0
    tint = {c: tuple(int(v) for v in np.clip(np.array(rgb) + rng.integers(-12, 13, 3), 0, 255)) for c, rgb in COLOURS.items()}
    disc = [(255, 255, 255), (225, 232, 245), (250, 235, 205)][rng.integers(3)]
    im = Image.new("RGB", (g["size"] * ss,) * 2, ground)
    d = ImageDraw.Draw(im)
    w = max(1, round(g["width"] * ss))
    pts = [tuple(float(v) for v in p) for p in g["P"] * ss]
    d.line(pts, fill=ink, width=w, joint="curve")
    r = g["r"] * ss
    M = g["M"] * ss
    if ends == "box":
        b = 12 * g["k"] * ss
        font = ImageFont.load_default(size=18 * g["k"] * ss)
        for (x, y), t in ((M[0], "S"), (M[-1], "E")):
            d.rectangle([x - b, y - b, x + b, y + b], fill=(255, 255, 255), outline=(0, 0, 0), width=round(2 * g["k"] * ss))
            d.text((x, y), t, fill=(0, 0, 0), font=font, anchor="mm")
        M = M[1:-1]
    font = ImageFont.load_default(size=1.35 * r)
    for (x, y), name in zip(M, names):
        if marks == "letter":
            d.ellipse([x - r, y - r, x + r, y + r], fill=disc, outline=(0, 0, 0), width=max(outline, ss))
            d.text((x, y), name, fill=(0, 0, 0), font=font, anchor="mm")
            continue
        colour, shape = name.split() if marks == "shape" else (name, "circle")
        if shape == "circle":
            d.ellipse([x - r, y - r, x + r, y + r], fill=tint[colour], outline=(0, 0, 0) if outline else None, width=outline)
            continue
        p = shape_points(shape, x, y, r)
        d.polygon(p, fill=tint[colour])
        if outline:
            d.line(p + p[:2], fill=(0, 0, 0), width=outline, joint="curve")
    return im.reduce(ss)


def question(rng, marks, ends, n, first):
    thing = {"colour": "colored dots", "shape": "colored shapes", "letter": "lettered circles"}[marks]
    name = {"colour": "colors", "shape": "colors and shapes", "letter": "letters"}[marks]
    how = {"colour": "Name each dot by its color.", "letter": "Name each circle by its letter.",
           "shape": "Name each one by its color and then its shape (" + ", ".join(SHAPES[:-1]) + " or " + SHAPES[-1] + ")."}[marks]
    if ends == "box":
        start, count = "S", f"all {n}"
        both = "starts at S and ends at E"
        tail = ""
    else:
        start = {"colour": f"the {first} dot", "shape": f"the {first}", "letter": f"circle {first}"}[marks]
        count = f"all {n}, beginning with {start}"
        both = f"starts at {start}"
        tail = f" Begin the list with {start}."
    return [
        f"The image shows one line that {both}, with {n} {thing} on it. Follow the line from its start to its end and list the "
        f"{name} in the order you pass them, separated by commas.{tail} {how if marks == 'shape' else ''}".rstrip() + " Answer with the list only.",
        f"Trace the line from {start} to its other end. Write down the {thing} in the order the line reaches them, {count}. "
        f"{how} Reply with a comma-separated list and nothing else.",
        f"Put your finger on {start} and move along the line without leaving it. Which of the {n} {thing} do you meet, in order?{tail} "
        f"{how} Give only the names, separated by commas.",
        f"{n} {thing} sit on a single line that may cross itself. In what order does the line visit them when you begin at {start}?"
        f"{tail} {how} Output only the ordered list, separated by commas.",
    ][rng.integers(4)]


# ---------------------------------------------------------------- build

def plan(i):
    """the mix: item i's kind of line, crossings, markers and ends (fixed shares in every 80 items)."""
    line, level = ([("grid", "0")] * 4 + [("smooth", "0")] * 2 + [("smooth", "1-3")] * 2 + [("smooth", "4-8")] * 2
                   + [("poly", "0")] * 2 + [("poly", "1-3")] * 2 + [("poly", "4-8")] * 2)[i % 16]
    marks = ["colour", "shape", "shape", "letter", "shape"][(i // 16 + i) % 5]
    return line, level, marks, "box" if (i // 16 + i // 4 + i) % 2 else "marker"


def item(seed, i):
    rng = np.random.default_rng([seed, CODE, i])
    line, level, marks, ends = plan(i)
    g = make(rng, line, level, marks, ends)
    pool = {"colour": list(COLOURS), "letter": LETTERS, "shape": [f"{c} {s}" for c in COLOURS for s in SHAPES]}[marks]
    names = [str(pool[j]) for j in rng.choice(len(pool), g["n"], replace=False)]
    M = g["M"][:-1] if ends == "box" else g["M"]               # the start, then the markers
    left, cur, near = list(range(1, len(M))), 0, [] if ends == "box" else [names[0]]
    while left:
        cur = min(left, key=lambda j: (math.dist(M[cur], M[j]), j))
        left.remove(cur)
        near.append(names[cur - 1] if ends == "box" else names[cur])
    img = draw(g, names, marks, ends, rng)
    sid = f"MX-s{seed}-{i:04d}"
    return img, dict(arm="MX", seed=seed, scene_id=sid, item_id=sid, image=f"MX/{sid}.png",
                     prompt=question(rng, marks, ends, g["n"], names[0]), prompt_kind="path", answer_seq=",".join(names),
                     token_grid=32, scale=1, canvas_px=g["size"], line_width_px=round(g["width"], 2), line=line, marks=marks,
                     ends=ends, n_markers=g["n"], level=level, n_cross=g["X"], nearest=",".join(near))


def _job(args):
    out, seed, i = args
    img, row = item(seed, i)
    img.save(os.path.join(out, row["image"]))
    return row


def build(a):
    from multiprocessing import Pool
    os.makedirs(os.path.join(a.out, "MX"), exist_ok=True)
    with Pool(a.workers) as pool:
        rows = []
        for r in pool.imap(_job, [(a.out, a.seed, i) for i in range(a.n)], chunksize=4):
            rows.append(r)
            if len(rows) % 100 == 0:
                print(f"{len(rows)}/{a.n}", flush=True)
    path = os.path.join(a.out, "manifest.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    md5 = hashlib.md5(open(path, "rb").read().replace(b"\r\n", b"\n")).hexdigest()
    print(f"{len(rows)} items: {path} (md5 {md5})")
    for key in ("line", "level", "marks", "ends", "canvas_px"):
        v = [str(r[key]) for r in rows]
        print(f"  {key}: " + ", ".join(f"{x} {v.count(x)}" for x in sorted(set(v))))


def shrink(a):
    """the same items with every canvas scaled to --size px, for a model that takes one fixed image size (InternVL3.5)."""
    from PIL import Image
    os.makedirs(os.path.join(a.out, "MX"), exist_ok=True)
    rows = list(csv.DictReader(open(os.path.join(a.src, "manifest.csv"), encoding="utf-8")))
    n = 0
    for r in rows:
        img = Image.open(os.path.join(a.src, r["image"])).convert("RGB")
        if img.size != (a.size, a.size):
            r["line_width_px"] = round(float(r["line_width_px"]) * a.size / img.width, 2)
            img, n = img.resize((a.size, a.size), Image.LANCZOS), n + 1
        r["canvas_px"] = a.size
        img.save(os.path.join(a.out, r["image"]))
    with open(os.path.join(a.out, "manifest.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} items in {a.out} at {a.size} px, {n} of them scaled down; questions and answers unchanged")


# ---------------------------------------------------------------- report

def parse(raw, marks):
    """one name per comma-separated entry of the reply; "" where it is not a name of this kind."""
    pat = {"colour": rf"\b({'|'.join(COLOURS)})\b", "letter": r"\b([A-Z])\b",
           "shape": rf"\b({'|'.join(COLOURS)})\s+({'|'.join(SHAPES)})\b"}[marks]
    out = []
    for part in raw.strip().strip(".").split(","):
        m = re.search(pat, part, 0 if marks == "letter" else re.I)
        out.append((" ".join(m.groups()) if marks == "letter" else " ".join(m.groups()).lower()) if m else "")
    return out


def report(a, runs, items):
    man = {r["item_id"]: r for r in csv.DictReader(open(a.mix_manifest, encoding="utf-8"))}
    n = len(items)
    bi = np.random.default_rng(0).integers(n, size=(a.boot, n))
    ci = lambda x: "[{:+.1f}, {:+.1f}]".format(*np.percentile(x, [2.5, 97.5]) * 100)

    def score(reply):
        ex, pos, bad = [], [], []
        for s in items:
            got, want, skip = reply(s), man[s]["answer_seq"].split(","), int(man[s]["ends"] == "marker")
            ex.append(got == want)
            pos.append(np.mean([i < len(got) and got[i] == want[i] for i in range(skip, len(want))]))
            bad.append(len(got) != len(want) or "" in got)
        return np.array(ex, float), np.array(pos), np.array(bad, float)

    res = [("nearest (rule)", score(lambda s: man[s]["nearest"].split(",")))]
    res += [(name, score(lambda s, rows=rows: parse(rows[s]["raw"], man[s]["marks"]))) for name, rows in runs]
    print(f"Mixed items (fix/mix.py), {n}, none trained on. Percent; 95 % CI, bootstrap over items.")
    print(f"\n{'model':28s} {'exact':>22s} {'positions right':>22s} {'invalid':>8s}")
    for name, (ex, pos, bad) in res:
        print(f"{name:28s} {ex.mean() * 100:5.1f} {ci(ex[bi].mean(1)):>16s} {pos.mean() * 100:5.1f} {ci(pos[bi].mean(1)):>16s} {bad.mean() * 100:8.1f}")
    for key in ("line", "level", "marks", "ends"):
        v = np.array([man[s][key] for s in items])
        print(f"\npositions right by {key}: " + ", ".join(f"{x} (n = {(v == x).sum()})" for x in sorted(set(v))))
        for name, (ex, pos, bad) in res:
            print(f"{name:28s} " + "  ".join(f"{pos[v == x].mean() * 100:5.1f}" for x in sorted(set(v))))
    print("\npaired over items")
    for j, (name, m) in enumerate(res[1:], 1):
        for base, k in res[1:j]:
            print(f"{name} against {base}: exact {(m[0] - k[0]).mean() * 100:+.1f} {ci((m[0] - k[0])[bi].mean(1))}   "
                  f"positions {(m[1] - k[1]).mean() * 100:+.1f} {ci((m[1] - k[1])[bi].mean(1))}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out", required=True)
    b.add_argument("--seed", type=int, required=True)
    b.add_argument("--n", type=int, required=True)
    b.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    k = sub.add_parser("shrink")
    k.add_argument("--src", required=True)
    k.add_argument("--out", required=True)
    k.add_argument("--size", type=int, default=448)
    a = ap.parse_args()
    (build if a.cmd == "build" else shrink)(a)


if __name__ == "__main__":
    main()
