"""Main stimuli: smooth non-crossing curves with one controlled competition segment.

A scene is built in a local frame and then randomly rotated and flipped (D4):

    S ~~~~~~~ ramp                              ramp ~~~~~~~ answer letter
                  \\                            /
                   A ========= target ======== B          (y = y0)
                   Ad ======== distractor ==== Bd         (y = y0 + gap)
                  /                            \\
    letter ~~~ ramp                              ramp ~~~~~~ jump letter

- The target starts at S. Over the competition segment (length SEG_LEN) it runs
  exactly straight and parallel to the distractor at centre-to-centre distance
  `gap_px`. Outside the segment, its ramps and a FUNNEL margin, every pair of
  curves stays >= far_px apart (default max(64, gap)).
- Curves are grown by integrating curvature at 1 px steps (|k| <= 1/20 px), so
  they are smooth by construction; ramps turn 45-75 deg away from the segment.
- Letters: every non-S end (3 with 2 curves; 5 with the optional decoy curve).
  Shortcut guard: the letter nearest to S, and the letter straight ahead of S,
  are never the answer.
- Known limitation: non-crossing curves keep their order, so the answer is always
  on S's side of the segment, and with 2 curves it is the only letter there. A
  "pick the letter on my side" shortcut would score 100 % at every gap. It can
  only flatten the accuracy-vs-gap curve, never create a failure regime, and
  validity check V2 catches a flat curve. `same_side` and `n_letters_S_side` are
  recorded per scene. A decoy that crosses the midline (decoy_cross=True) would
  break the shortcut but rarely fits on a 448 px canvas.

All coordinates are base-canvas pixels (BASE x BASE). Rendering at scale s draws
the same vectors natively at s, never by interpolation.
"""
import math
from dataclasses import dataclass, field, replace

import numpy as np
from PIL import Image, ImageDraw, ImageFont

BASE = 448            # multiple of 28 and 32
SEG_LEN = 160.0       # competition segment length (5 Qwen3-VL tokens at 1x)
LINE_W = 3.0
DOT_R = 3.5
FONT_PX = 18
LABEL_OFF = 15.0
MARGIN = 26.0
ERASE_LEN = 36.0
FUNNEL = 30.0         # px past each ramp where the diverging lines are exempt from the far-apart rule
LETTER_POOL = "ABCDEFGHJKLMNPQRTUVWXYZ"   # no S, I, O

PROMPT = ("Follow the line that starts at S. Which letter does it end at? "
          "Answer with one letter.")
# P2 (RULES change log 2026-12-07): same question, but the model is asked to reason first.
PROMPT_REASON = ("Follow the line that starts at S. Which letter does it end at? "
                 "Think it through step by step. Then write the last line as "
                 "\"Final answer:\" followed by one letter.")


def _u(a):
    return np.array([math.cos(a), math.sin(a)])


def _cross2(a, b):
    """z component of the cross product of two 2-D vectors."""
    return float(a[0] * b[1] - a[1] * b[0])


def grow(p, h, ramp_k, ramp_len, free_len, rng, k_free=1 / 30, k_wall=1 / 20, wall=48.0,
         lo=MARGIN + 4, hi=BASE - MARGIN - 4):
    """Integrate a curve at 1 px steps: a constant-curvature ramp, then a free part whose
    curvature is piecewise constant in [-k_free, k_free] and steers away from walls at k_wall."""
    x, y = float(p[0]), float(p[1])
    xs, ys = [x], [y]
    cos, sin = math.cos, math.sin
    for _ in range(int(round(ramp_len))):
        h += ramp_k
        x += cos(h)
        y += sin(h)
        xs.append(x)
        ys.append(y)
    k = ramp_k if ramp_len > 0 else 0.0
    left = free_len
    while left > 0:
        seg = min(left, rng.uniform(25, 70))
        kk = rng.uniform(-k_free, k_free)
        for _ in range(int(round(seg))):
            nx = (-1 if x - lo < wall else 0) + (1 if hi - x < wall else 0)
            ny = (-1 if y - lo < wall else 0) + (1 if hi - y < wall else 0)
            target = kk
            if (nx or ny) and cos(h) * nx + sin(h) * ny > -0.3:
                d = -sin(h) * nx + cos(h) * ny
                target = -math.copysign(k_wall, d if d != 0 else 1.0)
            k += 0.08 * (target - k)          # low-pass: curvature changes smoothly, no wiggles
            h += k
            x += cos(h)
            y += sin(h)
            xs.append(x)
            ys.append(y)
        left -= seg
    return np.c_[xs, ys]


def arclen(P):
    return np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]


def min_dist(P, Q, chunk=1024):
    if len(P) == 0 or len(Q) == 0:
        return np.inf
    best = np.inf
    for i in range(0, len(P), chunk):
        d = ((P[i:i + chunk, None, :] - Q[None, :, :]) ** 2).sum(-1)
        best = min(best, float(d.min()))
    return math.sqrt(best)


def self_clear(P, sep_arc=70.0, min_d=34.0, step=3):
    Q = P[::step]
    d = ((Q[:, None] - Q[None]) ** 2).sum(-1)
    idx = np.arange(len(Q))
    far = np.abs(idx[:, None] - idx[None]) * step >= sep_arc
    return not np.any(d[far] < min_d ** 2)


def outward(P, end):
    v = P[0] - P[min(6, len(P) - 1)] if end == 0 else P[-1] - P[max(-7, -len(P))]
    return v / (np.linalg.norm(v) + 1e-9)


@dataclass
class Scene:
    curves: list                 # [target, distractor, (decoy)] as (N,2) arrays, ~1 px spacing
    arcs: list                   # cumulative arc length per curve
    labels: list                 # dicts: text, pos, curve, end
    s_pos: np.ndarray            # position of the "S" label
    answer: str
    jump: str
    gap_px: float
    seg_axis: str                # 'h' (segment horizontal; rows matter) or 'v' (columns matter)
    c_t: float                   # target line coordinate across the segment
    c_d: float                   # distractor line coordinate
    same_side: bool
    n_letters_S_side: int
    core: list                   # [(arc_lo, arc_hi)] exempt region per curve
    meta: dict = field(default_factory=dict)

    @property
    def letters(self):
        return [l["text"] for l in self.labels]

    def transformed(self, fn):
        return replace(self, curves=[fn(c) for c in self.curves],
                       labels=[dict(l, pos=fn(l["pos"][None])[0]) for l in self.labels],
                       s_pos=fn(self.s_pos[None])[0])

    def shifted(self, delta):
        """Translate across the segment axis by delta base px."""
        v = np.array([0.0, delta]) if self.seg_axis == "h" else np.array([delta, 0.0])
        out = self.transformed(lambda P: P + v)
        meta = dict(self.meta)
        if "seg" in meta:
            meta["seg"] = (np.array(meta["seg"]) + v).tolist()
        return replace(out, c_t=self.c_t + delta, c_d=self.c_d + delta, meta=meta)

    def in_bounds(self, margin=8.0):
        pts = np.vstack(self.curves + [np.array([l["pos"] for l in self.labels]), self.s_pos[None]])
        return bool(pts.min() >= margin and pts.max() <= BASE - margin)

    def phase_mid(self, scale, token_px):
        """Fractional position of the midline between the two lines within a token row/column."""
        m = 0.5 * (self.c_t + self.c_d) * scale / token_px
        return m - math.floor(m)

    def pred_shared(self, scale, token_px, thick=1.0):
        """Do target and distractor touch a common token row (or column) over the segment?"""
        hw = 0.5 * LINE_W * thick * scale

        def cells(c):
            lo, hi = c * scale - hw, c * scale + hw
            return set(range(math.floor(lo / token_px), math.floor((hi - 1e-9) / token_px) + 1))

        return bool(cells(self.c_t) & cells(self.c_d))

    def with_phase(self, phase, scale, token_px):
        """Shift so the midline sits at `phase` (fraction of a token) at this scale and grid."""
        d = (phase - self.phase_mid(scale, token_px)) % 1.0
        if d > 0.5:
            d -= 1.0
        return self.shifted(d * token_px / scale)


def _d4(k, flip):
    c = BASE / 2.0
    Rk = np.linalg.matrix_power(np.array([[0, -1], [1, 0]], float), k)

    def fn(P):
        Q = (P - c) @ Rk.T + c
        if flip:
            Q = Q.copy()
            Q[:, 0] = BASE - Q[:, 0]
        return Q
    return fn


def _inside(P, m=MARGIN):
    return P.min() >= m and P.max() <= BASE - m


def make_scene(gap_px, rng, n_curves=2, far_px=None, max_tries=3000, decoy_tries=40, decoy_cross=False,
               decoy_side=None, decoy_far_px=None, answer_rank=None, match_tol=None, stats=None,
               balance_cues=False):
    """Rejection-sample one scene. Returns (Scene, tries).

    decoy_side="S" keeps both decoy letters on S's side, so 3 letters sit there and
    the side shortcut scores 1/3. decoy_far_px is the decoy's clearance from the
    other curves (default far_px); far_px = gap leaves no room for a decoy at large gaps.
    answer_rank (1-3, with decoy_side="S") fixes the answer's rank by distance to S
    among the letters on S's side. Balanced ranks make "nearest letter on my side"
    score 1/3 too, but at large gaps the answer is almost never the nearest.
    match_tol (with n_curves=3) requires a decoy letter whose distance to S is within
    this fraction of the answer's, so proximity cannot tell the two apart.
    balance_cues (with match_tol) also draws one fair coin per scene, before sampling, and sets
    two local cues of the answer vs the matched decoy against each other: heads, the answer is
    farther from S and the decoy has the larger end_cos_S; tails, the answer is nearer and has
    the larger end_cos_S (end_cos_S: cosine between the line's outward direction at its end
    and the direction from that end to S; as p4.probe.geometry). Each cue then favours the
    answer in half the scenes, and neither sign pattern does better than chance. (Two
    independent coins cannot be built: at 64-96 px, the decoy being both farther and higher
    in end_cos_S occurs in about 1 % of SP2 scenes.)
    """
    far_px = far_px if far_px is not None else max(64.0, gap_px)
    decoy_far_px = decoy_far_px if decoy_far_px is not None else far_px
    L = SEG_LEN
    want_far = bool(rng.integers(0, 2)) if balance_cues else None
    want_cos = (not want_far) if balance_cues else None

    def rej(why):
        if stats is not None:
            stats[why] = stats.get(why, 0) + 1

    for tries in range(1, max_tries + 1):
        xa = rng.uniform(110, BASE - 110 - L)
        y0 = rng.uniform(130, BASE - 130 - gap_px)
        A, B = np.array([xa, y0]), np.array([xa + L, y0])
        Ad, Bd = A + [0, gap_px], B + [0, gap_px]
        rl = rng.uniform(36, 60, 4)                       # ramp lengths
        rt = np.radians(rng.uniform(45, 75, 4))           # ramp turns
        fl = rng.uniform(110, 230, 4)                     # free length of each far part

        def build(A_, B_, up, i):
            sb = 1.0 if up else -1.0                      # "up" turns toward -y
            back = grow(A_, math.pi, sb * rt[i] / rl[i], rl[i], fl[i], rng)
            fwd = grow(B_, 0.0, -sb * rt[i + 1] / rl[i + 1], rl[i + 1], fl[i + 1], rng)
            n = max(2, int(round(np.linalg.norm(B_ - A_))))
            seg = A_ + (B_ - A_) * np.linspace(0, 1, n + 1)[:, None]
            P = np.vstack([back[::-1], seg[1:-1], fwd])
            s = arclen(P)
            a_arc = s[len(back) - 1]
            b_arc = s[len(back) - 1 + n]
            return P, s, (a_arc - rl[i] - FUNNEL, b_arc + rl[i + 1] + FUNNEL)

        Pt, st, core_t = build(A, B, True, 0)
        Pd, sd, core_d = build(Ad, Bd, False, 2)
        if not (_inside(Pt) and _inside(Pd)):
            rej("bounds")
            continue
        if not (self_clear(Pt) and self_clear(Pd)):
            rej("self")
            continue
        if core_t[0] < 70 or core_d[0] < 70:              # room for the erasure check before the segment
            rej("precore")
            continue
        nct = Pt[(st < core_t[0]) | (st > core_t[1])][::2]       # 2 px subsampling: error < 1 px
        ncd = Pd[(sd < core_d[0]) | (sd > core_d[1])][::2]
        if min_dist(nct, Pd[::2]) < far_px - 1 or min_dist(ncd, Pt[::2]) < far_px - 1:
            rej("far")
            continue
        if min_dist(Pt, Pd) < gap_px - 0.6:
            rej("crossgap")
            continue

        mid = y0 + gap_px / 2
        s_side = math.copysign(1, Pt[0][1] - mid)
        same = math.copysign(1, Pt[-1][1] - mid) == s_side
        s_pos = Pt[0] + LABEL_OFF * outward(Pt, 0)

        for _ in range(decoy_tries if n_curves == 3 else 1):
            curves, arcs, cores = [Pt, Pd], [st, sd], [core_t, core_d]
            if n_curves == 3:
                start = rng.uniform(MARGIN + 30, BASE - MARGIN - 30, 2)
                Pc = grow(start, rng.uniform(0, 2 * math.pi), 0.0, 0.0, rng.uniform(140, 300), rng)
                if not _inside(Pc) or not self_clear(Pc):
                    rej("decoy_shape")
                    continue
                sides = np.sign(Pc[[0, -1], 1] - mid)
                if decoy_cross and sides[0] == sides[1]:   # optionally one end on each side of the midline
                    rej("decoy_side")
                    continue
                if decoy_side == "S" and not np.all(sides == s_side):
                    rej("decoy_side")
                    continue
                dmin = min(min_dist(Pc[::2], Pt[::2]), min_dist(Pc[::2], Pd[::2]))
                if dmin < decoy_far_px - 1:
                    rej("decoy_far")
                    continue
                curves, arcs, cores = curves + [Pc], arcs + [arclen(Pc)], cores + [(0.0, -1.0)]
            allp = np.vstack(curves)

            ends = [(0, 1), (1, 0), (1, 1)] + ([(2, 0), (2, 1)] if n_curves == 3 else [])
            texts = list(rng.choice(list(LETTER_POOL), size=len(ends), replace=False))
            labels = []
            for (ci, e), t in zip(ends, texts):
                P = curves[ci]
                pos = (P[0] if e == 0 else P[-1]) + LABEL_OFF * outward(P, e)
                labels.append(dict(text=str(t), pos=pos, curve=ci, end=e))
            lp = np.array([l["pos"] for l in labels] + [s_pos])
            if lp.min() < 12 or lp.max() > BASE - 12:
                rej("label_bounds")
                continue
            dl = np.sqrt(((lp[:, None] - lp[None]) ** 2).sum(-1))
            if dl[np.triu_indices(len(lp), 1)].min() < 26:
                rej("label_sep")
                continue
            if min_dist(lp, allp) < 11:
                rej("label_line")
                continue
            # shortcut guards
            dS = [np.linalg.norm(l["pos"] - s_pos) for l in labels]
            if int(np.argmin(dS)) == 0:
                rej("nearest")
                continue
            head = -outward(Pt, 0)
            # NumPy 2.x rejects 2-D vectors in np.cross, so write the 2-D cross out.
            angs = [abs(math.degrees(math.atan2(_cross2(head, l["pos"] - Pt[0]),
                                                np.dot(head, l["pos"] - Pt[0])))) for l in labels]
            ahead = [i for i, a in enumerate(angs) if a <= 45]
            if ahead and min(ahead, key=lambda i: angs[i]) == 0:
                rej("ahead")
                continue
            n_s_side = int(sum(math.copysign(1, l["pos"][1] - mid) == s_side for l in labels))
            # The curve ends can sit on S's side while a letter, offset outward, does not.
            if decoy_side == "S" and n_s_side != 3:
                rej("decoy_side")
                continue
            on_side = [i for i, l in enumerate(labels) if math.copysign(1, l["pos"][1] - mid) == s_side]
            rank = 1 + sum(dS[i] < dS[0] for i in on_side if i != 0)
            if answer_rank is not None and rank != answer_rank:
                rej("answer_rank")
                continue
            matched = ""
            if match_tol is not None and n_curves == 3:
                rel = {i: abs(dS[i] - dS[0]) / dS[0] for i in (3, 4)}   # labels 3 and 4: the decoy ends
                best = min(rel, key=rel.get)
                if rel[best] > match_tol:
                    rej("match")
                    continue
                matched = labels[best]["text"]
                if balance_cues:
                    def end_cos(l):
                        P = curves[l["curve"]]
                        end, prev = (P[0], P[min(8, len(P) - 1)]) if l["end"] == 0 else (P[-1], P[max(-9, -len(P))])
                        o, t = end - prev, s_pos - end
                        return float(o @ t / (np.linalg.norm(o) * np.linalg.norm(t) + 1e-9))
                    if (dS[0] > dS[best]) != want_far or (end_cos(labels[0]) > end_cos(labels[best])) != want_cos:
                        rej("balance")
                        continue

            sc = Scene(curves=curves, arcs=arcs, labels=labels, s_pos=s_pos, answer=labels[0]["text"],
                       jump=labels[2]["text"], gap_px=float(gap_px), seg_axis="h", c_t=float(y0),
                       c_d=float(y0 + gap_px), same_side=bool(same), n_letters_S_side=n_s_side, core=cores,
                       meta=dict(erase_target=0.5 * core_t[0], erase_distractor=0.5 * core_d[0]))
            k, flip = int(rng.integers(0, 4)), bool(rng.integers(0, 2))
            fn = _d4(k, flip)
            out = sc.transformed(fn)
            a2, b2 = fn(np.array([A, B]))
            ad2 = fn(Ad[None])[0]
            if abs(b2[0] - a2[0]) > abs(b2[1] - a2[1]):
                out = replace(out, seg_axis="h", c_t=float(a2[1]), c_d=float(ad2[1]))
            else:
                out = replace(out, seg_axis="v", c_t=float(a2[0]), c_d=float(ad2[0]))
            out.meta.update(d4=(k, flip), tries=tries, seg=[a2.tolist(), b2.tolist()])   # target segment ends
            if n_curves == 3:
                out.meta["decoy_min_px"] = dmin
            out.meta["answer_rank_S"] = rank
            out.meta["matched_decoy"] = matched
            if balance_cues:
                out.meta["cues"] = dict(answer_farther=want_far, answer_end_cos_higher=want_cos)
            return out, tries
    raise RuntimeError(f"no valid scene for gap {gap_px} after {max_tries} tries")


def render(scene, scale=1.0, pad_to=None, thick=1.0, erase=None, ss=4):
    """Rasterize natively at `scale`. pad_to: final canvas side (scene centred, white padding).

    erase: None, 'target' or 'distractor' (removes ERASE_LEN px of that curve, halfway between
    its start and the competition segment).
    """
    W = int(round(BASE * scale))
    side = pad_to or W
    off = (side - W) // 2
    img = Image.new("L", (side * ss, side * ss), 255)
    d = ImageDraw.Draw(img)
    k = scale * ss
    o = off * ss
    width = max(1, int(round(LINE_W * thick * k)))
    for ci, (P, s) in enumerate(zip(scene.curves, scene.arcs)):
        keep = np.ones(len(P), bool)
        if erase is not None and ci == {"target": 0, "distractor": 1}[erase]:
            keep &= np.abs(s - scene.meta["erase_" + erase]) > ERASE_LEN / 2
        idx = np.flatnonzero(keep)
        for run in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
            if len(run) < 2:
                continue
            pts = P[run][::2]
            if not np.array_equal(pts[-1], P[run[-1]]):
                pts = np.vstack([pts, P[run[-1]]])
            d.line([tuple(p) for p in pts * k + o], fill=0, width=width, joint="curve")
        r = DOT_R * k * max(1.0, thick)
        for end in (P[0], P[-1]):
            c = end * k + o
            d.ellipse([c[0] - r, c[1] - r, c[0] + r, c[1] + r], fill=0)
    font = ImageFont.load_default(size=max(6, int(round(FONT_PX * k))))
    for l in scene.labels:
        d.text(tuple(l["pos"] * k + o), l["text"], fill=0, font=font, anchor="mm")
    d.text(tuple(scene.s_pos * k + o), "S", fill=0, font=font, anchor="mm")
    return img.reduce(ss)
