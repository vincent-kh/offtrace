#!/usr/bin/env python3
"""The go/no-go SET is discarded (2026-12-10, see README, Discarded), but this module's helpers
(e.g. _save) are still imported by build_single, build_single_q1, build_diag and build_junction.

Build the go/no-go stimulus set: images plus one manifest.csv.

    python -m stimuli.build_gonogo --out data/gonogo_v1 --workers 8
    python -m stimuli.build_gonogo --out data/gonogo_smoke --quick

Sizes follow gonogo/RULES.md (both stimulus seeds together):

| Arm     | Design                                                         | Images |
| ------- | -------------------------------------------------------------- | ------ |
| A       | 10 gaps x 100 scenes x scales 1, 1.5, 2, 3                     | 4,000  |
| B       | per token grid (32, 28): bands 0.5 / 1 / 4 tokens x 300 scenes | 7,200  |
|         | x midline phase 0, 1/4, 1/2, 3/4 at 1x                         |        |
| C       | 10 gaps x 100 scenes x plain 448 / padded 896 at 1x            | 2,000  |
| erase   | 100 scenes at gap 96 px x intact / target / distractor erased  | 300    |
| pilot0  | spirals: Low 100 at 1x; Moderate and High 100 x 4 scales       | 900    |
| W       | 28 px grid only: 0.5 / 1 / 2 tokens x 200 scenes               | 1,200  |
|         | x midline on a window edge / at a window centre, at 1x         |        |

Arm B is model-specific: gaps and phases are defined on that model's token grid
(`token_grid` column). Arms A, C and erase are shared by all models; the harness
picks the phase and shared-cell columns for the model's own grid.

Arm W is exploratory and outside the verdict. Qwen2.5-VL's vision encoder attends
within 112 px windows (4 x 4 tokens of 28 px) in all but 4 of its 32 blocks, and
that window grid scales with the image exactly like the token grid, so Arms A and
B cannot tell a token effect from a window effect in that model. Arm W holds the
token phase fixed (midline on a token edge, lines in different tokens) and moves
the midline by 56 px, from a window edge ("straddle": lines in different windows)
to a window centre ("inside": lines in one window). Qwen3-VL has no windows.

Each scene is drawn from np.random.default_rng([seed, arm, level, index]), so any
item can be regenerated alone, and changing one arm's size leaves the others unchanged.
"""
import argparse
import csv
import os
import time
import zlib
from multiprocessing import Pool

import numpy as np

from . import scene as S
from . import spiral as SP

GAPS = [4, 8, 12, 16, 24, 32, 48, 64, 96, 128]
SCALES = [1, 1.5, 2, 3]
PHASES = [0.0, 0.25, 0.5, 0.75]
ROLE = {0.0: "split", 0.5: "share"}           # midline phase -> role, same for every band (RULES.md T2)
BANDS = {"b05": 0.5, "b10": 1.0, "ctl": 4.0}
GRIDS = [32, 28]
WINDOW_GRID, WINDOW_PX = 28, 112               # Qwen2.5-VL: window_size 112 = 4 x 4 tokens of 28 px
WINDOW_BANDS = {"w05": 0.5, "w10": 1.0, "w20": 2.0}
WINDOW_POS = {0.0: "straddle", 0.5: "inside"}  # midline position within a window; both are token edges
ARM_CODE = {"A": 1, "B": 2, "C": 3, "erase": 4, "pilot0": 5, "D": 6, "W": 7}
ERASE_GAP = 96
PAD_TO = 896                                   # 2 x BASE: token count of plain 2x, offset 224 keeps phase

FIELDS = ["item_id", "image", "arm", "seed", "scene_id", "prompt_kind", "gap_px", "scale", "canvas_px",
          "thick", "padded", "erase", "token_grid", "phase", "phase_role", "phase_mid_32", "phase_mid_28",
          "pred_shared_32", "pred_shared_28", "answer", "jump", "letters", "n_terminals", "same_side",
          "n_letters_S_side", "seg_axis", "c_t", "c_d", "seg", "d4", "travel", "window_px", "window_pos",
          "window_role", "density", "turns", "ring_spacing_px", "line_width_px",
          "answer_seq"]


def travel(sc):
    """Direction the target runs along the competition segment, from S's side (image axes, y down)."""
    (x0, y0), (x1, y1) = sc.meta["seg"]
    if sc.seg_axis == "h":
        return "right" if x1 > x0 else "left"
    return "down" if y1 > y0 else "up"


def _scene_row(sc, **kw):
    k, flip = sc.meta["d4"]
    r = dict(d4=f"r{k}f{int(flip)}", travel=travel(sc),
             prompt_kind="letter", gap_px=sc.gap_px, answer=sc.answer, jump=sc.jump,
             letters="".join(sc.letters), n_terminals=len(sc.letters), same_side=int(sc.same_side),
             n_letters_S_side=sc.n_letters_S_side, seg_axis=sc.seg_axis, line_width_px=S.LINE_W,
             c_t=round(sc.c_t, 3), c_d=round(sc.c_d, 3),
             seg=";".join(f"{v:.2f}" for p in sc.meta["seg"] for v in p))
    r.update(kw)
    s = float(r.get("scale", 1))
    th = float(r.get("thick", 1))
    for T in GRIDS:
        r[f"phase_mid_{T}"] = round(sc.phase_mid(s, T), 4)
        r[f"pred_shared_{T}"] = int(sc.pred_shared(s, T, th))
    return r


def _save(img, out, rel):
    path = os.path.join(out, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    img.save(path, optimize=True)
    return rel.replace("\\", "/")


def job(args):
    """One scene (or spiral) and all its renderings. Returns manifest rows."""
    out, arm, seed, level, idx, opts = args
    code = int(round(level * 100)) if isinstance(level, float) else zlib.crc32(level.encode())  # stable
    rng = np.random.default_rng([seed, ARM_CODE[arm], code, idx])
    rows = []
    if arm == "pilot0":
        sp = SP.Spiral(level, rng)
        sid = f"P0-{level}-s{seed}-{idx:04d}"
        scales = [1] if level == "Low" else SCALES
        for s in scales:
            rel = _save(sp.render(s), out, f"pilot0/{sid}_x{s:g}.png")
            rows.append(dict(item_id=f"{sid}_x{s:g}", image=rel, arm=arm, seed=seed, scene_id=sid,
                             prompt_kind="colors", scale=s, canvas_px=int(round(SP.CANVAS * s)),
                             density=level, turns=round(sp.turns, 4), ring_spacing_px=round(sp.ring_spacing, 3),
                             line_width_px=SP.LINE_W, answer_seq=",".join(sp.colors), n_terminals=""))
        return rows

    if arm == "B":
        grid, band = opts["grid"], opts["band"]
        gap = BANDS[band] * grid
        sid = f"B{grid}-{band}-s{seed}-{idx:04d}"
        for _ in range(50):      # redraw (same rng stream) until every phase shift stays on the canvas
            sc, _ = S.make_scene(gap, rng)
            if all(sc.with_phase(ph, 1.0, grid).in_bounds() for ph in PHASES):
                break
        else:
            raise RuntimeError(f"{sid}: no scene whose phase shifts stay on the canvas")
        for ph in PHASES:
            shifted = sc.with_phase(ph, 1.0, grid)
            role = ROLE.get(ph, "other")
            if band != "ctl" and role != "other":
                want = role == "share"
                if shifted.pred_shared(1.0, grid) != want:
                    raise RuntimeError(f"{sid}: phase {ph} geometry says shared={not want}, role {role}")
            rel = _save(S.render(shifted, 1.0), out, f"B/{grid}/{sid}_p{int(ph * 100):02d}.png")
            rows.append(_scene_row(shifted, item_id=f"{sid}_p{int(ph * 100):02d}", image=rel, arm=arm, seed=seed,
                                   scene_id=sid, scale=1, canvas_px=S.BASE, token_grid=grid, phase=ph,
                                   phase_role=role))
        return rows

    if arm == "W":
        band = opts["band"]
        T, Wp = WINDOW_GRID, WINDOW_PX
        sid = f"W{T}-{band}-s{seed}-{idx:04d}"
        for _ in range(50):      # redraw until both window positions stay on the canvas
            sc, _ = S.make_scene(WINDOW_BANDS[band] * T, rng)
            if all(sc.with_phase(wp, 1.0, Wp).in_bounds() for wp in WINDOW_POS):
                break
        else:
            raise RuntimeError(f"{sid}: no scene whose window shifts stay on the canvas")
        for wp, role in WINDOW_POS.items():
            shifted = sc.with_phase(wp, 1.0, Wp)
            tph = shifted.phase_mid(1.0, T)
            if min(tph, 1 - tph) > 1e-6 or shifted.pred_shared(1.0, T):
                raise RuntimeError(f"{sid}: {role} moved the token phase ({tph:.4f}) or put both lines in one token")
            if shifted.pred_shared(1.0, Wp) != (role == "inside"):
                raise RuntimeError(f"{sid}: {role} geometry gives the wrong window membership")
            tag = f"{role[:2]}"
            rel = _save(S.render(shifted, 1.0), out, f"W/{sid}_{tag}.png")
            rows.append(_scene_row(shifted, item_id=f"{sid}_{tag}", image=rel, arm=arm, seed=seed, scene_id=sid,
                                   scale=1, canvas_px=S.BASE, token_grid=T, window_px=Wp, window_pos=wp,
                                   window_role=role))
        return rows

    gap = level
    sc, _ = S.make_scene(gap, rng)
    sid = f"{arm}-g{gap:g}-s{seed}-{idx:04d}"
    if arm == "A":
        for s in SCALES:
            rel = _save(S.render(sc, s), out, f"A/{sid}_x{s:g}.png")
            rows.append(_scene_row(sc, item_id=f"{sid}_x{s:g}", image=rel, arm=arm, seed=seed, scene_id=sid,
                                   scale=s, canvas_px=int(round(S.BASE * s))))
    elif arm == "C":
        for pad in (0, 1):
            rel = _save(S.render(sc, 1.0, pad_to=PAD_TO if pad else None), out, f"C/{sid}_pad{pad}.png")
            rows.append(_scene_row(sc, item_id=f"{sid}_pad{pad}", image=rel, arm=arm, seed=seed, scene_id=sid,
                                   scale=1, canvas_px=PAD_TO if pad else S.BASE, padded=pad))
    elif arm == "erase":
        for er in (None, "target", "distractor"):
            tag = er or "intact"
            rel = _save(S.render(sc, 1.0, erase=er), out, f"erase/{sid}_{tag}.png")
            rows.append(_scene_row(sc, item_id=f"{sid}_{tag}", image=rel, arm=arm, seed=seed, scene_id=sid,
                                   scale=1, canvas_px=S.BASE, erase=tag))
    elif arm == "D":
        for th in (1, 2, 3):
            rel = _save(S.render(sc, 1.0, thick=th), out, f"D/{sid}_w{th}.png")
            rows.append(_scene_row(sc, item_id=f"{sid}_w{th}", image=rel, arm=arm, seed=seed, scene_id=sid,
                                   scale=1, canvas_px=S.BASE, thick=th))
    return rows


def plan(out, n, seeds, arms):
    """n: scenes per seed for each cell, by arm."""
    jobs = []
    for seed in seeds:
        if "A" in arms:
            jobs += [(out, "A", seed, float(g), i, {}) for g in GAPS for i in range(n["A"])]
        if "B" in arms:
            jobs += [(out, "B", seed, f"{T}{b}", i, dict(grid=T, band=b))
                     for T in GRIDS for b in BANDS for i in range(n["B"])]
        if "C" in arms:
            jobs += [(out, "C", seed, float(g), i, {}) for g in GAPS for i in range(n["C"])]
        if "erase" in arms:
            jobs += [(out, "erase", seed, float(ERASE_GAP), i, {}) for i in range(n["erase"])]
        if "pilot0" in arms:
            jobs += [(out, "pilot0", seed, d, i, {}) for d in SP.DENSITY_TURNS for i in range(n["pilot0"])]
        if "W" in arms:
            jobs += [(out, "W", seed, f"W{b}", i, dict(band=b)) for b in WINDOW_BANDS for i in range(n["W"])]
        if "D" in arms:
            jobs += [(out, "D", seed, float(g), i, {}) for g in (16, 32) for i in range(n["D"])]
    return jobs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--arms", nargs="+", default=["A", "B", "C", "erase", "pilot0", "W"],
                    choices=list(ARM_CODE))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--quick", action="store_true", help="2 scenes per cell, for a smoke test")
    a = ap.parse_args()
    n = dict(A=50, B=150, C=50, erase=50, pilot0=50, W=100, D=50)
    if a.quick:
        n = {k: 2 for k in n}
    jobs = plan(a.out, n, a.seeds, a.arms)
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    rows = []
    with Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap(job, jobs, chunksize=4)):
            rows += r
            if (i + 1) % 200 == 0 or i + 1 == len(jobs):
                print(f"{i + 1}/{len(jobs)} scenes, {len(rows)} images, {time.time() - t0:.0f}s", flush=True)
    rows.sort(key=lambda r: r["item_id"])
    with open(os.path.join(a.out, "manifest.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in FIELDS})
    print(f"wrote {len(rows)} items to {os.path.join(a.out, 'manifest.csv')}")


if __name__ == "__main__":
    main()
