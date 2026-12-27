#!/usr/bin/env python3
"""Build the diagnostic sets that explain the Arm A drop at 2x and 3x (outside the verdict).

    python -m stimuli.build_diag --out data/diag_v1 --workers 8

Qwen3-VL-8B traced well at 1x but fell to near chance at 2x and 3x at every gap, while
padding a 1x scene to 896 px did not hurt. Two sets test why:

| Arm | Images                                                                 | Items |
| --- | ---------------------------------------------------------------------- | ----- |
| DW  | the Arm A scenes at gaps 4/16/48/128, re-rendered with a changed line  | 1,200 |
|     | width: 1x at 6 px, 2x at 3 px, 3x at 3 px                              |       |
| DS  | 3-curve scenes at 1x, gaps 16/32/64; the decoy curve lies wholly on    | 600   |
|     | S's side (3 letters there) or wholly on the far side (1 letter there)  |       |

DW reuses the Arm A random streams, so each DW image shows the same scene as an Arm A
image and keeps its `scene_id`. Together with Arm A, it crosses scene extent (1x, 2x,
3x) with line width (3 px, 6 px), so the two factors can be read apart. Letters and
end dots still scale with the scene.

DS tests the "side" shortcut of RULES.md 4b. With 2 curves, the answer is the only
letter on S's side of the competition segment. A model that picks "the letter on my
side" then scores like a tracer. The decoy changes how many letters sit on that side,
and `n_letters_S_side` records it. The shortcut predicts accuracy near 1/n_letters_S_side;
real tracing predicts no link. A decoy that crosses the midline (decoy_cross=True) would
give 2 letters, but it found no valid scene in 1,500 tries on the 448 px canvas.

SP is the pilot of the redesigned main scenes (RULES.md change log, 2026-11-17). Every
scene has a decoy curve with both letters on S's side, so the side shortcut scores 1/3
at every gap, while chance is 1/5. It covers the Arm A gaps 4-96 px at 1x, 900 items:

    python -m stimuli.build_diag --out data/pilot_side_v1 --arms SP --workers 8

The decoy keeps 64 px from the other curves instead of max(64, gap), because a decoy
128 px from both curves does not fit on 448 px. Even so, most gap-128 scenes find no
layout in 20,000 tries, so SP stops at 96 px (3 tokens or more for both models).
`decoy_min.csv` records the clearance and the answer's distance rank on S's side.

SP2 is SP with one more control. In SP, the models picked the letter nearest to S
about twice as often as chance, and at 96 px the answer was the farthest letter on
S's side in about 92 % of the scenes. Balancing that rank is not possible, because
the answer almost never ends nearest to S. So SP2 requires one decoy letter whose
distance to S is within 15 % of the answer's. Proximity then predicts equal picks of
the answer and that matched decoy; tracing predicts many more picks of the answer.
900 items:

    python -m stimuli.build_diag --out data/pilot_side2_v1 --arms SP2 --workers 8
"""
import argparse
import csv
import os
import time
from multiprocessing import Pool

import numpy as np

from . import build_gonogo as G
from . import scene as S

DW_GAPS = [4, 16, 48, 128]
DW_RENDERS = [(1, 2.0), (2, 0.5), (3, 1 / 3)]     # (scale, thick): 6 px, 3 px, 3 px lines
DS_GAPS = [16, 32, 64]                            # at 96 px and above, no decoy fits 448 px
DS_CODE = 8                                       # rng stream for DS; Arm codes stop at 7
SP_CODE = 9
SP_DECOY_FAR = 64.0
SP_GAPS = [g for g in G.GAPS if g < 128]          # at 128 px most scenes fail 20,000 tries
SP2_CODE = 10
SP2_MATCH = 0.15                                  # about 1 in 4 SP scenes meets this already
SP3_CODE = 12
SP3_TRIES = 1000000                               # at 96 px balance_cues keeps 7-14 % of SP2's scenes
SP4_CODE = 13                                     # SP3 with the distance match tightened
SP4_MATCH = 0.05
SP4_TRIES = 5000000


def sp34_scene(arm, seed, gap, idx):
    """SP3 (cue-balanced matched decoy) or SP4 (the same with the distance match within 5 %)."""
    code, tol, tries = (SP3_CODE, SP2_MATCH, SP3_TRIES) if arm == "SP3" else (SP4_CODE, SP4_MATCH, SP4_TRIES)
    rng = np.random.default_rng([seed, code, int(round(gap * 100)), idx])
    sc, _ = S.make_scene(gap, rng, n_curves=3, decoy_side="S", decoy_far_px=SP_DECOY_FAR,
                         match_tol=tol, max_tries=tries, balance_cues=True)
    return sc


def job(args):
    """One scene and its renderings. Returns manifest rows."""
    out, arm, seed, gap, idx = args
    rows = []
    if arm == "DW":
        # Same stream as Arm A in build_gonogo.job, so the scene is identical.
        rng = np.random.default_rng([seed, G.ARM_CODE["A"], int(round(gap * 100)), idx])
        sc, _ = S.make_scene(gap, rng)
        sid = f"A-g{gap:g}-s{seed}-{idx:04d}"
        for s, th in DW_RENDERS:
            tag = f"x{s:g}_w{S.LINE_W * th * s:g}"
            rel = G._save(S.render(sc, s, thick=th), out, f"DW/{sid}_{tag}.png")
            rows.append(G._scene_row(sc, item_id=f"DW-{sid}_{tag}", image=rel, arm=arm, seed=seed,
                                     scene_id=sid, scale=s, canvas_px=int(round(S.BASE * s)), thick=th))
        return rows
    if arm == "SP":
        rng = np.random.default_rng([seed, SP_CODE, int(round(gap * 100)), idx])
        # Gap 128 can need several thousand tries, so SP allows more than the default 3,000.
        sc, _ = S.make_scene(gap, rng, n_curves=3, decoy_side="S", decoy_far_px=SP_DECOY_FAR, max_tries=20000)
    elif arm == "SP2":
        rng = np.random.default_rng([seed, SP2_CODE, int(round(gap * 100)), idx])
        sc, _ = S.make_scene(gap, rng, n_curves=3, decoy_side="S", decoy_far_px=SP_DECOY_FAR,
                             match_tol=SP2_MATCH, max_tries=20000)
    elif arm in ("SP3", "SP4"):
        sc = sp34_scene(arm, seed, gap, idx)
    else:
        rng = np.random.default_rng([seed, DS_CODE, int(round(gap * 100)), idx])
        sc, _ = S.make_scene(gap, rng, n_curves=3)
    sid = f"{arm}-g{gap:g}-s{seed}-{idx:04d}"
    rel = G._save(S.render(sc, 1.0), out, f"{arm}/{sid}.png")
    row = G._scene_row(sc, item_id=sid, image=rel, arm=arm, seed=seed, scene_id=sid, scale=1,
                       canvas_px=S.BASE)
    row["decoy_min_px"] = round(sc.meta["decoy_min_px"], 1)
    row["answer_rank_S"] = sc.meta["answer_rank_S"]
    row["matched_decoy"] = sc.meta["matched_decoy"]
    return [row]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--n", type=int, default=50, help="scenes per seed in each cell")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--arms", nargs="+", default=["DW", "DS"], choices=["DW", "DS", "SP", "SP2", "SP3", "SP4"])
    a = ap.parse_args()
    jobs = []
    if "DW" in a.arms:
        jobs += [(a.out, "DW", sd, float(g), i) for sd in a.seeds for g in DW_GAPS for i in range(a.n)]
    if "DS" in a.arms:
        # DS has one cell per gap, so it takes 2n scenes to match the 600 items of the table.
        jobs += [(a.out, "DS", sd, float(g), i) for sd in a.seeds for g in DS_GAPS for i in range(2 * a.n)]
    if "SP" in a.arms:
        jobs += [(a.out, "SP", sd, float(g), i) for sd in a.seeds for g in SP_GAPS for i in range(a.n)]
    if "SP2" in a.arms:
        jobs += [(a.out, "SP2", sd, float(g), i) for sd in a.seeds for g in SP_GAPS for i in range(a.n)]
    for arm in ("SP3", "SP4"):
        if arm in a.arms:
            jobs += [(a.out, arm, sd, float(g), i) for sd in a.seeds for g in SP_GAPS for i in range(a.n)]
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    rows = []
    with Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap(job, jobs, chunksize=2)):
            rows += r
            if (i + 1) % 100 == 0 or i + 1 == len(jobs):
                print(f"{i + 1}/{len(jobs)} scenes, {len(rows)} images, {time.time() - t0:.0f}s", flush=True)
    rows.sort(key=lambda r: r["item_id"])
    with open(os.path.join(a.out, "manifest.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=G.FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in G.FIELDS})
    # The manifest format is fixed by build_gonogo, so the decoy clearance goes to a side file.
    dec = [r for r in rows if "decoy_min_px" in r]
    if dec:
        with open(os.path.join(a.out, "decoy_min.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["item_id", "decoy_min_px", "answer_rank_S", "matched_decoy"])
            w.writerows((r["item_id"], r["decoy_min_px"], r["answer_rank_S"], r["matched_decoy"]) for r in dec)
    print(f"wrote {len(rows)} items to {os.path.join(a.out, 'manifest.csv')}")


if __name__ == "__main__":
    main()
