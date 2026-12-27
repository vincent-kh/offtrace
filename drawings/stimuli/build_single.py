#!/usr/bin/env python3
"""Build the single-curve ordering set (arm SC; stimuli/single_curve.py).

    python -m stimuli.build_single --out data/single_v1
    python gonogo/single_curve.py audit --set data/single_v1

One spacing (64 px cells = 2 Qwen3-VL tokens), 6 x 6 grid, 2 seeds x 100 items (--n).
No prompt is set here and harness/run.py does not run SC items; `prompt_kind` "order"
only marks them for whoever writes the evaluation.
Writes SC/<item_id>.png at 1x, `manifest.csv` (the build_gonogo columns, prompt_kind
"order", the true order in `answer_seq` and the colours in `letters`, both comma-
separated, plus the line geometry), and `baselines.csv`
(each shortcut's order and its exact / pairs / prefix score). Every check raises an
error instead of writing a bad set:
- the image has the canvas size, every dot is drawn in its colour where the manifest
  says, and the S and E boxes are drawn;
- the 8 colours are the 8 distinct palette colours;
- the line stays CLEAR_MIN_FRAC cells from itself (stimuli/single_curve.make_line).
"""
import argparse
import csv
import json
import os
import time
from multiprocessing import Pool

import numpy as np

from . import build_gonogo as G
from . import single_curve as SC

ARM = "SC"
CODE = 12                                   # rng stream; build_diag uses up to 10; 11 is left unused
EXTRA = ["grid", "cell_px", "line_len", "clear_min", "clear_med", "marker_xy"]


def job(args):
    out, seed, idx, cell, grid = args
    rng = np.random.default_rng([seed, CODE, int(round(cell * 100)), grid, idx])
    it = SC.make_item(rng, cell=cell, grid=grid)
    sid = f"SC-c{cell:g}-g{grid}-s{seed}-{idx:04d}"
    img = SC.render(it)
    arr = np.asarray(img).astype(int)
    if arr.shape != (SC.BASE, SC.BASE, 3):
        raise RuntimeError(f"{sid}: image is {arr.shape}")
    for i, (p, name) in enumerate(zip(it.pts, it.names)):
        x, y = np.round(p).astype(int)
        if i in (0, len(it.names) - 1):      # S/E box: mostly white, with dark text and border
            box = arr[y - 9:y + 10, x - 9:x + 10].min(2)
            if box.min() > 100 or (box == 255).mean() < 0.3:
                raise RuntimeError(f"{sid}: no {name} box drawn at {p}")
        else:                                # dot: its own colour across the centre 7 x 7
            if np.abs(arr[y - 3:y + 4, x - 3:x + 4] - np.array(SC.COLORS[name])).max() > 2:
                raise RuntimeError(f"{sid}: no {name} dot drawn at {p}")
    if sorted(it.order) != sorted(SC.COLORS):
        raise RuntimeError(f"{sid}: bad colours {it.order}")
    rel = G._save(img, out, f"{ARM}/{sid}.png")
    m = it.meta
    row = dict(item_id=sid, image=rel, arm=ARM, seed=seed, scene_id=sid, prompt_kind="order",
               gap_px=cell, scale=1, canvas_px=SC.BASE, answer=it.order[0], letters=",".join(it.order),
               n_terminals=SC.K, line_width_px=SC.LINE_W, answer_seq=",".join(it.order),
               grid=grid, cell_px=cell, line_len=m["line_len"], clear_min=m["clear_min"], clear_med=m["clear_med"],
               marker_xy=";".join(f"{n}:{p[0]:.1f},{p[1]:.1f}" for n, p in zip(it.names, it.pts)))
    b = dict(item_id=sid, truth=",".join(it.order))
    for name, order in m["baselines"].items():
        s = SC.score(order, it.order)
        b.update({f"{name}_order": ",".join(order), f"{name}_exact": s["exact"],
                  f"{name}_pairs": round(s["pairs"], 4), f"{name}_prefix": s["prefix"]})
    return row, b


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--n", type=int, default=100, help="items per seed")
    ap.add_argument("--cell", type=float, default=64.0, help="grid cell = spacing of neighbouring runs (px)")
    ap.add_argument("--grid", type=int, default=6)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    jobs = [(a.out, sd, i, a.cell, a.grid) for sd in a.seeds for i in range(a.n)]
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    rows, brows = [], []
    with Pool(a.workers) as pool:
        for i, (r, b) in enumerate(pool.imap_unordered(job, jobs)):
            rows.append(r)
            brows.append(b)
            if (i + 1) % 50 == 0 or i + 1 == len(jobs):
                print(f"{i + 1}/{len(jobs)} items, {time.time() - t0:.0f}s", flush=True)
    rows.sort(key=lambda r: r["item_id"])
    brows.sort(key=lambda r: r["item_id"])
    fields = G.FIELDS + EXTRA
    with open(os.path.join(a.out, "manifest.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})
    with open(os.path.join(a.out, "baselines.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(brows[0]))
        w.writeheader()
        w.writerows(brows)
    with open(os.path.join(a.out, "build.json"), "w", encoding="utf-8") as f:
        json.dump(dict(arm=ARM, seeds=a.seeds, n=a.n, cell=a.cell, grid=a.grid, k=SC.K, warp_gmax=SC.WARP_GMAX,
                       clear_min_frac=SC.CLEAR_MIN_FRAC, jitter=SC.JITTER, dot_r=SC.DOT_R, colors=SC.COLORS), f, indent=1)
    print(f"wrote {len(rows)} items to {a.out}")


if __name__ == "__main__":
    main()
