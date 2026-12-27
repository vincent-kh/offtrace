#!/usr/bin/env python3
"""No-line control for the logit-lens test (lens/PLAN_draft.md): the SC images with the line left out.

    python -m lens.render_noline --set data/single_v1 --out data/single_v1_noline

Every item is rebuilt from its seed exactly as stimuli/build_single.py does it, and drawn
with stimuli.single_curve.render minus the line: same canvas, same S and E boxes, same dots
in the same places. Checks (any failure raises; nothing is written for a bad set):
- the rebuilt item drawn WITH the line is pixel-identical to the image in --set, so the
  rebuild is the same scene;
- the no-line image differs from that image only within LINE_W / 2 + 2 px of the line's centre.
Writes <out>/SC/<item_id>.png and <out>/manifest.csv (the --set manifest, unchanged: same
item ids, image paths and answers).
"""
import argparse
import csv
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from stimuli import build_single as BS     # noqa: E402
from stimuli import single_curve as SC     # noqa: E402


def rebuild(sid):
    _, c, g, s, i = sid.split("-")
    cell, grid, seed, idx = float(c[1:]), int(g[1:]), int(s[1:]), int(i)
    return SC.make_item(np.random.default_rng([seed, BS.CODE, int(round(cell * 100)), grid, idx]),
                        cell=cell, grid=grid)


def render_noline(it, scale=1.0, ss=4):
    """stimuli.single_curve.render without the d.line(...) call."""
    W = int(round(SC.BASE * scale))
    k = scale * ss
    img = Image.new("RGB", (W * ss, W * ss), (255, 255, 255))
    d = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=SC.FONT_PX * k)
    for i, (p, t) in enumerate(zip(it.pts * k, it.names)):
        if i in (0, len(it.names) - 1):
            r = SC.BOX * k
            d.rectangle([p[0] - r, p[1] - r, p[0] + r, p[1] + r], fill=(255, 255, 255), outline=(0, 0, 0),
                        width=int(2 * k))
            d.text(tuple(p), t, fill=(0, 0, 0), font=font, anchor="mm")
        else:
            r = SC.DOT_R * k
            d.ellipse([p[0] - r, p[1] - r, p[0] + r, p[1] + r], fill=SC.COLORS[t])
    return img.reduce(ss)


def off_line(it, mask, pad=2.0):
    """Pixels in mask farther than LINE_W / 2 + pad from the line's centre (P is sampled every 1 px)."""
    ys, xs = np.nonzero(mask)
    q = np.stack([xs + 0.5, ys + 0.5], 1)
    d = np.min([np.linalg.norm(q[:, None] - it.P[None, j:j + 256], axis=2).min(1)
                for j in range(0, len(it.P), 256)], axis=0) if len(q) else np.zeros(0)
    return int((d > SC.LINE_W / 2 + pad).sum()), float(d.max()) if len(d) else 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", default="data/single_v1")
    ap.add_argument("--out", default="data/single_v1_noline")
    a = ap.parse_args()
    rows = list(csv.DictReader(open(os.path.join(a.set, "manifest.csv"), encoding="utf-8")))
    imgs, worst = {}, 0.0
    for r in rows:
        it = rebuild(r["item_id"])
        ref = np.asarray(Image.open(os.path.join(a.set, r["image"])).convert("RGB"))
        if not np.array_equal(np.asarray(SC.render(it).convert("RGB")), ref):
            raise RuntimeError(f"{r['item_id']}: rebuilt scene does not match the image in {a.set}")
        nl = render_noline(it)
        n_off, dmax = off_line(it, (np.asarray(nl.convert("RGB")) != ref).any(2))
        worst = max(worst, dmax)
        if n_off:
            raise RuntimeError(f"{r['item_id']}: {n_off} px differ more than {SC.LINE_W / 2 + 2} px from the line")
        imgs[r["image"]] = nl
    for rel, im in imgs.items():
        os.makedirs(os.path.dirname(os.path.join(a.out, rel)), exist_ok=True)
        im.save(os.path.join(a.out, rel))
    with open(os.path.join(a.out, "manifest.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(imgs)} no-line images written to {a.out}; all checks passed "
          f"(changed pixels lie at most {worst:.2f} px from the line's centre)")


if __name__ == "__main__":
    main()
