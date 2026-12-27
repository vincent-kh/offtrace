#!/usr/bin/env python3
"""SP4 for the trained adapters: is the gain on SP2 line tracing, or a local shortcut?

    python -m fix.sp4 build --out data/sp4 --workers 8
    python -m fix.old_tests run --model Qwen3-VL-8B --manifest data/sp4/manifest.csv --arm SP4 \\
        --gaps 4 8 12 16 24 32 48 64 96 --per-gap 100 [--adapter DIR] --out sp4_8b_none.csv
    python -m fix.sp4 report --dir DIR --tag 8b
    python -m fix.sp4 single direct.csv full.csv        # untrained models or other reply settings

SP4 (RULES change log 2026-12-10; stimuli/build_diag.py --arms SP4): SP2's scenes, but the matched decoy is
within 5 % of the answer's distance to S, and one coin per scene sets distance and end direction against each
other: heads, the answer is farther and the decoy's end points more toward S; tails, the reverse. 900 items.
It needs stimuli/scene.py, stimuli/build_diag.py and gonogo/sp3_report.py of the branch `integration`.

`build`. The generator rejects up to about 100,000 candidates per scene, so a full build takes many CPU hours.
fix/sp4_states.csv holds, for every scene, the state of its random stream just before the candidate that was
accepted; the team's own code (build_diag.job, make_scene) then draws that one candidate. The search that found
the states used the same code with the curve growth compiled. Every scene is checked against the letters,
answer and matched decoy found in the search, and every image against its pixel hash.

`report`. D = picks of the answer - picks of the matched decoy. The verdict per file is the team's rule
(gonogo/sp3_report.py, same bootstrap): TRACES_WITHOUT_CUE if the 95 % CI of D lies above +10 points,
CUE_EXPLAINS if it lies below, otherwise INCONCLUSIVE. Then D in both halves of the coin, D and accuracy by
gap, and the paired change in D against no adapter and against the control band of the same seed. Intervals
cover the choice of items, not of seeds.

`single`. The same numbers for any finished SP4 files of harness/run.py, one after the other, without adapters
or controls; and, where the file has it, the letter with the highest logit at the first reply token.
"""
import argparse
import csv
import hashlib
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
STATES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sp4_states.csv")


class Resumed:
    """The scene's random stream, jumped to the accepted candidate after the coin (the first draw)."""

    def __init__(self, rng, state, has, u):
        self.rng, self.jump = rng, (state, has, u)

    def integers(self, *args):
        v = self.rng.integers(*args)
        if self.jump:
            st = self.rng.bit_generator.state
            st["state"]["state"], st["has_uint32"], st["uinteger"] = self.jump
            self.rng.bit_generator.state, self.jump = st, None
        return v

    def uniform(self, *args, **kw):
        return self.rng.uniform(*args, **kw)

    def choice(self, *args, **kw):
        return self.rng.choice(*args, **kw)


def pixels(path):
    from PIL import Image
    return hashlib.md5(np.asarray(Image.open(path).convert("RGB")).tobytes()).hexdigest()[:8]


def one(job):
    """(out, row of sp4_states.csv) -> (manifest row, pixel hash)"""
    from stimuli import build_diag as BD
    from stimuli import scene as S
    out, r = job
    _, g, s, i = r["item_id"].split("-")
    gap, seed, idx = float(g[1:]), int(s[1:]), int(i)

    def resumed(arm, *_):
        rng = np.random.default_rng([seed, BD.SP4_CODE, int(round(gap * 100)), idx])
        rng = Resumed(rng, int(r["state"], 16), int(r["has"]), int(r["u"]))
        return S.make_scene(gap, rng, n_curves=3, decoy_side="S", decoy_far_px=BD.SP_DECOY_FAR,
                            match_tol=BD.SP4_MATCH, max_tries=1, balance_cues=True)[0]

    BD.sp34_scene = resumed
    row = BD.job((out, "SP4", seed, gap, idx))[0]
    if row["item_id"] != r["item_id"] or row["answer"] != r["answer"] or row["matched_decoy"] != r["matched"]:
        raise SystemExit(f"{r['item_id']}: not the scene that was found in the search")
    return row, pixels(os.path.join(out, row["image"]))


def build(a):
    from multiprocessing import Pool
    from stimuli import build_gonogo as G
    states = list(csv.DictReader(open(STATES, encoding="utf-8")))
    if a.per_gap:
        seen, keep = {}, []
        for r in states:
            g = r["item_id"].split("-")[1]
            seen[g] = seen.get(g, 0) + 1
            if seen[g] <= a.per_gap:
                keep.append(r)
        states = keep
    t = time.time()
    with Pool(a.workers) as pool:
        done = pool.map(one, [(a.out, r) for r in states], chunksize=4)
    rows = sorted((d[0] for d in done), key=lambda r: r["item_id"])
    with open(os.path.join(a.out, "decoy_min.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["item_id", "decoy_min_px", "answer_rank_S", "matched_decoy"])
        w.writerows((r["item_id"], r["decoy_min_px"], r["answer_rank_S"], r["matched_decoy"]) for r in rows)
    with open(os.path.join(a.out, "manifest.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=G.FIELDS)
        w.writeheader()
        w.writerows({k: r.get(k, "") for k in G.FIELDS} for r in rows)
    diff = [r["item_id"] for r, (_, h) in zip(states, done) if r["pixels"] != h]
    print(f"{len(rows)} SP4 items in {a.out}, {time.time() - t:.0f} s; answers and matched decoys all as in the search; "
          f"images that differ in some pixel: {len(diff)} {diff[:5] if diff else ''}")


def report(a):
    from gonogo.sp3_report import THRESH, ci, coin
    path = lambda n: os.path.join(a.dir, f"sp4_{a.tag}_{n}.csv")
    names = ["none"] + [f"L{b}_s{s}_mix" for b in a.bands for s in a.seeds]
    here = [n for n in names if os.path.exists(path(n))]
    print("missing, left out: " + (", ".join(n for n in names if n not in here) or "nothing"))
    man = {r["item_id"]: r for r in csv.DictReader(open(a.manifest, encoding="utf-8"))}
    dec = {r["item_id"]: r["matched_decoy"] for r in
           csv.DictReader(open(os.path.join(os.path.dirname(a.manifest), "decoy_min.csv"), encoding="utf-8"))}
    runs = {n: {r["item_id"]: r for r in csv.DictReader(open(path(n), encoding="utf-8"))} for n in here}
    for n in [n for n in here if len(runs[n]) != len(man)]:
        print(f"{n}: {len(runs[n])} of {len(man)} items, not finished, left out")
        here.remove(n)
    if not here:
        raise SystemExit("no finished run")
    if any(set(runs[n]) != set(man) for n in here):
        raise SystemExit("a file holds other items than the manifest")
    items = sorted(man)
    gap = np.array([float(man[i]["gap_px"]) for i in items])
    heads = np.array([coin(man[i]["scene_id"]) for i in items])
    A = {n: np.array([runs[n][i]["pred"] == man[i]["answer"] for i in items], float) for n in here}
    M = {n: np.array([runs[n][i]["pred"] == dec[i] for i in items], float) for n in here}
    D = {n: A[n] - M[n] for n in here}
    J = {n: np.mean([runs[n][i]["pred"] == man[i]["jump"] for i in items]) for n in here}
    bad = {n: np.mean([runs[n][i]["valid"] != "1" for i in items]) for n in here}
    pts = lambda t: f"{t[0] * 100:+5.1f} [{t[1] * 100:+.1f}, {t[2] * 100:+.1f}]"
    boot = lambda x: ci(x, np.random.default_rng(0))

    def verdict(x):
        _, lo, hi = boot(x)
        return "TRACES_WITHOUT_CUE" if lo > THRESH else "CUE_EXPLAINS" if hi < THRESH else "INCONCLUSIVE"

    print(f"SP4, {len(items)} items, {a.reply}. Chance 20 %, side shortcut 33 %. 95 % CI over items, not over seeds.")
    print(f"\n{'adapter':15s} {'right %':>7s} {'decoy %':>7s} {'jump %':>7s} {'invalid %':>9s}  {'D, all items':22s} {'verdict':19s} "
          f"{'D, answer farther':22s} D, answer nearer")
    for n in here:
        print(f"{n:15s} {A[n].mean() * 100:7.1f} {M[n].mean() * 100:7.1f} {J[n] * 100:7.1f} {bad[n] * 100:9.1f}  {pts(boot(D[n])):22s} "
              f"{verdict(D[n]):19s} {pts(boot(D[n][heads])):22s} {pts(boot(D[n][~heads]))}")
    gs = sorted(set(gap))
    for what, v in (("right, %, by gap (px)", A), ("D, points, by gap (px)", D)):
        print(f"\n{what:22s}" + "".join(f"{g:6g}" for g in gs))
        for n in here:
            print(f"{n:22s}" + "".join(f"{v[n][gap == g].mean() * 100:6.0f}" for g in gs))
    print("\nchange in D, paired over items")
    ok = {}
    for n in here[1:] if here[0] == "none" else here:
        band, seed = n[1:].split("_")[:2]
        c = f"L{a.control}_{seed}_mix"
        base = [("no adapter", "none")] + ([(c, c)] if band != a.control else [])
        for label, b in base:
            if b not in here:
                print(f"{n:15s} against {label}: not available")
                ok[n, b] = None
                continue
            t = boot(D[n] - D[b])
            ok[n, b] = t[1] > 0
            print(f"{n:15s} against {label:15s} {pts(t)}")
    print("\nrules stated before the run, per band (each must hold for every seed on its own)")
    for b in a.bands:
        if b == a.control:
            continue
        ns = [f"L{b}_s{s}_mix" for s in a.seeds]
        if any(n not in here for n in ns) or any(ok.get((n, x)) is None for n, s in zip(ns, a.seeds)
                                                  for x in ("none", f"L{a.control}_s{s}_mix")):
            print(f"{b}: not complete")
            continue
        r1 = [verdict(D[n]) for n in ns]
        r2 = all(ok[n, "none"] and ok[n, f"L{a.control}_s{s}_mix"] for n, s in zip(ns, a.seeds))
        r3 = all(boot(D[n][h])[1] > 0 for n in ns for h in (heads, ~heads))
        print(f"{b}: 1. traces: {', '.join(r1)}   2. D above no adapter and above the control: {'yes' if r2 else 'no'}"
              f"   3. D above 0 in both halves of the coin: {'yes' if r3 else 'no'}"
              f"   -> {'ALL HOLD' if r2 and r3 and set(r1) == {'TRACES_WITHOUT_CUE'} else 'NOT ALL HOLD'}")


def single(a):
    from gonogo.sp3_report import THRESH, ci, coin
    man = {r["item_id"]: r for r in csv.DictReader(open(a.manifest, encoding="utf-8"))}
    dec = {r["item_id"]: r["matched_decoy"] for r in
           csv.DictReader(open(os.path.join(os.path.dirname(a.manifest), "decoy_min.csv"), encoding="utf-8"))}
    items = sorted(man)
    gap = np.array([float(man[i]["gap_px"]) for i in items])
    heads = np.array([coin(man[i]["scene_id"]) for i in items])
    pts = lambda t: f"{t[0] * 100:+.1f} [{t[1] * 100:+.1f}, {t[2] * 100:+.1f}]"
    boot = lambda x: ci(x, np.random.default_rng(0))
    print(f"SP4, {len(items)} items. Chance 20 %, side shortcut 33 %. 95 % CI over items.")
    for path in a.csv:
        rows = {r["item_id"]: r for r in csv.DictReader(open(path, encoding="utf-8"))}
        print(f"\n== {os.path.basename(path)}")
        if set(rows) != set(man):
            print(f"   not the manifest's items ({len(rows)} of {len(items)}); left out")
            continue
        col = lambda k: np.array([rows[i][k] for i in items])
        pred, ans = col("pred"), np.array([man[i]["answer"] for i in items])
        right, d = (pred == ans).astype(float), (pred == np.array([dec[i] for i in items])).astype(float)
        D = right - d
        t, far, near = boot(D), boot(D[heads]), boot(D[~heads])
        own = np.array([p != "" and p in man[i]["letters"] for p, i in zip(pred, items)])
        print(f"   right {right.mean() * 100:.1f} %, matched decoy {d.mean() * 100:.1f} %, jump "
              f"{np.mean(pred == np.array([man[i]['jump'] for i in items])) * 100:.1f} %, "
              f"no letter of the scene {np.mean(~own) * 100:.1f} %, reply not in the expected form {np.mean(col('valid') != '1') * 100:.1f} %")
        word = "TRACES_WITHOUT_CUE" if t[1] > THRESH else "CUE_EXPLAINS" if t[2] < THRESH else "INCONCLUSIVE"
        print(f"   D {pts(t)}: {word}")
        print(f"   D, answer farther {pts(far)}; answer nearer {pts(near)}; lead in both halves: "
              f"{'yes' if far[1] > 0 and near[1] > 0 else 'no'}")
        gs = sorted(set(gap))
        print("   gap, px  " + "".join(f"{g:5g}" for g in gs))
        print("   right, % " + "".join(f"{right[gap == g].mean() * 100:5.0f}" for g in gs))
        print("   D, points" + "".join(f"{D[gap == g].mean() * 100:5.0f}" for g in gs))
        m = col("margin")
        if all(m):
            print(f"   answer has the highest first-token logit of the scene's letters: {np.mean(m.astype(float) > 0) * 100:.1f} %")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out", default="data/sp4")
    b.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    b.add_argument("--per-gap", type=int, default=0, help="only the first N items of each gap (code check)")
    r = sub.add_parser("report")
    r.add_argument("--dir", required=True)
    r.add_argument("--tag", default="8b")
    r.add_argument("--manifest", default="data/sp4/manifest.csv")
    r.add_argument("--bands", nargs="+", default=["12-19", "4-11", "24-31"])
    r.add_argument("--control", default="24-31")
    r.add_argument("--reply", default="direct answer", help="how the model answered, for the first line")
    r.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    s = sub.add_parser("single")
    s.add_argument("csv", nargs="+")
    s.add_argument("--manifest", default="data/sp4/manifest.csv")
    a = ap.parse_args()
    {"build": build, "report": report, "single": single}[a.cmd](a)


if __name__ == "__main__":
    main()
