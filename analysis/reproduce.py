#!/usr/bin/env python3
"""Recompute every number of the report from data/episode_outcomes.csv (one row per evaluated episode).

Metric: first-attempt pick held rate (simulator grasp check), separately for the drawer-handle pick and the
object pick of put_object_cabinet. A pick that never got checked (stalled) counts as a failure.
Per seed the outcomes of a method are averaged first (several draws / runs / checkpoints), then over seeds.

Seed sets: rb26 = 26 standard seeds on which an earlier (non-DSRL) run had a pick failure (the main,
failure-prone evaluation set, fixed before DSRL existed); x24 = the other 24 of the 50 standard seeds.

Reproducibility: with the same noise the simulator + VLA replay an episode exactly, but only within one launch of
the VLA inference server; a new launch changes some trajectories (section 1 and 9). The evaluations ran on four
server launches: (a) clean_rows; (b) default_noise, SAC v2 s1, SAC v3 v3_s2; (c) SAC v2 s0/s2, SAC v3 v3_s0/v3_s1;
(d) noise_size_control (12-09). Section 9 also compares v3 with default noise within launch (b) alone.

    python analysis/reproduce.py            -> stdout and results/reproduced.txt
"""
import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
KINDS = ("handle", "object")
TARGETS = [1000, 2000, 3000, 4000, 5000, 6000]
T95 = {1: 12.71, 2: 4.30, 3: 3.18}
RUN_LABEL = {"v1_s0": "v1 (stall bug), seed 0", "s0": "v2 paper settings, seed 0", "s1": "v2 paper settings, seed 1",
             "s2": "v2 paper settings, seed 2", "v3_s0": "v3 stabilized, seed 0", "v3_s1": "v3 stabilized, seed 1",
             "v3_s2": "v3 stabilized, seed 2", "v3_nobs": "v3 context-free, seed 3"}


def load():
    return list(csv.DictReader(open(ROOT / "data/episode_outcomes.csv")))


def per_seed(rows, kind):
    acc = defaultdict(list)
    for r in rows:
        acc[int(r["env_seed"])].append(float(r[f"{kind}_held"]))
    return {s: float(np.mean(v)) for s, v in acc.items()}


def mean_rate(rows, kind):
    d = per_seed(rows, kind)
    return float(np.mean(list(d.values()))) if d else float("nan")


def sign_p(w, l):
    n, k = w + l, min(w, l)
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def paired(a_rows, b_rows, kind, B=10000):
    A, Bm = per_seed(a_rows, kind), per_seed(b_rows, kind)
    seeds = sorted(set(A) & set(Bm))
    d = np.array([A[s] - Bm[s] for s in seeds])
    rng = np.random.default_rng(0)
    boot = rng.choice(d, (B, len(d))).mean(1)
    w, l = int((d > 1e-9).sum()), int((d < -1e-9).sum())
    return dict(n=len(seeds), a=np.mean([A[s] for s in seeds]), b=np.mean([Bm[s] for s in seeds]), diff=d.mean(),
                lo=np.percentile(boot, 2.5), hi=np.percentile(boot, 97.5), w=w, l=l, p=sign_p(w, l))


def sel(rows, **kw):
    out = rows
    for k, v in kw.items():
        vals = v if isinstance(v, (list, tuple, set)) else [v]
        out = [r for r in out if r[k] in vals]
    return out


def main():
    R = load()
    L = []
    say = L.append
    rows26 = lambda: sel(R, seed_set="rb26", experiment="clean_rows",
                         condition=["det_a"] + [f"row_s{i}" for i in range(1, 6)])

    say("=== 1. Steerability (rb26, same pick start state, only the pick's noise row changes) ===")
    da = {int(r["env_seed"]): r for r in sel(R, seed_set="rb26", experiment="clean_rows", condition="det_a")}
    db = {int(r["env_seed"]): r for r in sel(R, seed_set="rb26", experiment="clean_rows", condition="det_b")}
    same = np.mean([all(da[s][f"{k}_held"] == db[s][f"{k}_held"] for k in KINDS) for s in da if s in db])
    say(f"determinism: two runs with identical noise in the same server launch agree on {same * 100:.0f}% of seeds ({len(da)} seeds)")
    dr = {int(r["env_seed"]): r for r in sel(R, experiment="noise_size_control", condition="det_a_rerun")}
    for k in KINDS:
        n = sum(da[s][f"{k}_held"] != dr[s][f"{k}_held"] for s in da if s in dr)
        say(f"  same noise, new server launch (det_a_rerun): {k} outcome changed on {n}/{len(dr)} seeds "
            f"({mean_rate(sel(R, seed_set='rb26', experiment='clean_rows', condition='det_a'), k):.2f} -> "
            f"{mean_rate(list(dr.values()), k):.2f})")
    for k in KINDS:
        by = defaultdict(list)
        for r in rows26():
            by[int(r["env_seed"])].append(int(r[f"{k}_held"]))
        cnt = np.bincount([sum(v) for v in by.values()], minlength=7)
        flip = cnt[1:6].sum() / cnt.sum()
        say(f"  {k:6s}: held count over 6 rows per seed {cnt.tolist()} -> noise alone flips {flip * 100:.0f}% of seeds; "
            f"random-row mean {mean_rate(rows26(), k):.2f}, oracle best-of-6 {np.mean([max(v) for v in by.values()]):.2f}")

    say("\n=== 2. Main comparison (rb26, 26 seeds; SAC = all evaluated checkpoints of all runs pooled per seed) ===")
    groups = {
        "default VLA noise (3 draws)": sel(R, seed_set="rb26", experiment="default_noise"),
        "random noise rows (6)": rows26(),
        "SAC v2 paper settings": sel(R, seed_set="rb26", method="sac_v2"),
        "SAC v3 stabilized": sel(R, seed_set="rb26", method="sac_v3"),
        "context-free (diverged run)": sel(R, seed_set="rb26", method="sac_v3_context_free"),
    }
    for name, g in groups.items():
        say(f"  {name:28s} handle {mean_rate(g, 'handle'):.2f}  object {mean_rate(g, 'object'):.2f}")

    say("\n=== 3. Paired tests over env seeds (diff [bootstrap 95% CI], seeds better/worse, sign test p) ===")
    v3 = groups["SAC v3 stabilized"]
    last = []
    for run in ("v3_s0", "v3_s1", "v3_s2"):
        rr = sel(v3, run=run)
        mx = max(int(r["checkpoint"]) for r in rr)
        last += [r for r in rr if int(r["checkpoint"]) == mx]
    tests = [("SAC v2 paper settings", groups["SAC v2 paper settings"]), ("SAC v3 stabilized", v3),
             ("SAC v3 last checkpoint only", last), ("context-free (diverged run)", groups["context-free (diverged run)"])]
    for k in KINDS:
        say(f"  [{k}]")
        for name, g in tests:
            for ref in ("default VLA noise (3 draws)", "random noise rows (6)"):
                t = paired(g, groups[ref], k)
                say(f"    {name:28s} {t['a']:.2f} vs {ref.split(' (')[0]:17s} {t['b']:.2f}: {t['diff'] * 100:+5.1f} pt "
                    f"[{t['lo'] * 100:+.1f}, {t['hi'] * 100:+.1f}]  {t['w']}/{t['l']}  p {t['p']:.3f}")

    say("\n=== 4. Learning curves (rb26): held rate at the first evaluated checkpoint >= target ===")
    for method, runs in (("sac_v2", ["s0", "s1", "s2"]), ("sac_v3", ["v3_s0", "v3_s1", "v3_s2"]),
                         ("sac_v3_context_free", ["v3_nobs"])):
        for k in KINDS:
            C = []
            for run in runs:
                rr = sel(R, seed_set="rb26", method=method, run=run)
                cks = sorted({int(r["checkpoint"]) for r in rr})
                C.append([mean_rate([r for r in rr if int(r["checkpoint"]) == min(c for c in cks if c >= t)], k)
                          for t in TARGETS])
            C = np.array(C)
            mu = C.mean(0)
            ci = T95[len(runs) - 1] * C.std(0, ddof=1) / np.sqrt(len(runs)) if len(runs) > 1 else None
            say(f"  {method:20s} {k:6s} " + " ".join(f"{m:.2f}" + (f"±{c:.2f}" if ci is not None else "")
                                                     for m, c in zip(mu, ci if ci is not None else mu)))

    say("\n=== 5. All 50 standard seeds: rb26 (failure-prone) vs x24 (the other 24) ===")
    for k in KINDS:
        say(f"  [{k}]")
        for ss in (("rb26",), ("x24",), ("rb26", "x24")):
            d = sel(R, seed_set=ss, experiment="default_noise")
            v = sel(R, seed_set=ss, method="sac_v3")
            nb = sel(R, seed_set=ss, method="sac_v3_context_free")
            t = paired(v, d, k)
            tn = paired(nb, d, k)
            say(f"    {'+'.join(ss):9s} n={t['n']:2d}: default {t['b']:.2f} | SAC v3 {t['a']:.2f} "
                f"({t['diff'] * 100:+.1f} pt [{t['lo'] * 100:+.1f},{t['hi'] * 100:+.1f}], p {t['p']:.3f}) | "
                f"context-free (diverged run) {tn['a']:.2f} ({tn['diff'] * 100:+.1f} pt, p {tn['p']:.3f})")

    say("\n=== 6. Random-noise test (rb26; noise only on picks, other queries random): held rate per condition ===")
    cond = sorted({r["condition"] for r in sel(R, experiment="random_noise_test")})
    for c in cond:
        g = sel(R, experiment="random_noise_test", condition=c)
        unread = np.mean([1 - int(r["handle_probed"]) * int(r["object_probed"]) for r in g])
        say(f"  {c:8s} handle {mean_rate(g, 'handle'):.2f}  object {mean_rate(g, 'object'):.2f}  "
            f"(episodes with an unchecked pick: {unread * 100:.0f}%)")

    say("\n=== 7. v1 (stalled picks were dropped instead of failed): held rate per checkpoint (rb26) ===")
    v1 = sel(R, method="sac_v1_stall_bug")
    for c in sorted({int(r["checkpoint"]) for r in v1}):
        g = [r for r in v1 if int(r["checkpoint"]) == c]
        say(f"  {c:5d} transitions: handle {mean_rate(g, 'handle'):.2f}  object {mean_rate(g, 'object'):.2f}")

    say("\n=== 8. Training stability (data/training_log.csv): the return is at most 1 plus a small entropy bonus, so |Q| > 100 = diverged ===")
    T = list(csv.DictReader(open(ROOT / "data/training_log.csv")))
    for run in dict.fromkeys(t["run"] for t in T):
        q = [abs(float(t["q_mean"])) for t in T if t["run"] == run]
        say(f"  {RUN_LABEL.get(run, run):28s} max |Q| {max(q):10.3g}   {'DIVERGED' if max(q) > 100 else 'stable'}")

    say("\n=== 9. Noise-size controls (rb26, run on a new server launch): is the gain just 'small noise'? ===")
    W = np.array([float(t["value"]) for t in csv.DictReader(open(ROOT / "data/v3_noise_values.csv"))])
    say(f"  final SAC v3 policies on 24 saved pick inputs ({W.size} values): mean |w| {np.abs(W).mean():.2f}, "
        f"share with |w| >= 0.5: {(np.abs(W) >= 0.5).mean() * 100:.0f}%  (random rows U[-1,1]: 0.50; small rows U[-0.32,0.32]: 0.16)")
    ctl = {"zero noise": sel(R, experiment="noise_size_control", method="zero_noise"),
           "small random rows (6)": sel(R, experiment="noise_size_control", method="small_random_row")}
    for name, g in ctl.items():
        say(f"  {name:28s} handle {mean_rate(g, 'handle'):.2f}  object {mean_rate(g, 'object'):.2f}")
    v3s2, v3s01 = sel(v3, run="v3_s2"), sel(v3, run=["v3_s0", "v3_s1"])
    pairs = [("zero noise", ctl["zero noise"], "default", groups["default VLA noise (3 draws)"]),
             ("small random rows", ctl["small random rows (6)"], "default", groups["default VLA noise (3 draws)"]),
             ("small random rows", ctl["small random rows (6)"], "random rows", groups["random noise rows (6)"]),
             ("SAC v3 stabilized", v3, "zero noise", ctl["zero noise"]),
             ("SAC v3 stabilized", v3, "small random rows", ctl["small random rows (6)"]),
             ("SAC v3 v3_s2 (launch b)", v3s2, "default (launch b)", groups["default VLA noise (3 draws)"]),
             ("SAC v3 v3_s0+s1 (launch c)", v3s01, "default (launch b)", groups["default VLA noise (3 draws)"])]
    for k in KINDS:
        say(f"  [{k}]")
        for an, a, bn, b in pairs:
            t = paired(a, b, k)
            say(f"    {an:26s} {t['a']:.2f} vs {bn:18s} {t['b']:.2f}: {t['diff'] * 100:+5.1f} pt "
                f"[{t['lo'] * 100:+.1f}, {t['hi'] * 100:+.1f}]  {t['w']}/{t['l']}  p {t['p']:.3f}")

    txt = "\n".join(L)
    print(txt)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/reproduced.txt").write_text(txt + "\n")


if __name__ == "__main__":
    main()
