#!/usr/bin/env python3
"""Rebuild the report figures 1, 2, 3, 5, 6 and 7 from data/*.csv (figure 4's right panel needs the
v1 checkpoints and saved camera inputs, which are not part of this repository; its PNG is in figures/).

    python analysis/plot.py   -> figures/fig1_steerability.png, fig2_learning_curves.png, fig3_main_result.png,
                                 fig5_50seeds.png, fig6_stability.png, fig7_noise_size.png
The context-free run diverged in training (fig6), so it is not shown as a method in figures 2, 3 and 5.
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reproduce import KINDS, ROOT, TARGETS, load, mean_rate, paired, sel  # noqa: E402

OUT = ROOT / "figures"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#8a8985", "#e6e5e1", "#fcfcfb"
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK, "font.size": 12, "axes.titlesize": 14, "axes.titleweight": "bold",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False})
ROWS = ["det_a"] + [f"row_s{i}" for i in range(1, 6)]
TITLE = {"handle": "Drawer-handle pick", "object": "Object pick"}


def curve(R, method, run, kind):
    rr = sel(R, seed_set="rb26", method=method, run=run)
    cks = sorted({int(r["checkpoint"]) for r in rr})
    return [mean_rate([r for r in rr if int(r["checkpoint"]) == min(c for c in cks if c >= t)], kind) for t in TARGETS]


def main():
    R = load()
    OUT.mkdir(exist_ok=True)
    rows26 = sel(R, seed_set="rb26", experiment="clean_rows", condition=ROWS)

    # fig 1
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for ax, kind in zip(axes, ("handle", "object")):
        by = defaultdict(list)
        for r in rows26:
            by[r["env_seed"]].append(int(r[f"{kind}_held"]))
        cnt = np.bincount([sum(v) for v in by.values()], minlength=7)
        ax.bar(range(7), cnt, width=0.6, color=[MUTED if i in (0, 6) else BLUE for i in range(7)])
        for i, c in enumerate(cnt):
            if c:
                ax.text(i, c + 0.3, str(c), ha="center", va="bottom", color=INK2, fontsize=11)
        ax.set_xticks(range(7))
        ax.set_xlabel("noise rows (of 6) that held the pick")
        ax.set_title(f"{TITLE[kind]}\nthe noise alone flips the outcome in {100 * cnt[1:6].sum() / cnt.sum():.0f}% of seeds",
                     loc="left", fontsize=12.5)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("number of seeds (of 26)")
    fig.suptitle("Same start state, only the pick's noise changes (26 seeds, 6 random noise rows each)",
                 x=0.01, ha="left", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "fig1_steerability.png", dpi=200)
    plt.close(fig)

    # fig 2
    default = sel(R, seed_set="rb26", experiment="default_noise")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    x = np.array(TARGETS) / 1000
    for ax, kind in zip(axes, ("object", "handle")):
        v3 = np.array([curve(R, "sac_v3", r, kind) for r in ("v3_s0", "v3_s1", "v3_s2")])
        mu, ci = v3.mean(0), 4.30 * v3.std(0, ddof=1) / np.sqrt(3)
        ax.fill_between(x, np.clip(mu - ci, 0, 1), np.clip(mu + ci, 0, 1), color=BLUE, alpha=0.15, linewidth=0)
        ax.plot(x, mu, color=BLUE, lw=2.2, marker="o", ms=6, label="SAC v3 (stabilized), mean of 3 seeds ±95% CI")
        v2 = np.array([curve(R, "sac_v2", r, kind) for r in ("s0", "s1", "s2")])
        ax.plot(x, v2.mean(0), color=ORANGE, lw=2, marker="s", ms=5.5, ls="--", label="SAC v2 (paper settings), mean of 3 seeds")
        by = defaultdict(list)
        for r in rows26:
            by[r["env_seed"]].append(int(r[f"{kind}_held"]))
        d, o = mean_rate(default, kind), np.mean([max(v) for v in by.values()])
        ax.axhline(d, color=MUTED, lw=1.5, ls="--")
        ax.text(6.08, d, f"default VLA\nnoise {d:.2f}", va="center", fontsize=10, color=INK2)
        ax.axhline(o, color=MUTED, lw=1.5, ls=":")
        ax.text(6.08, o, f"oracle best\nof 6 rows {o:.2f}", va="center", fontsize=10, color=INK2)
        ax.set_xlim(0.8, 6.2)
        ax.set_ylim(0, 1.02)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{int(t)}k" for t in x])
        ax.set_xlabel("training transitions")
        ax.set_ylabel("first-attempt held rate (26 seeds)")
        ax.set_title(TITLE[kind], loc="left")
    axes[0].legend(loc="lower left", fontsize=10)
    fig.tight_layout(w_pad=6)
    fig.savefig(OUT / "fig2_learning_curves.png", dpi=200)
    plt.close(fig)

    # fig 3
    groups = [("default VLA noise", default, MUTED), ("random noise rows", rows26, MUTED),
              ("SAC v2 (paper)", sel(R, seed_set="rb26", method="sac_v2"), ORANGE),
              ("SAC v3 (stabilized)", sel(R, seed_set="rb26", method="sac_v3"), BLUE)]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for ax, kind in zip(axes, ("object", "handle")):
        by = defaultdict(list)
        for r in rows26:
            by[r["env_seed"]].append(int(r[f"{kind}_held"]))
        labels = [g[0] for g in groups] + ["oracle best of 6 rows"]
        vals = [mean_rate(g[1], kind) for g in groups] + [np.mean([max(v) for v in by.values()])]
        y = np.arange(len(labels))[::-1]
        ax.barh(y, vals, height=0.55, color=[g[2] for g in groups] + ["#c9c8c3"])
        for yi, v in zip(y, vals):
            ax.text(v + 0.01, yi, f"{v:.2f}", va="center", fontsize=11, color=INK2)
        ax.set_yticks(y)
        ax.set_yticklabels(labels)
        ax.set_xlim(0, 1.05)
        t = paired(groups[3][1], default, kind)
        note = (f"{t['diff'] * 100:+.1f} pt vs default, p = {t['p']:.3f}" if t["p"] < 0.05 else "no significant change")
        ax.set_title(f"{TITLE[kind]}: {note}", loc="left", fontsize=13)
        ax.grid(axis="y", visible=False)
    fig.supxlabel("first-attempt held rate, 26 seeds (SAC: all evaluated checkpoints of 3 runs pooled per seed)", color=INK2, fontsize=12)
    fig.tight_layout(w_pad=3)
    fig.savefig(OUT / "fig3_main_result.png", dpi=200)
    plt.close(fig)

    # fig 5
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), sharey=True)
    series = [("default VLA noise", MUTED, dict(experiment="default_noise")), ("SAC v3 (stabilized)", BLUE, dict(method="sac_v3"))]
    for ax, kind in zip(axes, ("object", "handle")):
        for j, (lab, col, kw) in enumerate(series):
            vals = [mean_rate(sel(R, seed_set=ss, **kw), kind) for ss in ("rb26", "x24")]
            xx = np.arange(2) + (j - 0.5) * 0.3
            ax.bar(xx, vals, width=0.28, color=col, label=lab)
            for xi, v in zip(xx, vals):
                ax.text(xi, v + 0.015, f"{v:.2f}", ha="center", fontsize=10, color=INK2)
        ax.set_xticks(range(2))
        ax.set_xticklabels(["26 failure-prone seeds", "24 other standard seeds"])
        ax.set_ylim(0, 1.08)
        ax.set_title(TITLE[kind], loc="left")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("first-attempt held rate")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, fontsize=11, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(w_pad=3, rect=(0, 0, 1, 0.92))
    fig.savefig(OUT / "fig5_50seeds.png", dpi=200)
    plt.close(fig)

    # fig 6
    T = list(csv.DictReader(open(ROOT / "data/training_log.csv")))
    fig, ax = plt.subplots(figsize=(10.5, 5))
    groups6 = [("SAC v3 (stabilized), 3 seeds", BLUE, "-", ("v3_s0", "v3_s1", "v3_s2")),
               ("SAC v2 (paper settings), 3 seeds", ORANGE, "--", ("s0", "s1", "s2")),
               ("SAC v3 without observation, 1 seed", AQUA, ":", ("v3_nobs",))]
    for lab, col, ls, runs in groups6:
        for i, run in enumerate(runs):
            tt = [t for t in T if t["run"] == run]
            ax.plot([int(t["transitions"]) / 1000 for t in tt], [max(abs(float(t["q_mean"])), 0.1) for t in tt], color=col,
                    ls=ls, lw=2.2, label=lab if i == 0 else None)
    ax.axhline(10, color=MUTED, lw=1.2, ls=(0, (2, 3)))
    ax.text(0.5, 13, "largest possible return is about 1: anything far above is divergence", fontsize=10, color=INK2)
    ax.text(5.35, 4e6, "v2 seed 1", fontsize=11, color=INK2, ha="right", va="bottom")
    ax.text(2.6, 8e5, "without observation", fontsize=11, color=INK2, ha="center", va="bottom")
    ax.set_yscale("log")
    ax.set_ylim(0.1, 1e8)
    ax.set_xlim(0, 6.2)
    ax.set_xlabel("training transitions (thousands)")
    ax.set_ylabel("critic's mean |Q| (log scale)")
    ax.set_title("Training stability: all three v3 seeds stay stable, two other runs diverge", loc="left")
    ax.legend(loc="upper left", bbox_to_anchor=(0, 0.99), fontsize=10.5)
    fig.tight_layout()
    fig.savefig(OUT / "fig6_stability.png", dpi=200)
    plt.close(fig)
    # fig 7
    W = np.array([float(t["value"]) for t in csv.DictReader(open(ROOT / "data/v3_noise_values.csv"))])
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    ax.hist(W, bins=np.linspace(-1, 1, 41), density=True, color=BLUE, alpha=0.85, rwidth=0.88,
            label=f"SAC v3 (3 runs), mean |w| = {np.abs(W).mean():.2f}")
    ax.plot([-1, -1, 1, 1], [0, 0.5, 0.5, 0], color=MUTED, lw=2, ls="--", label="random noise rows U[-1, 1], mean |w| = 0.50")
    ax.plot([-0.32, -0.32, 0.32, 0.32], [0, 1 / 0.64, 1 / 0.64, 0], color=ORANGE, lw=2, ls=":",
            label="small random rows U[-0.32, 0.32], mean |w| = 0.16")
    ax.set_xlim(-1.05, 1.05)
    ax.set_xlabel("value of one noise dimension")
    ax.set_ylabel("density")
    ax.set_title("The noise the policy picks is mostly close to 0", loc="left")
    ax.legend(loc="upper right", fontsize=10.5)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(OUT / "fig7_noise_size.png", dpi=200)
    plt.close(fig)
    print("figures written to", OUT)


if __name__ == "__main__":
    main()
