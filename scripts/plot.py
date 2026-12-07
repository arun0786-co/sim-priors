"""figures for the ada runs: best-so-far vs sim calls and vs tokens, and per-seed
best at 100 calls next to the mean score of the last 20 proposals.

usage: plot.py [--base results/baselines_20seeds.json]
               [--llm 1.5b=results/llm_ada_1p5b.json --llm '7b 4-bit=results/llm_ada_7b_*.json']

the mlx pilot figures are kept as docs/figs/pilot_*.png (made by an earlier
version of this script, see git history).
"""

import argparse
import glob
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.ticker  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="results/baselines_20seeds.json")
ap.add_argument("--llm", action="append", default=None, help="label=glob of run_llm.py outputs")
ap.add_argument("--calls", type=int, default=100)
ap.add_argument("--out", default="docs/figs")
a = ap.parse_args()
specs = a.llm or ["1.5b=results/llm_ada_1p5b.json", "7b 4-bit=results/llm_ada_7b_*.json"]

V = ("natural", "counterfactual")
BASE_ARMS = ("random", "cma", "cma_tuned")
LLM_ARMS = ("iid", "hill", "shuffled")
LABEL = dict(random="random", cma="cma-es (sigma0 0.3)", cma_tuned="tuned cma-es (frozen)",
             iid="iid (no feedback)", hill="hill (real scores)", shuffled="shuffled scores")
COLOR = dict(random="#888888", cma="#000000", cma_tuned="#000000",
             iid="#1f77b4", hill="#d62728", shuffled="#ff9896")
STYLE = dict(random="-", cma=":", cma_tuned="--")
N = a.calls

base = [r for r in json.load(open(a.base))["runs"]]
models = {}
for spec in specs:
    label, pat = spec.split("=", 1)
    files = sorted(p for p in glob.glob(pat) if not p.endswith(".state.json"))
    if not files:
        raise SystemExit(f"no files for {spec}")
    models[label] = [r for p in files for r in json.load(open(p))["runs"]]


def sel(runs, v, arm):
    return sorted([r for r in runs if r["version"] == v and r["arm"] == arm], key=lambda r: r["seed"])


def bsf(R, n):
    return np.array([np.maximum.accumulate(r["f"][:n]) for r in R])


Path(a.out).mkdir(parents=True, exist_ok=True)
x = np.arange(1, N + 1)

# 1. best-so-far vs sim calls, mean over seeds (baselines 20 seeds, llm 5 seeds, shaded +-1 se)
fig, axes = plt.subplots(len(models), 2, figsize=(9, 3.2 * len(models)), sharex=True, squeeze=False)
for i, (m, runs) in enumerate(models.items()):
    for j, v in enumerate(V):
        ax = axes[i, j]
        for arm in BASE_ARMS:
            R = sel(base, v, arm)
            ax.plot(x, bsf(R, N).mean(0), STYLE[arm], color=COLOR[arm], lw=1.2,
                    label=f"{LABEL[arm]}, n={len(R)}")
        for arm in LLM_ARMS:
            R = sel(runs, v, arm)
            B = bsf(R, N)
            mu, se = B.mean(0), B.std(0, ddof=1) / np.sqrt(len(R))
            ax.plot(x, mu, color=COLOR[arm], lw=1.6, label=f"{LABEL[arm]}, n={len(R)}")
            ax.fill_between(x, mu - se, mu + se, color=COLOR[arm], alpha=0.15, lw=0)
        ax.set_title(f"{m}, {v}", fontsize=10)
        if j == 0:
            ax.set_ylabel("best-so-far distance (m)")
        if i == len(models) - 1:
            ax.set_xlabel("sim calls")
h, lab = axes[0, 0].get_legend_handles_labels()
fig.legend(h, lab, fontsize=8, frameon=False, loc="lower center", ncol=3)
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(f"{a.out}/best_vs_calls.png", dpi=130)

# 2. best-so-far vs tokens, one line per llm run
fig, axes = plt.subplots(len(models), 2, figsize=(9, 3.2 * len(models)), squeeze=False)
for i, (m, runs) in enumerate(models.items()):
    for j, v in enumerate(V):
        ax = axes[i, j]
        for arm in LLM_ARMS:
            for k, r in enumerate(sel(runs, v, arm)):
                n = min(len(r["f"]), N)
                ax.plot(r["tokens_at_call"][:n], np.maximum.accumulate(r["f"][:n]), color=COLOR[arm],
                        lw=1, alpha=0.8, label=LABEL[arm] if k == 0 else None)
        ax.set_title(f"{m}, {v}", fontsize=10)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda t, _: f"{t / 1000:g}"))
        if j == 0:
            ax.set_ylabel("best-so-far distance (m)")
        if i == len(models) - 1:
            ax.set_xlabel("llm tokens, thousands (prompt + completion)")
h, lab = axes[0, 0].get_legend_handles_labels()
fig.legend(h, lab, fontsize=8, frameon=False, loc="lower center", ncol=3)
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(f"{a.out}/best_vs_tokens.png", dpi=130)

# 3. per seed: best at N calls (top) and mean true score of the last 20 proposals (bottom)
rows = []
fig, axes = plt.subplots(2, 2, figsize=(9, 6), squeeze=False)
for j, v in enumerate(V):
    ticks, names = [], []
    for i, (m, runs) in enumerate(models.items()):
        for k, arm in enumerate(LLM_ARMS):
            pos = i * (len(LLM_ARMS) + 1) + k
            R = sel(runs, v, arm)
            best = [max(r["f"][:N]) for r in R]
            last = [float(np.mean(r["f"][N - 20:N])) for r in R]
            rows.append((m, v, arm, len(R), best, last))
            for ax, y in zip(axes[:, j], (best, last)):
                ax.scatter([pos] * len(y), y, s=14, color=COLOR[arm], zorder=3)
                ax.hlines(np.mean(y), pos - 0.3, pos + 0.3, color=COLOR[arm], lw=2)
            ticks.append(pos)
            names.append(f"{m}\n{arm}")
    for arm in ("random", "cma_tuned"):
        R = sel(base, v, arm)
        mu = np.mean([max(r["f"][:N]) for r in R])
        axes[0, j].axhline(mu, ls=STYLE[arm], color=COLOR[arm], lw=1, label=f"{LABEL[arm]} mean, n={len(R)}")
    axes[1, j].axhline(0, color="#cccccc", lw=0.8)
    axes[0, j].set_title(v, fontsize=10)
    for ax in axes[:, j]:
        ax.set_xticks(ticks, names, fontsize=7)
axes[0, 0].set_ylabel(f"best at {N} calls (m)")
axes[1, 0].set_ylabel(f"mean score, calls {N - 19} to {N} (m)")
axes[0, 1].legend(fontsize=7, frameon=False)
fig.tight_layout()
fig.savefig(f"{a.out}/seeds_best_and_late.png", dpi=130)

print(f"| model | version | arm | seeds | best at {N}, mean (sd) | last-20 mean, mean (sd) |")
print("|---|---|---|---|---|---|")
for m, v, arm, k, best, last in rows:
    print(f"| {m} | {v} | {arm} | {k} | {np.mean(best):.3f} ({np.std(best, ddof=1):.3f}) "
          f"| {np.mean(last):.3f} ({np.std(last, ddof=1):.3f}) |")
for v in V:
    for arm in BASE_ARMS:
        b = [max(r["f"][:N]) for r in sel(base, v, arm)]
        print(f"| baseline | {v} | {arm} | {len(b)} | {np.mean(b):.3f} ({np.std(b, ddof=1):.3f}) | |")
