"""best-so-far vs sim calls (all arms) and vs tokens (llm arms), and a summary table."""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.ticker  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

base = json.load(open("results/baselines.json"))
llm_path = Path("results/llm_pilot.json")
llm = json.load(open(llm_path)) if llm_path.exists() else {"runs": []}
runs = base["runs"] + llm["runs"]
# compare at the fewest calls any llm run reached (the pilot can stop early on its time cap)
nm = min([100] + [len(r["f"]) for r in llm["runs"]])
versions = ("natural", "counterfactual")
arms = ("random", "cma", "iid", "hill", "shuffled")
colors = dict(random="#888888", cma="#000000", iid="#1f77b4", hill="#d62728", shuffled="#ff9896")

fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=False)
rows = []
for ax, v in zip(axes, versions):
    for arm in arms:
        R = [r for r in runs if r["version"] == v and r["arm"] == arm]
        if not R:
            continue
        n = min(len(r["f"]) for r in R)
        B = np.array([np.maximum.accumulate(r["f"][:n]) for r in R])
        ax.plot(np.arange(1, n + 1), B.mean(0), color=colors[arm], label=f"{arm} (n={len(R)})")
        k = min(nm, n)
        rows.append((v, arm, len(R), n, B[:, -1].mean(), B[:, -1].std(),
                     B[:, k - 1].mean(), B[:, k - 1].std(), B[:, :k].mean()))
    ax.set_title(v)
    ax.set_xlabel("sim calls")
    ax.set_xscale("log")
axes[0].set_ylabel("best-so-far distance (m), mean over seeds")
axes[1].legend(fontsize=7, frameon=False)
fig.tight_layout()
Path("docs/figs").mkdir(parents=True, exist_ok=True)
fig.savefig("docs/figs/best_vs_calls.png", dpi=120)

if llm["runs"]:
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, v in zip(axes, versions):
        for arm in ("iid", "hill", "shuffled"):
            for r in [r for r in llm["runs"] if r["version"] == v and r["arm"] == arm]:
                ax.plot(r["tokens_at_call"], np.maximum.accumulate(r["f"]), color=colors[arm],
                        label=arm if r["seed"] == 0 else None)
        ax.set_title(v)
        ax.set_xlabel("llm tokens, thousands (prompt + completion)")
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x / 1000:g}"))
    axes[0].set_ylabel("best-so-far distance (m)")
    axes[1].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig("docs/figs/best_vs_tokens.png", dpi=120)

print(f"| version | arm | seeds | calls | best at end (mean, sd) | best at {nm} calls (mean, sd) | auc to {nm} calls |")
print("|---|---|---|---|---|---|---|")
for v, arm, k, n, m, s, bm, bs, auc in rows:
    print(f"| {v} | {arm} | {k} | {n} | {m:.3f} ({s:.3f}) | {bm:.3f} ({bs:.3f}) | {auc:.3f} |")
