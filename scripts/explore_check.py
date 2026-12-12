"""exploratory, after the stop (2026-12-12): does the hill arm stop exploring?

for every llm run, in the shown parameter space scaled to [0, 1] per parameter:
- dist_inc: mean distance of each proposal at calls 81 to 100 to the incumbent (best true score so far)
- spread: mean pairwise distance among the proposals at calls 81 to 100
- new_best: number of calls after call 20 that set a new best
no new runs; reads results/*.state.json.

  python scripts/explore_check.py
"""
import glob
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from simpriors.task import counterfactual_view, natural_view  # noqa: E402

VIEWS = {"natural": natural_view(), "counterfactual": counterfactual_view()}


def runs():
    for f in sorted(glob.glob("results/llm_ada_*.state.json")):
        st = json.load(open(f))
        size = "7b" if "7b" in f else "1.5b"
        for m, a in zip(st["meta"], st["arms"]):
            yield size, m, a


def stats(view, shown, true):
    z = (np.array(shown) - view.lo) / (view.hi - view.lo)
    f = np.array(true)
    late = range(80, len(z))
    inc = [z[np.argmax(f[:i])] for i in late]
    dist_inc = np.mean([np.linalg.norm(z[i] - c) for i, c in zip(late, inc)])
    spread = np.mean([np.linalg.norm(z[i] - z[j]) for i, j in combinations(late, 2)])
    best = np.maximum.accumulate(f)
    new_best = int(np.sum(best[20:] > best[19:-1]))
    return dist_inc, spread, new_best


def main():
    rows = {}
    for size, m, a in runs():
        s = stats(VIEWS[m["version"]], a["shown"], a["true"])
        rows.setdefault((size, m["version"], m["arm"]), []).append(s)
    print("| model | version | arm | seeds | dist to incumbent, calls 81-100 | spread, calls 81-100 | new bests after call 20 |")
    print("|---|---|---|---|---|---|---|")
    for (size, ver, arm), v in sorted(rows.items()):
        v = np.array(v)
        print(f"| {size} | {ver} | {arm} | {len(v)} | {v[:, 0].mean():.3f} | {v[:, 1].mean():.3f} | {v[:, 2].mean():.1f} |")
    print("\nuniform random points in [0,1]^14: mean distance about", round(np.mean(
        np.linalg.norm(np.random.default_rng(0).random((5000, 14)) - np.random.default_rng(1).random((5000, 14)), axis=1)), 3))


if __name__ == "__main__":
    main()
