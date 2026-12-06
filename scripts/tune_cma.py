"""pick a low-budget cma-es setting on the natural version only, then freeze it.

grid over sigma0 and popsize, budget 100 calls, tuning seeds 100..109 (the
evaluation seeds in run_baselines.py are 0..n-1, so they are not reused).
the setting with the highest mean best-at-100 is written to the output and
used unchanged for both versions by run_baselines.py --tuned.
"""

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from simpriors.search import run_cma
from simpriors.task import make_task

SIGMAS = (0.05, 0.1, 0.15, 0.2, 0.3, 0.5)
POPS = (None, 6)


def one(job):
    sigma0, pop, seed, budget = job
    tr = run_cma(make_task("natural"), budget, seed, sigma0=sigma0, popsize=pop)
    return {"sigma0": sigma0, "popsize": pop, "seed": seed, "best": tr.best[-1]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=100)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", default="results/cma_tune.json")
    a = ap.parse_args()
    t0 = time.time()
    jobs = [(s, p, 100 + k, a.budget) for s in SIGMAS for p in POPS for k in range(a.seeds)]
    with Pool(a.workers) as pool:
        runs = pool.map(one, jobs, chunksize=1)
    grid = []
    for s in SIGMAS:
        for p in POPS:
            b = [r["best"] for r in runs if r["sigma0"] == s and r["popsize"] == p]
            grid.append({"sigma0": s, "popsize": p, "mean": float(np.mean(b)), "sd": float(np.std(b))})
            print(f"sigma0 {s:4.2f} popsize {p or 'default':>7} best@{a.budget} {np.mean(b):.3f} ({np.std(b):.3f})")
    pick = max(grid, key=lambda g: g["mean"])
    print("picked", pick, f"({time.time() - t0:.0f}s)")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump({"version": "natural", "budget": a.budget, "tuning_seeds": [100, 100 + a.seeds - 1],
               "grid": grid, "picked": pick, "runs": runs}, open(a.out, "w"))
