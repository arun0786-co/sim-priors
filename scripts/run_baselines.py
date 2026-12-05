"""uniform random and cma-es on both task versions. cpu only."""

import argparse
import json
import time
from pathlib import Path

from simpriors.search import run_cma, run_random
from simpriors.task import make_task

ap = argparse.ArgumentParser()
ap.add_argument("--budget", type=int, default=500)
ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--out", default="results/baselines.json")
a = ap.parse_args()

runs = []
for version in ("natural", "counterfactual"):
    for arm, fn in (("random", run_random), ("cma", run_cma)):
        for seed in range(a.seeds):
            t0 = time.time()
            task = make_task(version)
            tr = fn(task, a.budget, seed)
            runs.append({
                "version": version, "arm": arm, "seed": seed,
                "f": [round(v, 4) for v in tr.f], "blowups": task.blowups,
            })
            print(f"{version:14s} {arm:6s} seed {seed} best {max(tr.f):.3f} ({time.time() - t0:.1f}s)",
                  flush=True)
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
json.dump({"budget": a.budget, "runs": runs}, open(a.out, "w"))
