"""uniform random and cma-es on both task versions. cpu only, one process per run."""

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

from simpriors.search import run_cma, run_random
from simpriors.task import make_task

ARMS = {"random": run_random, "cma": run_cma}
TUNED: dict = {}


def one(job):
    version, arm, seed, budget, tuned = job
    t0 = time.time()
    task = make_task(version)
    if arm == "cma_tuned":
        tr = run_cma(task, budget, seed, sigma0=tuned["sigma0"], popsize=tuned["popsize"])
    else:
        tr = ARMS[arm](task, budget, seed)
    print(f"{version:14s} {arm:6s} seed {seed} best {max(tr.f):.3f} ({time.time() - t0:.1f}s)",
          flush=True)
    return {"version": version, "arm": arm, "seed": seed,
            "f": [round(v, 4) for v in tr.f], "blowups": task.blowups}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=500)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", default="results/baselines.json")
    ap.add_argument("--tuned", default=None, help="cma_tune.json: also run its frozen pick as cma_tuned")
    a = ap.parse_args()

    tuned = json.load(open(a.tuned))["picked"] if a.tuned else None
    arms = list(ARMS) + (["cma_tuned"] if tuned else [])
    jobs = [(v, arm, s, a.budget, tuned) for v in ("natural", "counterfactual")
            for arm in arms for s in range(a.seeds)]
    with Pool(a.workers) as pool:
        runs = pool.map(one, jobs, chunksize=1)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump({"budget": a.budget, "timestep": make_task("natural").physics.timestep,
               "cma_tuned": tuned, "runs": runs}, open(a.out, "w"))
