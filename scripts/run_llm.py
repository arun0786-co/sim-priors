"""llm arms (iid, hill, shuffled) on both versions, batched in lockstep.

heavy job: check memory_pressure and take the shared lock before running.
"""

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

from simpriors.llm import LLMArm, drive  # noqa: E402
from simpriors.sampler import MLXSampler  # noqa: E402
from simpriors.task import make_task  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
ap.add_argument("--budget", type=int, default=100)
ap.add_argument("--seeds", type=int, default=2)
ap.add_argument("--batch", type=int, default=5, help="proposals per round per arm")
ap.add_argument("--temperature", type=float, default=0.8)
ap.add_argument("--versions", default="natural,counterfactual")
ap.add_argument("--modes", default="iid,hill,shuffled")
ap.add_argument("--out", default="results/llm_pilot.json")
ap.add_argument("--max-minutes", type=float, default=40, help="stop all arms after this and save")
a = ap.parse_args()

t0 = time.time()
sampler = MLXSampler(a.model)
print(f"loaded {a.model} in {time.time() - t0:.0f}s", flush=True)

arms, meta = [], []
for version in a.versions.split(","):
    for mode in a.modes.split(","):
        for seed in range(a.seeds):
            arm = LLMArm(make_task(version), mode, a.budget, seed=1000 + seed, batch=a.batch)
            arms.append(arm)
            meta.append({"version": version, "arm": mode, "seed": seed})


def dump():
    runs = []
    for m, arm in zip(meta, arms):
        runs.append({**m, **arm.summary(), "f": [round(v, 4) for v in arm.trace.f],
                     "tokens_at_call": arm.trace.tokens})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump({"model": a.model, "budget": a.budget, "batch": a.batch,
               "timestep": arms[0].task.physics.timestep,
               "temperature": a.temperature, "wall_s": round(time.time() - t0),
               "stopped_early": stopped, "runs": runs}, open(a.out, "w"))
    return runs


stopped = False


def progress(rnd, arms):
    global stopped
    calls = sum(len(x.trace.f) for x in arms)
    fails = sum(x.parse_fail for x in arms)
    print(f"round {rnd} calls {calls} parse_fail {fails} elapsed {time.time() - t0:.0f}s", flush=True)
    if time.time() - t0 > 60 * a.max_minutes and not stopped:
        stopped = True
        for x in arms:  # marks every arm done; partial traces are kept
            x.max_attempts = x.attempts
    dump()


drive(arms, sampler, temperature=a.temperature, seed=0, on_round=progress)
for m, arm in zip(meta, arms):
    print(m, arm.summary(), flush=True)
dump()
