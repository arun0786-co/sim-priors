"""llm arms (iid, hill, shuffled) on both versions, batched in lockstep.

backends: mlx (apple silicon) or hf (transformers on cuda, used on ada).
the arm state is saved to <out>.state.json after every round. with --resume
a run continues from that file, so a long run can be split into chunks
(--max-minutes per chunk, rerun the same command with --resume).
"""

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

from simpriors.llm import LLMArm, drive  # noqa: E402
from simpriors.task import make_task  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
ap.add_argument("--backend", default="mlx", choices=["mlx", "hf", "fake"])
ap.add_argument("--dtype", default="float16", help="hf backend only")
ap.add_argument("--gen-batch", type=int, default=32, help="hf backend: prompts per generate call")
ap.add_argument("--budget", type=int, default=100)
ap.add_argument("--seeds", default="0,1", help="comma list of seed indices (arm rng seed is 1000 + index)")
ap.add_argument("--batch", type=int, default=5, help="proposals per round per arm")
ap.add_argument("--temperature", type=float, default=0.8)
ap.add_argument("--versions", default="natural,counterfactual")
ap.add_argument("--modes", default="iid,hill,shuffled")
ap.add_argument("--out", default="results/llm_pilot.json")
ap.add_argument("--resume", action="store_true", help="continue from <out>.state.json if it exists")
ap.add_argument("--max-minutes", type=float, default=40, help="stop all arms after this and save")
a = ap.parse_args()

out = Path(a.out)
state_path = out.with_suffix(".state.json")
seeds = [int(x) for x in a.seeds.split(",")]

t0 = time.time()
arms, meta = [], []
for version in a.versions.split(","):
    for mode in a.modes.split(","):
        for seed in seeds:
            task = make_task(version)
            arms.append(LLMArm(task, mode, a.budget, seed=1000 + seed, batch=a.batch))
            meta.append({"version": version, "arm": mode, "seed": seed})

start_round, prev_wall, chunks = 0, 0, []
if a.resume and state_path.exists():
    st = json.load(open(state_path))
    assert st["model"] == a.model and st["budget"] == a.budget and st["batch"] == a.batch, "resume args differ"
    saved = {(m["version"], m["arm"], m["seed"]): s for m, s in zip(st["meta"], st["arms"])}
    for m, arm in zip(meta, arms):
        key = (m["version"], m["arm"], m["seed"])
        if key in saved:
            arm.load_state(saved[key])
    start_round, prev_wall, chunks = st["rounds"], st["wall_s"], st.get("chunks", [])
    print(f"resumed {len(saved)} arms at round {start_round}, "
          f"{sum(len(x.trace.f) for x in arms)} calls", flush=True)

if a.backend == "mlx":
    from simpriors.sampler import MLXSampler
    sampler = MLXSampler(a.model)
elif a.backend == "hf":
    from simpriors.sampler import HFSampler
    sampler = HFSampler(a.model, dtype=a.dtype, batch_size=a.gen_batch)
else:
    from simpriors.sampler import FakeSampler
    sampler = FakeSampler(arms[0].task.view, seed=start_round)
print(f"loaded {a.model} ({a.backend}) in {time.time() - t0:.0f}s", flush=True)

stopped = False
rounds = start_round
chunk = {"start_round": start_round, "start": time.strftime("%Y-%m-%d %H:%M:%S %z"),
         "host": os.uname().nodename, "job": os.environ.get("SLURM_JOB_ID")}


def dump():
    wall = prev_wall + round(time.time() - t0)
    runs = []
    for m, arm in zip(meta, arms):
        runs.append({**m, **arm.summary(), "f": [round(v, 4) for v in arm.trace.f],
                     "tokens_at_call": arm.trace.tokens})
    out.parent.mkdir(parents=True, exist_ok=True)
    ch = chunks + [{**chunk, "end_round": rounds, "wall_s": round(time.time() - t0)}]
    head = {"model": a.model, "backend": a.backend, "dtype": a.dtype if a.backend == "hf" else None,
            "budget": a.budget, "batch": a.batch, "timestep": arms[0].task.physics.timestep,
            "temperature": a.temperature, "wall_s": wall, "rounds": rounds, "chunks": ch}
    tmp = out.with_suffix(".tmp")
    json.dump({**head, "stopped_early": stopped, "runs": runs}, open(tmp, "w"))
    tmp.replace(out)
    tmp = state_path.with_suffix(".tmp")
    json.dump({**head, "meta": meta, "arms": [x.state() for x in arms]}, open(tmp, "w"))
    tmp.replace(state_path)


def progress(rnd, arms):
    global stopped, rounds
    rounds = rnd
    calls = sum(len(x.trace.f) for x in arms)
    fails = sum(x.parse_fail for x in arms)
    print(f"round {rnd} calls {calls} parse_fail {fails} elapsed {time.time() - t0:.0f}s", flush=True)
    if time.time() - t0 > 60 * a.max_minutes and not stopped:
        stopped = True
        for x in arms:  # marks every arm done; partial traces are kept and --resume continues
            x.max_attempts = x.attempts
    dump()


drive(arms, sampler, temperature=a.temperature, seed=0, on_round=progress, start_round=start_round)
for m, arm in zip(meta, arms):
    print(m, arm.summary(), flush=True)
dump()
print("stopped early, rerun with --resume" if stopped else "all arms done", flush=True)
