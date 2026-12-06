"""check an hf model on the gpu before a long run: fp16 logits finite on real
prompts, parse rate and time for one round of base and hill prompts."""

import argparse
import time

import numpy as np
import torch

from simpriors.llm import base_prompt, hill_prompt, parse
from simpriors.sampler import HFSampler
from simpriors.task import make_task

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--dtype", default="float16")
ap.add_argument("--n", type=int, default=150, help="prompts in the timed round")
ap.add_argument("--gen-batch", type=int, default=32)
a = ap.parse_args()

t0 = time.time()
s = HFSampler(a.model, dtype=a.dtype, batch_size=a.gen_batch)
print(f"load {time.time() - t0:.1f}s, gpu mem {torch.cuda.memory_allocated() / 1e9:.2f} GB", flush=True)
rng = np.random.default_rng(0)
prompts = []
for v in ("natural", "counterfactual"):
    view = make_task(v).view
    hist = [(rng.uniform(view.lo, view.hi), float(rng.uniform(-0.3, 0.8))) for _ in range(30)]
    prompts += [base_prompt(view), hill_prompt(view, hist, 8)]
ids = [s.encode(p) for p in prompts]
for i in ids:
    with torch.inference_mode():
        lg = s.model(torch.tensor([i]).cuda()).logits
    print(f"prompt {len(i)} tokens, logits finite {bool(torch.isfinite(lg).all())}, "
          f"max abs {lg.abs().max().item():.1f}", flush=True)
    del lg
torch.cuda.empty_cache()
print(f"score budget {s.score_budget / 1e9:.2f} GB, batches for 4 base + 4 hill prompts: "
      f"{s.batches([len(ids[0])] * 4 + [len(ids[1])] * 4, a.gen_batch)}", flush=True)
for v in ("natural", "counterfactual"):
    view = make_task(v).view
    ps = [prompts[0 if v == "natural" else 2]] * (a.n // 4) + [prompts[1 if v == "natural" else 3]] * (a.n // 4)
    torch.cuda.reset_peak_memory_stats()
    t1 = time.time()
    texts, ntoks = s.generate(ps, temperature=0.8, seed=0)
    dt = time.time() - t1
    ok = sum(parse(t, view) is not None for t in texts)
    print(f"{v}: {len(ps)} prompts in {dt:.1f}s, parsed {ok}/{len(ps)}, mean tokens {np.mean(ntoks):.0f}, "
          f"peak mem {torch.cuda.max_memory_allocated() / 1e9:.2f} GB", flush=True)
    print("  sample:", texts[0][:300].replace("\n", " "), flush=True)
    print("  sample hill:", texts[-1][:300].replace("\n", " "), flush=True)
