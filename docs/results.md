# results

all numbers here are pilot numbers. machine: shared 24 GB apple silicon mac, mujoco 4.1.0, cma 4.6.0, python 3.12.

## 1. does altered physics reorder designs?

```sh
.venv/bin/python scripts/physics_transfer.py   # 400 random designs, seed 1
```

`results/transfer.json`:

| | value |
|---|---|
| spearman, natural vs altered physics (gravity 1.62, friction 0.3) | 0.005 |
| mean percentile in altered of the natural top 10% | 0.49 |
| natural score quantiles (min, median, 90%, max), m | -0.791, 0.000, 0.257, 0.644 |
| altered score quantiles, m | -0.286, -0.002, 0.082, 0.303 |

so the counterfactual physics is a different problem: knowing what walks on earth does not predict what moves here. this alone does not show that "intuitive" designs are bad in the counterfactual task, only that they are no better than random.

## 2. non-llm arms, 500 calls x 5 seeds

```sh
.venv/bin/python scripts/run_baselines.py   # ~215 s cpu total, ~25 ms per call
.venv/bin/python scripts/plot.py
```

`results/baselines.json`, `docs/figs/best_vs_calls.png`. best-so-far distance in metres, mean (sd) over 5 seeds:

| version | arm | best at 500 | best at 100 | mean best-so-far over first 100 calls |
|---|---|---|---|---|
| natural | random | 0.891 (0.249) | 0.697 | 0.507 |
| natural | cma-es | 1.000 (0.046) | 0.727 | 0.589 |
| counterfactual | random | 0.299 (0.076) | 0.213 | 0.164 |
| counterfactual | cma-es | 0.630 (0.131) | 0.261 | 0.202 |

per seed best at 500: natural random 0.697, 0.644, 1.248, 1.135, 0.732; natural cma 1.040, 0.982, 0.917, 1.036, 1.025; counterfactual random 0.424, 0.233, 0.259, 0.346, 0.230; counterfactual cma 0.634, 0.685, 0.625, 0.805, 0.401. no sim blowups in any run.

sanity check (does the creature walk, do random and cma-es separate):
- the creature walks: cma-es's last 100 proposals have median scores of 0.29 to 0.89 m per seed in natural, while random's median proposal scores 0.00 m (most random designs fall or shuffle in place).
- counterfactual: cma-es beats random clearly (0.63 vs 0.30, every cma seed above every random seed but one).
- natural: separation is weak on best-of-500. cma-es wins on mean and is far less variable, but one random seed (1.248) beats every cma seed. the landscape has rare high peaks that random sampling sometimes hits.

### cma-es step size check (not used for the table above)

sigma0 was fixed at 0.3 before this run and is kept, to avoid tuning on the results. a side check with a scratch script `cmatune.py` (same setup, no maxfevals cap inside cma). the script and its output are not in this repo; only the sigma0 0.2 natural entry 3.342 was rerun (see below), the rest are unverified:

| sigma0 | natural best at 500, 5 seeds | counterfactual |
|---|---|---|
| 0.5 | 0.872 1.049 1.040 2.932 0.974 (mean 1.373) | 0.401 0.343 0.290 0.320 0.664 (mean 0.404) |
| 0.2 | 0.954 1.273 3.342 0.940 1.018 (mean 1.505) | 0.644 0.252 0.407 0.427 0.451 (mean 0.436) |

the 3 to 4 m outliers: rerunning sigma0 0.2 with cma seed 3 found a design at 4.33 m (score in `results/timestep.json`, from `scripts/timestep_check.py`). a rerun of that search on 2026-12-05 shows the 4.33 m design is call 505, in the generation that crosses the 500-call cap; the best within 500 calls is 3.342, which matches the table entry for that seed. the design details that follow come from an interactive check whose output was not saved, so they are unverified: short legs 0.093 + 0.053 m, leg radius 0.01, 0.63 m torso, 4.44 Hz, small amplitudes. it stays upright (torso height 0.16 to 0.24 m) in all 4 kicked rollouts with peak forward speed ~3.4 to 3.9 m/s. that is fast for this body and may be a contact or friction artifact ("skating" on thin capsules). checked in the timestep section below: it is mostly an integration artifact.

### timestep check: are high scores integration artifacts?

```sh
.venv/bin/python scripts/timestep_check.py   # ~50 s cpu
```

`results/timestep.json`. all runs above use dt 0.002 s, condim 3.

200 random designs per physics setting, rescored at dt 0.0005:

| physics | spearman dt 0.002 vs 0.0005 | max at 0.002 | max at 0.0005 | top 20 overlap |
|---|---|---|---|---|
| earth | 0.877 | 0.914 | 0.525 | 16 / 20 |
| altered | 0.787 | 0.250 | 0.263 | 12 / 20 |

the 4.33 m cma-es outlier (sigma0 0.2, seed 3, natural):

| dt | condim 3 | condim 6 |
|---|---|---|
| 0.002 | 4.331 | 2.168 |
| 0.001 | 3.032 | 2.363 |
| 0.0005 | 0.861 | 0.728 |

so typical designs rank about the same at the finer step, but an optimizer can find designs that exploit integration error at dt 0.002: the outlier loses 80% of its distance at dt 0.0005. the best natural random-design score also drops (0.914 to 0.525). the comparisons in this file are still between arms on the same simulator, so they are fair to each other, but "best design" in the natural version partly rewards exploiting the integrator. fix before the main runs: dt 0.0005 or 0.001, or rescore every arm's final best at a fine step and report both.

## 3. llm arms

did not run. the pilot (`scripts/run_llm.py`: Qwen2.5-Coder-1.5B-Instruct on mps, 100 calls x 2 seeds x 3 llm arms x 2 versions, 38 min cap) is a heavy job and needs the shared heavy lock. on 2026-12-05 a wait script polled the lock from 10:02 to 11:34 ist. the lock directory had been held since 05:07 by another job and was never released in that window, so the run was skipped as the compute rules require. no llm numbers exist yet, so the kill criterion (cma-es matches or beats every llm arm in both versions) cannot be applied.

to run it later: check `memory_pressure | tail -1` (over 35% free), take the shared heavy lock, then `.venv/bin/python scripts/run_llm.py --max-minutes 38` and release the lock. output in `results/llm_pilot.json`, then `scripts/plot.py`.

pipeline smoke test (not a result; scratch script, output not saved, unverified): `Qwen/Qwen2.5-0.5B-Instruct` on mlx cpu, 4 base prompts per version, temperature 0.8: 8 of 8 completions parsed, 512 to 638 tokens per completion including the prompt, about 9 s per completion on cpu.

## what did not run

- llm arms (iid, hill, shuffled): heavy lock unavailable for 90 min, see section 3.
- the review's 7-8b model and api model arms: not attempted (7b is heavy; no paid apis).
- shinkaevolve arm: out of scope for the pilot.

## next steps

1. move the main runs to dt 0.0005 or 0.001 (or rescore final bests at a fine step), then rerun the baselines. at dt 0.002 cma-es can exploit integration error in the natural version.
2. run the llm pilot when the heavy lock is free, then apply the kill criterion.
3. if the 1.5b model loses to cma-es everywhere, rerun the llm arms with a 7b 4-bit model before killing, since a small model losing is weak evidence.
