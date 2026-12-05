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
.venv/bin/python scripts/run_baselines.py   # 500 calls x 5 seeds x 2 versions
.venv/bin/python scripts/plot.py
```

### at dt 0.0005 (current sim, used for all comparisons with the llm arms)

`results/baselines.json` (timestep 0.0005). best-so-far distance in metres, mean (sd) over 5 seeds:

| version | arm | best at 500 | best at 100 | best at 79 | mean best-so-far over first 100 calls |
|---|---|---|---|---|---|
| natural | random | 0.778 (0.063) | 0.696 (0.134) | 0.690 (0.127) | 0.578 |
| natural | cma-es | 0.978 (0.131) | 0.630 (0.183) | 0.556 (0.171) | 0.477 |
| counterfactual | random | 0.310 (0.071) | 0.221 (0.069) | 0.216 (0.074) | 0.169 |
| counterfactual | cma-es | 0.444 (0.128) | 0.238 (0.059) | 0.206 (0.021) | 0.177 |

per seed best at 500: natural random 0.693, 0.803, 0.831, 0.850, 0.716; natural cma 1.034, 0.755, 1.157, 0.987, 0.956; counterfactual random 0.428, 0.214, 0.280, 0.334, 0.296; counterfactual cma 0.410, 0.692, 0.329, 0.416, 0.374. no sim blowups. at this step cma-es still beats random at 500 calls in both versions, but at 100 calls or fewer it does not (sigma0 0.3, popsize default): random is ahead in natural and level in counterfactual.

### at dt 0.002 (old sim, kept for reference)

`results/baselines_dt002.json`. best-so-far distance in metres, mean (sd) over 5 seeds:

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

`results/timestep.json`. the transfer check, the dt 0.002 baseline table and the sigma0 side check above use dt 0.002 s, condim 3.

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

so typical designs rank about the same at the finer step, but an optimizer can find designs that exploit integration error at dt 0.002: the outlier loses 80% of its distance at dt 0.0005. the best natural random-design score also drops (0.914 to 0.525). the comparisons in this file are still between arms on the same simulator, so they are fair to each other, but "best design" in the natural version partly rewards exploiting the integrator. fixed: the sim now uses dt 0.0005 (commit "switch sim dt to 0.0005"), and the baselines and llm arms were rerun at that step.

## 3. llm arms (pilot, 80 of 100 calls)

```sh
# memory_pressure over 35% free, shared heavy lock taken, caffeinate -i, alarm 2700 s
.venv/bin/python scripts/run_llm.py --max-minutes 38
.venv/bin/python scripts/plot.py
```

`results/llm_pilot.json`, `docs/figs/best_vs_calls.png`, `docs/figs/best_vs_tokens.png`. Qwen2.5-Coder-1.5B-Instruct (mlx, local cache), temperature 0.8, top-p 0.95, 5 proposals per round per arm, hill and shuffled show the 8 best of the history, dt 0.0005, 2 seeds per cell. run 2026-12-05 15:29 to 16:10 ist, wall 2440 s.

the run did not reach 100 calls. rounds took 50 s at first and about 165 s from round 4 on (hill prompts grow with the history), so the 38 min cap stopped all 12 runs after round 16: 80 calls each (79 for natural iid seed 0, one unparseable completion). 1 parse failure in 960 completions. calls 81 to 100 did not run. comparisons below are at 79 calls, the most every run reached.

best-so-far distance (m) at 79 calls, mean (sd); random and cma-es from the dt 0.0005 baselines above (5 seeds):

| version | random | cma-es | iid | hill (real scores) | shuffled scores | hill minus shuffled |
|---|---|---|---|---|---|---|
| natural | 0.690 (0.127) | 0.556 (0.171) | 0.502 (0.036) | 0.911 (0.110) | 0.843 (0.068) | +0.068 |
| counterfactual | 0.216 (0.074) | 0.206 (0.021) | 0.223 (0.026) | 0.422 (0.007) | 0.232 (0.034) | +0.190 |

per seed best at 80 calls: natural iid 0.466, 0.539; hill 1.021, 0.801; shuffled 0.774, 0.911. counterfactual iid 0.249, 0.197; hill 0.429, 0.435; shuffled 0.198, 0.266. mean best-so-far over the first 79 calls (area under the curve): natural hill 0.692, shuffled 0.730, iid 0.457; counterfactual hill 0.271, shuffled 0.139, iid 0.134.

tokens (prompt + completion) per run at 80 calls: iid about 51k natural and 42k counterfactual; hill and shuffled about 144k to 149k natural and 134k counterfactual, so a feedback call costs about 3x an iid call. at the iid token budget (51k natural, 42k counterfactual), hill and shuffled have made only 28 to 31 calls:

| version | tokens | iid | hill | shuffled |
|---|---|---|---|---|
| natural | <= 50.9k | 0.466, 0.539 (78, 80 calls) | 0.557, 0.801 (30 calls) | 0.618, 0.911 (31 calls) |
| counterfactual | <= 41.9k | 0.249, 0.197 (80, 79 calls) | 0.219, 0.277 (28 calls) | 0.198, 0.107 (28 calls) |

what this shows, with 2 seeds per cell:
- counterfactual: hill beats shuffled by 0.19 m and both seeds of hill (0.43, 0.43) are above every shuffled, iid, random and cma-es seed at 79 calls. shuffled is level with iid and random. so with priors removed, the gain comes from reading the real scores.
- natural: hill is only 0.07 m above shuffled, inside seed spread, and shuffled has the higher area under the curve. shuffled is far above iid (0.84 vs 0.50). showing the model its earlier designs helps in the natural version even when the scores attached to them are permuted, so in this version most of the loop's gain does not depend on the feedback being correct.
- iid with the natural description is below random sampling at 79 calls (0.50 vs 0.69). the model's priors about walking robots do not beat uniform sampling here.
- at matched tokens the picture is weaker: in counterfactual, hill at 28 calls (0.22, 0.28) is about level with iid at 80 calls (0.25, 0.20).

### kill criterion

criterion (docs/plan.md): drop if cma-es matches or beats every llm arm in both versions at equal sim calls. at 79 calls cma-es (0.556 natural, 0.206 counterfactual) is beaten by hill in both versions (0.911, 0.422) and by shuffled in natural. not killed by this criterion. caveats: 2 llm seeds; the comparison is at 79 calls, not the planned 100; cma-es with sigma0 0.3 is weak this early (random is ahead of it at 79 calls in natural), so "beats cma-es" here is a low bar; and at matched tokens hill has no clear edge over iid.

### why the earlier `results/llm_pilot.json` had only 5 calls per run

an earlier launch at 13:21 (scratchpad `llm.log`) printed the model load and round 1 (60 calls, 50 s) and nothing after: no summaries, no traceback, no exit line. `run_llm.py` writes the json after every round, so the file was the round 1 snapshot of a process that was stopped from outside before round 2. that file was replaced by the run above. the 10:02 to 11:17 log in scratchpad `simpriors_llm.log` is the earlier lock wait (`simpriors_heavy.sh`), which never got the lock and never started the pilot.

pipeline smoke test (not a result; scratch script, output not saved, unverified): `Qwen/Qwen2.5-0.5B-Instruct` on mlx cpu, 4 base prompts per version, temperature 0.8: 8 of 8 completions parsed, 512 to 638 tokens per completion including the prompt, about 9 s per completion on cpu.

## what did not run

- llm calls 81 to 100 (time cap), and more than 2 seeds per llm cell.
- the review's 7-8b model and api model arms: not attempted (7b is heavy; no paid apis).
- shinkaevolve arm: out of scope for the pilot.

## next steps

1. rerun the llm arms to 100 calls with more seeds (5) so the gaps have error bars; at ~165 s per round this needs about 55 min for 2 seeds, so split into resumable chunks or cut the history shown.
2. rerun with a 7b 4-bit model under heavy rules, since 1.5b results are weak evidence either way.
3. tune nothing on these numbers; if cma-es is kept as the reference at 100 calls, fix a smaller popsize or sigma0 before looking at llm results again.
