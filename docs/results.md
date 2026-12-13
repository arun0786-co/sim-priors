# results

all numbers here are pilot numbers. sections 1 to 3: shared 24 GB apple silicon mac, mujoco 4.1.0, cma 4.6.0, python 3.12. section 4: ada cluster (2080 ti gpus, cpu nodes).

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

`results/llm_pilot.json`, `docs/figs/pilot_best_vs_calls.png`, `docs/figs/pilot_best_vs_tokens.png` (made by `scripts/plot.py` before it was switched to the ada files). Qwen2.5-Coder-1.5B-Instruct (mlx, local cache), temperature 0.8, top-p 0.95, 5 proposals per round per arm, hill and shuffled show the 8 best of the history, dt 0.0005, 2 seeds per cell. run 2026-12-05 15:29 to 16:10 ist, wall 2440 s.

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

criterion (docs/plan.md): drop if cma-es matches or beats every llm arm in both versions at equal sim calls. at 79 calls cma-es (0.556 natural, 0.206 counterfactual) is beaten by hill in both versions (0.911, 0.422) and by shuffled in natural. not killed by this criterion (superseded by section 4, where the frozen tuned cma-es meets it for the 7b). caveats: 2 llm seeds; the comparison is at 79 calls, not the planned 100; cma-es with sigma0 0.3 is weak this early (random is ahead of it at 79 calls in natural), so "beats cma-es" here is a low bar; and at matched tokens hill has no clear edge over iid.

### why the earlier `results/llm_pilot.json` had only 5 calls per run

an earlier launch at 13:21 (scratchpad `llm.log`) printed the model load and round 1 (60 calls, 50 s) and nothing after: no summaries, no traceback, no exit line. `run_llm.py` writes the json after every round, so the file was the round 1 snapshot of a process that was stopped from outside before round 2. that file was replaced by the run above. the 10:02 to 11:17 log in scratchpad `simpriors_llm.log` is the earlier lock wait (`simpriors_heavy.sh`), which never got the lock and never started the pilot.

pipeline smoke test (not a result; scratch script, output not saved, unverified): `Qwen/Qwen2.5-0.5B-Instruct` on mlx cpu, 4 base prompts per version, temperature 0.8: 8 of 8 completions parsed, 512 to 638 tokens per completion including the prompt, about 9 s per completion on cpu.

## 4. ada runs: llm arms on cuda, 5 seeds, 100 calls (2026-12-06)

everything in this section ran on the ada cluster (account research, partition u22): llm arms on one RTX 2080 Ti per job, mujoco on the same job's cpus, shared env `/home2/arun0786/envs/research` (torch 2.14.1+cu126, transformers 5.22.1, bitsandbytes 0.50.2, mujoco 4.1.0, cma 4.6.0). still pilot scale: 5 seeds per llm cell.

mlx does not run on cuda, so the llm arms use the transformers backend (`--backend hf`, fp16, same prompts, parser, temperature 0.8, top-p 0.95, 5 proposals per round, 320 new tokens). sampling differs from mlx, so these runs do not reproduce the mlx pilot draw for draw. all llm arms were rerun here and only the ada numbers are compared with each other.

### runs

| what | job | node | wall | output |
|---|---|---|---|---|
| bitsandbytes into shared env, 1.5b download | 118042 | gnode007 (cpu) | ~5 min | 7b download in this job failed, see below |
| fp16 smoke, 1.5b (logits finite, 147/148 parsed) | 118074 | gnode045 | ~2 min | log only |
| cma-es tuning grid on natural, then 500-call baselines | 118049 | gnode008 (cpu) | 2 h, hit time limit | `results/cma_tune.json` (tuning done in 1594 s); baselines cut |
| random, cma (sigma0 0.3), tuned cma, 20 seeds x 100 calls | 118538 | gnode006 (cpu, 4 workers) | 19 min 52 s | `results/baselines_20seeds.json` |
| Qwen2.5-Coder-1.5B-Instruct, fp16, all 30 runs | 118103 | gnode043 | 2248 s | `results/llm_ada_1p5b.json` |
| 7b 4-bit, natural shuffled | 118520 | gnode043 | 55 min (2766 s run) | `results/llm_ada_7b_natural_shuffled.json` |
| 7b 4-bit, counterfactual iid + hill | 118523 | gnode046 | 1 h 17 min (4135 s run) | `results/llm_ada_7b_counterfactual_iid_hill.json` |
| 7b 4-bit, counterfactual shuffled | 118525 | gnode046 | 48 min (2460 s run) | `results/llm_ada_7b_counterfactual_shuffled.json` |
| 7b 4-bit, natural iid + hill | 118571 | gnode043 | 1 h 27 min (4362 s run) | `results/llm_ada_7b_natural_iid_hill.json` |

every run reached 100 calls with no early stop. parse failures: at most 2 per run (natural iid), 0 in every hill and shuffled run. `scripts/run_llm.py --resume` saves state after each round, but no run needed it.

7b model: `unsloth/Qwen2.5-Coder-7B-Instruct-bnb-4bit` (prequantized bitsandbytes nf4, 5.5 GB download, 5.55 GB on the gpu after load, fp16 compute). home on ada had too little free space for it, so `jobs/llm_scratch.sh` downloads it to node-local `/scratch` per job (329 to 692 s) and deletes it at exit. fp16 smoke in each 7b job: logits finite on 4 prompts up to 1929 tokens, 16/16 parsed, peak 8.9 GB.

### cma-es reference tuned on natural only, then frozen

`scripts/tune_cma.py`: grid sigma0 in {0.05, 0.1, 0.15, 0.2, 0.3, 0.5} x popsize {default 11, 6} (pycma default 4 + floor(3 ln 14) = 11; first written as 12, corrected 2026-12-13), 100 calls, tuning seeds 100 to 109 (evaluation seeds are 0 to 19), natural version only. mean best at 100:

| sigma0 | 0.05 | 0.1 | 0.15 | 0.2 | 0.3 | 0.5 |
|---|---|---|---|---|---|---|
| popsize default | 0.466 | 0.464 | 0.640 | 0.673 | 0.769 | 0.684 |
| popsize 6 | 0.501 | 0.621 | 0.782 | 0.779 | 0.787 | 0.805 |

picked sigma0 0.5, popsize 6, then frozen and used unchanged for both versions. the pick is at the edge of the sigma0 grid and the top four popsize-6 cells are within 0.03 of each other, so the grid is flat there.

### baselines at 100 calls, 20 seeds (`results/baselines_20seeds.json`)

| version | random | cma-es (sigma0 0.3) | tuned cma-es (0.5, pop 6) |
|---|---|---|---|
| natural | 0.627 (0.116) | 0.696 (0.164) | 0.749 (0.162) |
| counterfactual | 0.243 (0.070) | 0.244 (0.092) | 0.281 (0.097) |

mean (sd) best at 100 calls. with 20 seeds, default cma-es is level with random at 100 calls, and the tuned setting is ahead in both versions, including the counterfactual one it was not tuned on. (the 5-seed table in section 2 had random ahead of cma-es at 100 calls in natural. that was seed noise.)

### llm arms, best at 100 calls, mean (sd), 5 seeds

```sh
PYTHONPATH=src .venv/bin/python scripts/analyze.py --llm '1.5b=results/llm_ada_1p5b.json' \
  --llm '7b=results/llm_ada_7b_*.json' --out results/ada_summary.json
```

| model | version | iid | hill | shuffled | per seed hill | per seed shuffled |
|---|---|---|---|---|---|---|
| 1.5b | natural | 0.573 (0.090) | 0.906 (0.176) | 0.764 (0.181) | 1.000 0.758 0.799 0.801 1.171 | 0.818 0.515 0.849 0.982 0.658 |
| 1.5b | counterfactual | 0.270 (0.105) | 0.150 (0.058) | 0.209 (0.209) | 0.126 0.088 0.130 0.240 0.168 | 0.045 0.254 0.546 0.167 0.035 |
| 7b 4-bit | natural | 0.303 (0.101) | 0.599 (0.265) | 0.361 (0.244) | 0.591 0.783 0.735 0.742 0.143 | 0.126 0.693 0.542 0.239 0.203 |
| 7b 4-bit | counterfactual | 0.178 (0.075) | 0.258 (0.095) | 0.255 (0.047) | 0.252 0.422 0.189 0.229 0.199 | 0.316 0.204 0.284 0.258 0.214 |

tokens per run at 100 calls (prompt + completion): iid 64k natural, 52k counterfactual; hill and shuffled 182k to 186k natural, 170k counterfactual, for both models.

figures (`.venv/bin/python scripts/plot.py`): `docs/figs/best_vs_calls.png`, `docs/figs/best_vs_tokens.png`, `docs/figs/seeds_best_and_late.png`.

### hill minus shuffled

difference of means, welch se, bootstrap 95% ci (10k resamples), 5 vs 5 seeds:

| model | version | at 100 calls | welch p | at matched tokens (hill and shuffled, T = smallest final count) |
|---|---|---|---|---|
| 1.5b | natural | +0.141 (0.113) [-0.046, +0.344] | 0.25 | T 182k: +0.141 (98 vs 99 calls) |
| 1.5b | counterfactual | -0.059 (0.097) [-0.242, +0.091] | 0.57 | T 170k: -0.059 |
| 7b 4-bit | natural | +0.238 (0.161) [-0.063, +0.498] | 0.18 | T 184k: +0.238 |
| 7b 4-bit | counterfactual | +0.003 (0.047) [-0.069, +0.096] | 0.95 | T 170k: +0.003 |

hill and shuffled spend the same tokens per call, so matched tokens between them gives the same answer as matched calls. the token question is against iid. at the iid token budget (64k natural, 52k counterfactual), best so far, with mean calls used in brackets:

| model | version | iid (100 calls) | hill | shuffled |
|---|---|---|---|---|
| 1.5b | natural | 0.573 | 0.780 (38) | 0.733 (38) |
| 1.5b | counterfactual | 0.270 | 0.057 (34) | 0.048 (34) |
| 7b 4-bit | natural | 0.303 | 0.480 (37) | 0.253 (37) |
| 7b 4-bit | counterfactual | 0.178 | 0.242 (34) | 0.255 (34) |

a second view: mean true score of the last 20 proposals (where the arm is sampling at the end, not the best it found):

| model | version | iid | hill | shuffled | hill minus shuffled [ci] |
|---|---|---|---|---|---|
| 1.5b | natural | -0.015 | 0.637 | -0.205 | +0.842 [+0.559, +1.132] |
| 1.5b | counterfactual | -0.008 | 0.058 | -0.002 | +0.060 [+0.019, +0.101] |
| 7b 4-bit | natural | -0.061 | 0.415 | 0.036 | +0.379 [+0.156, +0.576] |
| 7b 4-bit | counterfactual | -0.034 | 0.058 | 0.020 | +0.038 [+0.012, +0.064] |

what this shows:
- on best-so-far at 100 calls, the measure the plan uses, hill minus shuffled is not distinguishable from zero for either model in either version. it is positive in natural (+0.14, +0.24) and about zero in counterfactual (-0.06, +0.00).
- this reverses the mlx pilot's main finding (counterfactual +0.19 with 2 seeds). on the same seed indices the counterfactual hill runs reached 0.43 and 0.42 on mlx but 0.13 and 0.09 on ada at 79 calls. 1.5b counterfactual hill is now below iid (0.15 vs 0.27) and below random (0.24, welch p 0.02). the pilot effect did not survive a different sampler and more seeds.
- real feedback does change what the model proposes: in all four cells hill's late proposals score higher than shuffled's (ci above zero). in counterfactual the gain is small (+0.04 to +0.06 m per proposal) and does not raise the best found within 100 calls. one possible reason, not measured: hill stays near its incumbent while shuffled and iid keep sampling widely and hit good designs by chance about as often.
- 7b is not better than 1.5b here: iid natural 0.30 vs 0.57, hill natural 0.60 vs 0.91. the 7b's priors about walking robots give worse first guesses than the 1.5b's and worse than uniform random (0.63).

### kill criterion

plan: drop if cma-es matches or beats every llm arm in both versions at equal sim calls; the real test needs a 7-8b model.

| reference at 100 calls | 1.5b | 7b 4-bit |
|---|---|---|
| cma-es sigma0 0.3 (0.696 nat, 0.244 cf) | not met: hill 0.906 nat, iid 0.270 cf are above | not met: counterfactual hill 0.258 and shuffled 0.255 are above 0.244 by 0.01 |
| tuned cma-es (0.749 nat, 0.281 cf) | not met: natural hill 0.906 above (welch p 0.12); in counterfactual tuned cma-es beats every arm | met: beats every arm in both versions |

with the stronger frozen reference, the criterion is met for the 7b model, which the plan names as the real test. the 1.5b escapes it through natural hill alone, by 0.16 m at p 0.12, in the version where priors are intact. in the counterfactual version, where the study needs the loop to help, no llm arm beats tuned cma-es at 100 calls with either model, and none is clearly above random sampling (1.5b iid 0.270 and 7b hill 0.258 vs random 0.243, 7b hill welch p 0.75).

## what did not run

- mlx pilot (section 3): llm calls 81 to 100 (time cap). superseded by the ada runs in section 4.
- llm arms with more than 5 seeds; a gpu-side check that the transformers and mlx samplers agree (they are not expected to match draw for draw, but the size of the counterfactual hill gap between them is unexplained).
- random and cma-es at 500 calls with 20 seeds (job 118049 hit its 2 h limit; the 20-seed run used 100 calls). the 5-seed 500-call table in section 2 stands.
- 7b in a non-bitsandbytes format (awq, gptq) and vllm: not tried; bitsandbytes nf4 through transformers ran on the 2080 ti without NaNs.
- api model arms (no paid apis) and a shinkaevolve arm (out of scope).

## next steps

1. decided 2026-12-07: stop (`docs/note.md`). with the frozen tuned cma-es the kill criterion is met for the 7b, and in the counterfactual version no llm arm is clearly above random sampling at 100 calls.
2. if continuing, the one positive signal is that real scores move late proposals up (last-20 mean) without moving best-so-far. a test of that needs a longer budget or a task where small steps from the incumbent pay off, not more seeds at 100 calls.
3. search again for a 2026 paper with counterfactual sim plus shuffled feedback in a physics engine (second half of the kill criterion).
