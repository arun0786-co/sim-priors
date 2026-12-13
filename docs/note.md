# sim-priors: closing note

verdict: negative. the kill criterion in `docs/plan.md` is met for the 7b model against a frozen, tuned cma-es. with priors removed, no llm arm beats tuned cma-es, none is clearly above random sampling, and real feedback does not raise the best design found within 100 calls. the project is stopped at pilot scale. all numbers below come from `docs/results.md`; that file has the full tables, job ids and commands.

## question

when an llm proposes designs for a simulator and reads back the scores, how much of its result comes from priors and how much from using the feedback? the test: a counterfactual version of the same simulator, where names, units and physics no longer match what the model knows, crossed with real, shuffled and absent feedback, at matched simulator calls and with tokens logged.

## setup

- task: mujoco quadruped, 14 design and gait parameters, open-loop sine gait, dt 0.0005. score = mean forward distance (m) over 4 small initial kicks, with a fall forfeiting progress. deterministic.
- natural version: real parameter names, units and ranges, earth gravity, friction 1.0.
- counterfactual version: parameters renamed p1..p14 in shuffled order, each affinely remapped (about half flipped), gravity 1.62, friction 0.3. on 400 random designs the spearman correlation of scores between the two physics settings is 0.005 (measured at dt 0.002; a rerun at dt 0.0005 gives 0.049, see .bridge/council/20261212-234307-journal-r1/synthesis.md).
- llm arms: iid (same prompt every time, no feedback), hill (top 8 designs so far with their real scores), shuffled (reported scores are a running random permutation of the true scores seen so far, so the prompt shows the top-8 reported scores attached to 8 random designs from the arm's own history; corrected 2026-12-13, first written "the same 8 designs with scores permuted"). 5 proposals per round, temperature 0.8, top-p 0.95, 320 new tokens.
- models: Qwen2.5-Coder-1.5B-Instruct (fp16) and Qwen2.5-Coder-7B-Instruct as prequantized bitsandbytes nf4 (`unsloth/Qwen2.5-Coder-7B-Instruct-bnb-4bit`), transformers on one RTX 2080 Ti per job on the ada cluster. 5 seeds per cell, 100 simulator calls per run. every run reached 100 calls; at most 2 parse failures in any run.
- references at 100 calls, 20 seeds: uniform random, cma-es (sigma0 0.3), and a cma-es setting tuned on the natural version only (separate seeds 100 to 109) and then frozen: sigma0 0.5, popsize 6. the same frozen setting is used for the counterfactual version.
- main measure: best-so-far at 100 calls. feedback use = hill minus shuffled.

## results

![best-so-far vs sim calls](figs/best_vs_calls.png)

best at 100 calls, mean (sd); llm 5 seeds, references 20 seeds:

| | random | cma-es | tuned cma-es | 1.5b iid | 1.5b hill | 1.5b shuffled | 7b iid | 7b hill | 7b shuffled |
|---|---|---|---|---|---|---|---|---|---|
| natural | 0.627 (0.116) | 0.696 (0.164) | 0.749 (0.162) | 0.573 (0.090) | 0.906 (0.176) | 0.764 (0.181) | 0.303 (0.101) | 0.599 (0.265) | 0.361 (0.244) |
| counterfactual | 0.243 (0.070) | 0.244 (0.092) | 0.281 (0.097) | 0.270 (0.105) | 0.150 (0.058) | 0.209 (0.209) | 0.178 (0.075) | 0.258 (0.095) | 0.255 (0.047) |

hill minus shuffled at 100 calls, difference of means with bootstrap 95% ci (5 vs 5 seeds):

| model | natural | counterfactual |
|---|---|---|
| 1.5b | +0.141 [-0.046, +0.344], welch p 0.25 | -0.059 [-0.242, +0.091], p 0.57 |
| 7b 4-bit | +0.238 [-0.063, +0.498], p 0.18 | +0.003 [-0.069, +0.096], p 0.95 |

no cell separates from zero. the gap leans positive where priors are intact and is about zero where they are removed, which is the opposite of the pattern the study was looking for (priors masking feedback use). hill and shuffled spend the same tokens per call (182k to 186k natural, 170k counterfactual at 100 calls), so matching them on tokens gives the same answer. iid costs about a third as much per call (64k and 52k); at the iid token budget hill and shuffled have made 34 to 38 calls and do not change the picture (`docs/results.md`, section 4).

other points:

- the 7b is worse than the 1.5b here (iid natural 0.30 vs 0.57, hill natural 0.60 vs 0.91), and its natural iid is below random sampling (0.63). larger priors did not give better first guesses on this task.
- 1.5b counterfactual hill (0.150) is below random (0.243, welch p 0.02).

### the pilot gap did not reproduce

the earlier mlx pilot on the mac (1.5b, 2 seeds, stopped at 79 to 80 calls by a time cap) showed counterfactual hill 0.422 vs shuffled 0.232, a +0.19 m gap with both hill seeds above every other seed. this was the pilot's main finding. on ada, with the same prompts and the same seed indices, the counterfactual hill runs reached 0.13 and 0.09 at 79 calls instead of 0.43 and 0.42, and over 5 seeds the gap is -0.06. the cause was not found: the samplers differ (mlx on the mac vs transformers fp16 on cuda, which do not match draw for draw) and the pilot had 2 seeds, and these were not separated. the pilot figures are kept as `figs/pilot_best_vs_calls.png` and `figs/pilot_best_vs_tokens.png`.

### the one positive signal

![per-seed best at 100 calls and mean score of the last 20 proposals](figs/seeds_best_and_late.png)

real feedback does change what the model proposes. the mean true score of the last 20 proposals (calls 81 to 100) is higher for hill than for shuffled in all four cells, with the bootstrap ci above zero:

| model | version | iid | hill | shuffled | hill minus shuffled [95% ci] |
|---|---|---|---|---|---|
| 1.5b | natural | -0.015 | 0.637 | -0.205 | +0.842 [+0.559, +1.132] |
| 1.5b | counterfactual | -0.008 | 0.058 | -0.002 | +0.060 [+0.019, +0.101] |
| 7b 4-bit | natural | -0.061 | 0.415 | 0.036 | +0.379 [+0.156, +0.576] |
| 7b 4-bit | counterfactual | -0.034 | 0.058 | 0.020 | +0.038 [+0.012, +0.064] |

so the model reads the scores and moves its proposals toward better designs. but in the counterfactual version the shift is small (+0.04 to +0.06 m per proposal) and it does not raise best-so-far within 100 calls. one possible reason, not measured: hill concentrates near its incumbent while shuffled and iid keep sampling widely and hit good designs by chance about as often.

![best-so-far vs tokens](figs/best_vs_tokens.png)

## kill verdict

the plan's criterion: drop if cma-es matches or beats every llm arm in both versions at equal simulator calls; a 1.5b model is weak evidence and the real test needs a 7-8b model.

| reference at 100 calls | 1.5b | 7b 4-bit |
|---|---|---|
| cma-es sigma0 0.3 (0.696 natural, 0.244 counterfactual) | not met | not met, by 0.01 m in counterfactual (hill 0.258, shuffled 0.255) |
| tuned cma-es, frozen (0.749, 0.281) | not met: natural hill 0.906 is above (welch p 0.12); in counterfactual tuned cma-es beats every arm | met: beats every arm in both versions |

with the frozen tuned reference, the criterion is met for the 7b, the model the plan names as the real test. the 1.5b escapes only through natural hill, by 0.16 m at p 0.12, in the version where priors are intact and where the loop is not needed for the study's claim. the second half of the criterion (a 2026 paper already running counterfactual-simulator plus shuffled-feedback controls in a physics engine) was last checked before the ada runs and not searched again for this note.

decision: stop. the decomposition the study wanted (feedback use that shows up once priors are removed) is not there at this scale, and the cheaper references match or beat the llm loop.

## limits

- sampler: the pilot used mlx on the mac and the ada runs used transformers fp16 on cuda. they do not match draw for draw, and the size of the pilot gap vs the ada result is unexplained. no run checked whether the two samplers give the same distribution of proposals.
- seeds: 5 per llm cell. the hill minus shuffled cis above are 0.17 to 0.56 m wide, so a gap of 0.1 m on best-so-far would not be detected.
- budget: 100 simulator calls per run. the late-proposal signal may turn into a best-so-far gain at a longer budget; that was not tested. the 500-call references exist only at 5 seeds (`docs/results.md`, section 2).
- the 7b is 4-bit nf4, not full precision; quantization effects were not measured.
- one task, one parametric space, open-loop gaits. the counterfactual remap is one fixed mapping (seed 12345).
- the tuned cma-es pick sits at the edge of its sigma0 grid (0.5), and the grid is flat near the top, so a stronger reference may exist.

## what would revive it

- a check that the pilot gap was seed noise: rerun the 1.5b counterfactual hill and shuffled arms on mlx with 5 or more seeds. if the +0.19 m gap holds on mlx and not on transformers, the sampler matters and that is a finding in itself.
- a test of the late-proposal signal: a longer budget (500 calls or more) or a task where small steps from the incumbent pay off, to see whether higher late proposals turn into a higher best-so-far under real scores. more seeds at 100 calls would not answer this.
- a stronger model whose counterfactual hill clearly beats tuned cma-es at matched calls, with hill minus shuffled above zero on best-so-far.

## addendum 2026-12-12: the hill arm stops exploring (exploratory, no new runs)

the note's open explanation was that hill concentrates near its incumbent. `scripts/explore_check.py` reads the stored proposals (results/*.state.json) and measures, in the shown parameter space scaled to [0, 1] per parameter, the distance of each proposal at calls 81 to 100 to the best design so far, the spread of those proposals, and how often a call after call 20 set a new best. full table: results/explore_check.md.

- with real feedback the proposals collapse onto the incumbent: mean distance 0.24 to 0.41 for hill against 0.51 to 1.75 for iid and 0.57 to 1.55 for shuffled (two random points in the 14-d unit cube are about 1.5 apart). spread among the last 20 proposals is lowest for hill in all four cells (corrected 2026-12-13; first written "three of the four").
- in the counterfactual version the 7b hill arm set a new best only 0.6 times after call 20 (iid 1.6). in the natural version hill sets the most new bests (5.2 and 5.4), where its incumbent region is already good.

so the model uses the scores, as the last-20 mean scores showed, but uses them to refine one design. where the starting region is poor (counterfactual), local refinement does not find better designs and random or cma-es sampling does as well. this is a description of 5 seeds per cell, not a test. a planned follow-up would pair the llm's refinement with an explicit exploration rule and compare at matched calls with the frozen tuned cma-es.
