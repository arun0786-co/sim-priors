# plan

## question

when an llm proposes designs for a simulator and reads back the scores, how much of its performance comes from what it already knows (priors) and how much from using the feedback? the lever here is a counterfactual version of the same simulator where priors are switched off, crossed with real, shuffled and absent feedback.

## task

- simulator: mujoco quadruped, 14 parameters (torso length and width, thigh and shin length, leg radius, hip and knee range, gait frequency, hip and knee amplitude, three phase lags, joint stiffness), open-loop sine gait, 2 s of sim time. score = mean forward x displacement over 4 fixed small initial torso velocity kicks. if the torso tips past ~70 degrees the rollout stops and forward progress is forfeited. deterministic. code: `src/simpriors/creature.py`.
- natural version: real names, units, ranges and short descriptions, earth gravity, friction 1.0.
- counterfactual version: names p1..p14 in a fixed shuffled order, each value affinely mapped to an arbitrary range (about half flipped), moon gravity (1.62) and friction 0.3. on 400 random designs the spearman correlation of scores between the two physics settings is 0.005, so knowing what walks on earth says nothing about what moves here (`results/transfer.json`). code: `src/simpriors/task.py`.

## arms (matched simulator calls, tokens logged)

1. uniform random in the shown box
2. cma-es (pycma, sigma0 0.3 on the unit box, start at the center)
3. llm iid best-of-n: the same base prompt every time, no feedback
4. llm hill sampling: prompt shows the top 8 designs so far with their real scores
5. llm hill sampling with shuffled scores: the same, but the reported scores are a random permutation of the true scores seen so far

unparseable completions cost tokens but no sim call.

## hypotheses

- h1 (sanity): cma-es beats random clearly on both versions. if not, the task is too flat or too noisy for anything else to mean much.
- h2 (priors): in the natural version llm iid beats random; in the counterfactual version it does not.
- h3 (feedback use): real minus shuffled gap in best-so-far at matched calls and at matched tokens. the decisive outcomes from the review are (i) real is no better than shuffled in both versions, or (ii) the gap is near zero in natural but large in counterfactual (priors mask feedback use).

## first experiment

- non-llm arms: 500 calls, 5 seeds, both versions (cpu).
- llm pilot: Qwen2.5-Coder-1.5B-Instruct via mlx-lm (already cached), 100 calls, 2 seeds, 3 llm arms, both versions, temperature 0.8, 5 proposals per arm per round.
- metrics: best-so-far vs calls and vs tokens, best at the end, area under the best-so-far curve, real minus shuffled.

## kill criterion (from the review)

drop it if, after the pilot, cma-es matches or beats every llm arm in both versions at equal simulator calls. then the problem is too easy or too low-dimensional for the question to mean anything, and a harder sim makes it unaffordable. also drop it if a 2026 paper turns up that already runs counterfactual-simulator plus shuffled-feedback controls in a physics engine (search again before building more).

caveat: a 1.5b model losing to cma-es is weak evidence. the real test needs a 7-8b model at least, on the same harness.

## out of scope (on purpose)

- policy learning per design (rl in the loop). open-loop gaits only, so a call stays at ~25 ms of cpu.
- writing body or controller code. the llm only sets numbers in a fixed parametric space.
- api models (no paid apis for now), shinkaevolve, and the software-under-faults domain (option d in the notes).
- molecules or other domains where the simulator is a weak proxy.

## related

- idea 5 in `~/RESEARCH/ideas.txt` and its review (ranked 6 of 8, verdict "pursue later").
- self-evolvellm: `src/simpriors/sampler.py` is adapted from `self-evolvellm/fdeg/generate.py`.
- durable-faults: a possible second domain later (llm chooses fault schedules vs random campaigns at matched campaigns), see the review's merge note 7 + 5(d) + durable-faults.
