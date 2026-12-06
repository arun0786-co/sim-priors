# sim-priors

does an llm in a propose, simulate, read-score loop actually use the simulator feedback, or is it sampling from its priors? this repo separates the two with a counterfactual version of one simulator, where the names, units and physics no longer match what the model knows, crossed with real, shuffled and absent feedback at matched simulator calls and logged tokens.

## why it matters

sim-in-the-loop agents are sold on the loop. if most of the gain comes from priors, the loop is worth little and a best-of-n sampler does the same job for less. if feedback use only shows up once priors are removed, that says when running such a loop pays off.

## closest prior work

- Gideoni, Risi, Gal 2026, [Simple Baselines are Competitive with Code Evolution](https://arxiv.org/abs/2602.16805). simple baselines match or beat code-evolution pipelines on math bounds, agent scaffold design, combinatorial heuristics and ml competitions, and search space and evaluation setup matter more than the search algorithm. no physics simulator, no shuffled-feedback control, no priors manipulation.
- Oved, Pony, Naparstek, Barzelay 2026, [LLM Evolutionary Search Strategies Should be Compared by Tokens](https://arxiv.org/abs/2610.23977). replays 600 logged runs: at equal tokens, evolution beats independent sampling by 5% or less on 12 of 15 task-method pairs. this is why every arm here logs tokens as well as sim calls. no physics simulator, no shuffled or counterfactual controls.
- Qin et al. 2026, [What Are LLM Agents Actually Learning on Low-Budget Molecular Optimization Benchmarks?](https://arxiv.org/abs/2611.08522). hiding task names and reference compounds on PMO drops agent performance a lot; a closer cousin of the counterfactual idea, but on molecules, where the oracle is a proxy.
- Smith 2026, [The Little Scientist](https://arxiv.org/abs/2608.16951). most loop arms fail to beat one-shot sampling on dna motif discovery.
- Beck, Ogren, Kobren 2026, [Hill Sampling for Test-Time Scaling](https://arxiv.org/abs/2609.25510). conditioning on the best solution so far beats repeated sampling on circle packing and the Erdos minimum-overlap problem, so feedback does help in some domains. the hill arm here follows this.
- Redko et al. 2026, [Prior Knowledge or Search? A Study of LLM Agents in Hardware-Aware Code Optimization](https://arxiv.org/abs/2605.19782). llm code optimization depends more on pretrained priors than on feedback. kernels, not physics.
- Chen et al. 2025, [PhysGym](https://arxiv.org/abs/2507.15550). physics environments with controlled priors, but for law discovery, not design optimization with feedback controls.
- physics design loops that already exist: ELM / Sodarace ([2206.08896](https://arxiv.org/abs/2206.08896)), RoboMorph ([2407.08626](https://arxiv.org/abs/2407.08626)), RoboMoRe ([2506.00276](https://arxiv.org/abs/2506.00276)). none of them separates priors from feedback use.

how this design differs from Gideoni and Oved: both ask whether the loop beats sampling, on code and math, and Oved fixes the budget unit. neither removes the model's priors nor feeds it permuted scores. here the same mujoco task is shown in a natural and a counterfactual version, and each llm arm is run with real, shuffled and no feedback, so "uses feedback" is measured directly as real minus shuffled, at matched calls and at matched tokens.

## remaining gap

a controlled priors-versus-feedback decomposition in a physical simulator where priors can be switched off. an ideas review kept outside this repo (`~/RESEARCH/ideas-review.md`, section 5) rates novelty as medium and the area as crowded (ranked 6 of 8 ideas).

## setup

```sh
uv venv --python 3.12 .venv
uv pip install -e ".[mlx,plot]" pytest
```

the llm pilot uses `Qwen/Qwen2.5-Coder-1.5B-Instruct` from the local hugging face cache (`HF_HUB_OFFLINE=1` is set in the script).

## run

```sh
.venv/bin/python -m pytest -q                 # tests
.venv/bin/python scripts/physics_transfer.py  # does altered physics reorder designs? (~20 s cpu)
.venv/bin/python scripts/timestep_check.py    # are top scores integration artifacts? (~50 s cpu)
.venv/bin/python scripts/run_baselines.py     # random and cma-es, 500 calls x 5 seeds x 2 versions (~5 min cpu)
.venv/bin/python scripts/run_llm.py           # llm arms, mlx on the mac (pilot only; --resume continues a stopped run)
.venv/bin/python scripts/analyze.py           # hill minus shuffled, matched calls and tokens, kill check
.venv/bin/python scripts/plot.py              # figures in docs/figs and the summary table
```

on ada (jobs/*.sh, submitted with `ada-connect submit --push jobs/<script>.sh <args>`): `jobs/llm.sh` runs `run_llm.py --backend hf --resume` on one gpu, `jobs/llm_scratch.sh <model> <args>` does the same with the model downloaded to node scratch (the 7b), `jobs/cpu_baselines.sh` tunes cma-es on natural once and runs random, cma-es and tuned cma-es.

## layout

| path | what |
|---|---|
| `src/simpriors/creature.py` | mujoco quadruped, sine gait, deterministic fitness |
| `src/simpriors/task.py` | natural and counterfactual views, call counting |
| `src/simpriors/search.py` | random and cma-es arms |
| `src/simpriors/llm.py` | prompts, parser, iid / hill / shuffled arms, batched driver |
| `src/simpriors/sampler.py` | mlx-lm sampler with token counts, fake sampler for tests |
| `docs/plan.md` | hypotheses, first experiment, kill criterion, scope |
| `docs/results.md` | what ran, numbers, what did not run |
| `results/` | small result json files |

## status

pilot stage, verdict negative so far. the sim runs at dt 0.0005. the llm arms were rerun on the ada cluster (transformers on a 2080 ti; mlx is mac-only, so these do not reproduce the mlx pilot draw for draw) with 5 seeds to 100 calls for Qwen2.5-Coder-1.5B and a 7b 4-bit model, against random and a cma-es setting tuned on the natural version only and then frozen (20 seeds). at 100 calls, hill minus shuffled is not distinguishable from zero in any cell: +0.14 and +0.24 m in natural, -0.06 and +0.00 m in counterfactual (1.5b, 7b). the mlx pilot's counterfactual gap (+0.19, 2 seeds) did not reproduce. with the frozen cma-es reference the kill criterion is met for the 7b, and in the counterfactual version no llm arm beats tuned cma-es and none is clearly above random sampling (best gap +0.03 m, 1.5b iid). real scores do raise the mean score of late proposals, but not the best found. details in `docs/results.md` section 4.
