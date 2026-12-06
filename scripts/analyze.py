"""hill minus shuffled per version and model, at matched calls and matched
tokens, plus the kill criterion against random and cma-es.

usage: analyze.py --base results/baselines_20seeds.json \
           --llm 1.5b=results/llm_ada_1p5b*.json --llm 7b=results/llm_ada_7b*.json
"""

import argparse
import glob
import json

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="results/baselines_20seeds.json")
ap.add_argument("--llm", action="append", default=[], help="label=glob of run_llm.py outputs")
ap.add_argument("--calls", type=int, default=100)
ap.add_argument("--out", default=None)
a = ap.parse_args()
V = ("natural", "counterfactual")
rng = np.random.default_rng(0)


def best_at(f, n):
    return float(np.max(f[:n])) if len(f) >= 1 else np.nan


def best_within_tokens(r, T):
    k = sum(1 for t in r["tokens_at_call"] if t <= T)
    return (float(np.max(r["f"][:k])) if k else np.nan), k


def diff_stats(x, y):
    x, y = np.asarray(x), np.asarray(y)
    d = x.mean() - y.mean()
    se = np.sqrt(x.var(ddof=1) / len(x) + y.var(ddof=1) / len(y))
    boot = [rng.choice(x, len(x)).mean() - rng.choice(y, len(y)).mean() for _ in range(10000)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"diff": d, "se": se, "t": d / se if se > 0 else np.nan, "ci95": [lo, hi]}


def fmt(x):
    return f"{np.mean(x):.3f} ({np.std(x, ddof=1):.3f})"


base = json.load(open(a.base))
summary = {"calls": a.calls, "base": {}, "models": {}}
print(f"## baselines at {a.calls} calls ({a.base})\n")
print(f"| version | arm | seeds | best at {a.calls}, mean (sd) | best at 500 |")
print("|---|---|---|---|---|")
for v in V:
    for arm in ("random", "cma", "cma_tuned"):
        R = [r for r in base["runs"] if r["version"] == v and r["arm"] == arm]
        if not R:
            continue
        b = [best_at(r["f"], a.calls) for r in R]
        b500 = [best_at(r["f"], 500) for r in R] if base["budget"] >= 500 else [np.nan] * len(R)
        summary["base"][f"{v}/{arm}"] = {"best": b, "best500": b500}
        print(f"| {v} | {arm} | {len(R)} | {fmt(b)} | {fmt(b500)} |")

for spec in a.llm:
    label, pat = spec.split("=", 1)
    runs, meta = [], []
    files = sorted(p for p in glob.glob(pat) if not p.endswith(".state.json"))  # resume state, not results
    for p in files:
        d = json.load(open(p))
        runs += d["runs"]
        meta.append({"file": p, "model": d["model"], "wall_s": d["wall_s"], "rounds": d.get("rounds"),
                     "stopped_early": d["stopped_early"]})
    print(f"\n## {label}: {', '.join(files)}\n")
    for m in meta:
        print(f"- {m}")
    ms = summary["models"][label] = {"files": meta, "versions": {}}
    print("\n| version | arm | seeds | calls (min) | tokens at end, mean | best at calls, mean (sd) | per seed |")
    print("|---|---|---|---|---|---|---|")
    for v in V:
        out = ms["versions"][v] = {}
        n = min(len(r["f"]) for r in runs if r["version"] == v)
        n = min(n, a.calls)
        for arm in ("iid", "hill", "shuffled"):
            R = sorted([r for r in runs if r["version"] == v and r["arm"] == arm], key=lambda r: r["seed"])
            b = [best_at(r["f"], n) for r in R]
            out[arm] = {"best": b, "seeds": [r["seed"] for r in R], "tokens": [r["tokens"] for r in R],
                        "calls": [r["calls"] for r in R], "parse_fail": [r["parse_fail"] for r in R]}
            print(f"| {v} | {arm} | {len(R)} | {min(r['calls'] for r in R)} | {np.mean(out[arm]['tokens']):.0f} "
                  f"| {fmt(b)} | {', '.join(f'{x:.3f}' for x in b)} |")
        out["n_calls"] = n
        out["hill_minus_shuffled_calls"] = diff_stats(out["hill"]["best"], out["shuffled"]["best"])
        # mean true score of the last 20 calls: does the arm move toward better designs at all
        last = {arm: [float(np.mean(r["f"][max(0, n - 20):n])) for r in runs if r["version"] == v and r["arm"] == arm]
                for arm in ("iid", "hill", "shuffled")}
        out["last20_mean"] = {**last, "hill_minus_shuffled": diff_stats(last["hill"], last["shuffled"])}
        R = {arm: [r for r in runs if r["version"] == v and r["arm"] == arm] for arm in ("iid", "hill", "shuffled")}
        # matched tokens 1: the smallest final token count over hill and shuffled runs
        T = min(r["tokens_at_call"][min(len(r["f"]), a.calls) - 1] for r in R["hill"] + R["shuffled"])
        bh = [best_within_tokens(r, T) for r in R["hill"]]
        bs = [best_within_tokens(r, T) for r in R["shuffled"]]
        out["matched_tokens_hs"] = {"T": T, "hill": bh, "shuffled": bs,
                                    **diff_stats([x for x, _ in bh], [x for x, _ in bs])}
        # matched tokens 2: the median iid token count at n calls
        Ti = float(np.median([r["tokens_at_call"][n - 1] for r in R["iid"]]))
        out["matched_tokens_iid"] = {
            "T": Ti, **{arm: [best_within_tokens(r, Ti) for r in R[arm]] for arm in ("iid", "hill", "shuffled")}}

    print(f"\nhill minus shuffled ({label}):\n")
    print("| version | at calls: diff (se) [boot 95% ci] | matched tokens T | at T: hill, shuffled (mean calls) | diff (se) [ci] |")
    print("|---|---|---|---|---|")
    for v in V:
        o = ms["versions"][v]
        c, t = o["hill_minus_shuffled_calls"], o["matched_tokens_hs"]
        hc = np.mean([k for _, k in t["hill"]])
        sc = np.mean([k for _, k in t["shuffled"]])
        print(f"| {v} | {c['diff']:+.3f} ({c['se']:.3f}) [{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}] at {o['n_calls']} "
              f"| {t['T'] / 1000:.0f}k | {np.mean([x for x, _ in t['hill']]):.3f} ({hc:.0f}), "
              f"{np.mean([x for x, _ in t['shuffled']]):.3f} ({sc:.0f}) "
              f"| {t['diff']:+.3f} ({t['se']:.3f}) [{t['ci95'][0]:+.3f}, {t['ci95'][1]:+.3f}] |")
    print(f"\nmean score of the last 20 calls ({label}):\n")
    print("| version | iid | hill | shuffled | hill minus shuffled (se) [ci] |")
    print("|---|---|---|---|---|")
    for v in V:
        o = ms["versions"][v]["last20_mean"]
        d = o["hill_minus_shuffled"]
        print(f"| {v} | {fmt(o['iid'])} | {fmt(o['hill'])} | {fmt(o['shuffled'])} "
              f"| {d['diff']:+.3f} ({d['se']:.3f}) [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}] |")
    print(f"\nat the iid token budget ({label}): best (mean calls used)\n")
    print("| version | T | iid | hill | shuffled |")
    print("|---|---|---|---|---|")
    for v in V:
        o = ms["versions"][v]["matched_tokens_iid"]
        cells = [f"{np.nanmean([x for x, _ in o[arm]]):.3f} ({np.mean([k for _, k in o[arm]]):.0f})"
                 for arm in ("iid", "hill", "shuffled")]
        print(f"| {v} | {o['T'] / 1000:.0f}k | " + " | ".join(cells) + " |")

    print(f"\nkill criterion ({label}): cma-es matches or beats every llm arm in both versions at equal calls\n")
    kill = {}
    for ref in ("cma", "cma_tuned"):
        per_v = {}
        for v in V:
            o = ms["versions"][v]
            n = o["n_calls"]
            Rb = [r for r in base["runs"] if r["version"] == v and r["arm"] == ref]
            if not Rb:
                continue
            c = float(np.mean([best_at(r["f"], n) for r in Rb]))
            llm_best = {arm: float(np.mean(o[arm]["best"])) for arm in ("iid", "hill", "shuffled")}
            per_v[v] = {"ref": c, "llm": llm_best, "ref_beats_all": all(c >= x for x in llm_best.values())}
            print(f"- {ref} {v} at {n} calls: {c:.3f} vs " + ", ".join(f"{k} {x:.3f}" for k, x in llm_best.items())
                  + f" -> ref beats all: {per_v[v]['ref_beats_all']}")
        if per_v:
            kill[ref] = {"per_version": per_v, "killed": all(p["ref_beats_all"] for p in per_v.values())}
            print(f"- {ref}: killed = {kill[ref]['killed']}")
    ms["kill"] = kill

if a.out:
    json.dump(summary, open(a.out, "w"), default=float)
