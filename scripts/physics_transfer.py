"""how much does the altered physics reorder designs? scores the same random
designs under natural and altered physics and reports rank correlation."""

import argparse
import json

import numpy as np

from simpriors.creature import ALTERED, HI, LO, NATURAL, simulate

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=400)
ap.add_argument("--out", default="results/transfer.json")
a = ap.parse_args()

rng = np.random.default_rng(1)
X = rng.uniform(LO, HI, size=(a.n, len(LO)))
fa = np.array([simulate(x, NATURAL)[0] for x in X])
fb = np.array([simulate(x, ALTERED)[0] for x in X])
ra, rb = fa.argsort().argsort(), fb.argsort().argsort()
top = np.argsort(fa)[-a.n // 10:]
res = {
    "n": a.n,
    "spearman": float(np.corrcoef(ra, rb)[0, 1]),
    "top10_natural_mean_pct_rank_altered": float(rb[top].mean() / (a.n - 1)),
    "natural_quantiles": np.quantile(fa, [0, .5, .9, 1]).round(3).tolist(),
    "altered_quantiles": np.quantile(fb, [0, .5, .9, 1]).round(3).tolist(),
}
print(json.dumps(res, indent=1))
json.dump(res, open(a.out, "w"), indent=1)
