"""is the score an integration artifact? rescore designs at a smaller timestep.

1. 200 random designs per physics setting: rank agreement of scores at dt 0.002
   (used everywhere) vs dt 0.0005.
2. the cma-es outlier (sigma0 0.2, seed 3, natural, 500 calls; the best is call 505,
   in the last generation, which crosses the cap): its score at
   dt 0.002, 0.001, 0.0005 and with condim 3 vs 6.
"""

import dataclasses
import json
from pathlib import Path

import cma
import numpy as np

import simpriors.creature as C
from simpriors.task import make_task


def score(x, ph):
    return float(np.mean([C.rollout(x, ph, k)[0] for k in C.INIT_KICKS]))


def ranks(v):
    return np.argsort(np.argsort(v))


out = {"random": {}, "outlier": {}}
OLD_DT = 0.002  # the step used before the switch to 0.0005; this script compares against it
t = make_task("natural")
t.physics = dataclasses.replace(t.physics, timestep=OLD_DT)
lo, hi = t.lo, t.hi
rng = np.random.default_rng(7)
for name, base in [("earth", dataclasses.replace(C.NATURAL, timestep=OLD_DT)),
                   ("altered", dataclasses.replace(C.ALTERED, timestep=OLD_DT))]:
    X = lo + rng.random((200, len(lo))) * (hi - lo)
    a = np.array([score(x, base) for x in X])
    b = np.array([score(x, dataclasses.replace(base, timestep=0.0005)) for x in X])
    out["random"][name] = {
        "spearman": round(float(np.corrcoef(ranks(a), ranks(b))[0, 1]), 3),
        "max_dt002": round(float(a.max()), 3),
        "max_dt0005": round(float(b.max()), 3),
        "top20_overlap": len(set(np.argsort(a)[-20:]) & set(np.argsort(b)[-20:])),
    }
    print(name, out["random"][name], flush=True)

es = cma.CMAEvolutionStrategy([0.5] * len(lo), 0.2, {"bounds": [0, 1], "seed": 3, "verbose": -9})
best, n = (-9.0, None), 0
while n < 500:
    zs = es.ask()
    r = []
    for z in zs:
        x = lo + np.asarray(z) * (hi - lo)
        f = t.evaluate(x)
        r.append(-f)
        n += 1
        if f > best[0]:
            best = (f, x)
    es.tell(zs, r)
f, x = best
out["outlier"]["score_dt002"] = round(f, 3)
build = C.build_xml
for dt in [0.002, 0.001, 0.0005]:
    for cd in [3, 6]:
        if cd == 6:
            C.build_xml = lambda x, p, _b=build: _b(x, p).replace('condim="3"', 'condim="6"')
        s = score(x, dataclasses.replace(C.NATURAL, timestep=dt))
        C.build_xml = build
        out["outlier"][f"dt{dt}_condim{cd}"] = round(s, 3)
print(out["outlier"])
Path("results").mkdir(exist_ok=True)
json.dump(out, open("results/timestep.json", "w"), indent=1)
