"""non-llm arms: uniform random and cma-es, both in the shown space."""

from __future__ import annotations

import cma
import numpy as np

from .task import Task


class Trace:
    """per-call log: fitness, best so far and cumulative llm tokens."""

    def __init__(self):
        self.f: list[float] = []
        self.best: list[float] = []
        self.tokens: list[int] = []

    def add(self, f: float, tokens: int = 0):
        self.f.append(float(f))
        self.best.append(max(self.best[-1], f) if self.best else float(f))
        self.tokens.append(int(tokens))

    def to_dict(self) -> dict:
        return {"f": self.f, "best": self.best, "tokens": self.tokens}


def run_random(task: Task, budget: int, seed: int) -> Trace:
    rng = np.random.default_rng(seed)
    tr = Trace()
    for _ in range(budget):
        s = rng.uniform(task.lo, task.hi)
        tr.add(task.evaluate(s))
    return tr


def run_cma(task: Task, budget: int, seed: int, sigma0: float = 0.3, popsize: int | None = None) -> Trace:
    """cma-es on [0,1]^d mapped linearly to the shown box, with bound handling.
    popsize None means the pycma default (4 + 3 ln d, 11 for d = 14)."""
    lo, hi = task.lo, task.hi
    d = len(lo)
    opts = {"bounds": [0, 1], "seed": seed + 1, "verbose": -9, "maxfevals": budget}
    if popsize:
        opts["popsize"] = popsize
    es = cma.CMAEvolutionStrategy([0.5] * d, sigma0, opts)
    tr = Trace()
    while len(tr.f) < budget:
        zs = es.ask()
        zs = zs[: budget - len(tr.f)]
        fs = []
        for z in zs:
            f = task.evaluate(lo + np.asarray(z) * (hi - lo))
            tr.add(f)
            fs.append(-f)
        if len(zs) < es.popsize:
            break
        es.tell(zs, fs)
    return tr
