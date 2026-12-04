"""the two versions of the task the optimizers see.

natural: real names, units and ranges, normal physics.
counterfactual: names p1..pN in a shuffled order, each value affinely
rescaled (some flipped) into an arbitrary range, and altered physics.

every optimizer works in the "shown" space. the task maps shown values back
to physical values, runs the sim and counts calls.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .creature import ALTERED, DIM, HI, LO, NATURAL, PARAMS, Physics, simulate

VIEW_SEED = 12345  # fixed so the counterfactual mapping is the same in every run


@dataclass(frozen=True)
class ShownParam:
    key: str
    lo: float
    hi: float
    unit: str
    desc: str


@dataclass
class View:
    params: list[ShownParam]
    order: np.ndarray  # shown index i -> physical index order[i]
    flip: np.ndarray  # per shown index
    natural: bool

    @property
    def lo(self) -> np.ndarray:
        return np.array([p.lo for p in self.params])

    @property
    def hi(self) -> np.ndarray:
        return np.array([p.hi for p in self.params])

    @property
    def keys(self) -> list[str]:
        return [p.key for p in self.params]

    def to_physical(self, s) -> np.ndarray:
        s = np.clip(np.asarray(s, dtype=float), self.lo, self.hi)
        z = (s - self.lo) / (self.hi - self.lo)
        z = np.where(self.flip, 1.0 - z, z)
        x = np.empty(DIM)
        x[self.order] = LO[self.order] + z * (HI[self.order] - LO[self.order])
        return x

    def to_shown(self, x) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        z = (x[self.order] - LO[self.order]) / (HI[self.order] - LO[self.order])
        z = np.where(self.flip, 1.0 - z, z)
        return self.lo + z * (self.hi - self.lo)


def natural_view() -> View:
    ps = [ShownParam(p.name, p.lo, p.hi, p.unit, p.desc) for p in PARAMS]
    return View(ps, np.arange(DIM), np.zeros(DIM, bool), natural=True)


def counterfactual_view(seed: int = VIEW_SEED) -> View:
    rng = np.random.default_rng(seed)
    order = rng.permutation(DIM)
    flip = rng.random(DIM) < 0.5
    ps = []
    for i in range(DIM):
        lo = float(np.round(rng.uniform(-50, 50), 1))
        width = float(np.round(10 ** rng.uniform(0, 2), 1)) + 1.0
        ps.append(ShownParam(f"p{i + 1}", lo, round(lo + width, 1), "", ""))
    return View(ps, order, flip, natural=False)


@dataclass
class Task:
    version: str  # "natural" or "counterfactual"
    view: View
    physics: Physics
    calls: int = 0
    blowups: int = 0
    log: list[dict] = field(default_factory=list)

    @property
    def lo(self) -> np.ndarray:
        return self.view.lo

    @property
    def hi(self) -> np.ndarray:
        return self.view.hi

    def evaluate(self, s) -> float:
        x = self.view.to_physical(s)
        f, ok = simulate(x, self.physics)
        self.calls += 1
        self.blowups += int(not ok)
        return f


def make_task(version: str) -> Task:
    if version == "natural":
        return Task(version, natural_view(), NATURAL)
    if version == "counterfactual":
        return Task(version, counterfactual_view(), ALTERED)
    raise ValueError(version)
