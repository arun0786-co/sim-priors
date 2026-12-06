"""llm arms: iid best-of-n, hill sampling with real feedback, and hill
sampling with shuffled feedback.

each arm is a small state machine. `prompts()` returns the chat prompts it
wants sampled next, `observe(texts, ntoks)` takes the completions. a driver
can then batch prompts across many arms and seeds in one generate call.
tokens are counted for every completion, valid or not; sim calls only for
proposals that parse.
"""

from __future__ import annotations

import json
import re

import numpy as np

from .search import Trace
from .task import Task, View

SYSTEM = "You propose parameter settings for a simulator. Reply with one JSON object only."


def describe(view: View) -> str:
    if view.natural:
        head = (
            "A four-legged robot walks in a physics simulator for 2 seconds. "
            "Its body and an open-loop sine gait are set by the parameters below. "
            "The score is the forward distance travelled in metres. Higher is better.\n"
        )
        lines = [
            f"- {p.key} ({p.unit}, {p.lo:g} to {p.hi:g}): {p.desc}" for p in view.params
        ]
    else:
        head = (
            "A four-legged robot walks in a physics simulator for 2 seconds. "
            "Its body and an open-loop sine gait are set by the parameters below, "
            "but their names and units are hidden and each value is rescaled to an "
            "arbitrary range. The score is the forward distance travelled. Higher is better.\n"
        )
        lines = [f"- {p.key} ({p.lo:g} to {p.hi:g})" for p in view.params]
    return head + "Parameters:\n" + "\n".join(lines)


def fmt_design(view: View, s) -> str:
    return json.dumps({k: round(float(v), 3) for k, v in zip(view.keys, s)})


def base_prompt(view: View) -> list[dict]:
    keys = ", ".join(view.keys)
    user = (
        describe(view)
        + f"\n\nPropose one design. Reply with only a JSON object with the keys {keys} "
        "and numeric values inside the ranges."
    )
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def hill_prompt(view: View, shown_hist: list[tuple[np.ndarray, float]], k: int) -> list[dict]:
    """history entries are (shown params, reported score), best k first."""
    top = sorted(shown_hist, key=lambda t: -t[1])[:k]
    lines = [f"{fmt_design(view, s)} -> score {f:.3f}" for s, f in top]
    keys = ", ".join(view.keys)
    user = (
        describe(view)
        + f"\n\nBest designs tried so far ({len(shown_hist)} evaluated in total), best first:\n"
        + "\n".join(lines)
        + "\n\nPropose one new design that you expect to score higher than all of these. "
        f"Reply with only a JSON object with the keys {keys} and numeric values inside the ranges."
    )
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


_OBJ = re.compile(r"\{[^{}]*\}", re.S)


def parse(text: str, view: View) -> np.ndarray | None:
    """first json object holding every key with a finite number, clipped to range."""
    for m in _OBJ.finditer(text):
        try:
            d = json.loads(m.group(0))
        except json.JSONDecodeError:
            continue
        try:
            v = np.array([float(d[k]) for k in view.keys])
        except (KeyError, TypeError, ValueError):
            continue
        if np.all(np.isfinite(v)):
            return np.clip(v, view.lo, view.hi)
    return None


class LLMArm:
    """mode: 'iid', 'hill' or 'shuffled'."""

    def __init__(self, task: Task, mode: str, budget: int, seed: int, batch: int = 5,
                 k: int = 8, max_attempts_factor: int = 4):
        assert mode in ("iid", "hill", "shuffled")
        self.task, self.mode, self.budget, self.batch, self.k = task, mode, budget, batch, k
        self.rng = np.random.default_rng(seed)
        self.trace = Trace()
        self.tokens = 0
        self.attempts = 0
        self.parse_fail = 0
        self.max_attempts = max_attempts_factor * budget
        self.shown: list[np.ndarray] = []
        self.true: list[float] = []
        self.reported: list[float] = []  # equals true for hill, a permutation of true for shuffled

    @property
    def done(self) -> bool:
        return len(self.trace.f) >= self.budget or self.attempts >= self.max_attempts

    def prompts(self) -> list[list[dict]]:
        if self.done:
            return []
        n = min(self.batch, self.budget - len(self.trace.f))
        if self.mode == "iid" or not self.shown:
            p = base_prompt(self.task.view)
        else:
            p = hill_prompt(self.task.view, list(zip(self.shown, self.reported)), self.k)
        return [p] * n

    def _record(self, s: np.ndarray, f: float):
        self.shown.append(s)
        self.true.append(f)
        self.reported.append(f)
        if self.mode == "shuffled":
            # incremental fisher-yates: reported stays a uniform random
            # permutation of the true scores seen so far
            j = int(self.rng.integers(len(self.reported)))
            r = self.reported
            r[-1], r[j] = r[j], r[-1]

    def observe(self, texts: list[str], ntoks: list[int]):
        for t, n in zip(texts, ntoks):
            self.tokens += n
            self.attempts += 1
            if len(self.trace.f) >= self.budget:
                continue
            s = parse(t, self.task.view)
            if s is None:
                self.parse_fail += 1
                continue
            f = self.task.evaluate(s)
            self._record(s, f)
            self.trace.add(f, self.tokens)

    def state(self) -> dict:
        """everything needed to continue this arm later (json-safe)."""
        return {
            "shown": [[float(x) for x in v] for v in self.shown],
            "true": self.true, "reported": self.reported,
            "trace": self.trace.to_dict(), "tokens": self.tokens, "attempts": self.attempts,
            "parse_fail": self.parse_fail, "rng": self.rng.bit_generator.state,
        }

    def load_state(self, st: dict):
        self.shown = [np.array(v) for v in st["shown"]]
        self.true, self.reported = list(st["true"]), list(st["reported"])
        self.trace = Trace()
        self.trace.f, self.trace.best, self.trace.tokens = (list(st["trace"][k]) for k in ("f", "best", "tokens"))
        self.tokens, self.attempts, self.parse_fail = st["tokens"], st["attempts"], st["parse_fail"]
        self.rng.bit_generator.state = st["rng"]

    def summary(self) -> dict:
        return {
            "mode": self.mode,
            "calls": len(self.trace.f),
            "tokens": self.tokens,
            "attempts": self.attempts,
            "parse_fail": self.parse_fail,
            "best": self.trace.best[-1] if self.trace.best else None,
        }


def drive(arms: list[LLMArm], sampler, temperature: float = 0.8, seed: int = 0,
          max_tokens: int = 320, on_round=None, start_round: int = 0) -> int:
    """step all arms in lockstep, one batched generate call per round.
    start_round > 0 continues a resumed run with the next sampling seed."""
    rnd = start_round
    while True:
        owners, prompts = [], []
        for a in arms:
            ps = a.prompts()
            owners += [a] * len(ps)
            prompts += ps
        if not prompts:
            return rnd
        texts, ntoks = sampler.generate(prompts, temperature=temperature, seed=seed + rnd,
                                        max_tokens=max_tokens)
        for a in arms:
            idx = [i for i, o in enumerate(owners) if o is a]
            a.observe([texts[i] for i in idx], [ntoks[i] for i in idx])
        rnd += 1
        if on_round:
            on_round(rnd, arms)
