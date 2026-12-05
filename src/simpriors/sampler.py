"""local sampling with mlx-lm.

adapted from self-evolvellm/fdeg/generate.py (MLXSampler). this version
also returns token counts (prompt + completion) per completion.
"""

from __future__ import annotations

from pathlib import Path


def local_path(model: str) -> str:
    """use the one cached snapshot directly when the hub cache has no refs
    (e.g. a copied cache), so offline loads still work."""
    if Path(model).exists():
        return model
    snaps = Path.home() / ".cache/huggingface/hub" / f"models--{model.replace('/', '--')}" / "snapshots"
    found = sorted(snaps.glob("*/config.json")) if snaps.exists() else []
    return str(found[0].parent) if len(found) == 1 else model


class MLXSampler:
    def __init__(self, model: str):
        from mlx_lm import load

        self.name = model
        self.model, self.tokenizer = load(local_path(model))

    def encode(self, msgs: list[dict]) -> list[int]:
        return self.tokenizer.apply_chat_template(msgs, add_generation_prompt=True)

    def generate(self, prompts, temperature=0.8, seed=0, max_tokens=320, batch_size=48):
        import mlx.core as mx
        from mlx_lm import batch_generate
        from mlx_lm.sample_utils import make_sampler

        mx.random.seed(seed)
        sampler = make_sampler(temp=temperature, top_p=0.95) if temperature > 0 else None
        toks = [self.encode(m) for m in prompts]
        texts: list[str] = []
        for i in range(0, len(toks), batch_size):
            res = batch_generate(
                self.model,
                self.tokenizer,
                toks[i : i + batch_size],
                max_tokens=max_tokens,
                sampler=sampler,
                completion_batch_size=batch_size,
            )
            texts.extend(res.texts)
        ntoks = [len(t) + len(self.tokenizer.encode(x)) for t, x in zip(toks, texts)]
        return texts, ntoks


class FakeSampler:
    """deterministic stand-in for tests: proposes random in-range json."""

    def __init__(self, view, seed=0, bad_every=0):
        import numpy as np

        self.view = view
        self.rng = np.random.default_rng(seed)
        self.bad_every = bad_every
        self.n = 0

    def generate(self, prompts, temperature=0.8, seed=0, max_tokens=320):
        import json

        texts = []
        for _ in prompts:
            self.n += 1
            if self.bad_every and self.n % self.bad_every == 0:
                texts.append("i cannot do that")
                continue
            s = self.rng.uniform(self.view.lo, self.view.hi)
            texts.append("sure " + json.dumps(dict(zip(self.view.keys, map(float, s)))))
        return texts, [100] * len(prompts)
