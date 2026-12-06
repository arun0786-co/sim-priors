"""local sampling: mlx-lm on apple silicon, transformers on cuda.

MLXSampler is adapted from self-evolvellm/fdeg/generate.py. both samplers
return token counts (prompt + completion) per completion, with the
completion counted by re-encoding its text, so the two count the same way.
"""

from __future__ import annotations

import os
from pathlib import Path


def local_path(model: str) -> str:
    """use the one cached snapshot directly when the hub cache has no refs
    (e.g. a copied cache), so offline loads still work."""
    if Path(model).exists():
        return model
    hub = Path(os.environ["HF_HOME"]) / "hub" if "HF_HOME" in os.environ else Path.home() / ".cache/huggingface/hub"
    snaps = hub / f"models--{model.replace('/', '--')}" / "snapshots"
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


class HFSampler:
    """transformers on cuda. turing gpus (2080 ti) have no bf16, so the
    default is fp16; bitsandbytes 4-bit checkpoints also compute in fp16.
    sampling matches the mlx run: temperature and top-p only (the model's
    default top-k and repetition penalty are switched off)."""

    def __init__(self, model: str, dtype: str = "float16", batch_size: int = 32):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.name = model
        self.batch_size = batch_size
        path = local_path(model)
        self.tokenizer = AutoTokenizer.from_pretrained(path, padding_side="left")
        self.dtype = getattr(torch, dtype)
        self.model = AutoModelForCausalLM.from_pretrained(path, dtype=self.dtype, device_map="cuda")
        self.model.eval()
        for m in self.model.modules():  # bnb 4-bit layers may carry bf16 compute from the checkpoint
            if hasattr(m, "compute_dtype"):
                m.compute_dtype = self.dtype
        gc = self.model.generation_config
        eos = gc.eos_token_id
        self.eos = set(eos if isinstance(eos, list) else [eos])
        self.pad = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else min(self.eos)
        # on turing the sdpa prefill falls back to the math path, which holds about two
        # fp32 score tensors of batch x heads x len^2. a 7b at batch 16 (and at 4 on
        # ~1900-token hill prompts) ran out of memory there, so long prompts get
        # smaller batches: 40% of the memory left after loading goes to scores.
        free = torch.cuda.get_device_properties(0).total_memory - torch.cuda.memory_allocated()
        self.score_budget = 0.4 * free
        self.n_heads = self.model.config.num_attention_heads

    def batches(self, lens: list[int], bs: int) -> list[list[int]]:
        """prompt indices sorted by length (less padding), cut so that each batch
        has at most bs prompts and fits the score budget (always >= 1 prompt)."""
        out: list[list[int]] = []
        for i in sorted(range(len(lens)), key=lambda i: lens[i]):
            cur = out[-1] if out else None
            if cur is not None and len(cur) < bs and \
                    (len(cur) + 1) * self.n_heads * lens[i] ** 2 * 8 <= self.score_budget:
                cur.append(i)
            else:
                out.append([i])
        return out

    def encode(self, msgs: list[dict]) -> list[int]:
        text = self.tokenizer.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    def generate(self, prompts, temperature=0.8, seed=0, max_tokens=320, batch_size=None):
        import torch

        bs = batch_size or self.batch_size
        torch.manual_seed(seed)
        toks = [self.encode(m) for m in prompts]
        texts: list[str] = [""] * len(toks)
        for idx in self.batches([len(t) for t in toks], bs):
            L = max(len(toks[i]) for i in idx)
            ids = torch.full((len(idx), L), self.pad, dtype=torch.long)
            att = torch.zeros((len(idx), L), dtype=torch.long)
            for r, i in enumerate(idx):
                ids[r, L - len(toks[i]) :] = torch.tensor(toks[i])
                att[r, L - len(toks[i]) :] = 1
            with torch.inference_mode():
                out = self.model.generate(
                    input_ids=ids.cuda(), attention_mask=att.cuda(), max_new_tokens=max_tokens,
                    do_sample=temperature > 0, temperature=temperature if temperature > 0 else None,
                    top_p=0.95 if temperature > 0 else None, top_k=0, repetition_penalty=1.0,
                    pad_token_id=self.pad,
                )
            for r, i in enumerate(idx):
                gen = out[r, L:].tolist()
                cut = next((j for j, t in enumerate(gen) if t in self.eos), len(gen))
                texts[i] = self.tokenizer.decode(gen[:cut], skip_special_tokens=True)
        ntoks = [len(t) + len(self.tokenizer.encode(x, add_special_tokens=False)) for t, x in zip(toks, texts)]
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
