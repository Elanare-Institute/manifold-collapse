"""Common utilities: device selection, seed control, jsonl IO, lm_head extraction.

Following CLAUDE.md §不変量1 (numerical precision hierarchy: bf16 / fp32 / fp64).
The only non-pure function here is `set_global_seed`, which mutates RNG state.
"""

from __future__ import annotations

import json
import os
import random
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import torch


def get_device(prefer_cuda: bool = True) -> torch.device:
    """Return the best available device.

    Order: CUDA → MPS (Apple silicon) → CPU.
    """
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_global_seed(seed: int = 42) -> None:
    """Fix all RNGs (torch, numpy, random, PYTHONHASHSEED).

    Side effect only — used in conftest autouse fixture and experiment entry points.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    # NPY002: legacy global seeding is exactly the intent here — we want any
    # caller using np.random.* (e.g. shuffle helpers) to be deterministic.
    np.random.seed(seed)  # noqa: NPY002
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def log_softmax_stable(logits: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Numerically stable log-softmax with bf16/fp16 → fp32 promotion.

    Following CLAUDE.md §不変量1: low-precision logits are promoted to fp32 before
    log-softmax to avoid quantization artifacts (Brett 2026, §3.3).
    """
    if logits.dtype in (torch.bfloat16, torch.float16):
        logits = logits.float()
    return torch.nn.functional.log_softmax(logits, dim=dim)


def softmax_from_logits(
    logits: torch.Tensor, dim: int = -1, dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    """Stable softmax via log_softmax → exp.

    Returns a tensor of the requested dtype (default fp32).
    """
    return log_softmax_stable(logits, dim=dim).exp().to(dtype)


def write_jsonl(
    path: str | Path,
    records: list[dict[str, Any]],
    append: bool = False,
) -> None:
    """Stream-write a list of dicts as one JSON object per line.

    Used by experiments to checkpoint intermediate results so a long run can be
    resumed after a crash (CLAUDE.md §設計).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if append else "w"
    with path.open(mode, encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    """Stream-read a jsonl file, yielding one dict per line."""
    path = Path(path)
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def save_config(path: str | Path, config: dict[str, Any]) -> None:
    """Persist an experiment config as JSON next to the raw outputs."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(config, fh, indent=2, ensure_ascii=False, sort_keys=True)


def _try_attr_chain(obj: object, *names: str) -> object | None:
    """Walk a dotted attribute chain, returning None if any link is missing."""
    cur: object | None = obj
    for n in names:
        if cur is None:
            return None
        cur = getattr(cur, n, None)
    return cur


def get_lm_head_weight(model: torch.nn.Module) -> torch.Tensor:
    """Extract the unembedding matrix W ∈ R^{V × d}.

    Fallback order accommodates HF model naming differences:
      1. ``model.lm_head.weight``         (GPT-2, OPT)
      2. ``model.embed_out.weight``       (Pythia / GPT-NeoX)
      3. ``model.get_output_embeddings().weight``  (generic fallback)
    """
    w = _try_attr_chain(model, "lm_head", "weight")
    if isinstance(w, torch.Tensor):
        return w
    w = _try_attr_chain(model, "embed_out", "weight")
    if isinstance(w, torch.Tensor):
        return w
    getter = getattr(model, "get_output_embeddings", None)
    if callable(getter):
        out = getter()
        w = getattr(out, "weight", None) if out is not None else None
        if isinstance(w, torch.Tensor):
            return w
    raise AttributeError(
        f"Could not locate lm_head/embed_out/output_embeddings on {type(model).__name__}"
    )


def get_lm_head_bias(model: torch.nn.Module) -> torch.Tensor | None:
    """Return bias of the unembedding layer if present, else None."""
    b = _try_attr_chain(model, "lm_head", "bias")
    if isinstance(b, torch.Tensor):
        return b
    b = _try_attr_chain(model, "embed_out", "bias")
    if isinstance(b, torch.Tensor):
        return b
    getter = getattr(model, "get_output_embeddings", None)
    if callable(getter):
        out = getter()
        b = getattr(out, "bias", None) if out is not None else None
        if isinstance(b, torch.Tensor):
            return b
    return None
