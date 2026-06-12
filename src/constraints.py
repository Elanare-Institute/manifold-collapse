"""Constraint injection and constraint-conflict measures.

CLAUDE.md §ハマりどころ: GPT-2 / OPT / Pythia do **not** support a chat
template / system prompt. Constraints must be **prepended** as plain text.
We never call ``tokenizer.apply_chat_template`` on these models.

The conflict measures (KL, Fisher–Rao geodesic) operate on the next-token
distribution conditioned on the same passage but with *different* constraint
prefixes. This is the empirical hook for the central claim that conflicting
constraints push the manifold towards collapse.
"""

from __future__ import annotations

import numpy as np
import torch
from transformers import PreTrainedTokenizerBase

from src.constants import CONSTRAINT_PAIRS  # noqa: F401  re-export for callers
from src.fisher import fisher_rao_distance_lower_bound
from src.precision import recompute_logits_fp32_from_weights
from src.utils import get_lm_head_bias, get_lm_head_weight, softmax_from_logits


def inject_constraints(
    tokenizer: PreTrainedTokenizerBase,
    passage: str,
    system_prompt: str = "",
    max_length: int = 2048,
) -> tuple[torch.Tensor, list[int]]:
    """Following CLAUDE_CODE_INSTRUCTIONS_v2.md §5.3.

    Build the input as ``f"{system_prompt}\\n\\n{passage}"`` (or just
    ``passage`` if ``system_prompt`` is empty), tokenize, and report which
    token positions belong to the passage portion (the "needle" used by
    Experiments 3 and 4).

    Args:
        tokenizer: HF tokenizer.
        passage: the WikiText/needle text.
        system_prompt: prepended constraint text (may be empty).
        max_length: hard cap on the tokenized length.

    Returns:
        input_ids: ``[1, seq_len]`` int64 torch tensor.
        needle_positions: 0-indexed positions of the passage tokens.
    """
    if system_prompt:
        prefix = system_prompt + "\n\n"
        full = prefix + passage
    else:
        prefix = ""
        full = passage

    encoded_full = tokenizer(
        full,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
    )
    input_ids = encoded_full["input_ids"].long()

    if not prefix:
        return input_ids, list(range(input_ids.shape[1]))

    # Tokenize the prefix alone to find the boundary. Some tokenizers (BPE)
    # may merge across the boundary; we report the strict end-of-prefix
    # position, accepting a 1-token slop.
    prefix_ids = tokenizer(prefix, return_tensors="pt", add_special_tokens=False)["input_ids"]
    prefix_len = int(prefix_ids.shape[1])
    seq_len = int(input_ids.shape[1])
    # Account for any leading BOS token that the full encoding added.
    needle_start = min(prefix_len + (seq_len - prefix_len - len(passage.split())), seq_len)
    # Safer: just use `prefix_len` clamped to seq_len.
    needle_start = min(prefix_len, seq_len)
    needle_positions = list(range(needle_start, seq_len))
    return input_ids, needle_positions


def _final_layer_logits(
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    text: str,
    max_length: int = 2048,
) -> torch.Tensor:
    """Run model and project the last hidden state through lm_head in fp32.

    Returns:
        logits: ``[seq_len, V]`` float32 (CPU).
    """
    enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)
    input_ids = enc["input_ids"].to(next(model.parameters()).device)
    with torch.no_grad():
        out = model(input_ids, output_hidden_states=True)
    h = out.hidden_states[-1].squeeze(0)  # [seq_len, d]
    w = get_lm_head_weight(model).detach()
    b = get_lm_head_bias(model)
    if b is not None:
        b = b.detach()
    return recompute_logits_fp32_from_weights(h, w, b).cpu()


def compute_conflict_measure_kl(
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    passage: str,
    constraint_ex: str,
    constraint_im: str,
    max_length: int = 2048,
    eps: float = 1e-10,
) -> np.ndarray:
    """Conflict definition candidate B (CLAUDE_CODE_INSTRUCTIONS_v2.md §3.4).

    KL(p_ex || p_im) per token position, where p_ex / p_im are the next-token
    distributions when the model sees the explicit-only / implicit-only
    constraint prepended to the same passage.

    Returns:
        kl_divergence: ``[n_positions]`` float64 (n_positions = min of two seq lens).
    """
    text_ex = (constraint_ex + "\n\n" + passage) if constraint_ex else passage
    text_im = (constraint_im + "\n\n" + passage) if constraint_im else passage
    logits_ex = _final_layer_logits(model, tokenizer, text_ex, max_length)
    logits_im = _final_layer_logits(model, tokenizer, text_im, max_length)
    n = min(logits_ex.shape[0], logits_im.shape[0])
    p_ex = softmax_from_logits(logits_ex[-n:], dim=-1, dtype=torch.float64).numpy()
    p_im = softmax_from_logits(logits_im[-n:], dim=-1, dtype=torch.float64).numpy()
    p_ex = np.clip(p_ex, eps, None)
    p_im = np.clip(p_im, eps, None)
    kl = np.sum(p_ex * (np.log(p_ex) - np.log(p_im)), axis=-1)
    return np.asarray(kl, dtype=np.float64)


def compute_conflict_measure_geometric(
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    passage: str,
    constraint_ex: str,
    constraint_im: str,
    max_length: int = 2048,
) -> np.ndarray:
    """Conflict definition candidate C: Fisher–Rao lower bound per position.

    d_g(p_ex, p_im) ≥ 2 arccos BC(p_ex, p_im)  (Mabrok 2026, Prop. 8.3).

    Returns:
        fisher_rao_lower_bound: ``[n_positions]`` float64.
    """
    text_ex = (constraint_ex + "\n\n" + passage) if constraint_ex else passage
    text_im = (constraint_im + "\n\n" + passage) if constraint_im else passage
    logits_ex = _final_layer_logits(model, tokenizer, text_ex, max_length)
    logits_im = _final_layer_logits(model, tokenizer, text_im, max_length)
    n = min(logits_ex.shape[0], logits_im.shape[0])
    p_ex = softmax_from_logits(logits_ex[-n:], dim=-1, dtype=torch.float64).numpy()
    p_im = softmax_from_logits(logits_im[-n:], dim=-1, dtype=torch.float64).numpy()
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        out[i] = fisher_rao_distance_lower_bound(p_ex[i], p_im[i])
    return out
