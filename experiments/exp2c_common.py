"""Shared loaders for Phase 2C analysis scripts.

These helpers consume Phase 2B outputs (``data/raw/exp2/``) and re-project the
final-layer hidden states through each model's lm_head in fp32. They live in
``experiments/`` (not ``src/``) because they depend on transformers downloads.

Pipeline shared by exp2c_margin_table / exp2c_slope_ci / exp2c_entropy_corr /
exp2c_curvature_redo:

    iter_exp2_npz(input_dir)        # discover (model, level) views
    load_lm_head_only(model_name)   # fetch W (and optional bias) once per model
    margins_from_npz_view(view, W, b)
    stream_per_position_logp(view, W, b)  # (margins, entropies, vocab_size)
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from src.constants import CONSTRAINT_PAIRS
from src.precision import margins_from_logits, recompute_logits_fp32_from_weights
from src.utils import get_lm_head_bias, get_lm_head_weight, log_softmax_stable


@dataclass(frozen=True)
class Exp2NpzView:
    """Read-only view over a single ``(model, level)/hidden_states.npz``."""

    model_name: str
    safe_name: str
    level: int
    name: str  # constraint level name (CONSTRAINT_PAIRS[level]["name"])
    n_layers: int  # number of ``layer_*`` keys minus 1
    hidden_dim: int
    needle_lengths: np.ndarray  # [n_pass] int32
    token_ids: np.ndarray  # [n_pass, needle_n] int32
    final_layer_hidden: np.ndarray  # [n_pass, needle_n, d] float16


def _level_name(level: int) -> str:
    return CONSTRAINT_PAIRS[level]["name"]


def iter_exp2_npz(
    input_dir: Path,
    models: list[str] | None = None,
) -> Iterator[Exp2NpzView]:
    """Yield one view per ``(model, level)`` discovered under ``input_dir``.

    Reads ``config.json`` to recover the canonical ``model_name`` (matches the
    pattern used by exp7). Skips models not in the optional ``models`` filter.
    """
    if not input_dir.exists():
        return
    for model_dir in sorted(input_dir.iterdir()):
        if not model_dir.is_dir():
            continue
        cfg_path = model_dir / "config.json"
        if not cfg_path.exists():
            continue
        cfg = json.loads(cfg_path.read_text())
        model_name = cfg["model_name"]
        if models and model_name not in models:
            continue
        for level_dir in sorted(model_dir.glob("level_*")):
            level = int(level_dir.name.split("_", 1)[1])
            npz_path = level_dir / "hidden_states.npz"
            if not npz_path.exists():
                continue
            data = np.load(npz_path)
            n_layer_keys = sum(1 for k in data.files if k.startswith("layer_"))
            if n_layer_keys == 0:
                continue
            n_layers = n_layer_keys - 1
            final_key = f"layer_{n_layers}"
            final_h = np.asarray(data[final_key])
            n_pass = int(final_h.shape[0])
            needle_n = int(final_h.shape[1])
            if "needle_lengths" in data.files:
                needle_lengths = np.asarray(data["needle_lengths"], dtype=np.int32)
            else:
                needle_lengths = np.full(n_pass, needle_n, dtype=np.int32)
            if "token_ids" in data.files:
                token_ids = np.asarray(data["token_ids"], dtype=np.int32)
            else:
                token_ids = np.zeros((n_pass, needle_n), dtype=np.int32)
            yield Exp2NpzView(
                model_name=model_name,
                safe_name=model_dir.name,
                level=level,
                name=_level_name(level),
                n_layers=n_layers,
                hidden_dim=int(final_h.shape[-1]),
                needle_lengths=needle_lengths,
                token_ids=token_ids,
                final_layer_hidden=final_h,
            )


def load_lm_head_only(
    model_name: str,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Load the HF model just to extract ``lm_head.weight`` (and bias) in fp32.

    Uses :func:`load_model_bundle_safe` so we inherit the Phase 2B precision
    and OOM-fallback discipline. Returns float32 detached CPU tensors so
    subsequent calls do not need the device or the full model.
    """
    # Imported lazily to keep this module importable in test contexts that
    # never call into transformers.
    from experiments._helpers import load_model_bundle_safe

    bundle, _ = load_model_bundle_safe(model_name, device=device, dtype=dtype)
    w = get_lm_head_weight(bundle.model).detach().float().cpu().contiguous()
    b = get_lm_head_bias(bundle.model)
    b_cpu = b.detach().float().cpu().contiguous() if b is not None else None
    del bundle
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()
    return w, b_cpu


def _concat_needle_positions(view: Exp2NpzView) -> torch.Tensor:
    """Collect non-padded needle hidden states into a single ``[N, d]`` fp32 tensor."""
    h = view.final_layer_hidden
    n_pass = h.shape[0]
    pieces: list[np.ndarray] = []
    for p_idx in range(n_pass):
        L = int(view.needle_lengths[p_idx])
        if L == 0:
            continue
        pieces.append(h[p_idx, :L].astype(np.float32))
    if not pieces:
        return torch.zeros((0, view.hidden_dim), dtype=torch.float32)
    return torch.from_numpy(np.concatenate(pieces, axis=0))


def margins_from_npz_view(
    view: Exp2NpzView,
    lm_head_weight: torch.Tensor,
    lm_head_bias: torch.Tensor | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project the masked needle hidden states through fp32 lm_head.

    Returns:
        margins: ``[N]`` float64 (N = sum(needle_lengths), typically 1800).
        top_tokens: ``[N]`` int64.
        runner_up_tokens: ``[N]`` int64.
    """
    h_cat = _concat_needle_positions(view)
    if h_cat.shape[0] == 0:
        return (
            np.zeros(0, dtype=np.float64),
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.int64),
        )
    logits = recompute_logits_fp32_from_weights(h_cat, lm_head_weight, lm_head_bias)
    return margins_from_logits(logits.cpu())


def stream_per_position_logp(
    view: Exp2NpzView,
    lm_head_weight: torch.Tensor,
    lm_head_bias: torch.Tensor | None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Compute (margins, per-position entropies, vocab_size) from one view.

    Used by the entropy-margin task. Entropy is in nats (natural log).
    """
    h_cat = _concat_needle_positions(view)
    if h_cat.shape[0] == 0:
        return (
            np.zeros(0, dtype=np.float64),
            np.zeros(0, dtype=np.float64),
            int(lm_head_weight.shape[0]),
        )
    logits = recompute_logits_fp32_from_weights(h_cat, lm_head_weight, lm_head_bias).cpu()
    margins, _, _ = margins_from_logits(logits)
    log_p = log_softmax_stable(logits, dim=-1)
    p = log_p.exp()
    H = (-(p * log_p).sum(dim=-1)).double().numpy()
    return margins, H, int(logits.shape[-1])
