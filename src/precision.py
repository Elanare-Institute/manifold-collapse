"""Float32 margin recomputation following Brett (2026), Section 3.3.

bfloat16 logit quantization (7-bit mantissa) lands margin values on a coarse
grid, degrading R² from 0.9997 to 0.927. The fix: upcast hidden states to
float32 and recompute lm_head projection in float32, regardless of the
inference dtype.

CLAUDE.md §不変量1 makes this required for *all* margin computations in this
project.
"""

from __future__ import annotations

import numpy as np
import torch

from src.utils import get_lm_head_bias, get_lm_head_weight


def recompute_logits_fp32_from_weights(
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    lm_head_bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pure function: project hidden states through lm_head in float32.

    Args:
        hidden_states: ``[n_points, d]``, any dtype/device.
        lm_head_weight: ``[V, d]``, any dtype.
        lm_head_bias: ``[V]`` or None.

    Returns:
        logits_fp32: ``[n_points, V]`` float32 on the same device as ``hidden_states``.
    """
    device = hidden_states.device
    h = hidden_states.float().to(device)
    w = lm_head_weight.float().to(device)
    logits = h @ w.T
    if lm_head_bias is not None:
        logits = logits + lm_head_bias.float().to(device)
    return logits


def margins_from_logits(
    logits: torch.Tensor,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract Voronoi margin and (t*, t**) from logits.

    Following Mabrok (2026), Definition 10.1:  m(h) = ℓ_{t*}(h) − ℓ_{t**}(h).

    Args:
        logits: ``[n_points, V]`` (any dtype, internally cast to fp32).

    Returns:
        margins: ``[n_points]`` float64 numpy.
        top_tokens: ``[n_points]`` int64 numpy.
        runner_up_tokens: ``[n_points]`` int64 numpy.
    """
    logits_fp32 = logits.float()
    top2 = torch.topk(logits_fp32, k=2, dim=-1)
    margins = (top2.values[:, 0] - top2.values[:, 1]).cpu().double().numpy()
    top_tokens = top2.indices[:, 0].long().cpu().numpy()
    runner_up_tokens = top2.indices[:, 1].long().cpu().numpy()
    return margins, top_tokens, runner_up_tokens


def recompute_margins_fp32(
    model: torch.nn.Module,
    hidden_states_bf16: torch.Tensor,
) -> tuple[np.ndarray, torch.Tensor]:
    """Following Brett (2026), Section 3.3.

    Project low-precision hidden states through lm_head in float32 and return
    the float64 margins together with the float32 logits (the latter is useful
    for downstream Fisher / softmax computations).

    Args:
        model: HuggingFace-like model exposing lm_head or embed_out.
        hidden_states_bf16: ``[n_points, d]`` (bfloat16/float16/float32 all OK).

    Returns:
        margins_fp32: ``[n_points]`` float64 numpy (margins, not logits).
        logits_fp32: ``[n_points, V]`` float32 torch (CPU).
    """
    w = get_lm_head_weight(model).detach()
    b = get_lm_head_bias(model)
    if b is not None:
        b = b.detach()
    logits = recompute_logits_fp32_from_weights(hidden_states_bf16, w, b)
    logits_cpu = logits.cpu()
    margins, _, _ = margins_from_logits(logits_cpu)
    return margins, logits_cpu
