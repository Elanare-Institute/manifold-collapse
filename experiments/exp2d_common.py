"""Phase 2D shared helpers: boundary subset selection + lightweight head model.

Used by both ``exp2d_boundary_distance.py`` and ``exp2d_fisher_eigenvalues.py``
to (a) select the boundary-proximal subset of margins (lower 20% by default)
and (b) wrap a pre-extracted (W, b) pair into the minimal ``nn.Module`` shape
that ``src.fisher`` helpers expect — without holding the full HF model in
memory while we iterate over levels.
"""

from __future__ import annotations

import numpy as np
import torch

EXP2D_BOUNDARY_PERCENTILE: int = 20
EXP2D_FISHER_BATCH: int = 25
EXP2D_K_NEIGHBORS: int = 20
EXP2D_INTRINSIC_DIM: int = 10
EXP2D_RCOND: float = 1e-6


def select_boundary_indices(
    margins: np.ndarray,
    percentile: int = EXP2D_BOUNDARY_PERCENTILE,
) -> np.ndarray:
    """Return indices of ``margins`` whose value is ≤ the ``percentile`` quantile.

    Boundary-proximal points are where Theorem 10.5's ``λ`` premise matters
    most. Restricting Phase 2D measurements to this lower tail keeps the
    Fisher pseudo-inverse computation tractable while still capturing the
    geometry-of-collapse signal.

    Args:
        margins: ``[n]`` non-negative margin scalars.
        percentile: integer in ``(0, 100)``. Default ``EXP2D_BOUNDARY_PERCENTILE``.

    Returns:
        ``[n_b]`` int64 indices, sorted ascending.

    Raises:
        ValueError: if ``percentile`` is not in the open interval (0, 100).
    """
    if not 0 < percentile < 100:
        raise ValueError(f"percentile must be in (0, 100), got {percentile}")
    margins_arr = np.asarray(margins, dtype=np.float64)
    if margins_arr.size == 0:
        return np.zeros(0, dtype=np.int64)
    threshold = float(np.percentile(margins_arr, percentile))
    mask = margins_arr <= threshold
    return np.flatnonzero(mask).astype(np.int64)


def make_head_only_model(
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.nn.Module:
    """Bundle ``(W, b)`` into a minimal ``nn.Module`` exposing ``.lm_head.weight``.

    Lets ``src/fisher.py`` helpers run on a pre-extracted unembedding without
    holding the full HF model in memory. Mirrors ``tests._fakes.FakeLMHead``
    but is production-safe (no test imports).
    """
    head = torch.nn.Module()
    head.weight = torch.nn.Parameter(weight, requires_grad=False)
    if bias is not None:
        head.bias = torch.nn.Parameter(bias, requires_grad=False)
    else:
        # ``get_lm_head_bias`` checks for the attribute being a Tensor; absence
        # is handled there. Set to None so downstream ``getattr(..., 'bias',
        # None)`` returns None.
        head.bias = None  # type: ignore[assignment]
    model = torch.nn.Module()
    model.lm_head = head
    return model
