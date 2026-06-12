"""Tests for src/precision.py.

The headline test reproduces the bf16 quantization phenomenon documented by
Brett (2026, §3.3): margins computed in bf16 land on a coarse grid with far
fewer unique values than their fp32 counterparts.
"""

from __future__ import annotations

import numpy as np
import torch
from src.precision import (
    margins_from_logits,
    recompute_logits_fp32_from_weights,
    recompute_margins_fp32,
)

from tests._fakes import FakeLMHeadModel


def test_recompute_margins_fp32_returns_fp64_margins() -> None:
    """The output margins must be float64 numpy (CLAUDE.md §不変量1)."""
    rng = np.random.default_rng(0)
    w = torch.from_numpy(rng.standard_normal((50, 8)).astype(np.float32))
    h = torch.from_numpy(rng.standard_normal((20, 8)).astype(np.float32))
    model = FakeLMHeadModel(w)

    margins, logits = recompute_margins_fp32(model, h.bfloat16())

    assert margins.dtype == np.float64
    assert margins.shape == (20,)
    assert logits.dtype == torch.float32
    assert logits.shape == (20, 50)


def test_bf16_quantization_creates_fewer_unique_margins() -> None:
    """Brett (2026) §3.3: bf16 logits quantize to a coarse grid.

    Computing margins entirely in bf16 should yield strictly fewer unique
    values than computing them in fp32, on the same hidden states.
    """
    rng = np.random.default_rng(0)
    w_np = rng.standard_normal((50_000, 768)).astype(np.float32)
    h_np = rng.standard_normal((1000, 768)).astype(np.float32)

    w = torch.from_numpy(w_np)
    h = torch.from_numpy(h_np)

    # bf16 path: cast everything down, do matmul in bf16, then read margins.
    logits_bf16 = (h.bfloat16() @ w.bfloat16().T).float()
    margins_bf16, _, _ = margins_from_logits(logits_bf16)

    # fp32 path: matmul in fp32 (the project's required precision).
    logits_fp32 = h.float() @ w.float().T
    margins_fp32, _, _ = margins_from_logits(logits_fp32)

    n_unique_bf16 = len(np.unique(margins_bf16))
    n_unique_fp32 = len(np.unique(margins_fp32))

    # fp32 should produce notably more distinct margin values.
    assert n_unique_fp32 > n_unique_bf16 * 1.5, (
        f"fp32 unique={n_unique_fp32}, bf16 unique={n_unique_bf16}: "
        "expected fp32 to be >1.5x richer"
    )


def test_recompute_logits_fp32_pure_function() -> None:
    """Lower-level function works with raw (h, W, b) — no model object."""
    h = torch.randn(5, 4)
    w = torch.randn(7, 4)
    b = torch.randn(7)

    logits = recompute_logits_fp32_from_weights(h.bfloat16(), w.bfloat16(), b.bfloat16())

    assert logits.dtype == torch.float32
    assert logits.shape == (5, 7)
    # Sanity: it really applied the bias.
    logits_no_bias = recompute_logits_fp32_from_weights(h.bfloat16(), w.bfloat16(), None)
    assert not torch.allclose(logits, logits_no_bias)


def test_margins_from_logits_handcalc() -> None:
    """logits = [[3, 1, -2], [0, 5, 5]] → margins = [2, 0], top=[0, 1 or 2], runner=other.

    The second row has a tie; topk's tie-breaking returns the lower index first,
    so top=1, runner=2 (or vice versa depending on backend); margin must be 0.
    """
    logits = torch.tensor([[3.0, 1.0, -2.0], [0.0, 5.0, 5.0]])
    margins, top, runner = margins_from_logits(logits)

    assert margins[0] == 2.0
    assert margins[1] == 0.0
    assert top[0] == 0
    assert runner[0] == 1  # second-largest is 1 (logit=1)
    # Second row: top1 and runner-up share value 5, indices {1, 2}; both must appear.
    assert {int(top[1]), int(runner[1])} == {1, 2}


def test_margins_from_logits_returns_correct_dtypes() -> None:
    logits = torch.randn(10, 20)
    margins, top, runner = margins_from_logits(logits)
    assert margins.dtype == np.float64
    assert top.dtype == np.int64
    assert runner.dtype == np.int64
    assert margins.shape == (10,)
    assert top.shape == (10,)
    assert runner.shape == (10,)
