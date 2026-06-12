"""Tests for src/utils.py.

Verifies seed determinism, lm_head fallback chain, and bf16→fp32 promotion.
"""

from __future__ import annotations

import torch
from src.utils import (
    get_lm_head_bias,
    get_lm_head_weight,
    log_softmax_stable,
    read_jsonl,
    set_global_seed,
    softmax_from_logits,
    write_jsonl,
)

from tests._fakes import FakeEmbedOutModel, FakeLMHeadModel


def test_set_global_seed_makes_torch_deterministic() -> None:
    set_global_seed(42)
    a = torch.randn(5)
    set_global_seed(42)
    b = torch.randn(5)
    assert torch.equal(a, b)


def test_get_lm_head_weight_from_lm_head() -> None:
    w = torch.randn(10, 4)
    model = FakeLMHeadModel(w)
    assert torch.equal(get_lm_head_weight(model), w)


def test_get_lm_head_weight_falls_back_to_embed_out() -> None:
    """Pythia-style: only `embed_out` is present."""
    w = torch.randn(10, 4)
    model = FakeEmbedOutModel(w)
    assert torch.equal(get_lm_head_weight(model), w)


def test_get_lm_head_bias_returns_none_when_absent() -> None:
    model = FakeLMHeadModel(torch.randn(10, 4))
    assert get_lm_head_bias(model) is None


def test_get_lm_head_bias_returns_bias_when_present() -> None:
    bias = torch.randn(10)
    model = FakeLMHeadModel(torch.randn(10, 4), bias=bias)
    out = get_lm_head_bias(model)
    assert out is not None
    assert torch.equal(out, bias)


def test_log_softmax_stable_promotes_bf16_to_fp32() -> None:
    logits_bf16 = torch.randn(3, 5).bfloat16()
    out = log_softmax_stable(logits_bf16, dim=-1)
    assert out.dtype == torch.float32


def test_log_softmax_stable_preserves_fp32() -> None:
    logits = torch.randn(3, 5)
    out = log_softmax_stable(logits, dim=-1)
    assert out.dtype == torch.float32


def test_softmax_sums_to_one() -> None:
    logits = torch.randn(4, 7)
    p = softmax_from_logits(logits, dim=-1)
    assert torch.allclose(p.sum(dim=-1), torch.ones(4), atol=1e-6)


def test_jsonl_roundtrip(tmp_path) -> None:
    records = [{"a": 1, "b": "x"}, {"a": 2, "b": "y"}]
    path = tmp_path / "out.jsonl"
    write_jsonl(path, records)
    loaded = list(read_jsonl(path))
    assert loaded == records


def test_jsonl_append(tmp_path) -> None:
    path = tmp_path / "stream.jsonl"
    write_jsonl(path, [{"i": 1}])
    write_jsonl(path, [{"i": 2}], append=True)
    assert list(read_jsonl(path)) == [{"i": 1}, {"i": 2}]
