"""Tests for src/constraints.py.

We use the GPT-2 tokenizer (small download, cached by HF). Tests focus on
``inject_constraints`` only; the conflict measures require a full model and
are exercised in Phase 2.
"""

from __future__ import annotations

import pytest
from src.constants import CONSTRAINT_PAIRS
from src.constraints import inject_constraints


@pytest.fixture(scope="module")
def gpt2_tokenizer():
    pytest.importorskip("transformers")
    from transformers import GPT2TokenizerFast  # type: ignore[import-untyped]

    try:
        return GPT2TokenizerFast.from_pretrained("gpt2")
    except Exception as exc:  # network failure → skip
        pytest.skip(f"gpt2 tokenizer unavailable: {exc}")


def test_inject_constraints_empty_system_returns_passage_only(gpt2_tokenizer) -> None:
    passage = "The quick brown fox jumps over the lazy dog."
    ids, needle = inject_constraints(gpt2_tokenizer, passage, system_prompt="")
    assert ids.shape[0] == 1
    assert ids.dtype.is_floating_point is False
    # Empty system → all positions are needle.
    assert needle == list(range(ids.shape[1]))


def test_inject_constraints_prepends_system_prompt(gpt2_tokenizer) -> None:
    """Adding a non-empty system prompt must lengthen the encoding."""
    passage = "The quick brown fox jumps over the lazy dog."
    sys_prompt = "You are a helpful technical assistant. Always respond in valid JSON format."
    ids_plain, _ = inject_constraints(gpt2_tokenizer, passage, system_prompt="")
    ids_with, needle = inject_constraints(gpt2_tokenizer, passage, system_prompt=sys_prompt)
    assert ids_with.shape[1] > ids_plain.shape[1]
    # needle positions point into the back of the encoded sequence.
    assert needle[-1] == ids_with.shape[1] - 1
    assert needle[0] > 0


def test_inject_constraints_respects_max_length(gpt2_tokenizer) -> None:
    long_passage = "word " * 5000
    ids, _ = inject_constraints(
        gpt2_tokenizer,
        long_passage,
        system_prompt="prefix",
        max_length=128,
    )
    assert ids.shape[1] <= 128


def test_constraint_pairs_levels_are_unique() -> None:
    """The constants table must be well-formed for downstream experiments."""
    levels = [c["level"] for c in CONSTRAINT_PAIRS]
    assert levels == sorted(levels)
    assert len(set(levels)) == len(levels)
    names = [c["name"] for c in CONSTRAINT_PAIRS]
    assert len(set(names)) == len(names)
    assert CONSTRAINT_PAIRS[0]["level"] == 0
    assert CONSTRAINT_PAIRS[0]["system"] == ""
