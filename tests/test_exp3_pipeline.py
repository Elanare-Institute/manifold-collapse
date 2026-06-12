"""Phase 2C task 6 (Exp 3) tests: context-length needle composition + figure smoke."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from experiments.exp3_context_length import (
    _compose_context,
    _load_all_exp3_records,
    _render_fig6,
)

from tests._fakes import DummyTokenizer


def test_compose_context_beginning_keeps_needle_at_index_zero() -> None:
    tokenizer = DummyTokenizer()
    ids, start, n_used = _compose_context(
        tokenizer, "needle word here",
        haystack_text="x " * 10,
        needle_position="beginning",
        needle_n_tokens=3,
        max_length=64,
    )
    assert start == 0
    assert n_used == 3
    assert ids.shape == (1, 3 + 10)


def test_compose_context_middle_places_needle_at_half_haystack() -> None:
    tokenizer = DummyTokenizer()
    ids, start, n_used = _compose_context(
        tokenizer, "alpha beta",
        haystack_text="x " * 10,
        needle_position="middle",
        needle_n_tokens=2,
        max_length=64,
    )
    assert start == 10 // 2  # haystack length 10, mid = 5
    assert n_used == 2
    assert ids.shape == (1, 12)


def test_compose_context_end_places_needle_after_haystack() -> None:
    tokenizer = DummyTokenizer()
    ids, start, n_used = _compose_context(
        tokenizer, "alpha beta gamma delta",
        haystack_text="x " * 7,
        needle_position="end",
        needle_n_tokens=4,
        max_length=64,
    )
    assert start == 7
    assert n_used == 4
    assert ids.shape == (1, 11)


def test_compose_context_respects_max_length() -> None:
    tokenizer = DummyTokenizer()
    ids, start, n_used = _compose_context(
        tokenizer, "n " * 60,
        haystack_text="x " * 100,
        needle_position="end",
        needle_n_tokens=60,
        max_length=64,
    )
    assert ids.shape[1] <= 64
    # haystack_budget = 64 − 60 = 4; needle starts after the 4 haystack tokens.
    assert start == 4
    assert n_used == 60


def test_compose_context_unknown_position_raises() -> None:
    tokenizer = DummyTokenizer()
    with pytest.raises(ValueError, match="needle_position"):
        _compose_context(
            tokenizer, "n", haystack_text="x x", needle_position="left",
            needle_n_tokens=1, max_length=64,
        )


def test_load_all_exp3_records_returns_empty_for_missing_dir(tmp_path: Path) -> None:
    df = _load_all_exp3_records(tmp_path / "nope")
    assert df.empty


def test_render_fig6_smoke(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    rows = []
    for model in ("gpt2", "facebook/opt-125m", "EleutherAI/pythia-160m"):
        for pos in ("beginning", "middle", "end"):
            for haystack in (0, 100, 250, 500, 800):
                rows.append({
                    "model": model,
                    "needle_position": pos,
                    "haystack_len": haystack,
                    "passage_idx": 0,
                    "margin_median": 1.0 - 0.0001 * haystack,
                })
    df = pd.DataFrame(rows)
    out = tmp_path / "fig6.pdf"
    _render_fig6(df, out)
    assert out.exists()
    assert out.stat().st_size > 1000
