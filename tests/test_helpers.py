"""Tests for ``experiments/_helpers.py`` Phase 2B additions.

The HF-tokenizer-dependent tests use ``gpt2`` (small download, cached).
Pure file-IO and dataclass tests need no model.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from experiments._helpers import (
    completed_record_keys,
    make_jsonl_sink,
    truncate_passage_by_tokens,
)


@pytest.fixture(scope="module")
def gpt2_tokenizer():
    pytest.importorskip("transformers")
    from transformers import GPT2TokenizerFast

    try:
        return GPT2TokenizerFast.from_pretrained("gpt2")
    except Exception as exc:
        pytest.skip(f"gpt2 tokenizer unavailable: {exc}")


# ---------------------------------------------------------------------------
# truncate_passage_by_tokens
# ---------------------------------------------------------------------------


def test_truncate_passage_by_tokens_returns_canonical_text(gpt2_tokenizer) -> None:
    text = "The quick brown fox jumps over the lazy dog. " * 50
    canon, n = truncate_passage_by_tokens(gpt2_tokenizer, text, n_tokens=20)
    re_ids = gpt2_tokenizer(canon, add_special_tokens=False)["input_ids"]
    assert n == 20
    assert len(re_ids) == 20


def test_truncate_short_passage_returns_actual_count(gpt2_tokenizer) -> None:
    canon, n = truncate_passage_by_tokens(gpt2_tokenizer, "Hi.", n_tokens=20)
    assert n < 20
    assert n >= 1
    re_ids = gpt2_tokenizer(canon, add_special_tokens=False)["input_ids"]
    assert len(re_ids) == n


# ---------------------------------------------------------------------------
# completed_record_keys / make_jsonl_sink: generic key_fields
# ---------------------------------------------------------------------------


def test_completed_record_keys_default_layer_field(tmp_path: Path) -> None:
    p = tmp_path / "m.jsonl"
    p.write_text(
        '{"kind":"a","layer":0}\n'
        '{"kind":"b","layer":-1}\n'
    )
    keys = completed_record_keys(p)
    assert ("a", 0) in keys
    assert ("b", -1) in keys


def test_completed_record_keys_supports_multi_field_key(tmp_path: Path) -> None:
    p = tmp_path / "m.jsonl"
    p.write_text(
        '{"kind":"foo","level":0,"layer":3}\n'
        '{"kind":"foo","level":1,"layer":3}\n'
        '{"kind":"bar","level":0,"layer":3}\n'
    )
    keys = completed_record_keys(p, key_fields=("level", "layer"))
    assert ("foo", 0, 3) in keys
    assert ("foo", 1, 3) in keys
    assert ("bar", 0, 3) in keys
    assert len(keys) == 3


def test_completed_record_keys_returns_empty_for_missing_file(tmp_path: Path) -> None:
    assert completed_record_keys(tmp_path / "nope.jsonl") == set()


def test_make_jsonl_sink_skips_known_keys(tmp_path: Path) -> None:
    p = tmp_path / "m.jsonl"
    sink = make_jsonl_sink(p, already_done={("a", 0)})
    sink({"kind": "a", "layer": 0})  # skipped
    sink({"kind": "a", "layer": 1})  # written
    lines = p.read_text().splitlines()
    assert len(lines) == 1
    assert '"layer": 1' in lines[0]


def test_make_jsonl_sink_uses_custom_key_fields(tmp_path: Path) -> None:
    p = tmp_path / "m.jsonl"
    sink = make_jsonl_sink(p, already_done=set(), key_fields=("level", "layer"))
    sink({"kind": "x", "level": 0, "layer": 1})
    sink({"kind": "x", "level": 0, "layer": 1})  # dedup
    sink({"kind": "x", "level": 0, "layer": 2})
    sink({"kind": "x", "level": 1, "layer": 1})
    assert len(p.read_text().splitlines()) == 3
