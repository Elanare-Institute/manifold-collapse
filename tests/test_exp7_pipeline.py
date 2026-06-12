"""Tests for Experiment 7 (mid-layer ambiguity) pipeline."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import torch
from experiments.exp7_midlayer_ambiguity import (
    _load_all_exp7_records,
    _measure_layer_spearman,
    _print_summary_table,
    _render_fig9_layer_spearman,
)
from src.precision import recompute_margins_fp32
from src.voronoi import compute_voronoi_margins

from tests._fakes import FakeLMHeadModel


@dataclass
class _StubBundle:
    name: str
    model: torch.nn.Module
    n_layers: int
    hidden_dim: int
    vocab_size: int


# ---------------------------------------------------------------------------
# Sanity: virtual margin at layer L matches the canonical Voronoi margin
# ---------------------------------------------------------------------------


def test_virtual_margin_at_final_layer_matches_voronoi_margin() -> None:
    rng = np.random.default_rng(0)
    n, d, V = 50, 8, 30
    h = rng.standard_normal((n, d)).astype(np.float32)
    W = rng.standard_normal((V, d)).astype(np.float32)
    fake = FakeLMHeadModel(torch.from_numpy(W))
    margins_voronoi, _, _ = compute_voronoi_margins(fake, torch.from_numpy(h))
    _, logits = recompute_margins_fp32(fake, torch.from_numpy(h))
    top2 = torch.topk(logits, k=2, dim=-1)
    virtual = (top2.values[:, 0] - top2.values[:, 1]).cpu().double().numpy()
    np.testing.assert_allclose(margins_voronoi, virtual, rtol=1e-6)


# ---------------------------------------------------------------------------
# _measure_layer_spearman: synthetic .npz → finite ρ in [-1, 1]
# ---------------------------------------------------------------------------


def _make_synthetic_npz(tmp_path: Path, n_pass: int, needle_n: int, d: int,
                        n_layers: int, V: int, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    arrays: dict[str, np.ndarray] = {}
    for layer in range(n_layers + 1):
        arrays[f"layer_{layer}"] = (
            rng.standard_normal((n_pass, needle_n, d)).astype(np.float16)
        )
    arrays["token_ids"] = rng.integers(0, V, (n_pass, needle_n)).astype(np.int32)
    arrays["needle_starts"] = np.zeros(n_pass, dtype=np.int32)
    arrays["needle_lengths"] = np.full(n_pass, needle_n, dtype=np.int32)
    path = tmp_path / "h.npz"
    np.savez(path, **arrays)
    return path


def test_ce_margin_spearman_returns_finite_value_in_range(tmp_path: Path) -> None:
    n_pass, needle_n, d, V, n_layers = 4, 10, 8, 30, 3
    npz_path = _make_synthetic_npz(tmp_path, n_pass, needle_n, d, n_layers, V)
    data = np.load(npz_path)
    rng = np.random.default_rng(1)
    fake = FakeLMHeadModel(
        torch.from_numpy(rng.standard_normal((V, d)).astype(np.float32))
    )
    bundle = _StubBundle(
        name="fake", model=fake, n_layers=n_layers, hidden_dim=d, vocab_size=V
    )
    records: list[dict] = []
    _measure_layer_spearman(bundle, data, level=2, layer=1, sink=records.append)
    assert len(records) == 1
    rec = records[0]
    assert rec["kind"] == "ce_margin_spearman"
    assert rec["level"] == 2
    assert rec["layer"] == 1
    assert rec["n"] == n_pass * (needle_n - 1)
    if rec["rho"] == rec["rho"]:  # NaN check
        assert -1.0 <= rec["rho"] <= 1.0


def test_ce_margin_spearman_handles_short_needle(tmp_path: Path) -> None:
    """needle_lengths < 2 must not crash; ρ becomes NaN if all passages are short."""
    n_pass, needle_n, d, V = 2, 3, 4, 10
    rng = np.random.default_rng(0)
    arrays = {
        "layer_0": rng.standard_normal((n_pass, needle_n, d)).astype(np.float16),
        "token_ids": rng.integers(0, V, (n_pass, needle_n)).astype(np.int32),
        "needle_starts": np.zeros(n_pass, dtype=np.int32),
        "needle_lengths": np.array([1, 1], dtype=np.int32),
    }
    path = tmp_path / "h.npz"
    np.savez(path, **arrays)
    data = np.load(path)
    fake = FakeLMHeadModel(
        torch.from_numpy(rng.standard_normal((V, d)).astype(np.float32))
    )
    bundle = _StubBundle(name="fake", model=fake, n_layers=0, hidden_dim=d, vocab_size=V)
    records: list[dict] = []
    _measure_layer_spearman(bundle, data, level=0, layer=0, sink=records.append)
    assert records[0]["n"] == 0
    assert records[0]["rho"] != records[0]["rho"]  # NaN


# ---------------------------------------------------------------------------
# _load_all_exp7_records & _render_fig9_smoke
# ---------------------------------------------------------------------------


def _write_exp7_jsonl(model_dir: Path, model_name: str, n_layers: int = 3) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    records = []
    for level in range(5):
        for layer in range(n_layers + 1):
            records.append({
                "kind": "ce_margin_spearman",
                "model": model_name,
                "level": level,
                "layer": layer,
                "n": 100,
                "rho": float(rng.uniform(-0.5, 0.5)),
                "virtual_margin_p50": 1.0,
                "ce_p50": 3.0,
            })
    (model_dir / "measurements.jsonl").write_text(
        "\n".join(json.dumps(r) for r in records) + "\n"
    )


def test_load_all_exp7_records_groups_by_level_and_layer(tmp_path: Path) -> None:
    _write_exp7_jsonl(tmp_path / "gpt2", "gpt2", n_layers=3)
    per_model = _load_all_exp7_records(tmp_path)
    assert "gpt2" in per_model
    assert set(per_model["gpt2"].keys()) == {0, 1, 2, 3, 4}
    for recs in per_model["gpt2"].values():
        assert len(recs) == 4  # n_layers + 1
        assert recs == sorted(recs, key=lambda r: r["layer"])


def test_render_fig9_smoke(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    _write_exp7_jsonl(tmp_path / "gpt2", "gpt2")
    per_model = _load_all_exp7_records(tmp_path)
    out = tmp_path / "fig9.pdf"
    _render_fig9_layer_spearman(per_model, out)
    assert out.exists()
    assert out.stat().st_size > 1000


def test_print_summary_table_runs(tmp_path: Path, capsys) -> None:
    _write_exp7_jsonl(tmp_path / "gpt2", "gpt2")
    per_model = _load_all_exp7_records(tmp_path)
    _print_summary_table(per_model)
    out = capsys.readouterr().out
    assert "mid-layer ambiguity" in out
    assert "gpt2" in out
