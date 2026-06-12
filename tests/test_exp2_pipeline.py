"""Tests for the Experiment 2 (constraint conflict injection) pipeline."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import torch
from experiments._helpers import HiddenStateBatch
from experiments.exp2_constraint_conflict import (
    EXP2_KIND_PER_LEVEL,
    EXP2_N_BINS,
    _level_complete,
    _load_all_exp2_records,
    _measure_level,
    _print_summary_table,
    _render_fig2_margin_violins,
    _render_fig3_lambda_vs_level,
    _render_fig4_eta_loglog_grid,
    _render_fig5_curvature,
    _save_hidden_states_npz,
)
from src.constants import CONSTRAINT_PAIRS

from tests._fakes import FakeLMHeadModel

# ---------------------------------------------------------------------------
# Static schema
# ---------------------------------------------------------------------------


def test_constraint_pairs_has_5_levels() -> None:
    assert len(CONSTRAINT_PAIRS) == 5
    assert [c["level"] for c in CONSTRAINT_PAIRS] == [0, 1, 2, 3, 4]
    assert CONSTRAINT_PAIRS[0]["system"] == ""


def test_kind_per_level_matches_measure_level_outputs() -> None:
    assert set(EXP2_KIND_PER_LEVEL) == {
        "margin_distribution",
        "margin_gradient",
        "expressibility_gap",
        "curvature",
        "token_entropy",
        "tokens",
    }


# ---------------------------------------------------------------------------
# .npz round-trip
# ---------------------------------------------------------------------------


def test_save_hidden_states_npz_roundtrip(tmp_path: Path) -> None:
    n_pass, needle_n, d, n_layers = 3, 5, 8, 2
    rng = np.random.default_rng(0)
    batches = [
        HiddenStateBatch(
            hidden_states=tuple(
                torch.from_numpy(rng.standard_normal((needle_n, d)).astype(np.float32))
                for _ in range(n_layers + 1)
            ),
            token_ids=torch.arange(needle_n, dtype=torch.long),
            passage_idx=i,
            needle_start=4,
        )
        for i in range(n_pass)
    ]
    npz_path = tmp_path / "h.npz"
    _save_hidden_states_npz(batches, npz_path, n_layers)
    data = np.load(npz_path)
    assert data["layer_0"].shape == (n_pass, needle_n, d)
    assert data["layer_2"].shape == (n_pass, needle_n, d)
    assert data["layer_0"].dtype == np.float16
    assert data["token_ids"].shape == (n_pass, needle_n)
    assert (data["needle_starts"] == 4).all()
    assert data["needle_lengths"].tolist() == [needle_n] * n_pass


def test_save_hidden_states_npz_handles_short_passage(tmp_path: Path) -> None:
    """Shorter needles get row-mean padded so the array is rectangular."""
    rng = np.random.default_rng(0)
    d = 4
    h_long = torch.from_numpy(rng.standard_normal((6, d)).astype(np.float32))
    h_short = torch.from_numpy(rng.standard_normal((3, d)).astype(np.float32))
    batches = [
        HiddenStateBatch(
            hidden_states=(h_long,),
            token_ids=torch.arange(6, dtype=torch.long),
            passage_idx=0,
            needle_start=0,
        ),
        HiddenStateBatch(
            hidden_states=(h_short,),
            token_ids=torch.arange(3, dtype=torch.long),
            passage_idx=1,
            needle_start=0,
        ),
    ]
    _save_hidden_states_npz(batches, tmp_path / "h.npz", n_layers=0)
    data = np.load(tmp_path / "h.npz")
    assert data["layer_0"].shape == (2, 6, d)
    assert data["needle_lengths"].tolist() == [6, 3]


# ---------------------------------------------------------------------------
# _measure_level: synthetic FakeLMHead → all 6 record kinds appear
# ---------------------------------------------------------------------------


@dataclass
class _StubBundle:
    name: str
    model: torch.nn.Module
    n_layers: int
    hidden_dim: int
    vocab_size: int


def test_measure_level_emits_six_record_kinds() -> None:
    rng = np.random.default_rng(42)
    n_pass, needle_n, d, V = 3, 25, 8, 50
    h = rng.standard_normal((needle_n, d)).astype(np.float32)
    W = rng.standard_normal((V, d)).astype(np.float32)
    fake = FakeLMHeadModel(torch.from_numpy(W))
    bundle = _StubBundle(name="fake", model=fake, n_layers=1, hidden_dim=d, vocab_size=V)

    batches = [
        HiddenStateBatch(
            hidden_states=(torch.zeros(needle_n, d), torch.from_numpy(h)),
            token_ids=torch.from_numpy(rng.integers(0, V, needle_n).astype(np.int64)),
            passage_idx=i,
            needle_start=0,
        )
        for i in range(n_pass)
    ]

    records: list[dict] = []
    _measure_level(bundle, batches, level=0, level_name="control",
                   sink=records.append, seed=42, curv_subsample=30)

    kinds = {r["kind"] for r in records}
    assert kinds == set(EXP2_KIND_PER_LEVEL)

    eta_rec = next(r for r in records if r["kind"] == "expressibility_gap")
    assert len(eta_rec["epsilons"]) == EXP2_N_BINS
    assert eta_rec["fit_range"] == [0.01, 0.5]

    md = next(r for r in records if r["kind"] == "margin_distribution")
    assert "margins_sample" in md
    assert len(md["margins_sample"]) <= 200

    mg = next(r for r in records if r["kind"] == "margin_gradient")
    assert mg["lambda_estimate"] >= mg["min"]  # p5 >= min by definition


# ---------------------------------------------------------------------------
# _level_complete
# ---------------------------------------------------------------------------


def test_level_complete_requires_all_kinds() -> None:
    done_partial = {("margin_distribution", 0), ("margin_gradient", 0)}
    assert not _level_complete(done_partial, level=0)
    done_full = {(k, 0) for k in EXP2_KIND_PER_LEVEL}
    assert _level_complete(done_full, level=0)
    assert not _level_complete(done_full, level=1)


# ---------------------------------------------------------------------------
# _load_all_exp2_records: synthetic jsonl groups by (model, level, kind)
# ---------------------------------------------------------------------------


def _write_minimal_jsonl(model_dir: Path, model_name: str) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    records = []
    for lvl in range(5):
        records.append({
            "kind": "margin_distribution", "model": model_name, "level": lvl,
            "name": CONSTRAINT_PAIRS[lvl]["name"], "n": 100,
            "mean": 1.0, "median": 0.9, "p5": 0.1, "p25": 0.5,
            "p75": 1.5, "p95": 2.0, "min": 0.05, "max": 3.0,
            "needle_n_total": 100,
            "margins_sample": rng.uniform(0, 1, 100).tolist(),
        })
        records.append({
            "kind": "margin_gradient", "model": model_name, "level": lvl,
            "n": 100, "p5": 0.5 - 0.1 * lvl, "p50": 1.0, "p95": 2.0,
            "lambda_estimate": 0.5 - 0.1 * lvl, "min": 0.4 - 0.1 * lvl,
        })
        records.append({
            "kind": "expressibility_gap", "model": model_name, "level": lvl,
            "n_bins": 50, "fit_range": [0.01, 0.5],
            "epsilons": np.logspace(-3, 0, 50).tolist(),
            "eta": sorted(rng.uniform(1e-3, 1.0, 50).tolist()),
            "slope": 1.0 - 0.05 * lvl, "intercept": 0.0,
            "r_squared": 0.999 - 0.001 * lvl,
        })
        records.append({
            "kind": "curvature", "model": model_name, "level": lvl,
            "k_neighbors": 20, "n_subsample": 100,
            "p5": 0.01, "p25": 0.02, "p50": 0.05 * (lvl + 1),
            "p75": 0.1, "p95": 0.2, "mean": 0.06, "std": 0.02,
        })
        records.append({
            "kind": "token_entropy", "model": model_name, "level": lvl,
            "n": 100, "mean": 2.0, "median": 1.9, "p5": 0.5, "p95": 4.0,
        })
        records.append({
            "kind": "tokens", "model": model_name, "level": lvl,
            "top_tokens": list(range(10)), "runner_up_tokens": list(range(10, 20)),
        })
    (model_dir / "measurements.jsonl").write_text(
        "\n".join(json.dumps(r) for r in records) + "\n"
    )


def test_load_all_exp2_records_groups_by_level(tmp_path: Path) -> None:
    _write_minimal_jsonl(tmp_path / "gpt2", "gpt2")
    _write_minimal_jsonl(tmp_path / "facebook__opt-125m", "facebook/opt-125m")
    per_model = _load_all_exp2_records(tmp_path)
    assert set(per_model.keys()) == {"gpt2", "facebook/opt-125m"}
    for model_data in per_model.values():
        assert set(model_data.keys()) == {0, 1, 2, 3, 4}
        for lvl_data in model_data.values():
            assert set(lvl_data.keys()) >= {
                "margin_distribution", "margin_gradient",
                "expressibility_gap", "curvature", "token_entropy", "tokens",
            }


def test_print_summary_table_runs(tmp_path: Path, capsys) -> None:
    _write_minimal_jsonl(tmp_path / "gpt2", "gpt2")
    per_model = _load_all_exp2_records(tmp_path)
    _print_summary_table(per_model)
    out = capsys.readouterr().out
    assert "constraint conflict" in out
    assert "gpt2" in out
    assert "control" in out
    assert "extreme_conflict" in out


# ---------------------------------------------------------------------------
# Figure smoke (slow because of matplotlib)
# ---------------------------------------------------------------------------


def test_render_fig2_smoke(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    _write_minimal_jsonl(tmp_path / "gpt2", "gpt2")
    per_model = _load_all_exp2_records(tmp_path)
    out = tmp_path / "fig2.pdf"
    _render_fig2_margin_violins(per_model, out)
    assert out.exists()
    assert out.stat().st_size > 1000


def test_render_fig3_smoke(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    _write_minimal_jsonl(tmp_path / "gpt2", "gpt2")
    per_model = _load_all_exp2_records(tmp_path)
    out = tmp_path / "fig3.pdf"
    _render_fig3_lambda_vs_level(per_model, out)
    assert out.exists()
    assert out.stat().st_size > 1000


def test_render_fig4_smoke(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    _write_minimal_jsonl(tmp_path / "gpt2", "gpt2")
    per_model = _load_all_exp2_records(tmp_path)
    out = tmp_path / "fig4.pdf"
    _render_fig4_eta_loglog_grid(per_model, out)
    assert out.exists()
    assert out.stat().st_size > 1000


def test_render_fig5_smoke(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    _write_minimal_jsonl(tmp_path / "gpt2", "gpt2")
    per_model = _load_all_exp2_records(tmp_path)
    out = tmp_path / "fig5.pdf"
    _render_fig5_curvature(per_model, out)
    assert out.exists()
    assert out.stat().st_size > 1000
