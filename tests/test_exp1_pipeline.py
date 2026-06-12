"""Tests for the Experiment 1 pipeline.

Data-independent tests run in CI. Tests requiring real HF models or matplotlib
PDF rendering are tagged ``slow`` and skipped by default.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import torch
from experiments._helpers import (
    HiddenStateBatch,
    safe_model_name,
    stack_layer_points,
)
from experiments.exp1_baseline import (
    EXP1_N_BINS,
    EXP1_R2_THRESHOLD,
    _completed_record_keys,
    _load_all_records,
    _make_jsonl_sink,
    _measure_final_layer_geometry,
    _measure_intrinsic_dim_per_layer,
    _print_summary_table,
    _render_eta_loglog,
    _render_hourglass,
)

from tests._fakes import FakeLMHeadModel

# ---------------------------------------------------------------------------
# Stage 1: pure helpers
# ---------------------------------------------------------------------------


def test_safe_model_name_handles_hf_slash() -> None:
    assert safe_model_name("gpt2") == "gpt2"
    assert safe_model_name("facebook/opt-125m") == "facebook__opt-125m"
    assert safe_model_name("EleutherAI/pythia-160m") == "EleutherAI__pythia-160m"


def test_stack_layer_points_concatenates_across_passages() -> None:
    h0_p1 = torch.zeros(5, 4)
    h1_p1 = torch.ones(5, 4)
    h0_p2 = torch.zeros(5, 4)
    h1_p2 = torch.ones(5, 4) * 2.0
    batches = [
        HiddenStateBatch(
            hidden_states=(h0_p1, h1_p1),
            token_ids=torch.zeros(5, dtype=torch.long),
            passage_idx=0,
        ),
        HiddenStateBatch(
            hidden_states=(h0_p2, h1_p2),
            token_ids=torch.zeros(5, dtype=torch.long),
            passage_idx=1,
        ),
    ]
    stacked = stack_layer_points(batches, layer_idx=1)
    assert stacked.shape == (10, 4)
    assert stacked.dtype == np.float32
    np.testing.assert_allclose(stacked[:5], 1.0)
    np.testing.assert_allclose(stacked[5:], 2.0)


def test_stack_layer_points_handles_unequal_passage_lengths() -> None:
    h_p1 = torch.full((3, 4), 1.0)
    h_p2 = torch.full((7, 4), 2.0)
    batches = [
        HiddenStateBatch(
            hidden_states=(h_p1,), token_ids=torch.zeros(3, dtype=torch.long), passage_idx=0
        ),
        HiddenStateBatch(
            hidden_states=(h_p2,), token_ids=torch.zeros(7, dtype=torch.long), passage_idx=1
        ),
    ]
    stacked = stack_layer_points(batches, layer_idx=0)
    assert stacked.shape == (10, 4)


# ---------------------------------------------------------------------------
# Stage 3: jsonl streaming + resume
# ---------------------------------------------------------------------------


def test_completed_record_keys_resume(tmp_path: Path) -> None:
    p = tmp_path / "m.jsonl"
    p.write_text(
        '{"kind": "intrinsic_dim", "model": "x", "layer": 0, "twonn": 5.0}\n'
        '{"kind": "expressibility_gap", "model": "x", "layer": -1, "slope": 1.0}\n'
    )
    keys = _completed_record_keys(p)
    assert ("intrinsic_dim", 0) in keys
    assert ("expressibility_gap", -1) in keys
    assert len(keys) == 2


def test_jsonl_sink_skips_already_done(tmp_path: Path) -> None:
    p = tmp_path / "m.jsonl"
    sink = _make_jsonl_sink(p, already_done={("intrinsic_dim", 0)})
    sink({"kind": "intrinsic_dim", "model": "x", "layer": 0, "twonn": 5.0})  # skipped
    sink({"kind": "intrinsic_dim", "model": "x", "layer": 1, "twonn": 6.0})  # written
    lines = p.read_text().splitlines()
    assert len(lines) == 1
    written = json.loads(lines[0])
    assert written["layer"] == 1
    assert "done_at" in written  # sink stamped a timestamp


def test_jsonl_sink_appends_for_new_keys(tmp_path: Path) -> None:
    p = tmp_path / "m.jsonl"
    sink = _make_jsonl_sink(p, already_done=set())
    sink({"kind": "intrinsic_dim", "model": "x", "layer": 0, "twonn": 5.0})
    sink({"kind": "intrinsic_dim", "model": "x", "layer": 1, "twonn": 6.0})
    sink({"kind": "intrinsic_dim", "model": "x", "layer": 0, "twonn": 99.0})  # dedup
    lines = p.read_text().splitlines()
    assert len(lines) == 2


# ---------------------------------------------------------------------------
# Stage 4: measurement orchestration with FakeLMHeadModel
# ---------------------------------------------------------------------------


@dataclass
class _StubBundle:
    """Minimal substitute for ModelBundle in measurement-only tests."""

    name: str
    model: torch.nn.Module
    n_layers: int
    hidden_dim: int
    vocab_size: int


def test_measure_intrinsic_dim_per_layer_emits_one_record_per_layer() -> None:
    rng = np.random.default_rng(0)
    n, d = 80, 6
    n_layers = 3
    layers = tuple(
        torch.from_numpy(rng.standard_normal((n, d)).astype(np.float32))
        for _ in range(n_layers + 1)
    )
    batches = [
        HiddenStateBatch(
            hidden_states=layers,
            token_ids=torch.zeros(n, dtype=torch.long),
            passage_idx=0,
        )
    ]
    bundle = _StubBundle(
        name="fake",
        model=FakeLMHeadModel(torch.from_numpy(rng.standard_normal((20, d)).astype(np.float32))),
        n_layers=n_layers,
        hidden_dim=d,
        vocab_size=20,
    )

    records: list[dict] = []
    _measure_intrinsic_dim_per_layer(bundle, batches, records.append)
    assert len(records) == n_layers + 1
    for layer_idx, rec in enumerate(records):
        assert rec["kind"] == "intrinsic_dim"
        assert rec["layer"] == layer_idx
        assert rec["n_points"] == n
        assert isinstance(rec["twonn"], float)
        assert isinstance(rec["mle"], float)


def test_measure_final_layer_geometry_emits_full_metric_set() -> None:
    """Synthetic hidden states → all five final-layer kinds appear; eta gap fits."""
    rng = np.random.default_rng(42)
    n, d, V = 200, 8, 50
    h = rng.standard_normal((n, d)).astype(np.float32)
    W = rng.standard_normal((V, d)).astype(np.float32)
    fake_model = FakeLMHeadModel(torch.from_numpy(W))

    batches = [
        HiddenStateBatch(
            hidden_states=(torch.zeros(n, d), torch.from_numpy(h)),
            token_ids=torch.zeros(n, dtype=torch.long),
            passage_idx=0,
        )
    ]
    bundle = _StubBundle(
        name="fake", model=fake_model, n_layers=1, hidden_dim=d, vocab_size=V
    )

    records: list[dict] = []
    _measure_final_layer_geometry(bundle, batches, seed=42, dev=True, sink=records.append)

    kinds = {r["kind"] for r in records}
    assert {
        "margin_distribution",
        "margin_gradient",
        "expressibility_gap",
        "curvature",
        "fisher_restricted",
    } == kinds

    eta_rec = next(r for r in records if r["kind"] == "expressibility_gap")
    assert len(eta_rec["epsilons"]) == EXP1_N_BINS
    assert len(eta_rec["eta"]) == EXP1_N_BINS
    assert eta_rec["fit_range"] == [0.01, 0.5]
    # Random Gaussian hidden states do not give a clean Theorem 10.5 fit but
    # the regression must still produce a finite R² and slope.
    assert np.isfinite(eta_rec["r_squared"])
    assert np.isfinite(eta_rec["slope"])


# ---------------------------------------------------------------------------
# Stage 6-7: analysis loaders + figure smoke
# ---------------------------------------------------------------------------


def _write_synthetic_jsonl(model_dir: Path, model_name: str, n_layers: int = 3) -> None:
    """Helper to create a minimal measurements.jsonl for figure smoke tests."""
    model_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for layer in range(n_layers + 1):
        records.append(
            {
                "kind": "intrinsic_dim",
                "model": model_name,
                "layer": layer,
                "twonn": 5.0 + 0.5 * layer,
                "mle": 4.8 + 0.5 * layer,
                "n_points": 100,
            }
        )
    rng = np.random.default_rng(0)
    epsilons = np.logspace(-3, 0, 50).tolist()
    eta = np.clip(rng.uniform(0.0, 1.0, 50), 1e-6, None).tolist()
    records.append(
        {
            "kind": "expressibility_gap",
            "model": model_name,
            "layer": -1,
            "n_bins": 50,
            "fit_range": [0.01, 0.5],
            "epsilons": epsilons,
            "eta": sorted(eta),
            "slope": 0.998,
            "intercept": -0.013,
            "r_squared": 0.9998,
        }
    )
    path = model_dir / "measurements.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n")


def test_load_all_records_buckets_per_model(tmp_path: Path) -> None:
    _write_synthetic_jsonl(tmp_path / "gpt2", "gpt2", n_layers=3)
    _write_synthetic_jsonl(tmp_path / "facebook__opt-125m", "facebook/opt-125m", n_layers=3)
    per_model = _load_all_records(tmp_path)
    assert set(per_model.keys()) == {"gpt2", "facebook/opt-125m"}
    for model_data in per_model.values():
        assert len(model_data["intrinsic_dim"]) == 4
        assert "expressibility_gap" in model_data


def test_print_summary_table_runs_without_error(tmp_path: Path, capsys) -> None:
    _write_synthetic_jsonl(tmp_path / "gpt2", "gpt2", n_layers=3)
    per_model = _load_all_records(tmp_path)
    _print_summary_table(per_model)
    out = capsys.readouterr().out
    assert "Mabrok / Brett baseline reproduction" in out
    assert "gpt2" in out
    assert str(EXP1_R2_THRESHOLD) in out
    # Synthetic R²=0.9998 → STRICT_OK label
    assert "STRICT_OK" in out


def test_render_figures_smoke(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    _write_synthetic_jsonl(tmp_path / "gpt2", "gpt2", n_layers=3)
    per_model = _load_all_records(tmp_path)
    out_a = tmp_path / "hourglass.pdf"
    out_b = tmp_path / "eta_loglog.pdf"
    _render_hourglass(per_model, out_a)
    _render_eta_loglog(per_model, out_b)
    assert out_a.exists()
    assert out_a.stat().st_size > 1000
    assert out_b.exists()
    assert out_b.stat().st_size > 1000


# ---------------------------------------------------------------------------
# slow: end-to-end with a real model
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_gpt2_smoke_5_passages(tmp_path: Path) -> None:
    pytest.importorskip("transformers")
    pytest.importorskip("datasets")
    from experiments.exp1_baseline import _process_model

    device = torch.device("cpu")  # CI safety
    _process_model(
        model_name="gpt2",
        output_dir=tmp_path,
        seed=42,
        dev=True,
        device=device,
    )
    measurements = list(
        json.loads(line) for line in (tmp_path / "gpt2" / "measurements.jsonl").read_text().splitlines()
    )
    eta = next(r for r in measurements if r["kind"] == "expressibility_gap")
    # dev mode is small (5 passages × 32 tokens) so we relax R² to 0.95.
    assert eta["r_squared"] > 0.95
