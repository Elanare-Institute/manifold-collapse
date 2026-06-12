"""Tests for Exp 4 (λ tracking) and Exp 5 (curvature divergence) wrappers.

Both scripts only delegate to Exp 2's analysis helpers; the tests below
verify the expected output files appear when given a synthetic Exp 2 jsonl.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from experiments._cli import ExpArgs
from experiments.exp2_constraint_conflict import _load_all_exp2_records
from experiments.exp4_lambda_tracking import (
    run_analysis as exp4_run_analysis,
)
from experiments.exp4_lambda_tracking import (
    run_collection as exp4_run_collection,
)
from experiments.exp5_curvature_divergence import (
    run_analysis as exp5_run_analysis,
)
from experiments.exp5_curvature_divergence import (
    run_collection as exp5_run_collection,
)
from src.constants import CONSTRAINT_PAIRS


def _exp_args(input_dir: Path, figures_dir: Path) -> ExpArgs:
    return ExpArgs(
        models=[],
        output=None,
        analyze=True,
        input=input_dir,
        figures=figures_dir,
        seed=42,
        dev=False,
        passages=None,
        max_length=None,
        batch_size=None,
    )


def _write_exp2_jsonl(model_dir: Path, model_name: str) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    records = []
    for lvl in range(5):
        records.append({
            "kind": "margin_gradient", "model": model_name, "level": lvl,
            "n": 100, "p5": 0.5 - 0.1 * lvl, "p50": 1.0, "p95": 2.0,
            "lambda_estimate": 0.5 - 0.1 * lvl, "min": 0.4 - 0.1 * lvl,
        })
        records.append({
            "kind": "curvature", "model": model_name, "level": lvl,
            "k_neighbors": 20, "n_subsample": 100,
            "p5": 0.01, "p25": 0.02, "p50": 0.05 * (lvl + 1),
            "p75": 0.1, "p95": 0.2, "mean": 0.06, "std": 0.02,
        })
        records.append({
            "kind": "expressibility_gap", "model": model_name, "level": lvl,
            "n_bins": 50, "fit_range": [0.01, 0.5],
            "epsilons": np.logspace(-3, 0, 50).tolist(),
            "eta": sorted(rng.uniform(1e-3, 1.0, 50).tolist()),
            "slope": 1.0, "intercept": 0.0, "r_squared": 0.999,
        })
    (model_dir / "measurements.jsonl").write_text(
        "\n".join(json.dumps(r) for r in records) + "\n"
    )


def test_exp4_run_collection_is_no_op(capsys) -> None:
    exp4_run_collection(_exp_args(Path("/nope"), Path("/nope")))
    captured = capsys.readouterr()
    assert "no collection step" in captured.err


def test_exp4_renders_fig3(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    _write_exp2_jsonl(tmp_path / "exp2" / "gpt2", "gpt2")
    figures_dir = tmp_path / "figures"
    exp4_run_analysis(_exp_args(tmp_path / "exp2", figures_dir))
    out = figures_dir / "fig3_lambda_vs_level.pdf"
    assert out.exists()
    assert out.stat().st_size > 1000


def test_exp5_run_collection_is_no_op(capsys) -> None:
    exp5_run_collection(_exp_args(Path("/nope"), Path("/nope")))
    captured = capsys.readouterr()
    assert "no collection step" in captured.err


def test_exp5_renders_fig5(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    _write_exp2_jsonl(tmp_path / "exp2" / "gpt2", "gpt2")
    figures_dir = tmp_path / "figures"
    exp5_run_analysis(_exp_args(tmp_path / "exp2", figures_dir))
    out = figures_dir / "fig5_curvature.pdf"
    assert out.exists()
    assert out.stat().st_size > 1000


def test_load_all_exp2_records_handles_missing_kinds(tmp_path: Path) -> None:
    """If only margin_gradient is present, _load_all_exp2_records still returns the level."""
    _write_exp2_jsonl(tmp_path / "gpt2", "gpt2")
    per_model = _load_all_exp2_records(tmp_path)
    assert "gpt2" in per_model
    assert all(lvl in per_model["gpt2"] for lvl in range(5))
    # constraint pair names look right.
    assert CONSTRAINT_PAIRS[0]["name"] == "control"
