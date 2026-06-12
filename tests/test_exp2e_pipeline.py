"""Phase 2E pipeline tests: density helper, observed-β join, figure smoke."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from experiments.exp2e_coarea import (
    EXP2E_DELTA_THRESHOLD,
    _density_count_below_median,
    _join_observed_beta,
    _render_fig_beta_consistency,
    _render_fig_coarea_density,
)


def test_density_count_below_median_handles_uniform() -> None:
    """For continuous samples, ~half lie strictly below the median."""
    rng = np.random.default_rng(0)
    margins = rng.uniform(0.0, 1.0, size=10_000)
    n = _density_count_below_median(margins)
    assert abs(n - 5_000) < 200  # within 2% of n/2


def test_density_count_below_median_handles_empty() -> None:
    assert _density_count_below_median(np.array([], dtype=np.float64)) == 0


def test_join_observed_beta_attaches_phase2c_columns(tmp_path) -> None:
    """Inner-join over (model, level) populates observed_β + Δβ + consistent."""
    bootstrap = tmp_path / "slope_bootstrap.csv"
    pd.DataFrame([
        {
            "model": "gpt2", "safe_name": "gpt2", "level": 0, "name": "control",
            "n_margins": 1800, "n_boot": 1000, "ci_excludes_one": False,
            "slope_median": 1.02, "slope_mean": 1.02, "slope_std": 0.02,
            "slope_p2_5": 0.98, "slope_p97_5": 1.06, "n_failed": 0,
        },
        {
            "model": "gpt2", "safe_name": "gpt2", "level": 4, "name": "extreme_conflict",
            "n_margins": 1800, "n_boot": 1000, "ci_excludes_one": True,
            "slope_median": 0.81, "slope_mean": 0.81, "slope_std": 0.04,
            "slope_p2_5": 0.73, "slope_p97_5": 0.90, "n_failed": 0,
        },
    ]).to_csv(bootstrap, index=False)

    summary_rows = [
        {
            "model": "gpt2", "safe_name": "gpt2", "level": 0, "name": "control",
            "n_total": 1800, "n_below_median": 900,
            "density_concentration_ratio": 1.0,
            "alpha_fit": 0.0, "log_C": 0.0, "r_squared_coarea": 0.5,
            "predicted_beta": 1.0,
        },
        {
            "model": "gpt2", "safe_name": "gpt2", "level": 4, "name": "extreme_conflict",
            "n_total": 1800, "n_below_median": 1200,
            "density_concentration_ratio": 1.33,
            "alpha_fit": 0.18, "log_C": 0.0, "r_squared_coarea": 0.95,
            "predicted_beta": 0.82,
        },
    ]
    df = _join_observed_beta(summary_rows, bootstrap)
    assert {"observed_beta", "delta_beta", "consistent", "ci_excludes_one"} <= set(df.columns)
    # control cell: observed 1.02 vs predicted 1.0 → Δβ ≈ 0.02 → consistent
    row0 = df[df.level == 0].iloc[0]
    assert abs(float(row0["delta_beta"]) - 0.02) < 1e-9
    assert bool(row0["consistent"]) is True
    assert bool(row0["ci_excludes_one"]) is False
    # extreme cell: observed 0.81 vs predicted 0.82 → Δβ ≈ -0.01 → consistent
    row4 = df[df.level == 4].iloc[0]
    assert abs(float(row4["delta_beta"]) - (-0.01)) < 1e-9
    assert bool(row4["consistent"]) is True
    assert bool(row4["ci_excludes_one"]) is True


def test_join_observed_beta_warns_when_bootstrap_missing(tmp_path, capsys) -> None:
    summary_rows = [{
        "model": "gpt2", "safe_name": "gpt2", "level": 0, "name": "control",
        "n_total": 100, "n_below_median": 50,
        "density_concentration_ratio": 1.0,
        "alpha_fit": 0.0, "log_C": 0.0, "r_squared_coarea": 0.0,
        "predicted_beta": 1.0,
    }]
    df = _join_observed_beta(summary_rows, tmp_path / "missing.csv")
    captured = capsys.readouterr()
    assert "missing" in captured.err
    assert df["observed_beta"].isna().all()
    assert bool(df["ci_excludes_one"].iloc[0]) is False


def test_render_fig_coarea_density_smoke(tmp_path) -> None:
    pytest.importorskip("matplotlib")
    rng = np.random.default_rng(0)
    table_rows = []
    summary_rows = []
    for model, level in (("gpt2", 4), ("facebook/opt-125m", 3)):
        s = np.logspace(-3, 0, 50)
        a = np.maximum(2.0 * s ** -0.2 + rng.normal(0, 0.02, 50), 1e-6)
        for i, (sc, ah) in enumerate(zip(s, a, strict=True)):
            table_rows.append({
                "model": model, "safe_name": model.replace("/", "__"),
                "level": level,
                "name": ["control", "compatible", "mild_conflict",
                         "strong_conflict", "extreme_conflict"][level],
                "bin_idx": i, "s_center": float(sc), "A_hat": float(ah),
                "count": 100, "n_total": 1800,
            })
        summary_rows.append({
            "model": model, "safe_name": model.replace("/", "__"),
            "level": level,
            "name": ["control", "compatible", "mild_conflict",
                     "strong_conflict", "extreme_conflict"][level],
            "alpha_fit": 0.2, "log_C": np.log(2.0), "r_squared_coarea": 0.97,
            "predicted_beta": 0.8,
        })
    table_df = pd.DataFrame(table_rows)
    summary_df = pd.DataFrame(summary_rows)
    out = tmp_path / "fig_coarea_density.pdf"
    _render_fig_coarea_density(
        table_df, summary_df, out,
        featured=(("gpt2", 4), ("facebook/opt-125m", 3)),
    )
    assert out.exists()
    assert out.stat().st_size > 1000


def test_render_fig_beta_consistency_smoke(tmp_path) -> None:
    pytest.importorskip("matplotlib")
    rows = []
    for model in ("gpt2", "facebook/opt-125m"):
        for level in range(5):
            base = 1.0 - 0.05 * level
            ci_flag = level == 4
            rows.append({
                "model": model, "safe_name": model.replace("/", "__"),
                "level": level,
                "name": ["control", "compatible", "mild_conflict",
                         "strong_conflict", "extreme_conflict"][level],
                "alpha_fit": 0.05 * level, "log_C": 0.0,
                "r_squared_coarea": 0.95,
                "predicted_beta": 1.0 - 0.05 * level,
                "observed_beta": base + (0.05 if ci_flag else 0.01),
                "observed_beta_p2_5": base - 0.05,
                "observed_beta_p97_5": base + 0.05,
                "ci_excludes_one": ci_flag,
                "delta_beta": 0.05 if ci_flag else 0.01,
                "consistent": True,
            })
    df = pd.DataFrame(rows)
    out = tmp_path / "fig_beta_consistency.pdf"
    _render_fig_beta_consistency(df, out)
    assert out.exists()
    assert out.stat().st_size > 1000
    # Sanity: delta threshold imported and matches expected
    assert pytest.approx(0.1) == EXP2E_DELTA_THRESHOLD
