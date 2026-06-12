"""Phase 2C task 1: margin distribution summary table.

Reads Phase 2B outputs (``data/raw/exp2/``), recomputes the full ``[1800]``
margin array per (model, level), and writes a long-format CSV plus a heatmap
of z-scored statistics. KS test compares each conflict level against the
control (level 0).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from src.utils import get_device, set_global_seed

from experiments._cli import ExpArgs, parse_common_args
from experiments.exp2_constraint_conflict import _apply_paper_rcparams
from experiments.exp2c_common import (
    iter_exp2_npz,
    load_lm_head_only,
    margins_from_npz_view,
)

DEFAULT_HISTOGRAM_BINS = 64

# Metrics that go into the heatmap (in display order).
HEATMAP_METRICS: tuple[str, ...] = (
    "mean",
    "median",
    "p5",
    "p95",
    "Pr_lt_0_5",
    "Pr_lt_0_1",
    "distribution_entropy",
    "ks_statistic_vs_control",
)


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------


def compute_margin_summary(
    margins: np.ndarray, n_bins: int = DEFAULT_HISTOGRAM_BINS
) -> dict[str, float]:
    """Return per-distribution summary statistics including a discrete entropy.

    The entropy is computed on a histogram over ``log10(max(m, 1e-12))`` so the
    metric is scale-invariant under multiplicative reweighting of the margins.
    """
    m = np.asarray(margins, dtype=np.float64)
    if m.size == 0:
        nan = float("nan")
        return {k: nan for k in (
            "mean", "median", "p5", "p25", "p75", "p95",
            "Pr_lt_0_5", "Pr_lt_0_1", "distribution_entropy",
        )} | {"n": 0}
    log_m = np.log10(np.clip(m, 1e-12, None))
    hist, _ = np.histogram(log_m, bins=n_bins, density=True)
    if hist.sum() > 0:
        p = hist / hist.sum()
        p_pos = p[p > 0]
        H = float(-(p_pos * np.log(p_pos)).sum())
    else:
        H = 0.0
    return {
        "mean": float(np.mean(m)),
        "median": float(np.median(m)),
        "p5": float(np.percentile(m, 5)),
        "p25": float(np.percentile(m, 25)),
        "p75": float(np.percentile(m, 75)),
        "p95": float(np.percentile(m, 95)),
        "Pr_lt_0_5": float(np.mean(m < 0.5)),
        "Pr_lt_0_1": float(np.mean(m < 0.1)),
        "distribution_entropy": H,
        "n": int(m.size),
    }


def compute_ks_vs_control(
    margins_by_level: dict[int, np.ndarray],
) -> dict[int, tuple[float, float]]:
    """KS-2-sample (level k vs level 0) for k=0..max. Level 0 returns (0.0, 1.0)."""
    if 0 not in margins_by_level:
        raise KeyError("control level (0) is required for KS test")
    control = margins_by_level[0]
    out: dict[int, tuple[float, float]] = {0: (0.0, 1.0)}
    for lvl, m in margins_by_level.items():
        if lvl == 0:
            continue
        if m.size == 0 or control.size == 0:
            out[lvl] = (float("nan"), float("nan"))
            continue
        stat, pval = ks_2samp(control, m)
        out[lvl] = (float(stat), float(pval))
    return out


def _row(model_name: str, safe_name: str, level: int, name: str,
         metric: str, value: float) -> dict[str, Any]:
    return {
        "model": model_name,
        "safe_name": safe_name,
        "level": level,
        "name": name,
        "metric": metric,
        "value": value,
    }


# ---------------------------------------------------------------------------
# Heatmap rendering
# ---------------------------------------------------------------------------


def _render_margin_stats_heatmap(df: pd.DataFrame, out: Path) -> None:
    import matplotlib.pyplot as plt

    pivot = (
        df[df.metric.isin(HEATMAP_METRICS)]
        .pivot_table(index=["model", "name"], columns="metric", values="value")
        .reindex(columns=list(HEATMAP_METRICS))
    )
    if pivot.empty:
        return
    std = pivot.std(axis=0).replace(0, 1.0)
    z = (pivot - pivot.mean(axis=0)) / std

    fig, ax = plt.subplots(figsize=(8, max(4, 0.32 * len(z.index) + 1)))
    im = ax.imshow(z.values, cmap="RdBu_r", vmin=-2, vmax=2, aspect="auto")
    ax.set_xticks(range(len(z.columns)))
    ax.set_xticklabels(z.columns, rotation=30, ha="right", fontsize=8)
    ax.set_yticks(range(len(z.index)))
    ax.set_yticklabels(
        [f"{m.split('/')[-1]} / {n}" for m, n in z.index], fontsize=7
    )
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("z-score within metric", fontsize=8)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, format="pdf")
    plt.close(fig)


def _print_summary(df: pd.DataFrame) -> None:
    print()
    print("=== Phase 2C task 1: margin distribution summary ===")
    pivot = df.pivot_table(
        index=["model", "name"], columns="metric", values="value"
    ).reindex(columns=["median", "Pr_lt_0_5", "Pr_lt_0_1",
                       "distribution_entropy", "ks_statistic_vs_control",
                       "ks_pvalue_vs_control"])
    if not pivot.empty:
        with pd.option_context(
            "display.max_rows", None,
            "display.width", 140,
            "display.float_format", lambda v: f"{v:>9.4f}",
        ):
            print(pivot.to_string())
    print()


# ---------------------------------------------------------------------------
# CLI orchestration
# ---------------------------------------------------------------------------


def run_analysis(args: ExpArgs) -> None:
    set_global_seed(args.seed)
    input_dir = args.input or Path("data/raw/exp2")
    out_dir = (args.output or Path("data/processed")).resolve()
    fig_dir = args.figures or Path("figures/fig2b")
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    device = get_device()

    by_model: dict[str, list] = {}
    for view in iter_exp2_npz(input_dir, models=args.models or None):
        by_model.setdefault(view.model_name, []).append(view)

    if not by_model:
        print(f"[exp2c-margin-table] no exp2 data found under {input_dir}",
              file=sys.stderr)
        return

    rows: list[dict[str, Any]] = []
    for model_name, views in by_model.items():
        print(f"[exp2c-margin-table] {model_name}: loading lm_head", flush=True)
        w, b = load_lm_head_only(model_name, device=device)
        margins_by_level: dict[int, np.ndarray] = {}
        for view in views:
            margins, _, _ = margins_from_npz_view(view, w, b)
            margins_by_level[view.level] = margins
        ks_results = (
            compute_ks_vs_control(margins_by_level) if 0 in margins_by_level else {}
        )
        for view in views:
            summary = compute_margin_summary(margins_by_level[view.level])
            for metric, value in summary.items():
                rows.append(_row(model_name, view.safe_name, view.level,
                                 view.name, metric, float(value)))
            stat, pval = ks_results.get(view.level, (float("nan"), float("nan")))
            rows.append(_row(model_name, view.safe_name, view.level,
                             view.name, "ks_statistic_vs_control", stat))
            rows.append(_row(model_name, view.safe_name, view.level,
                             view.name, "ks_pvalue_vs_control", pval))
        del w, b

    df = pd.DataFrame(rows)
    csv_path = out_dir / "margin_summary_table.csv"
    df.to_csv(csv_path, index=False)
    print(f"[exp2c-margin-table] wrote {csv_path}")

    _apply_paper_rcparams()
    _render_margin_stats_heatmap(df, fig_dir / "margin_stats_heatmap.pdf")
    print(f"[exp2c-margin-table] wrote {fig_dir / 'margin_stats_heatmap.pdf'}")

    _print_summary(df)


def main() -> int:
    args = parse_common_args(__doc__ or "")
    # collection step would be a no-op; we always analyze.
    run_analysis(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
