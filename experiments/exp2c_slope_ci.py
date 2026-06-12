"""Phase 2C task 2 (★ paper-critical figure): slope bootstrap confidence intervals.

For each (model, constraint level) we recompute the full margin set from the
Phase 2B ``.npz`` snapshots, then bootstrap-resample those margins ``n_boot``
times, recomputing the expressibility-gap log-log slope each time. The 95%
CI on the slope is what tells us whether constraint conflict has *significantly*
broken Mabrok's Theorem 10.5 *conclusion* (β = 1 linear scaling).

Interpretation (revised in Phase 2D): ``ci_excludes_one == True`` falsifies the
Theorem 10.5 conclusion for that (model, level) cell, but does *not* in
isolation identify which premise has broken — the result is consistent with,
but not exclusively attributable to, λ → 0. Mabrok's other premises (bounded
second fundamental form, regular tangent space) may also be in violation.
See ``experiments/exp2d_boundary_distance.py`` and
``experiments/exp2d_fisher_eigenvalues.py`` for the disambiguating direct
measurements of d_F and the Fisher eigenvalue spectrum.

CLI note: the existing ``--passages`` flag is repurposed here to mean
``n_boot`` (number of bootstrap iterations). Defaults to 1000.

Output:
  data/processed/slope_bootstrap.csv
  figures/fig4b/slope_bootstrap_ci.pdf
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from src.constants import CONSTRAINT_PAIRS, MODEL_COLORS
from src.utils import get_device, set_global_seed
from src.voronoi import compute_expressibility_gap, loglog_regression

from experiments._cli import ExpArgs, parse_common_args
from experiments.exp2_constraint_conflict import _apply_paper_rcparams, _short_name
from experiments.exp2c_common import (
    iter_exp2_npz,
    load_lm_head_only,
    margins_from_npz_view,
)

DEFAULT_N_BOOT = 1000
DEFAULT_N_BINS = 1000
DEFAULT_FIT_RANGE: tuple[float, float] = (0.01, 0.5)


# ---------------------------------------------------------------------------
# Pure helper
# ---------------------------------------------------------------------------


def bootstrap_slope_ci(
    margins: np.ndarray,
    n_boot: int = DEFAULT_N_BOOT,
    n_bins: int = DEFAULT_N_BINS,
    fit_range: tuple[float, float] = DEFAULT_FIT_RANGE,
    seed: int = 42,
) -> dict[str, float | int]:
    """Bootstrap CI for the log-log slope of η(ε) (Mabrok Theorem 10.5).

    Resamples ``margins`` with replacement ``n_boot`` times. For each draw we
    recompute the expressibility gap and run ``loglog_regression``. Returns the
    median + 95% CI of the resulting slope distribution.

    Returns:
        dict with ``slope_median``, ``slope_mean``, ``slope_std``,
        ``slope_p2_5``, ``slope_p97_5``, ``n_failed`` (samples on which the
        log-log fit could not be evaluated).
    """
    rng = np.random.default_rng(seed)
    n = int(np.asarray(margins).size)
    nan_result: dict[str, float | int] = {
        "slope_median": float("nan"),
        "slope_mean": float("nan"),
        "slope_std": float("nan"),
        "slope_p2_5": float("nan"),
        "slope_p97_5": float("nan"),
        "n_failed": int(n_boot),
    }
    if n < 2:
        return nan_result

    slopes: list[float] = []
    n_failed = 0
    for _ in range(n_boot):
        sample = rng.choice(margins, size=n, replace=True)
        try:
            eps, eta = compute_expressibility_gap(sample, n_bins=n_bins)
            slope, _, _ = loglog_regression(eps, eta, fit_range=fit_range)
        except (ValueError, RuntimeError):
            n_failed += 1
            continue
        if np.isfinite(slope):
            slopes.append(float(slope))
        else:
            n_failed += 1

    if not slopes:
        return nan_result | {"n_failed": int(n_failed or n_boot)}

    arr = np.asarray(slopes, dtype=np.float64)
    return {
        "slope_median": float(np.median(arr)),
        "slope_mean": float(np.mean(arr)),
        "slope_std": float(np.std(arr)),
        "slope_p2_5": float(np.percentile(arr, 2.5)),
        "slope_p97_5": float(np.percentile(arr, 97.5)),
        "n_failed": int(n_failed),
    }


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------


def _grid_dims(n_models: int) -> tuple[int, int]:
    rows = 1 if n_models <= 3 else 2
    cols = min(3, max(1, n_models)) if n_models <= 3 else 3
    return rows, cols


def _render_slope_ci_panels(df: pd.DataFrame, out: Path) -> None:
    import matplotlib.pyplot as plt

    models = list(df["model"].drop_duplicates())
    rows, cols = _grid_dims(len(models))
    fig, axes = plt.subplots(rows, cols, figsize=(11, 6.5), squeeze=False)
    axes_flat = list(axes.flat)
    for ax, model in zip(axes_flat, models, strict=False):
        sub = df[df.model == model].sort_values("level")
        ax.axhspan(0.95, 1.05, alpha=0.15, color="gray",
                   label=r"$\pm$5% tolerance")
        ax.axhline(1.0, color="red", lw=1.0, alpha=0.7,
                   label=r"Mabrok $\beta=1$")
        for _, row in sub.iterrows():
            level = int(row.level)
            median = float(row.slope_median)
            lo = float(row.slope_p2_5)
            hi = float(row.slope_p97_5)
            ci_excludes = bool(row.ci_excludes_one)
            color = "red" if ci_excludes else MODEL_COLORS.get(
                _short_name(model), "tab:blue"
            )
            marker = "X" if ci_excludes else "o"
            yerr = [[max(0.0, median - lo)], [max(0.0, hi - median)]]
            ax.errorbar(
                level, median, yerr=yerr,
                fmt=marker, color=color, capsize=3, markersize=7,
                ecolor=color, elinewidth=1.2,
            )
        ax.set_ylim(0.5, 1.3)
        ax.set_xticks(range(5))
        ax.set_xticklabels(
            [c["name"] for c in CONSTRAINT_PAIRS],
            rotation=30, ha="right", fontsize=7,
        )
        ax.set_ylabel(r"slope $\beta$")
        ax.set_title(_short_name(model))
        ax.grid(True, alpha=0.3)
    for ax in axes_flat[len(models):]:
        ax.set_visible(False)
    handles, labels = axes_flat[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles[:2], labels[:2], loc="lower center", ncols=2,
                   fontsize=8, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, format="pdf")
    plt.close(fig)


def _print_summary(df: pd.DataFrame) -> None:
    print()
    print("=== Phase 2C task 2: slope bootstrap CI (★ paper-critical) ===")
    cols = ["model", "level", "name", "slope_median",
            "slope_p2_5", "slope_p97_5", "ci_excludes_one", "n_failed"]
    with pd.option_context(
        "display.max_rows", None,
        "display.width", 140,
        "display.float_format", lambda v: f"{v:>9.4f}",
    ):
        print(df[cols].sort_values(["model", "level"]).to_string(index=False))
    print()
    flagged = df[df.ci_excludes_one]
    if len(flagged) > 0:
        print(f"[exp2c-slope-ci] {len(flagged)} (model, level) cells have "
              f"95% CI that exclude β = 1.")


# ---------------------------------------------------------------------------
# CLI orchestration
# ---------------------------------------------------------------------------


def run_analysis(args: ExpArgs) -> None:
    set_global_seed(args.seed)
    input_dir = args.input or Path("data/raw/exp2")
    out_dir = (args.output or Path("data/processed")).resolve()
    fig_dir = args.figures or Path("figures/fig4b")
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    device = get_device()

    n_boot = args.passages or DEFAULT_N_BOOT

    by_model: dict[str, list] = {}
    for view in iter_exp2_npz(input_dir, models=args.models or None):
        by_model.setdefault(view.model_name, []).append(view)

    if not by_model:
        print(f"[exp2c-slope-ci] no exp2 data found under {input_dir}",
              file=sys.stderr)
        return

    rows: list[dict[str, Any]] = []
    for model_name, views in by_model.items():
        print(f"[exp2c-slope-ci] {model_name}: loading lm_head", flush=True)
        w, b = load_lm_head_only(model_name, device=device)
        for view in views:
            margins, _, _ = margins_from_npz_view(view, w, b)
            ci = bootstrap_slope_ci(
                margins, n_boot=n_boot, seed=args.seed + view.level,
            )
            ci_excludes_one = bool(
                np.isfinite(ci["slope_p2_5"]) and np.isfinite(ci["slope_p97_5"])
                and not (ci["slope_p2_5"] <= 1.0 <= ci["slope_p97_5"])
            )
            rows.append({
                "model": model_name,
                "safe_name": view.safe_name,
                "level": view.level,
                "name": view.name,
                "n_margins": int(margins.size),
                "n_boot": int(n_boot),
                "ci_excludes_one": ci_excludes_one,
                **ci,
            })
            print(
                f"  level {view.level} ({view.name:>17}): "
                f"β={ci['slope_median']:.3f} "
                f"[{ci['slope_p2_5']:.3f}, {ci['slope_p97_5']:.3f}] "
                f"{'★ excludes 1' if ci_excludes_one else ''}",
                flush=True,
            )
        del w, b

    df = pd.DataFrame(rows)
    csv_path = out_dir / "slope_bootstrap.csv"
    df.to_csv(csv_path, index=False)
    print(f"[exp2c-slope-ci] wrote {csv_path}")

    _apply_paper_rcparams()
    fig_path = fig_dir / "slope_bootstrap_ci.pdf"
    _render_slope_ci_panels(df, fig_path)
    print(f"[exp2c-slope-ci] wrote {fig_path}")

    _print_summary(df)


def main() -> int:
    args = parse_common_args(__doc__ or "")
    run_analysis(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
