"""Phase 2E: empirical coarea density A_C(s) verification of Theorem 1C.

Theorem 1C (Mabrok-Ishibashi singularity decomposition):

    A_C(s) ~ C · s^{-α}    ⟹    η_C(ε) ~ ε^{1-α}    ⟹    β = 1 - α

Phase 2C measured ``β`` directly via η(ε) log-log slope (with bootstrap CI).
Phase 2E measures the *underlying* singularity exponent ``α`` from the empirical
margin density and checks that ``predicted_β = 1 - α`` agrees with the
``observed_β`` from Phase 2C — completing the chain of evidence that β < 1
is driven by the postulated coarea singularity rather than an artefact.

Output:
  data/processed/coarea_table.csv        long format (model, level, bin)
  data/processed/coarea_fit_summary.csv  per-cell α / predicted_β / observed_β
  figures/fig_coarea_density.pdf         3 featured cells (log A vs log s)
  figures/fig_beta_consistency.pdf       observed vs predicted β scatter
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from src.constants import CONSTRAINT_PAIRS, MODEL_COLORS
from src.utils import get_device, set_global_seed
from src.voronoi import estimate_coarea_density, fit_coarea_exponent

from experiments._cli import ExpArgs, parse_common_args
from experiments.exp2_constraint_conflict import _apply_paper_rcparams, _short_name
from experiments.exp2c_common import (
    iter_exp2_npz,
    load_lm_head_only,
    margins_from_npz_view,
)

EXP2E_N_BINS: int = 200
EXP2E_FIT_RANGE: tuple[float, float] = (0.01, 0.5)
EXP2E_DELTA_THRESHOLD: float = 0.1
EXP2E_FEATURED_CELLS: tuple[tuple[str, int], ...] = (
    ("facebook/opt-1.3b", 4),
    ("gpt2", 4),
    ("facebook/opt-125m", 3),
)


def _density_count_below_median(margins: np.ndarray) -> int:
    """Phase 2E task 5: count of points with margin < median.

    A perfectly uniform margin distribution gives ``n // 2``; any value above
    ``n // 2`` indicates left-skew (concentration of mass near the boundary).
    Used together with ``alpha`` to separate sampling-density concentration
    from gradient-norm degeneration.
    """
    m = np.asarray(margins, dtype=np.float64)
    if m.size == 0:
        return 0
    med = float(np.median(m))
    return int((m < med).sum())


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def _render_fig_coarea_density(
    table: pd.DataFrame,
    summary: pd.DataFrame,
    out: Path,
    featured: tuple[tuple[str, int], ...] = EXP2E_FEATURED_CELLS,
) -> None:
    """1×3 panel: log A_hat vs log s with fit line for the featured cells."""
    import matplotlib.pyplot as plt

    n = len(featured)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 4.0), squeeze=False)
    for ax, (model, level) in zip(axes[0], featured, strict=False):
        sub = table[(table.model == model) & (table.level == level)]
        if sub.empty:
            ax.set_visible(False)
            continue
        s = sub["s_center"].to_numpy(dtype=np.float64)
        a = sub["A_hat"].to_numpy(dtype=np.float64)
        mask = a > 0
        color = MODEL_COLORS.get(_short_name(model), "tab:blue")
        ax.scatter(s[mask], a[mask], s=8, color=color, alpha=0.7, label="empirical")

        fit_row = summary[(summary.model == model) & (summary.level == level)]
        if not fit_row.empty:
            alpha = float(fit_row["alpha_fit"].iloc[0])
            log_c = float(fit_row["log_C"].iloc[0])
            r2 = float(fit_row["r_squared_coarea"].iloc[0])
            xs = np.logspace(np.log10(EXP2E_FIT_RANGE[0]), np.log10(EXP2E_FIT_RANGE[1]), 100)
            ys = np.exp(log_c) * xs ** (-alpha)
            ax.plot(
                xs, ys, "k--", lw=1.2,
                label=rf"fit: $\alpha={alpha:.3f}$, $R^2={r2:.3f}$",
            )

        ax.axvspan(*EXP2E_FIT_RANGE, color="grey", alpha=0.07)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(r"margin $s$")
        ax.set_ylabel(r"$\hat A(s)$")
        level_name = CONSTRAINT_PAIRS[level]["name"]
        ax.set_title(f"{_short_name(model)} L{level} ({level_name})")
        ax.grid(True, alpha=0.3, which="both")
        ax.legend(fontsize=7, loc="best")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, format="pdf")
    plt.close(fig)


def _render_fig_beta_consistency(summary: pd.DataFrame, out: Path) -> None:
    """observed_β vs predicted_β scatter with diagonal + ±0.1 grey band."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    valid = summary.dropna(subset=["observed_beta", "predicted_beta"])
    if valid.empty:
        ax.text(
            0.5, 0.5, "no valid (observed_β, predicted_β) cells\n"
            "(slope_bootstrap.csv missing?)",
            ha="center", va="center", transform=ax.transAxes,
        )
        ax.set_axis_off()
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, format="pdf")
        plt.close(fig)
        return

    lo = float(min(valid["observed_beta"].min(), valid["predicted_beta"].min(), 0.0))
    hi = float(max(valid["observed_beta"].max(), valid["predicted_beta"].max(), 1.2))
    pad = 0.05 * (hi - lo)
    lo, hi = lo - pad, hi + pad

    diag = np.array([lo, hi])
    ax.fill_between(
        diag, diag - EXP2E_DELTA_THRESHOLD, diag + EXP2E_DELTA_THRESHOLD,
        color="grey", alpha=0.12, label=rf"$|\Delta\beta|\leq{EXP2E_DELTA_THRESHOLD}$",
    )
    ax.plot(diag, diag, "k-", lw=0.8, alpha=0.6)

    for model in valid["model"].drop_duplicates():
        sub = valid[valid.model == model]
        flag = sub["ci_excludes_one"].astype(bool).to_numpy()
        ok = ~flag
        color = MODEL_COLORS.get(_short_name(model), "tab:gray")
        if ok.any():
            ax.scatter(
                sub["observed_beta"][ok], sub["predicted_beta"][ok],
                s=40, color=color, edgecolor="black", linewidth=0.5,
                label=_short_name(model), zorder=3,
            )
        if flag.any():
            ax.scatter(
                sub["observed_beta"][flag], sub["predicted_beta"][flag],
                s=70, color=color, edgecolor="red", linewidth=1.5,
                marker="o", zorder=4,
            )

    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel(r"observed $\beta$ (Phase 2C bootstrap median)")
    ax.set_ylabel(r"predicted $\beta = 1 - \alpha$ (Phase 2E coarea fit)")
    ax.set_title(r"$\beta$ consistency check (red edge: 95% CI excludes 1)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7, loc="best")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, format="pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Summary printer
# ---------------------------------------------------------------------------


def _print_summary(summary: pd.DataFrame) -> None:
    print()
    print("=== Phase 2E: coarea density singularity α + consistency with observed β ===")
    if summary.empty:
        print("(no rows)")
        return
    cols = [
        "model", "level", "name",
        "alpha_fit", "predicted_beta", "observed_beta",
        "delta_beta", "consistent", "ci_excludes_one",
    ]
    sub = summary[cols].copy()
    with pd.option_context(
        "display.max_rows", None,
        "display.width", 160,
        "display.float_format", lambda v: f"{v:>9.4f}",
    ):
        print(sub.to_string(index=False))
    print()
    valid = summary.dropna(subset=["delta_beta"])
    if not valid.empty:
        n_total = len(valid)
        n_ok = int(valid["consistent"].sum())
        flagged = valid[valid.ci_excludes_one]
        n_flag = len(flagged)
        n_flag_ok = int(flagged["consistent"].sum()) if n_flag else 0
        print(
            f"Theorem 1C verification:  |Δβ|<{EXP2E_DELTA_THRESHOLD} in "
            f"{n_ok}/{n_total} cells  "
            f"(β≠1 cells: {n_flag_ok}/{n_flag} consistent)"
        )
        print(
            f"  mean |Δβ| = {float(valid['delta_beta'].abs().mean()):.4f}, "
            f"max |Δβ| = {float(valid['delta_beta'].abs().max()):.4f}"
        )


# ---------------------------------------------------------------------------
# CLI orchestration
# ---------------------------------------------------------------------------


def _join_observed_beta(
    summary_rows: list[dict[str, Any]],
    bootstrap_csv: Path,
) -> pd.DataFrame:
    """Inner-join coarea summary with Phase 2C slope_bootstrap.csv on (model, level)."""
    df = pd.DataFrame(summary_rows)
    if df.empty:
        return df
    if not bootstrap_csv.exists():
        print(
            f"[exp2e-coarea] WARN: {bootstrap_csv} missing; "
            "observed_β columns left as NaN",
            file=sys.stderr,
        )
        df["observed_beta"] = float("nan")
        df["observed_beta_p2_5"] = float("nan")
        df["observed_beta_p97_5"] = float("nan")
        df["ci_excludes_one"] = False
        df["delta_beta"] = float("nan")
        df["consistent"] = False
        return df
    boot = pd.read_csv(bootstrap_csv)
    keep = boot[[
        "model", "level", "slope_median", "slope_p2_5", "slope_p97_5", "ci_excludes_one",
    ]].rename(columns={
        "slope_median": "observed_beta",
        "slope_p2_5": "observed_beta_p2_5",
        "slope_p97_5": "observed_beta_p97_5",
    })
    merged = df.merge(keep, on=["model", "level"], how="left")
    merged["delta_beta"] = merged["observed_beta"] - merged["predicted_beta"]
    merged["consistent"] = merged["delta_beta"].abs() < EXP2E_DELTA_THRESHOLD
    return merged


def run_analysis(args: ExpArgs) -> None:
    set_global_seed(args.seed)
    input_dir = args.input or Path("data/raw/exp2")
    out_dir = (args.output or Path("data/processed")).resolve()
    fig_dir = args.figures or Path("figures")
    bootstrap_csv = out_dir / "slope_bootstrap.csv"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    device = get_device()

    by_model: dict[str, list] = {}
    for view in iter_exp2_npz(input_dir, models=args.models or None):
        by_model.setdefault(view.model_name, []).append(view)
    if not by_model:
        print(f"[exp2e-coarea] no exp2 data under {input_dir}", file=sys.stderr)
        return

    table_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    for model_name, views in by_model.items():
        print(f"[exp2e-coarea] {model_name}: loading lm_head", flush=True)
        w, b = load_lm_head_only(model_name, device=device)
        for view in views:
            margins, _, _ = margins_from_npz_view(view, w, b)
            n_total = int(margins.size)
            if n_total == 0:
                continue
            try:
                s_centers, a_hat, counts = estimate_coarea_density(
                    margins, n_bins=EXP2E_N_BINS,
                )
            except ValueError as e:
                print(
                    f"  L{view.level} ({view.name:>17}) skipped: {e}",
                    file=sys.stderr, flush=True,
                )
                continue
            for bin_idx, (sc, ah, ct) in enumerate(zip(s_centers, a_hat, counts, strict=True)):
                table_rows.append({
                    "model": model_name,
                    "safe_name": view.safe_name,
                    "level": view.level,
                    "name": view.name,
                    "bin_idx": bin_idx,
                    "s_center": float(sc),
                    "A_hat": float(ah),
                    "count": int(ct),
                    "n_total": n_total,
                })
            try:
                alpha, log_c, r2, predicted_beta = fit_coarea_exponent(
                    s_centers, a_hat, counts=counts, fit_range=EXP2E_FIT_RANGE,
                )
            except ValueError as e:
                print(
                    f"  L{view.level} ({view.name:>17}) fit failed: {e}",
                    file=sys.stderr, flush=True,
                )
                alpha = log_c = r2 = predicted_beta = float("nan")
            n_below = _density_count_below_median(margins)
            half = n_total / 2.0
            density_ratio = n_below / half if half > 0 else float("nan")
            summary_rows.append({
                "model": model_name,
                "safe_name": view.safe_name,
                "level": view.level,
                "name": view.name,
                "n_total": n_total,
                "n_below_median": n_below,
                "density_concentration_ratio": density_ratio,
                "alpha_fit": float(alpha),
                "log_C": float(log_c),
                "r_squared_coarea": float(r2),
                "predicted_beta": float(predicted_beta),
            })
            print(
                f"  L{view.level} ({view.name:>17}) "
                f"α={alpha:.4f} predicted_β={predicted_beta:.4f} "
                f"R²={r2:.4f} n_below_med={n_below}",
                flush=True,
            )
        del w, b

    table_df = pd.DataFrame(table_rows)
    summary_df = _join_observed_beta(summary_rows, bootstrap_csv)

    table_path = out_dir / "coarea_table.csv"
    summary_path = out_dir / "coarea_fit_summary.csv"
    table_df.to_csv(table_path, index=False)
    summary_df.to_csv(summary_path, index=False)
    print(f"[exp2e-coarea] wrote {table_path}")
    print(f"[exp2e-coarea] wrote {summary_path}")

    _apply_paper_rcparams()
    fig_density_path = fig_dir / "fig_coarea_density.pdf"
    fig_beta_path = fig_dir / "fig_beta_consistency.pdf"
    _render_fig_coarea_density(table_df, summary_df, fig_density_path)
    _render_fig_beta_consistency(summary_df, fig_beta_path)
    print(f"[exp2e-coarea] wrote {fig_density_path}")
    print(f"[exp2e-coarea] wrote {fig_beta_path}")

    _print_summary(summary_df)


def main() -> int:
    args = parse_common_args(__doc__ or "")
    run_analysis(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
