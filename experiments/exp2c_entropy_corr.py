"""Phase 2C task 4: per-position entropy–margin Spearman correlation.

For each (model, level) we recompute the per-position next-token entropy and
margin from the Phase 2B ``.npz`` snapshots. A strongly negative ρ would
indicate the usual "high entropy ⇔ small margin" coupling; if ρ rises towards
zero under conflict the relationship between geometric margin and predictive
uncertainty is being eroded.

Output:
  data/processed/entropy_margin_corr.csv
  figures/fig_entropy_margin_corr.pdf
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from src.constants import CONSTRAINT_PAIRS, MODEL_COLORS
from src.utils import get_device, set_global_seed

from experiments._cli import ExpArgs, parse_common_args
from experiments.exp2_constraint_conflict import _apply_paper_rcparams, _short_name
from experiments.exp2c_common import (
    iter_exp2_npz,
    load_lm_head_only,
    stream_per_position_logp,
)

# ---------------------------------------------------------------------------
# Pure helper
# ---------------------------------------------------------------------------


def compute_entropy_margin_corr(
    margins: np.ndarray, entropies: np.ndarray,
) -> dict[str, float]:
    """Spearman ρ(entropy, margin). Returns NaN on degenerate input."""
    m = np.asarray(margins, dtype=np.float64)
    h = np.asarray(entropies, dtype=np.float64)
    if (m.size < 3 or h.size < 3 or m.size != h.size
            or float(np.var(m)) == 0 or float(np.var(h)) == 0):
        return {"n": int(m.size), "spearman_rho": float("nan"),
                "spearman_p": float("nan")}
    rho, p = spearmanr(h, m)
    return {
        "n": int(m.size),
        "spearman_rho": float(rho) if rho == rho else float("nan"),
        "spearman_p": float(p) if p == p else float("nan"),
    }


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------


def _render_entropy_margin_corr(df: pd.DataFrame, out: Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    for model, sub in df.groupby("model"):
        sub = sub.sort_values("level")
        color = MODEL_COLORS.get(_short_name(str(model)), "gray")
        ax.plot(
            sub.level, sub.spearman_rho,
            marker="o", color=color, label=_short_name(str(model)),
        )
    ax.axhline(0, color="black", lw=0.5, alpha=0.5)
    ax.set_xticks(range(5))
    ax.set_xticklabels(
        [c["name"] for c in CONSTRAINT_PAIRS],
        rotation=30, ha="right", fontsize=8,
    )
    ax.set_xlabel("constraint level")
    ax.set_ylabel(r"Spearman $\rho$ (entropy, margin)")
    ax.set_title("Entropy–margin coupling under constraint conflict")
    ax.legend(fontsize=7, loc="best")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, format="pdf")
    plt.close(fig)


def _print_summary(df: pd.DataFrame) -> None:
    print()
    print("=== Phase 2C task 4: entropy–margin Spearman ρ ===")
    cols = ["model", "level", "name", "n", "spearman_rho", "spearman_p"]
    with pd.option_context(
        "display.max_rows", None,
        "display.width", 140,
        "display.float_format", lambda v: f"{v:>10.4g}",
    ):
        print(df[cols].sort_values(["model", "level"]).to_string(index=False))
    print()


# ---------------------------------------------------------------------------
# CLI orchestration
# ---------------------------------------------------------------------------


def run_analysis(args: ExpArgs) -> None:
    set_global_seed(args.seed)
    input_dir = args.input or Path("data/raw/exp2")
    out_dir = (args.output or Path("data/processed")).resolve()
    fig_dir = args.figures or Path("figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    device = get_device()

    by_model: dict[str, list] = {}
    for view in iter_exp2_npz(input_dir, models=args.models or None):
        by_model.setdefault(view.model_name, []).append(view)
    if not by_model:
        print(f"[exp2c-entropy-corr] no exp2 data found under {input_dir}",
              file=sys.stderr)
        return

    rows: list[dict[str, Any]] = []
    for model_name, views in by_model.items():
        print(f"[exp2c-entropy-corr] {model_name}: loading lm_head", flush=True)
        w, b = load_lm_head_only(model_name, device=device)
        for view in views:
            margins, entropies, _ = stream_per_position_logp(view, w, b)
            stats = compute_entropy_margin_corr(margins, entropies)
            rows.append({
                "model": model_name,
                "safe_name": view.safe_name,
                "level": view.level,
                "name": view.name,
                **stats,
            })
            print(
                f"  level {view.level} ({view.name:>17}): "
                f"ρ={stats['spearman_rho']:>+.4f} (n={stats['n']})",
                flush=True,
            )
        del w, b

    df = pd.DataFrame(rows)
    csv_path = out_dir / "entropy_margin_corr.csv"
    df.to_csv(csv_path, index=False)
    print(f"[exp2c-entropy-corr] wrote {csv_path}")

    _apply_paper_rcparams()
    fig_path = fig_dir / "fig_entropy_margin_corr.pdf"
    _render_entropy_margin_corr(df, fig_path)
    print(f"[exp2c-entropy-corr] wrote {fig_path}")

    _print_summary(df)


def main() -> int:
    args = parse_common_args(__doc__ or "")
    run_analysis(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
