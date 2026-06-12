"""Phase 2C task 3: Brett (2026) ambiguity regime width per constraint level.

Reads ``data/raw/exp7/{model}/measurements.jsonl`` (Spearman ρ per layer) and
summarises, for each (model, level), the layer range with ρ < 0 — the
"ambiguity regime" of Brett (2026) §4.3, here measured under constraint
conflict.

Output:
  data/processed/ambiguity_width.csv
  figures/fig9b/ambiguity_width.pdf
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from src.constants import CONSTRAINT_PAIRS, MODEL_COLORS
from src.utils import set_global_seed

from experiments._cli import ExpArgs, parse_common_args
from experiments.exp2_constraint_conflict import _apply_paper_rcparams, _short_name
from experiments.exp7_midlayer_ambiguity import _load_all_exp7_records

# ---------------------------------------------------------------------------
# Pure helper
# ---------------------------------------------------------------------------


def compute_ambiguity_width(rho_by_layer: dict[int, float]) -> dict[str, float]:
    """Summarise the layers with ρ < 0.

    Returns:
        ``shallowest`` (min layer with ρ<0, -1 if none),
        ``deepest`` (max layer with ρ<0, -1 if none),
        ``width`` (count of layers with ρ<0),
        ``normalized_width`` (= width / n_layers),
        ``n_layers`` (= max layer index + 1).
    """
    if not rho_by_layer:
        return {
            "shallowest": -1,
            "deepest": -1,
            "width": 0,
            "normalized_width": 0.0,
            "n_layers": 0,
        }
    negative = sorted(
        layer for layer, rho in rho_by_layer.items()
        if np.isfinite(rho) and rho < 0.0
    )
    n_layers = max(rho_by_layer) + 1
    if not negative:
        return {
            "shallowest": -1,
            "deepest": -1,
            "width": 0,
            "normalized_width": 0.0,
            "n_layers": int(n_layers),
        }
    return {
        "shallowest": int(negative[0]),
        "deepest": int(negative[-1]),
        "width": int(len(negative)),
        "normalized_width": float(len(negative) / n_layers),
        "n_layers": int(n_layers),
    }


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------


def _grid_dims(n_models: int) -> tuple[int, int]:
    rows = 1 if n_models <= 3 else 2
    cols = min(3, max(1, n_models)) if n_models <= 3 else 3
    return rows, cols


def _render_ambiguity_width(df: pd.DataFrame, out: Path) -> None:
    import matplotlib.pyplot as plt

    models = list(df["model"].drop_duplicates())
    rows, cols = _grid_dims(len(models))
    fig, axes = plt.subplots(rows, cols, figsize=(11, 6.5), squeeze=False)
    axes_flat = list(axes.flat)
    for ax, model in zip(axes_flat, models, strict=False):
        sub = df[df.model == model].sort_values("level")
        x = sub.level.to_numpy(dtype=float)
        ax.bar(
            x - 0.2, sub.width, width=0.4,
            color=MODEL_COLORS.get(_short_name(model), "tab:blue"),
            label="# layers ρ<0",
        )
        ax2 = ax.twinx()
        ax2.bar(
            x + 0.2, sub.normalized_width, width=0.4,
            color="tab:orange", alpha=0.5, label="normalized width",
        )
        ax.set_xticks(range(5))
        ax.set_xticklabels(
            [c["name"] for c in CONSTRAINT_PAIRS],
            rotation=30, ha="right", fontsize=7,
        )
        ax.set_ylabel("# layers with ρ<0")
        ax2.set_ylabel("normalized width", color="tab:orange")
        ax.set_title(_short_name(model))
        ax.grid(True, alpha=0.3, axis="y")
    for ax in axes_flat[len(models):]:
        ax.set_visible(False)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, format="pdf")
    plt.close(fig)


def _print_summary(df: pd.DataFrame) -> None:
    print()
    print("=== Phase 2C task 3: Brett (2026) ambiguity regime width ===")
    cols = ["model", "level", "name", "n_layers", "shallowest",
            "deepest", "width", "normalized_width"]
    with pd.option_context(
        "display.max_rows", None,
        "display.width", 140,
        "display.float_format", lambda v: f"{v:>9.4f}",
    ):
        print(df[cols].sort_values(["model", "level"]).to_string(index=False))
    print()
    valid = df[(df.width > 0)]
    if len(valid) > 1:
        rho, p = spearmanr(valid["level"].to_numpy(), valid["width"].to_numpy())
        print(f"[exp2c-ambiguity-width] Spearman(level, width) across all "
              f"(model, level) pairs with width>0: ρ={rho:.3f} (p={p:.4g})")
    print()


# ---------------------------------------------------------------------------
# CLI orchestration
# ---------------------------------------------------------------------------


def run_analysis(args: ExpArgs) -> None:
    set_global_seed(args.seed)
    input_dir = args.input or Path("data/raw/exp7")
    out_dir = (args.output or Path("data/processed")).resolve()
    fig_dir = args.figures or Path("figures/fig9b")
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    per_model = _load_all_exp7_records(input_dir)
    if not per_model:
        print(f"[exp2c-ambiguity-width] no exp7 data found under {input_dir}",
              file=sys.stderr)
        return

    rows: list[dict[str, Any]] = []
    for model_name, by_level in per_model.items():
        if args.models and model_name not in args.models:
            continue
        safe = model_name.replace("/", "__")
        for level in sorted(by_level):
            recs = by_level[level]
            rho_by_layer = {int(r["layer"]): float(r["rho"]) for r in recs}
            summary = compute_ambiguity_width(rho_by_layer)
            rows.append({
                "model": model_name,
                "safe_name": safe,
                "level": level,
                "name": CONSTRAINT_PAIRS[level]["name"],
                **summary,
            })

    df = pd.DataFrame(rows)
    csv_path = out_dir / "ambiguity_width.csv"
    df.to_csv(csv_path, index=False)
    print(f"[exp2c-ambiguity-width] wrote {csv_path}")

    _apply_paper_rcparams()
    fig_path = fig_dir / "ambiguity_width.pdf"
    _render_ambiguity_width(df, fig_path)
    print(f"[exp2c-ambiguity-width] wrote {fig_path}")

    _print_summary(df)


def main() -> int:
    args = parse_common_args(__doc__ or "")
    run_analysis(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
