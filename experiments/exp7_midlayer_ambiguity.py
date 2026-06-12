"""Experiment 7: mid-layer geometric ambiguity regime under conflict.

Following CLAUDE_CODE_INSTRUCTIONS_v2.md §4 Experiment 7. Extension of
Brett (2026) §4.3.

For each (model, level, layer) we project the layer's needle hidden states
through the model's lm_head in float32 to obtain *virtual* logits, compute the
virtual margin (top-1 − top-2) and the next-token cross-entropy
``-log p(token_{i+1} | h_i)``, then report the Spearman correlation
``ρ(virtual_margin_i, CE_i)`` over all (passage, position) pairs aligned to
length ``needle_n − 1``. ``ρ < 0`` is the spec's "ambiguity regime" signal.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.stats import spearmanr
from src.constants import COLORS, CONSTRAINT_PAIRS
from src.precision import recompute_margins_fp32
from src.utils import get_device, log_softmax_stable, read_jsonl, set_global_seed

from experiments._cli import ExpArgs, parse_common_args
from experiments._helpers import (
    ModelBundle,
    completed_record_keys,
    load_model_bundle_safe,
    make_jsonl_sink,
)
from experiments.exp2_constraint_conflict import (
    _apply_paper_rcparams,
    _short_name,
)

# =====================================================================
# Collection
# =====================================================================


def run_collection(args: ExpArgs) -> None:
    """For each Exp 2 model: walk level_*/hidden_states.npz, project through
    lm_head, compute Spearman(CE, virtual margin) per layer."""
    set_global_seed(args.seed)
    device = get_device()
    input_dir = args.input or Path("data/raw/exp2")
    output_dir = args.output or Path("data/raw/exp7")

    if not input_dir.exists():
        print(f"[exp7] no exp2 input directory at {input_dir}", file=sys.stderr)
        return

    models_filter = set(args.models) if args.models else None

    for model_dir in sorted(input_dir.iterdir()):
        if not model_dir.is_dir():
            continue
        config_path = model_dir / "config.json"
        if not config_path.exists():
            continue
        cfg = json.loads(config_path.read_text())
        model_name = cfg["model_name"]
        if models_filter and model_name not in models_filter:
            continue

        out_model_dir = output_dir / model_dir.name
        out_model_dir.mkdir(parents=True, exist_ok=True)
        measurements = out_model_dir / "measurements.jsonl"
        done = completed_record_keys(measurements, key_fields=("level", "layer"))
        sink = make_jsonl_sink(measurements, done, key_fields=("level", "layer"))

        # Lazy-load: only instantiate the HF model if at least one (level, layer)
        # is missing. Saves the full download if everything's already on disk.
        bundle: ModelBundle | None = None
        actual_device = device
        for level_dir in sorted(model_dir.glob("level_*")):
            level = int(level_dir.name.split("_", 1)[1])
            npz_path = level_dir / "hidden_states.npz"
            if not npz_path.exists():
                continue
            data = np.load(npz_path)
            n_layers = sum(1 for k in data.files if k.startswith("layer_")) - 1
            for layer in range(n_layers + 1):
                if ("ce_margin_spearman", level, layer) in done:
                    continue
                if bundle is None:
                    print(f"[exp7] loading {model_name} on {device}", flush=True)
                    bundle, actual_device = load_model_bundle_safe(
                        model_name, device=device, dtype=torch.bfloat16
                    )
                _measure_layer_spearman(bundle, data, level, layer, sink)
        if bundle is not None:
            del bundle
            if actual_device.type == "mps":
                torch.mps.empty_cache()
            elif actual_device.type == "cuda":
                torch.cuda.empty_cache()


def _measure_layer_spearman(
    bundle: ModelBundle,
    npz_data: Any,
    level: int,
    layer: int,
    sink: Callable[[dict[str, Any]], None],
) -> None:
    """Compute Spearman(virtual_margin, next-token CE) at one (level, layer)."""
    h = npz_data[f"layer_{layer}"]  # [n_pass, needle_n, d] float16
    token_ids = npz_data["token_ids"]  # [n_pass, needle_n] int32
    needle_lengths = (
        npz_data["needle_lengths"]
        if "needle_lengths" in npz_data.files
        else np.full(h.shape[0], h.shape[1], dtype=np.int32)
    )
    n_pass, needle_n, d = h.shape

    # Project ALL needle positions in one shot via fp32 recompute.
    h_t = torch.from_numpy(h.reshape(-1, d).astype(np.float32))
    _, logits = recompute_margins_fp32(bundle.model, h_t)  # [N, V] fp32 cpu

    top2 = torch.topk(logits, k=2, dim=-1)
    virtual_margin = (top2.values[:, 0] - top2.values[:, 1]).cpu().double().numpy()
    virtual_margin = virtual_margin.reshape(n_pass, needle_n)

    log_p = log_softmax_stable(logits, dim=-1).cpu().double().numpy()
    log_p = log_p.reshape(n_pass, needle_n, -1)

    # Per-passage next-token CE: position i predicts token_ids[i+1]; we mask
    # away padded positions using the per-passage real length.
    margin_aligned: list[float] = []
    ce_aligned: list[float] = []
    for p_idx in range(n_pass):
        L_real = int(needle_lengths[p_idx])
        if L_real < 2:
            continue
        ids = token_ids[p_idx, :L_real].astype(np.int64)
        rows = np.arange(L_real - 1)
        ce = -log_p[p_idx, rows, ids[1:]]
        margin_aligned.extend(virtual_margin[p_idx, : L_real - 1].tolist())
        ce_aligned.extend(ce.tolist())

    margin_arr = np.asarray(margin_aligned, dtype=np.float64)
    ce_arr = np.asarray(ce_aligned, dtype=np.float64)
    if margin_arr.size < 2 or float(np.var(margin_arr)) == 0 or float(np.var(ce_arr)) == 0:
        rho = float("nan")
    else:
        rho_value, _ = spearmanr(margin_arr, ce_arr)
        rho = float(rho_value) if rho_value == rho_value else float("nan")

    sink(
        {
            "kind": "ce_margin_spearman",
            "model": bundle.name,
            "level": level,
            "layer": layer,
            "n": int(margin_arr.size),
            "rho": rho,
            "virtual_margin_p50": float(np.median(margin_arr)) if margin_arr.size else float("nan"),
            "ce_p50": float(np.median(ce_arr)) if ce_arr.size else float("nan"),
        }
    )


# =====================================================================
# Analysis
# =====================================================================


def run_analysis(args: ExpArgs) -> None:
    input_dir = args.input or Path("data/raw/exp7")
    figures_dir = args.figures or Path("figures")
    figures_dir.mkdir(parents=True, exist_ok=True)
    _apply_paper_rcparams()
    per_model = _load_all_exp7_records(input_dir)
    if not per_model:
        print(f"[exp7] no measurements found under {input_dir}", file=sys.stderr)
        return
    out = figures_dir / "fig9_midlayer_ambiguity.pdf"
    _render_fig9_layer_spearman(per_model, out)
    _print_summary_table(per_model)
    print(f"[exp7] wrote {out}")


def _load_all_exp7_records(input_dir: Path) -> dict[str, dict[int, list[dict]]]:
    """Map ``model_name → {level → [records sorted by layer]}``."""
    out: dict[str, dict[int, list[dict]]] = {}
    if not input_dir.exists():
        return out
    for model_dir in sorted(input_dir.iterdir()):
        path = model_dir / "measurements.jsonl"
        if not path.exists():
            continue
        records = list(read_jsonl(path))
        if not records:
            continue
        model_name = records[0].get("model", model_dir.name)
        bucket: dict[int, list[dict]] = {}
        for r in records:
            if r["kind"] != "ce_margin_spearman":
                continue
            bucket.setdefault(int(r["level"]), []).append(r)
        for lvl in bucket:
            bucket[lvl].sort(key=lambda r: r["layer"])
        out[model_name] = bucket
    return out


def _level_color(level: int) -> str:
    name = CONSTRAINT_PAIRS[level]["name"]
    short = name.split("_")[0]
    return COLORS.get(short, "gray")


def _render_fig9_layer_spearman(per_model: dict, out_path: Path) -> None:
    import matplotlib.pyplot as plt

    n = max(1, len(per_model))
    rows = 1 if n <= 3 else 2
    cols = min(3, n) if n <= 3 else 3
    fig, axes = plt.subplots(rows, cols, figsize=(11, 6.5), squeeze=False)
    axes_flat = axes.flat
    for ax, (model_name, by_level) in zip(axes_flat, per_model.items(), strict=False):
        L = max(
            (max((r["layer"] for r in recs), default=0) for recs in by_level.values()),
            default=1,
        )
        for level in sorted(by_level):
            recs = by_level[level]
            xs = np.array([r["layer"] for r in recs], dtype=float) / max(L, 1)
            ys = np.array([r["rho"] for r in recs], dtype=float)
            ax.plot(xs, ys, color=_level_color(level), marker="o",
                    markersize=3, label=f"L{level}")
        ax.axhline(0, color="black", lw=0.5, alpha=0.5)
        ax.set_title(_short_name(model_name))
        ax.set_xlabel(r"$\ell / L$")
        ax.set_ylabel(r"Spearman $\rho$ (CE, virtual margin)")
        ax.legend(fontsize=6, loc="lower right")
        ax.grid(True, alpha=0.3)
    for ax in axes_flat:
        if not ax.has_data():
            ax.set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, format="pdf")
    import matplotlib.pyplot as plt

    plt.close(fig)


def _print_summary_table(per_model: dict) -> None:
    print()
    print("=== Experiment 7: mid-layer ambiguity (Spearman ρ) ===")
    header = f"{'model':>30}  {'level':>5}  {'min ρ':>7}  {'argmin ℓ':>8}  {'max ρ':>7}"
    print(header)
    for model_name, by_level in per_model.items():
        for level in sorted(by_level):
            recs = by_level[level]
            rhos = np.array([r["rho"] for r in recs], dtype=float)
            layers = np.array([r["layer"] for r in recs], dtype=int)
            mask = np.isfinite(rhos)
            if not mask.any():
                print(f"{model_name:>30}  {level:>5}  {'nan':>7}  {'-':>8}  {'nan':>7}")
                continue
            argmin = int(layers[mask][np.argmin(rhos[mask])])
            print(
                f"{model_name:>30}  {level:>5}  "
                f"{float(rhos[mask].min()):>7.3f}  {argmin:>8d}  "
                f"{float(rhos[mask].max()):>7.3f}"
            )
    print()


def main() -> int:
    args = parse_common_args(__doc__ or "")
    if args.analyze:
        run_analysis(args)
    else:
        run_collection(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
