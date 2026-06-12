"""Common CLI scaffolding for exp1–8.

The collection / analysis split mirrors §7 of the spec:
  python experiments/expN.py --models all --output data/raw/expN/
  python experiments/expN.py --analyze --input data/raw/expN/ --figures figures/
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

from src.constants import DEFAULT_SEED, MODELS_ALL, MODELS_LARGE, MODELS_SMALL


@dataclass
class ExpArgs:
    models: list[str]
    output: Path | None
    analyze: bool
    input: Path | None
    figures: Path | None
    seed: int
    dev: bool
    # Phase 2B: per-experiment overrides. ``None`` means "use the script default".
    passages: int | None = None
    max_length: int | None = None
    batch_size: int | None = None


def _resolve_models(specs: list[str]) -> list[str]:
    """Accept either a single keyword/CSV string or multiple positional names.

    Examples:
        ["all"] → MODELS_ALL
        ["small"] → MODELS_SMALL
        ["gpt2,facebook/opt-125m"] → ["gpt2", "facebook/opt-125m"]
        ["gpt2", "facebook/opt-125m"] → ["gpt2", "facebook/opt-125m"]
    """
    if len(specs) == 1:
        single = specs[0]
        if single == "all":
            return MODELS_ALL
        if single == "small":
            return MODELS_SMALL
        if single == "large":
            return MODELS_LARGE
        return [m.strip() for m in single.split(",") if m.strip()]
    # Multiple tokens after --models → treat each as an explicit model id.
    return [m.strip() for m in specs if m.strip()]


def parse_common_args(description: str) -> ExpArgs:
    """Parse the standard argument set used by every experiment script."""
    p = argparse.ArgumentParser(description=description)
    p.add_argument(
        "--models",
        nargs="+",
        default=["all"],
        help=(
            "'all' | 'small' | 'large' | comma-separated HuggingFace IDs | "
            "space-separated HF IDs"
        ),
    )
    p.add_argument(
        "--output",
        type=Path,
        default=None,
        help="raw output directory (jsonl + config.json)",
    )
    p.add_argument(
        "--analyze",
        action="store_true",
        help="analysis mode: read --input, write --figures",
    )
    p.add_argument("--input", type=Path, default=None)
    p.add_argument("--figures", type=Path, default=None)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument(
        "--dev",
        action="store_true",
        help="dev mode: small models + few samples (faster smoke test)",
    )
    p.add_argument(
        "--passages",
        type=int,
        default=None,
        help="number of passages to sample (None → script default)",
    )
    p.add_argument(
        "--max-length",
        type=int,
        default=None,
        help="needle length in tokens (None → script default)",
    )
    p.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="forward-pass batch size (None → script default)",
    )
    args = p.parse_args()

    return ExpArgs(
        models=_resolve_models(args.models),
        output=args.output,
        analyze=args.analyze,
        input=args.input,
        figures=args.figures,
        seed=args.seed,
        dev=args.dev,
        passages=args.passages,
        max_length=args.max_length,
        batch_size=args.batch_size,
    )
