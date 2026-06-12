"""Experiment 5: curvature divergence under constraint conflict.

Following CLAUDE_CODE_INSTRUCTIONS_v2.md §4 Experiment 5.

Like Exp 4 this is a pure analysis script: it reads ``curvature`` and
``margin_gradient`` records from Exp 2 and emits Figure 5.
"""

from __future__ import annotations

import sys
from pathlib import Path

from experiments._cli import ExpArgs, parse_common_args
from experiments.exp2_constraint_conflict import (
    _apply_paper_rcparams,
    _load_all_exp2_records,
    _render_fig5_curvature,
)


def run_collection(args: ExpArgs) -> None:
    print(
        "[exp5] no collection step; reads exp2 jsonl in --analyze mode",
        file=sys.stderr,
        flush=True,
    )


def run_analysis(args: ExpArgs) -> None:
    input_dir = args.input or Path("data/raw/exp2")
    figures_dir = args.figures or Path("figures")
    figures_dir.mkdir(parents=True, exist_ok=True)
    _apply_paper_rcparams()
    per_model = _load_all_exp2_records(input_dir)
    if not per_model:
        print(f"[exp5] no exp2 measurements found under {input_dir}", file=sys.stderr)
        return
    out = figures_dir / "fig5_curvature.pdf"
    _render_fig5_curvature(per_model, out)
    print(f"[exp5] wrote {out}")


def main() -> int:
    args = parse_common_args(__doc__ or "")
    if args.analyze:
        run_analysis(args)
    else:
        run_collection(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
