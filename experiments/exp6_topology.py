"""Experiment 6: persistent homology of latent topology.

Following CLAUDE_CODE_INSTRUCTIONS_v2.md §4 Experiment 6 and Fay et al.
(ICLR 2026, arXiv:2505.20435). Tracks H₀ across constraint levels to
distinguish Navigation / Collapse / Fragmentation phases.

Requires the [topology] extra: ``uv sync --extra topology``.

Status: SKELETON ONLY (Phase 1). Reads Exp 2 outputs.
"""

from __future__ import annotations

import sys

from experiments._cli import ExpArgs, parse_common_args


def run_collection(args: ExpArgs) -> None:
    raise NotImplementedError("Phase 2: implement persistent homology of Exp 2 hidden states")


def run_analysis(args: ExpArgs) -> None:
    raise NotImplementedError("Phase 2: implement topology analysis (Figure 8)")


def main() -> int:
    args = parse_common_args(__doc__ or "")
    if args.analyze:
        run_analysis(args)
    else:
        run_collection(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
