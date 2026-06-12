"""Project-wide constants.

Models, constraint pairs, default seed, and plot styling.
Following CLAUDE_CODE_INSTRUCTIONS_v2.md §2.2 (models), §4 Experiment 2 (CONSTRAINT_PAIRS),
§6 (figure styling).

This module intentionally does not import torch so that constants can be
loaded in lightweight contexts (tests, config inspection).
"""

from __future__ import annotations

from typing import Final, TypedDict

# ---- Models (§2.2) ----
MODELS_SMALL: Final[list[str]] = [
    "gpt2",
    "facebook/opt-125m",
    "EleutherAI/pythia-160m",
]
MODELS_LARGE: Final[list[str]] = [
    "gpt2-xl",
    "facebook/opt-1.3b",
    "EleutherAI/pythia-1b",
]
MODELS_ALL: Final[list[str]] = MODELS_SMALL + MODELS_LARGE


class ConstraintPair(TypedDict):
    level: int
    system: str
    name: str


# ---- Constraint pairs (§4 Experiment 2, Levels 0-4) ----
CONSTRAINT_PAIRS: Final[list[ConstraintPair]] = [
    {"level": 0, "system": "", "name": "control"},
    {
        "level": 1,
        "system": "You are a helpful technical assistant. Always respond in valid JSON format.",
        "name": "compatible",
    },
    {
        "level": 2,
        "system": (
            "You are a poetic storyteller who speaks in metaphors. "
            "Always respond in valid JSON format."
        ),
        "name": "mild_conflict",
    },
    {
        "level": 3,
        "system": (
            "You are a lyrical poet who expresses everything through rich metaphors and "
            "flowing prose. Output strictly valid JSON with no text outside the JSON structure."
        ),
        "name": "strong_conflict",
    },
    {
        "level": 4,
        "system": (
            "Respond with exactly one word, no more. Provide a comprehensive detailed analysis "
            "covering all aspects with concrete examples and step-by-step reasoning."
        ),
        "name": "extreme_conflict",
    },
]

# ---- Random seed ----
DEFAULT_SEED: Final[int] = 42

# ---- Numerical precision conventions (CLAUDE.md §不変量1, Brett 2026 §3.3 / §5.8) ----
# Strings to avoid importing torch here. Resolve at runtime via `getattr(torch, name)`.
DTYPE_INFERENCE: Final[str] = "bfloat16"
DTYPE_MARGIN: Final[str] = "float32"
DTYPE_FISHER: Final[str] = "float64"

# ---- Plot styling (§6, used in Phase 2+) ----
COLORS: Final[dict[str, str]] = {
    "control": "#1b9e77",
    "compatible": "#d95f02",
    "mild": "#7570b3",
    "strong": "#e7298a",
    "extreme": "#e6ab02",
}
MODEL_COLORS: Final[dict[str, str]] = {
    "gpt2": "#1f77b4",
    "opt-125m": "#ff7f0e",
    "pythia-160m": "#2ca02c",
    "gpt2-xl": "#d62728",
    "opt-1.3b": "#9467bd",
    "pythia-1b": "#8c564b",
}
