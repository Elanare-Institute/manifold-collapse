"""Fake HF-like models for unit testing without downloading real weights.

The src/ functions are designed to accept any nn.Module exposing a `.lm_head.weight`
attribute (or `.embed_out.weight` for Pythia-style). These fakes let us check
analytic identities (handcalc margins, decomposition equality) without VRAM.
"""

from __future__ import annotations

import torch


class FakeLMHead(torch.nn.Module):
    """Minimal stand-in for HF lm_head: exposes `.weight` and optional `.bias`."""

    def __init__(self, weight: torch.Tensor, bias: torch.Tensor | None = None) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(weight, requires_grad=False)
        if bias is not None:
            self.bias = torch.nn.Parameter(bias, requires_grad=False)
        else:
            self.bias = None  # type: ignore[assignment]


class FakeLMHeadModel(torch.nn.Module):
    """Holds a FakeLMHead at `.lm_head` (mimics GPT-2/OPT layout)."""

    def __init__(self, weight: torch.Tensor, bias: torch.Tensor | None = None) -> None:
        super().__init__()
        self.lm_head = FakeLMHead(weight, bias)


class FakeEmbedOutModel(torch.nn.Module):
    """Holds a FakeLMHead at `.embed_out` (mimics Pythia layout)."""

    def __init__(self, weight: torch.Tensor, bias: torch.Tensor | None = None) -> None:
        super().__init__()
        self.embed_out = FakeLMHead(weight, bias)


class DummyTokenizer:
    """Whitespace-tokenizer stand-in used by Exp 3 unit tests.

    Mimics just enough of the HF tokenizer surface for ``_compose_context``:
      - ``__call__(text, add_special_tokens=False) -> {"input_ids": list[int]}``
      - ``decode(ids) -> str``

    Tokens are mapped to integers by hashing within a fixed vocab; collisions
    are fine because the tests check positions (``needle_start``), not the
    actual token ids.
    """

    def __init__(self, vocab_size: int = 1024) -> None:
        self.vocab_size = vocab_size

    def _encode(self, text: str) -> list[int]:
        return [(hash(tok) % (self.vocab_size - 1)) + 1 for tok in text.split()]

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict:
        return {"input_ids": self._encode(text)}

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        # The Exp 3 tests do not rely on round-trip equality, so we return a
        # placeholder string per id. Long enough to round-trip the count.
        return " ".join(f"t{int(i)}" for i in ids)
