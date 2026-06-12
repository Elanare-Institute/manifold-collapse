"""Shared experiment helpers (HF model loading, WikiText passages, hidden-state extraction).

Reused by Exp 1–8. Lives outside ``src/`` because functions here have side
effects (HF Hub downloads, dataset caching) that violate the purity contract
of the ``src/`` modules.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from src.utils import read_jsonl, write_jsonl


@dataclass(frozen=True)
class ModelBundle:
    """Loaded HF model + tokenizer + identifying metadata."""

    name: str  # "gpt2"
    safe_name: str  # "gpt2" or "facebook__opt-125m"
    revision: str  # HF Hub commit SHA, or "unknown"
    model: torch.nn.Module  # eval(), bf16, on device
    tokenizer: Any  # PreTrainedTokenizerBase (loose typing for transformers)
    device: torch.device
    dtype_inference: torch.dtype  # torch.bfloat16
    n_layers: int  # transformer block count L
    hidden_dim: int  # d
    vocab_size: int  # V


@dataclass(frozen=True)
class HiddenStateBatch:
    """Per-passage forward-pass result.

    ``hidden_states`` is a tuple of length ``L+1`` (embedding output + L
    transformer block outputs). Each element has shape ``[tokens_used, d]``,
    is float32, and lives on CPU.

    ``needle_start`` is the index where the passage portion of the input begins
    (= 0 when no constraint prefix was prepended). Phase 2B adds this so Exp 2
    callers can slice off the prefix.
    """

    hidden_states: tuple[torch.Tensor, ...]
    token_ids: torch.Tensor  # [tokens_used] int64 on CPU
    passage_idx: int
    needle_start: int = 0


def safe_model_name(name: str) -> str:
    """Translate an HF model id into a filesystem-safe directory name.

    ``"facebook/opt-125m"`` → ``"facebook__opt-125m"``.
    """
    return name.replace("/", "__")


def load_wikitext_passages(
    n_passages: int = 30,
    min_token_count: int = 60,
    seed: int = 42,
) -> list[str]:
    """Sample ``n_passages`` non-empty passages from WikiText-103 validation.

    Uses a whitespace-token length heuristic (``str.split()``) to pre-filter
    short rows; an exact tokenizer-based length check happens later inside
    :func:`extract_hidden_states`.

    A local ``random.Random(seed)`` is used so this function does not pollute
    global RNG state.
    """
    from datasets import load_dataset

    ds = load_dataset("wikitext", "wikitext-103-v1", split="validation")
    candidates = [row["text"] for row in ds if len(row["text"].split()) >= min_token_count]
    rng = random.Random(seed)
    if len(candidates) < n_passages:
        raise RuntimeError(
            f"WikiText-103 has only {len(candidates)} candidates of length ≥ "
            f"{min_token_count}; cannot sample {n_passages}."
        )
    return rng.sample(candidates, n_passages)


def stack_layer_points(
    batches: list[HiddenStateBatch],
    layer_idx: int,
) -> np.ndarray:
    """Concatenate hidden states at a given layer across all passages.

    Returns ``[n_total_tokens, d]`` float32 numpy. Passages truncated below
    the requested length contribute fewer rows; we never pad-up the analysis
    set.
    """
    pieces = [b.hidden_states[layer_idx].numpy() for b in batches]
    stacked = np.concatenate(pieces, axis=0).astype(np.float32, copy=False)
    return np.asarray(stacked, dtype=np.float32)


def iter_layer_arrays(
    batches: list[HiddenStateBatch],
    n_layers: int,
) -> Iterator[tuple[int, np.ndarray]]:
    """Yield ``(layer_idx, [n_total_tokens, d])`` for layer_idx ∈ [0, n_layers]."""
    for layer_idx in range(n_layers + 1):
        yield layer_idx, stack_layer_points(batches, layer_idx)


def _resolve_revision(name: str, model: torch.nn.Module) -> str:
    """Best-effort fetch of the HF Hub commit SHA.

    Tries the Hub API first, then ``model.config._commit_hash``, else "unknown".
    """
    try:
        from huggingface_hub import HfApi

        info = HfApi().model_info(name)
        sha = getattr(info, "sha", None)
        if sha:
            return str(sha)
    except Exception:
        pass
    sha = getattr(model.config, "_commit_hash", None)
    return str(sha) if sha else "unknown"


def _detect_n_layers(model: torch.nn.Module) -> int:
    """Count transformer blocks across GPT-2 / OPT / Pythia layouts."""
    cfg = model.config
    for attr in ("n_layer", "num_hidden_layers", "n_layers"):
        n = getattr(cfg, attr, None)
        if isinstance(n, int):
            return n
    raise AttributeError(f"Cannot detect n_layers on {type(model).__name__}")


def load_model_bundle(
    name: str,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
) -> ModelBundle:
    """Load HF model + tokenizer with ``output_hidden_states=True``-friendly defaults.

    - ``tokenizer.pad_token`` is set to ``eos_token`` if missing (GPT-2, OPT).
    - The model is moved to ``device`` and put in ``eval()``.
    - HF revision is resolved via :func:`_resolve_revision`.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype)
    # transformers v5 typing overrides nn.Module.to and rejects torch.device.
    model.to(device)  # type: ignore[arg-type]
    model.eval()

    revision = _resolve_revision(name, model)
    n_layers = _detect_n_layers(model)
    hidden_dim = int(getattr(model.config, "hidden_size", getattr(model.config, "n_embd", 0)))
    vocab_size = int(model.config.vocab_size)

    return ModelBundle(
        name=name,
        safe_name=safe_model_name(name),
        revision=revision,
        model=model,
        tokenizer=tokenizer,
        device=device,
        dtype_inference=dtype,
        n_layers=n_layers,
        hidden_dim=hidden_dim,
        vocab_size=vocab_size,
    )


@torch.no_grad()
def extract_hidden_states(
    bundle: ModelBundle,
    passages: list[str],
    max_tokens_per_passage: int = 60,
    batch_size: int = 4,
) -> list[HiddenStateBatch]:
    """Tokenize passages, run model with ``output_hidden_states=True``, return per-passage batches.

    For each passage we keep the first ``min(max_tokens_per_passage, real_token_count)``
    positions from every layer (embedding output + L blocks). Hidden states are
    immediately cast to float32 on CPU because numpy does not support bfloat16
    and downstream geometry uses fp32 / fp64.
    """
    out: list[HiddenStateBatch] = []
    for batch_start in range(0, len(passages), batch_size):
        chunk = passages[batch_start : batch_start + batch_size]
        enc = bundle.tokenizer(
            chunk,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_tokens_per_passage,
        )
        input_ids = enc["input_ids"].to(bundle.device)
        attention_mask = enc["attention_mask"].to(bundle.device)

        outputs = bundle.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )

        # outputs.hidden_states is a tuple of length L+1, each [B, T, d].
        hidden_layers = tuple(h.float().cpu() for h in outputs.hidden_states)

        for i in range(input_ids.shape[0]):
            n_real = int(attention_mask[i].sum().item())
            keep = min(n_real, max_tokens_per_passage)
            per_layer = tuple(layer[i, :keep, :].contiguous() for layer in hidden_layers)
            ids = input_ids[i, :keep].cpu().long()
            out.append(
                HiddenStateBatch(
                    hidden_states=per_layer,
                    token_ids=ids,
                    passage_idx=batch_start + i,
                )
            )

        del outputs, hidden_layers, input_ids, attention_mask
        if bundle.device.type == "mps":
            torch.mps.empty_cache()
        elif bundle.device.type == "cuda":
            torch.cuda.empty_cache()

    return out


# ---------------------------------------------------------------------------
# Phase 2B additions: needle-aligned constraint injection, OOM-safe loader,
# generic jsonl resume helpers.
# ---------------------------------------------------------------------------


def truncate_passage_by_tokens(
    tokenizer: Any,
    passage: str,
    n_tokens: int,
) -> tuple[str, int]:
    """Tokenize ``passage`` → take the first ``n_tokens`` ids → detokenize.

    The returned text, when re-tokenized with ``add_special_tokens=False``,
    yields the same first ``n_tokens`` ids (or fewer if the passage is shorter).
    Phase 2B uses this to canonicalise needles so all five constraint levels
    see exactly the same passage portion regardless of where BPE merges it.

    Returns:
        canonical_text: detokenized first ``n_tokens`` ids.
        actual_n_tokens: ``min(len(tokenize(passage)), n_tokens)``.
    """
    ids = tokenizer(passage, add_special_tokens=False)["input_ids"]
    actual = min(len(ids), n_tokens)
    text = tokenizer.decode(ids[:actual], skip_special_tokens=False)
    return text, actual


@torch.no_grad()
def extract_hidden_states_with_prefix(
    bundle: ModelBundle,
    passages: list[str],
    prefix: str,
    needle_n_tokens: int,
    max_length: int = 2048,
    batch_size: int = 4,
) -> list[HiddenStateBatch]:
    """Forward ``prefix + "\\n\\n" + passage`` and return the **needle slice** per layer.

    For each passage we:
      1. compute ``needle_start`` from the tokenized length of ``prefix + "\\n\\n"``
         (or 0 if ``prefix`` is empty);
      2. tokenize the full string up to ``max_length`` tokens;
      3. slice every layer's hidden state to ``[needle_start : needle_start + needle_n_tokens]``;
      4. cast to float32 on CPU (numpy does not support bfloat16).

    The returned ``HiddenStateBatch.needle_start`` carries the slice offset for
    later inspection, but ``hidden_states`` already contains the needle only.
    """
    if prefix:
        full_prefix = prefix + "\n\n"
        prefix_ids = bundle.tokenizer(full_prefix, add_special_tokens=False)["input_ids"]
        prefix_len = len(prefix_ids)
    else:
        full_prefix = ""
        prefix_len = 0

    texts = [(full_prefix + p) if full_prefix else p for p in passages]

    out: list[HiddenStateBatch] = []
    for batch_start in range(0, len(texts), batch_size):
        chunk = texts[batch_start : batch_start + batch_size]
        enc = bundle.tokenizer(
            chunk,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        )
        input_ids = enc["input_ids"].to(bundle.device)
        attention_mask = enc["attention_mask"].to(bundle.device)

        outputs = bundle.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )
        hidden_layers = tuple(h.float().cpu() for h in outputs.hidden_states)

        for i in range(input_ids.shape[0]):
            n_real = int(attention_mask[i].sum().item())
            # Cap the needle so we never run past the last real (non-pad) token.
            needle_end = min(prefix_len + needle_n_tokens, n_real)
            start = min(prefix_len, max(0, needle_end - 1))
            per_layer = tuple(
                layer[i, start:needle_end, :].contiguous() for layer in hidden_layers
            )
            ids = input_ids[i, start:needle_end].cpu().long()
            out.append(
                HiddenStateBatch(
                    hidden_states=per_layer,
                    token_ids=ids,
                    passage_idx=batch_start + i,
                    needle_start=start,
                )
            )

        del outputs, hidden_layers, input_ids, attention_mask
        if bundle.device.type == "mps":
            torch.mps.empty_cache()
        elif bundle.device.type == "cuda":
            torch.cuda.empty_cache()

    return out


def load_model_bundle_safe(
    name: str,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[ModelBundle, torch.device]:
    """Try ``device``; on MPS/CUDA OOM, retry on CPU.

    Returns the bundle and the device actually used so callers can record it
    in their config.json.
    """
    try:
        return load_model_bundle(name, device=device, dtype=dtype), device
    except (torch.OutOfMemoryError, RuntimeError) as exc:
        msg = str(exc).lower()
        oom_signals = ("out of memory", "mps backend", "alloc")
        if device.type in ("mps", "cuda") and any(s in msg for s in oom_signals):
            print(
                f"[helpers] {device.type.upper()} OOM for {name}; falling back to CPU",
                flush=True,
            )
            cpu = torch.device("cpu")
            return load_model_bundle(name, device=cpu, dtype=dtype), cpu
        raise


# ---------------------------------------------------------------------------
# Generic jsonl streaming helpers (Phase 2B: extracted from exp1_baseline.py
# and parametrised by the dedup key fields).
# ---------------------------------------------------------------------------


def completed_record_keys(
    jsonl_path: Path,
    key_fields: tuple[str, ...] = ("layer",),
) -> set[tuple[Any, ...]]:
    """Scan ``jsonl_path`` and return the set of ``(kind, *key_fields)`` tuples.

    Used to skip already-written records on resume. Missing key fields default
    to ``-1`` (consistent with the historical Exp1 behaviour for ``layer``).
    """
    keys: set[tuple[Any, ...]] = set()
    if not jsonl_path.exists():
        return keys
    for rec in read_jsonl(jsonl_path):
        keys.add((rec["kind"], *(int(rec.get(f, -1)) for f in key_fields)))
    return keys


def make_jsonl_sink(
    path: Path,
    already_done: set[tuple[Any, ...]],
    key_fields: tuple[str, ...] = ("layer",),
) -> Callable[[dict[str, Any]], None]:
    """Build an append-only sink that timestamps each record and dedupes by key.

    The sink stamps ``done_at`` (UTC ISO seconds) on records that lack it and
    skips records whose ``(kind, *key_fields)`` tuple is already in
    ``already_done``. Newly written keys are added to ``already_done``
    in-place so a single sink instance remains coherent across the full run.
    """

    def sink(record: dict[str, Any]) -> None:
        key = (record["kind"], *(int(record.get(f, -1)) for f in key_fields))
        if key in already_done:
            return
        record.setdefault(
            "done_at", datetime.now(timezone.utc).isoformat(timespec="seconds")
        )
        write_jsonl(path, [record], append=True)
        already_done.add(key)

    return sink
