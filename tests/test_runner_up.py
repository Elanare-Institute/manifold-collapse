"""Tests for src/runner_up.py."""

from __future__ import annotations

import numpy as np
from src.runner_up import analyze_runner_up_rotation


def test_no_rotation_when_runner_ups_identical() -> None:
    n = 50
    m = np.ones(n)
    top = np.zeros(n, dtype=np.int64)
    ru = np.full(n, 7, dtype=np.int64)
    out = analyze_runner_up_rotation(m, m, top, top, ru, ru)
    assert out["rotation_rate"] == 0.0
    assert out["wider_margin_rate"] == 0.0
    assert out["mean_margin_delta"] == 0.0
    assert out["top1_preserved_rate"] == 1.0


def test_full_rotation_when_all_different() -> None:
    n = 30
    m_b = np.ones(n)
    m_c = np.ones(n) * 2.0
    top = np.zeros(n, dtype=np.int64)
    ru_b = np.zeros(n, dtype=np.int64)
    ru_c = np.ones(n, dtype=np.int64)
    out = analyze_runner_up_rotation(m_b, m_c, top, top, ru_b, ru_c)
    assert out["rotation_rate"] == 1.0
    assert out["wider_margin_rate"] == 1.0  # margin grew everywhere
    assert out["mean_margin_delta"] == 1.0
    assert out["top1_preserved_rate"] == 1.0


def test_partial_rotation_metrics() -> None:
    # 4 positions, 2 rotated, 1 with wider margin.
    m_b = np.array([1.0, 1.0, 1.0, 1.0])
    m_c = np.array([1.0, 1.0, 2.0, 0.5])
    top = np.zeros(4, dtype=np.int64)
    ru_b = np.array([0, 0, 0, 0], dtype=np.int64)
    ru_c = np.array([0, 0, 1, 1], dtype=np.int64)
    out = analyze_runner_up_rotation(m_b, m_c, top, top, ru_b, ru_c)
    assert out["rotation_rate"] == 0.5
    assert out["wider_margin_rate"] == 0.5  # 1 of 2 grew
    assert out["mean_margin_delta"] == ((2.0 - 1.0) + (0.5 - 1.0)) / 2.0


def test_top1_preserved_rate_drops_when_top_changes() -> None:
    n = 10
    top_b = np.zeros(n, dtype=np.int64)
    top_c = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1], dtype=np.int64)
    out = analyze_runner_up_rotation(
        np.ones(n), np.ones(n), top_b, top_c, np.ones(n, dtype=np.int64),
        np.ones(n, dtype=np.int64),
    )
    assert out["top1_preserved_rate"] == 0.5


def test_empty_input_returns_zeros() -> None:
    e = np.array([], dtype=np.int64)
    out = analyze_runner_up_rotation(e.astype(float), e.astype(float), e, e, e, e)
    assert out == {
        "rotation_rate": 0.0,
        "wider_margin_rate": 0.0,
        "mean_margin_delta": 0.0,
        "top1_preserved_rate": 0.0,
    }
