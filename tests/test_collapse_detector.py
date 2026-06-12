"""Tests for src/collapse_detector.py."""

from __future__ import annotations

import numpy as np
from src.collapse_detector import detect_collapse


def test_no_collapse_for_healthy_geometry() -> None:
    grads = np.full(100, 1.0)  # large λ
    curv = np.full(100, 0.01)  # small curvature
    sig = detect_collapse(grads, curv, h0=1)
    assert sig.is_collapsed is False
    assert sig.reasons == []
    assert sig.h0 == 1


def test_collapse_when_lambda_below_threshold() -> None:
    grads = np.full(100, 1e-5)
    curv = np.full(100, 0.01)
    sig = detect_collapse(grads, curv, h0=1, lambda_threshold=1e-3)
    assert sig.is_collapsed is True
    assert any("lambda" in r for r in sig.reasons)


def test_collapse_when_curvature_diverges() -> None:
    grads = np.full(100, 1.0)
    curv = np.full(100, 1e3)
    sig = detect_collapse(grads, curv, h0=1, curvature_threshold=1e2)
    assert sig.is_collapsed is True
    assert any("curvature" in r for r in sig.reasons)


def test_collapse_when_h0_is_zero() -> None:
    grads = np.full(100, 1.0)
    curv = np.full(100, 0.01)
    sig = detect_collapse(grads, curv, h0=0)
    assert sig.is_collapsed is True
    assert any("h0=0" in r for r in sig.reasons)


def test_lambda_estimate_is_5th_percentile() -> None:
    grads = np.linspace(0.0, 1.0, 101)  # percentiles align with values
    curv = np.full(10, 0.01)
    sig = detect_collapse(grads, curv, h0=1)
    np.testing.assert_allclose(sig.lambda_estimate, 0.05, atol=1e-9)
