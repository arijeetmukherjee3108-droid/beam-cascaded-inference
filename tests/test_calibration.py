"""Tests for Tier-1 temperature scaling calibration helpers."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.calibrate_tier1 import (
    expected_calibration_error,
    fit_temperature,
    negative_log_likelihood,
    softmax,
)


def test_softmax_sums_to_one_and_is_numerically_stable() -> None:
    logits = np.array(
        [
            [1000.0, 1001.0, 999.0],
            [-1000.0, -999.0, -1001.0],
            [0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    probs = softmax(logits)

    assert np.all(np.isfinite(probs))
    assert np.allclose(np.sum(probs, axis=1), 1.0, atol=1e-12)
    assert np.allclose(probs[0], probs[1], atol=1e-12)
    assert np.allclose(probs[2], 1.0 / 3.0, atol=1e-12)

    with pytest.raises(ValueError, match="temperature must be positive"):
        softmax(logits, temperature=0.0)


def test_fit_temperature_recovers_scaling_and_preserves_argmax() -> None:
    rng = np.random.default_rng(42)
    num_samples = 20_000
    num_classes = 5
    true_temperature = 2.5

    # Generate well-calibrated base logits and sample labels from softmax(base_logits).
    base_logits = rng.normal(loc=0.0, scale=1.5, size=(num_samples, num_classes))
    base_probs = softmax(base_logits, temperature=1.0)
    cdf = np.cumsum(base_probs, axis=1)
    u = rng.random(size=(num_samples, 1))
    labels = np.argmax(u < cdf, axis=1).astype(np.int64)

    # Scale logits up to simulate an overconfident model whose optimal T is true_temperature.
    overconfident_logits = base_logits * true_temperature

    nll_before = negative_log_likelihood(overconfident_logits, labels, temperature=1.0)
    fitted_t = fit_temperature(overconfident_logits, labels)
    nll_after = negative_log_likelihood(overconfident_logits, labels, temperature=fitted_t)

    assert np.isclose(fitted_t, true_temperature, rtol=0.1)
    assert nll_after < nll_before
    assert np.array_equal(
        np.argmax(softmax(overconfident_logits, temperature=fitted_t), axis=1),
        np.argmax(overconfident_logits, axis=1),
    )


def test_expected_calibration_error_near_zero_when_perfectly_calibrated() -> None:
    # Exact 0.8 confidence with exactly 8/10 correct predictions -> ECE == 0.0.
    probs_partial = np.array([[0.8, 0.2]] * 10, dtype=np.float64)
    labels_partial = np.array([0] * 8 + [1] * 2, dtype=np.int64)
    assert expected_calibration_error(probs_partial, labels_partial, num_bins=15) == pytest.approx(
        0.0, abs=1e-12
    )

    # Exact 1.0 confidence with 100% accuracy -> ECE == 0.0.
    probs_certain = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    labels_certain = np.array([0, 1, 0], dtype=np.int64)
    assert expected_calibration_error(probs_certain, labels_certain, num_bins=15) == pytest.approx(
        0.0, abs=1e-12
    )
