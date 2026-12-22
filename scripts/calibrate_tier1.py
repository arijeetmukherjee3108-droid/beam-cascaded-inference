"""Fit temperature scaling on Tier-1 validation logits and save calibration metadata."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.optimize import minimize_scalar

MIN_TEMPERATURE = 0.05
MAX_TEMPERATURE = 10.0


def softmax(logits: npt.NDArray[Any], temperature: float = 1.0) -> npt.NDArray[np.float64]:
    """Compute numerically stable softmax probabilities with temperature scaling."""
    if temperature <= 0.0:
        raise ValueError(f"temperature must be positive, got {temperature}")
    scaled = np.asarray(logits, dtype=np.float64) / temperature
    shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=-1, keepdims=True)


def negative_log_likelihood(
    logits: npt.NDArray[Any],
    labels: npt.NDArray[np.integer[Any]],
    temperature: float = 1.0,
) -> float:
    """Compute mean cross-entropy loss (NLL) directly via log-sum-exp."""
    if temperature <= 0.0:
        raise ValueError(f"temperature must be positive, got {temperature}")
    scaled = np.asarray(logits, dtype=np.float64) / temperature
    if scaled.ndim != 2:
        raise ValueError(f"Expected 2D logits array, got shape {scaled.shape}")
    label_arr = np.asarray(labels, dtype=np.int64)
    if label_arr.shape != (scaled.shape[0],):
        raise ValueError(f"Expected labels shape {(scaled.shape[0],)}, got {label_arr.shape}")
    shifted = scaled - np.max(scaled, axis=1, keepdims=True)
    log_denom = np.log(np.sum(np.exp(shifted), axis=1))
    correct_logits = shifted[np.arange(scaled.shape[0]), label_arr]
    return float(np.mean(log_denom - correct_logits))


def expected_calibration_error(
    probs: npt.NDArray[Any],
    labels: npt.NDArray[np.integer[Any]],
    num_bins: int = 15,
) -> float:
    """Compute standard equal-width Expected Calibration Error (ECE)."""
    if num_bins <= 0:
        raise ValueError(f"num_bins must be positive, got {num_bins}")
    prob_arr = np.asarray(probs, dtype=np.float64)
    if prob_arr.ndim != 2:
        raise ValueError(f"Expected 2D probs array, got shape {prob_arr.shape}")
    label_arr = np.asarray(labels, dtype=np.int64)
    if label_arr.shape != (prob_arr.shape[0],):
        raise ValueError(f"Expected labels shape {(prob_arr.shape[0],)}, got {label_arr.shape}")

    n = prob_arr.shape[0]
    if n == 0:
        return 0.0

    confidences = np.max(prob_arr, axis=1)
    predictions = np.argmax(prob_arr, axis=1)
    correctness = (predictions == label_arr).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, num_bins + 1)
    ece = 0.0
    for idx in range(num_bins):
        low = bin_edges[idx]
        high = bin_edges[idx + 1]
        if idx == 0:
            in_bin = (confidences >= low) & (confidences <= high)
        else:
            in_bin = (confidences > low) & (confidences <= high)

        count = int(np.sum(in_bin))
        if count == 0:
            continue
        avg_confidence = float(np.mean(confidences[in_bin]))
        avg_accuracy = float(np.mean(correctness[in_bin]))
        ece += (count / n) * abs(avg_accuracy - avg_confidence)

    return float(ece)


def fit_temperature(
    logits: npt.NDArray[Any],
    labels: npt.NDArray[np.integer[Any]],
) -> float:
    """Fit a positive scalar temperature minimizing NLL on validation logits."""
    result = minimize_scalar(
        lambda t: negative_log_likelihood(logits, labels, temperature=float(t)),
        bounds=(MIN_TEMPERATURE, MAX_TEMPERATURE),
        method="bounded",
    )
    if not result.success:
        raise RuntimeError(f"Temperature optimization failed: {result.message}")
    return float(result.x)


def calibrate_tier1(artifacts_dir: Path, num_bins: int = 15) -> dict[str, Any]:
    """Fit temperature scaling on artifacts_dir/val_logits.npz and save calibration.json."""
    val_logits_path = artifacts_dir / "val_logits.npz"
    with np.load(val_logits_path, allow_pickle=False) as data:
        logits = np.asarray(data["logits"], dtype=np.float64)
        labels = np.asarray(data["labels"], dtype=np.int64)

    probs_before = softmax(logits, temperature=1.0)
    nll_before = negative_log_likelihood(logits, labels, temperature=1.0)
    ece_before = expected_calibration_error(probs_before, labels, num_bins=num_bins)
    accuracy_before = float(np.mean(np.argmax(probs_before, axis=1) == labels))

    temperature = fit_temperature(logits, labels)

    probs_after = softmax(logits, temperature=temperature)
    nll_after = negative_log_likelihood(logits, labels, temperature=temperature)
    ece_after = expected_calibration_error(probs_after, labels, num_bins=num_bins)
    accuracy_after = float(np.mean(np.argmax(probs_after, axis=1) == labels))

    assert nll_after <= nll_before + 1e-9, (
        f"Calibration did not improve NLL: before={nll_before:.6f}, after={nll_after:.6f}"
    )
    assert accuracy_before == accuracy_after, (
        f"Temperature scaling changed accuracy: before={accuracy_before:.6f}, "
        f"after={accuracy_after:.6f}"
    )

    calibration: dict[str, Any] = {
        "temperature": temperature,
        "nll_before": nll_before,
        "nll_after": nll_after,
        "ece_before": ece_before,
        "ece_after": ece_after,
        "val_accuracy": accuracy_after,
        "num_bins": num_bins,
        "val_rows": int(logits.shape[0]),
    }

    output_path = artifacts_dir / "calibration.json"
    output_path.write_text(
        json.dumps(calibration, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return calibration


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fit temperature scaling on Tier-1 validation logits."
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=Path("artifacts/tier1"),
        help="Directory containing val_logits.npz where calibration.json will be written.",
    )
    parser.add_argument(
        "--num-bins",
        type=int,
        default=15,
        help="Number of equal-width bins for Expected Calibration Error (ECE).",
    )
    args = parser.parse_args()

    calibration = calibrate_tier1(artifacts_dir=args.artifacts_dir, num_bins=args.num_bins)
    output_path = args.artifacts_dir / "calibration.json"
    print(
        f"T={calibration['temperature']:.4f} | "
        f"NLL: {calibration['nll_before']:.4f} -> {calibration['nll_after']:.4f} | "
        f"ECE: {calibration['ece_before']:.4f} -> {calibration['ece_after']:.4f} | "
        f"acc={calibration['val_accuracy']:.4f} | "
        f"saved={output_path}"
    )


if __name__ == "__main__":
    main()
