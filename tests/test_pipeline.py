"""Unit and integration tests for pipeline helpers, cost math, and test-split guard."""

from __future__ import annotations

from pathlib import Path

import pytest

from beam_cascaded_inference import (
    MockTier2ModelHandler,
    Tier1OnnxModelHandler,
    compute_evaluation_summary,
    estimate_token_cost_usd,
    guard_test_split,
    load_examples,
    run_cascade_pipeline,
)
from beam_cascaded_inference.pipeline import (
    DEFAULT_ARTIFACTS_DIR,
    DEFAULT_LABELS_PATH,
    DEFAULT_VAL_PATH,
)


def test_guard_test_split_blocks_test_files_without_flag() -> None:
    for blocked in (
        "test.jsonl",
        "data/splits/test.jsonl",
        "data/banking77/banking77_test.jsonl",
        "test_frozen.jsonl",
    ):
        with pytest.raises(ValueError, match="Refusing to read frozen test split"):
            guard_test_split(blocked)

    # Explicit override permits reading.
    guard_test_split("data/splits/test.jsonl", allow_test_split=True)

    # Validation files (even inside directories containing 'test_') are allowed.
    guard_test_split("/tmp/pytest_test_dir/val.jsonl")
    guard_test_split(DEFAULT_VAL_PATH)


def test_estimate_token_cost_usd() -> None:
    # gemini-3.5-flash-lite: $0.30 / 1M in, $2.50 / 1M out
    assert estimate_token_cost_usd(1_000_000, 1_000_000, "gemini-3.5-flash-lite") == pytest.approx(
        2.80
    )
    # gemini-4-hydrogen: $1.50 / 1M in, $7.50 / 1M out
    assert estimate_token_cost_usd(1_000_000, 1_000_000, "gemini-4-hydrogen") == pytest.approx(9.00)

    with pytest.raises(ValueError, match="Unknown pricing preset"):
        estimate_token_cost_usd(100, 100, "unknown-model")
    with pytest.raises(ValueError, match="non-negative"):
        estimate_token_cost_usd(-1, 10)


def test_load_examples_respects_guard_and_limit() -> None:
    with pytest.raises(ValueError, match="Refusing to read frozen test split"):
        load_examples(Path("data/splits/test.jsonl"))

    examples = load_examples(DEFAULT_VAL_PATH, limit=10)
    assert len(examples) == 10
    assert all(ex.example_id.startswith("b77_train_") for ex in examples)
    assert all(ex.true_label is not None for ex in examples)


def test_run_cascade_pipeline_rejects_unknown_runner() -> None:
    examples = load_examples(DEFAULT_VAL_PATH, limit=2)
    t1 = Tier1OnnxModelHandler(DEFAULT_ARTIFACTS_DIR, DEFAULT_LABELS_PATH)
    t2 = MockTier2ModelHandler(use_true_label=True, labels_path=DEFAULT_LABELS_PATH)
    with pytest.raises(ValueError, match="Unsupported runner"):
        run_cascade_pipeline(examples, t1, t2, runner="DirectRunner")


@pytest.mark.parametrize("runner", ["FnApiRunner", "PrismRunner"])
def test_run_cascade_pipeline_and_evaluation_summary(runner: str) -> None:
    examples = load_examples(DEFAULT_VAL_PATH, limit=16)
    namespace = f"PipelineHelper_{runner}"
    tier1_handler = Tier1OnnxModelHandler(
        DEFAULT_ARTIFACTS_DIR,
        DEFAULT_LABELS_PATH,
        max_batch_size=8,
        metrics_namespace=namespace,
    )
    tier2_handler = MockTier2ModelHandler(
        use_true_label=True,
        labels_path=DEFAULT_LABELS_PATH,
        input_tokens=650,
        output_tokens=12,
        max_batch_size=8,
        metrics_namespace=namespace,
    )

    results, metrics_summary, wall_clock_s = run_cascade_pipeline(
        examples,
        tier1_handler,
        tier2_handler,
        runner=runner,
        confidence_threshold=0.90,
        metrics_namespace=namespace,
    )

    assert len(results) == 16
    assert wall_clock_s > 0.0

    summary = compute_evaluation_summary(
        results,
        metrics_summary,
        wall_clock_s,
        pricing_preset="gemini-3.5-flash-lite",
    )
    assert summary["total_examples"] == 16
    assert summary["labeled_examples"] == 16
    assert summary["tier1_resolved"] + summary["tier2_escalated"] == 16
    assert summary["tier1_model_loads"] == 1
    assert summary["tier1_latency_ms"] is not None
    assert summary["tier1_latency_ms"]["count"] >= 1
    assert summary["num_input_tokens"] == summary["tier2_succeeded"] * 650
    assert summary["num_output_tokens"] == summary["tier2_succeeded"] * 12
    assert summary["estimated_cost_usd"] == pytest.approx(
        estimate_token_cost_usd(
            summary["num_input_tokens"],
            summary["num_output_tokens"],
            "gemini-3.5-flash-lite",
        )
    )
    assert set(summary["cost_by_preset"]) == {"gemini-3.5-flash-lite", "gemini-4-hydrogen"}
