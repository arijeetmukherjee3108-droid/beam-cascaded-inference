"""Unit and Beam runner tests for CascadedRunInference."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import apache_beam as beam
import pytest
from apache_beam.metrics.metric import MetricsFilter
from apache_beam.ml.inference.base import ModelHandler, PredictionResult
from apache_beam.options.pipeline_options import PipelineOptions
from apache_beam.testing.test_pipeline import TestPipeline
from apache_beam.testing.util import assert_that, equal_to

from beam_cascaded_inference import (
    CachingTier2ModelHandler,
    CascadedRunInference,
    MockTier2ModelHandler,
    TextExample,
    Tier1OnnxModelHandler,
    Tier1Output,
)

ARTIFACTS_DIR = Path("artifacts/tier1")
SPLITS_DIR = Path("data/splits")
LABELS_PATH = SPLITS_DIR / "labels.json"
VAL_SPLIT_PATH = SPLITS_DIR / "val.jsonl"


class _FixedTier1Handler(ModelHandler[TextExample, PredictionResult, dict[str, Tier1Output]]):
    """Deterministic fake Tier-1 handler for exact boundary and routing tests."""

    def __init__(self, outputs_by_id: Mapping[str, Tier1Output]) -> None:
        super().__init__()
        self._items = tuple(outputs_by_id.items())

    def load_model(self) -> dict[str, Tier1Output]:
        return dict(self._items)

    def run_inference(
        self,
        batch: Sequence[TextExample],
        model: dict[str, Tier1Output],
        inference_args: dict[str, Any] | None = None,
    ) -> Iterable[PredictionResult]:
        return [PredictionResult(example=ex, inference=model[ex.example_id]) for ex in batch]


def _load_val_examples(limit: int = 24) -> list[TextExample]:
    examples: list[TextExample] = []
    with VAL_SPLIT_PATH.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            examples.append(
                TextExample(
                    example_id=str(row["id"]),
                    text=str(row["text"]),
                    true_label=str(row["label_name"]),
                )
            )
            if len(examples) >= limit:
                break
    return examples


def _query_counters(pipeline_result: Any, namespace: str) -> dict[str, int]:
    queried = pipeline_result.metrics().query(MetricsFilter().with_namespace(namespace))
    return {c.key.metric.name: int(c.committed) for c in queried["counters"]}


def test_cascade_validates_thresholds() -> None:
    t1 = _FixedTier1Handler({})
    t2 = MockTier2ModelHandler(default_label="card_arrival")

    with pytest.raises(ValueError, match="confidence_threshold"):
        CascadedRunInference(t1, t2, confidence_threshold=-0.1)
    with pytest.raises(ValueError, match="confidence_threshold"):
        CascadedRunInference(t1, t2, confidence_threshold=1.1)
    with pytest.raises(ValueError, match="margin_threshold"):
        CascadedRunInference(t1, t2, margin_threshold=-0.01)
    with pytest.raises(ValueError, match="margin_threshold"):
        CascadedRunInference(t1, t2, margin_threshold=1.5)


def test_routing_boundary_thresholds() -> None:
    examples = [
        TextExample("low", "low conf query"),
        TextExample("exact", "boundary conf query"),
        TextExample("high", "high conf query"),
    ]
    t1_map = {
        "low": Tier1Output("card_arrival", confidence=0.50, top2_margin=0.20, latency_ms=1.0),
        "exact": Tier1Output("card_arrival", confidence=0.80, top2_margin=0.60, latency_ms=1.0),
        "high": Tier1Output("card_arrival", confidence=0.95, top2_margin=0.90, latency_ms=1.0),
    }

    # threshold=0.0 -> 100% resolved at Tier-1, zero Tier-2 calls.
    ns_zero = "CascadeBoundaryZero"
    with TestPipeline() as p:
        res = (
            p
            | "Create" >> beam.Create(examples)
            | "Cascade"
            >> CascadedRunInference(
                _FixedTier1Handler(t1_map),
                MockTier2ModelHandler(
                    default_label="activate_my_card",
                    fail_ids={"low", "exact", "high"},
                    metrics_namespace=ns_zero,
                ),
                confidence_threshold=0.0,
                metrics_namespace=ns_zero,
            )
            | "Extract" >> beam.Map(lambda r: (r.example_id, r.tier_used, r.predicted_label))
        )
        assert_that(
            res,
            equal_to(
                [
                    ("low", "tier1", "card_arrival"),
                    ("exact", "tier1", "card_arrival"),
                    ("high", "tier1", "card_arrival"),
                ]
            ),
        )
    counters_zero = _query_counters(p.result, ns_zero)
    assert counters_zero.get("tier1_resolved") == 3
    assert counters_zero.get("tier2_escalated", 0) == 0
    assert counters_zero.get("tier2_calls", 0) == 0

    # threshold=1.0 -> 100% escalated to Tier-2.
    ns_one = "CascadeBoundaryOne"
    with TestPipeline() as p:
        res = (
            p
            | "Create" >> beam.Create(examples)
            | "Cascade"
            >> CascadedRunInference(
                _FixedTier1Handler(t1_map),
                MockTier2ModelHandler(
                    default_label="activate_my_card",
                    input_tokens=50,
                    output_tokens=5,
                    metrics_namespace=ns_one,
                ),
                confidence_threshold=1.0,
                metrics_namespace=ns_one,
            )
            | "Extract" >> beam.Map(lambda r: (r.example_id, r.tier_used, r.predicted_label))
        )
        assert_that(
            res,
            equal_to(
                [
                    ("low", "tier2", "activate_my_card"),
                    ("exact", "tier2", "activate_my_card"),
                    ("high", "tier2", "activate_my_card"),
                ]
            ),
        )
    counters_one = _query_counters(p.result, ns_one)
    assert counters_one.get("tier1_resolved", 0) == 0
    assert counters_one.get("tier2_escalated") == 3
    assert counters_one.get("tier2_succeeded") == 3
    assert counters_one.get("num_input_tokens") == 150
    assert counters_one.get("num_output_tokens") == 15

    # threshold=0.80 -> strict `<`: only "low" escalates, "exact" and "high" stay at Tier-1.
    ns_mid = "CascadeBoundaryMid"
    with TestPipeline() as p:
        res = (
            p
            | "Create" >> beam.Create(examples)
            | "Cascade"
            >> CascadedRunInference(
                _FixedTier1Handler(t1_map),
                MockTier2ModelHandler(
                    default_label="activate_my_card",
                    metrics_namespace=ns_mid,
                ),
                confidence_threshold=0.80,
                metrics_namespace=ns_mid,
            )
            | "Extract" >> beam.Map(lambda r: (r.example_id, r.tier_used, r.predicted_label))
        )
        assert_that(
            res,
            equal_to(
                [
                    ("low", "tier2", "activate_my_card"),
                    ("exact", "tier1", "card_arrival"),
                    ("high", "tier1", "card_arrival"),
                ]
            ),
        )
    counters_mid = _query_counters(p.result, ns_mid)
    assert counters_mid.get("tier1_resolved") == 2
    assert counters_mid.get("tier2_escalated") == 1
    assert counters_mid.get("tier2_succeeded") == 1


def test_margin_threshold_triggers_escalation_when_confidence_passes() -> None:
    examples = [
        TextExample("wide_margin", "clear query"),
        TextExample("narrow_margin", "ambiguous query"),
    ]
    t1_map = {
        "wide_margin": Tier1Output(
            "card_arrival", confidence=0.90, top2_margin=0.80, latency_ms=1.0
        ),
        "narrow_margin": Tier1Output(
            "card_arrival", confidence=0.90, top2_margin=0.05, latency_ms=1.0
        ),
    }
    ns = "CascadeMarginTest"
    with TestPipeline() as p:
        res = (
            p
            | "Create" >> beam.Create(examples)
            | "Cascade"
            >> CascadedRunInference(
                _FixedTier1Handler(t1_map),
                MockTier2ModelHandler(
                    default_label="lost_or_stolen_card",
                    metrics_namespace=ns,
                ),
                confidence_threshold=0.80,
                margin_threshold=0.15,
                metrics_namespace=ns,
            )
            | "Extract" >> beam.Map(lambda r: (r.example_id, r.tier_used, r.predicted_label))
        )
        assert_that(
            res,
            equal_to(
                [
                    ("wide_margin", "tier1", "card_arrival"),
                    ("narrow_margin", "tier2", "lost_or_stolen_card"),
                ]
            ),
        )
    counters = _query_counters(p.result, ns)
    assert counters.get("tier1_resolved") == 1
    assert counters.get("tier2_escalated") == 1


def test_fallback_to_tier1_recovers_entire_failed_batch_with_zero_loss() -> None:
    examples = [
        TextExample("resolved_1", "confident query"),
        TextExample("esc_ok_in_bad_batch", "escalated peer in failing batch"),
        TextExample("esc_boom", "escalated failing item"),
    ]
    t1_map = {
        "resolved_1": Tier1Output(
            "card_arrival", confidence=0.95, top2_margin=0.90, latency_ms=1.0
        ),
        "esc_ok_in_bad_batch": Tier1Output(
            "card_arrival", confidence=0.40, top2_margin=0.10, latency_ms=1.0
        ),
        "esc_boom": Tier1Output(
            "activate_my_card", confidence=0.35, top2_margin=0.05, latency_ms=1.0
        ),
    }
    ns = "CascadeFallbackTrue"
    with TestPipeline() as p:
        res = (
            p
            | "Create" >> beam.Create(examples)
            | "Cascade"
            >> CascadedRunInference(
                _FixedTier1Handler(t1_map),
                MockTier2ModelHandler(
                    default_label="lost_or_stolen_card",
                    fail_ids={"esc_boom"},
                    min_batch_size=2,
                    max_batch_size=2,
                    metrics_namespace=ns,
                ),
                confidence_threshold=0.80,
                fallback_to_tier1=True,
                metrics_namespace=ns,
            )
            | "Extract"
            >> beam.Map(lambda r: (r.example_id, r.tier_used, r.predicted_label, r.confidence))
        )
        assert_that(
            res,
            equal_to(
                [
                    ("resolved_1", "tier1", "card_arrival", 0.95),
                    ("esc_ok_in_bad_batch", "tier1_fallback", "card_arrival", 0.40),
                    ("esc_boom", "tier1_fallback", "activate_my_card", 0.35),
                ]
            ),
        )
    counters = _query_counters(p.result, ns)
    assert counters.get("tier1_resolved") == 1
    assert counters.get("tier2_escalated") == 2
    assert counters.get("tier2_succeeded", 0) == 0
    assert counters.get("tier2_fallbacks") == 2


def test_fallback_false_propagates_tier2_exception() -> None:
    examples = [TextExample("boom", "failing query")]
    t1_map = {
        "boom": Tier1Output("card_arrival", confidence=0.20, top2_margin=0.05, latency_ms=1.0)
    }
    with pytest.raises(Exception, match="Simulated Tier-2 failure"), TestPipeline() as p:
        _ = (
            p
            | "Create" >> beam.Create(examples)
            | "Cascade"
            >> CascadedRunInference(
                _FixedTier1Handler(t1_map),
                MockTier2ModelHandler(default_label="card_arrival", fail_ids={"boom"}),
                confidence_threshold=0.80,
                fallback_to_tier1=False,
            )
        )


@pytest.mark.parametrize("runner", ["FnApiRunner", "PrismRunner"])
def test_end_to_end_cascade_with_real_tier1_and_cached_tier2(runner: str, tmp_path: Path) -> None:
    examples = _load_val_examples(limit=24)
    namespace = f"CascadeE2E_{runner}"
    cache_path = tmp_path / f"tier2_cache_{runner}.jsonl"

    tier1_handler = Tier1OnnxModelHandler(
        ARTIFACTS_DIR,
        LABELS_PATH,
        top_k=5,
        max_batch_size=8,
        metrics_namespace=namespace,
    )
    # Fail the first example if it gets escalated so we exercise both tier2 and tier1_fallback.
    # Determine exact predictions first to pick a confident threshold that splits cleanly.
    t1_direct = list(tier1_handler.run_inference(examples, tier1_handler.load_model()))
    confs = sorted(
        pred.inference.confidence for pred in t1_direct if isinstance(pred.inference, Tier1Output)
    )
    threshold = float((confs[len(confs) // 3] + confs[len(confs) // 3 + 1]) / 2.0)
    lowest_pred = min(
        t1_direct,
        key=lambda pred: (
            pred.inference.confidence if isinstance(pred.inference, Tier1Output) else 1.0
        ),
    )
    assert isinstance(lowest_pred.example, TextExample)
    lowest_id = lowest_pred.example.example_id

    tier2_handler = CachingTier2ModelHandler(
        MockTier2ModelHandler(
            use_true_label=True,
            labels_path=LABELS_PATH,
            fail_ids={lowest_id},
            latency_ms=6.0,
            input_tokens=90,
            output_tokens=8,
            metrics_namespace=namespace,
        ),
        cache_path=cache_path,
        read_only=False,
        max_batch_size=1,
        metrics_namespace=namespace,
    )

    options = PipelineOptions([f"--runner={runner}"])
    with TestPipeline(options=options) as p:
        results = (
            p
            | "CreateExamples" >> beam.Create(examples)
            | "Cascade"
            >> CascadedRunInference(
                tier1_handler=tier1_handler,
                tier2_handler=tier2_handler,
                confidence_threshold=threshold,
                fallback_to_tier1=True,
                metrics_namespace=namespace,
            )
        )
        # Conservation of records: exact input count with zero duplicates or losses.
        assert_that(
            results | "Count" >> beam.combiners.Count.Globally(),
            equal_to([len(examples)]),
            label="AssertCount",
        )
        assert_that(
            results | "Ids" >> beam.Map(lambda r: r.example_id),
            equal_to([ex.example_id for ex in examples]),
            label="AssertExactIds",
        )
        assert_that(
            results
            | "Tiers" >> beam.Map(lambda r: r.tier_used)
            | "DistinctTiers" >> beam.Distinct(),
            equal_to(["tier1", "tier2", "tier1_fallback"]),
            label="AssertAllTiersUsed",
        )

    pipeline_result: Any = p.result
    counters = _query_counters(pipeline_result, namespace)
    expected_resolved = sum(1 for c in confs if c >= threshold)
    expected_escalated = len(examples) - expected_resolved

    assert expected_resolved >= 1
    assert expected_escalated >= 2
    assert counters.get("tier1_resolved") == expected_resolved
    assert counters.get("tier2_escalated") == expected_escalated
    assert counters.get("tier2_fallbacks") == 1
    assert counters.get("tier2_succeeded") == expected_escalated - 1
    assert counters.get("num_input_tokens") == (expected_escalated - 1) * 90
    assert counters.get("num_output_tokens") == (expected_escalated - 1) * 8
