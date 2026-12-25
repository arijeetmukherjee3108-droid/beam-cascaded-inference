"""CascadedRunInference PTransform routing low-confidence Tier-1 predictions to Tier-2."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, Literal

import apache_beam as beam
from apache_beam.metrics import Metrics
from apache_beam.ml.inference.base import (
    KeyedModelHandler,
    ModelHandler,
    PredictionResult,
    RunInference,
)
from apache_beam.pvalue import TaggedOutput

from beam_cascaded_inference.tier1_handler import DEFAULT_METRICS_NAMESPACE
from beam_cascaded_inference.types import CascadedResult, TextExample, Tier1Output, Tier2Output

TAG_RESOLVED: Literal["resolved"] = "resolved"
TAG_ESCALATED: Literal["escalated"] = "escalated"


def _build_tier1_result(
    example: TextExample,
    tier1: Tier1Output,
    *,
    tier_used: str,
) -> CascadedResult:
    if tier_used == "tier1":
        return CascadedResult(
            example_id=example.example_id,
            text=example.text,
            predicted_label=tier1.predicted_label,
            confidence=tier1.confidence,
            tier_used="tier1",
            tier1_label=tier1.predicted_label,
            tier1_confidence=tier1.confidence,
            tier1_margin=tier1.top2_margin,
            tier1_latency_ms=tier1.latency_ms,
            tier2_latency_ms=0.0,
            input_tokens=0,
            output_tokens=0,
            true_label=example.true_label,
        )
    return CascadedResult(
        example_id=example.example_id,
        text=example.text,
        predicted_label=tier1.predicted_label,
        confidence=tier1.confidence,
        tier_used="tier1_fallback",
        tier1_label=tier1.predicted_label,
        tier1_confidence=tier1.confidence,
        tier1_margin=tier1.top2_margin,
        tier1_latency_ms=tier1.latency_ms,
        tier2_latency_ms=0.0,
        input_tokens=0,
        output_tokens=0,
        true_label=example.true_label,
    )


class _ConfidenceRouterDoFn(beam.DoFn):
    """Route Tier-1 PredictionResults into 'resolved' or 'escalated' tagged outputs."""

    def __init__(
        self,
        confidence_threshold: float,
        margin_threshold: float | None,
        metrics_namespace: str,
    ) -> None:
        super().__init__()
        self._confidence_threshold = confidence_threshold
        self._margin_threshold = margin_threshold
        self._metrics_namespace = metrics_namespace

    def process(
        self, element: PredictionResult
    ) -> Iterable[
        TaggedOutput[Literal["resolved"], CascadedResult]
        | TaggedOutput[Literal["escalated"], tuple[Tier1Output, TextExample]]
    ]:
        example = element.example
        tier1 = element.inference
        if not isinstance(example, TextExample):
            raise TypeError(f"Expected TextExample, got {type(example).__name__}")
        if not isinstance(tier1, Tier1Output):
            raise TypeError(f"Expected Tier1Output, got {type(tier1).__name__}")

        escalate = tier1.confidence < self._confidence_threshold or (
            self._margin_threshold is not None and tier1.top2_margin < self._margin_threshold
        )
        if escalate:
            Metrics.counter(self._metrics_namespace, "tier2_escalated").inc()
            pair: tuple[Tier1Output, TextExample] = (tier1, example)
            yield TaggedOutput(TAG_ESCALATED, pair)
        else:
            Metrics.counter(self._metrics_namespace, "tier1_resolved").inc()
            resolved_record: CascadedResult = _build_tier1_result(example, tier1, tier_used="tier1")
            yield TaggedOutput(TAG_RESOLVED, resolved_record)


class _FormatTier2SuccessDoFn(beam.DoFn):
    """Convert (Tier1Output, PredictionResult[Tier2Output]) pairs into CascadedResult."""

    def __init__(self, metrics_namespace: str) -> None:
        super().__init__()
        self._metrics_namespace = metrics_namespace

    def process(self, element: tuple[Tier1Output, PredictionResult]) -> Iterable[CascadedResult]:
        tier1, pred_result = element
        example = pred_result.example
        tier2 = pred_result.inference
        if not isinstance(tier1, Tier1Output):
            raise TypeError(f"Expected Tier1Output key, got {type(tier1).__name__}")
        if not isinstance(example, TextExample):
            raise TypeError(f"Expected TextExample, got {type(example).__name__}")
        if not isinstance(tier2, Tier2Output):
            raise TypeError(f"Expected Tier2Output, got {type(tier2).__name__}")

        Metrics.counter(self._metrics_namespace, "tier2_succeeded").inc()
        yield CascadedResult(
            example_id=example.example_id,
            text=example.text,
            predicted_label=tier2.predicted_label,
            confidence=tier1.confidence,
            tier_used="tier2",
            tier1_label=tier1.predicted_label,
            tier1_confidence=tier1.confidence,
            tier1_margin=tier1.top2_margin,
            tier1_latency_ms=tier1.latency_ms,
            tier2_latency_ms=tier2.latency_ms,
            input_tokens=tier2.input_tokens,
            output_tokens=tier2.output_tokens,
            true_label=example.true_label,
        )


class _UnwrapFailedBatchDoFn(beam.DoFn):
    """Unwrap Beam RunInference DLQ (failed_batch, exc_info) tuples to Tier-1 fallbacks."""

    def __init__(self, metrics_namespace: str) -> None:
        super().__init__()
        self._metrics_namespace = metrics_namespace

    def process(
        self,
        element: tuple[list[tuple[Tier1Output, TextExample]], Any],
    ) -> Iterable[CascadedResult]:
        failed_batch, _exc_info = element
        for tier1, example in failed_batch:
            if not isinstance(tier1, Tier1Output):
                raise TypeError(f"Expected Tier1Output key in DLQ, got {type(tier1).__name__}")
            if not isinstance(example, TextExample):
                raise TypeError(f"Expected TextExample in DLQ, got {type(example).__name__}")
            Metrics.counter(self._metrics_namespace, "tier2_fallbacks").inc()
            yield _build_tier1_result(example, tier1, tier_used="tier1_fallback")


class CascadedRunInference(beam.PTransform):
    """Provider-agnostic two-tier cascaded inference PTransform for Apache Beam.

    Executes Tier-1 ``RunInference``, routes elements whose confidence (or optional
    top-2 margin) falls below the configured threshold to Tier-2 ``RunInference`` via
    ``KeyedModelHandler``, optionally recovers Tier-2 failures via
    ``with_exception_handling()`` as ``tier1_fallback``, and merges all outputs into a
    single ``PCollection[CascadedResult]``.
    """

    def __init__(
        self,
        tier1_handler: ModelHandler[TextExample, PredictionResult, Any],
        tier2_handler: ModelHandler[TextExample, PredictionResult, Any],
        *,
        confidence_threshold: float = 0.85,
        margin_threshold: float | None = None,
        fallback_to_tier1: bool = True,
        metrics_namespace: str = DEFAULT_METRICS_NAMESPACE,
    ) -> None:
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError(
                f"confidence_threshold must be in [0.0, 1.0], got {confidence_threshold}"
            )
        if margin_threshold is not None and not 0.0 <= margin_threshold <= 1.0:
            raise ValueError(f"margin_threshold must be in [0.0, 1.0], got {margin_threshold}")

        super().__init__()
        self.tier1_handler = tier1_handler
        self.tier2_handler = tier2_handler
        self.confidence_threshold = float(confidence_threshold)
        self.margin_threshold = float(margin_threshold) if margin_threshold is not None else None
        self.fallback_to_tier1 = fallback_to_tier1
        self.metrics_namespace = metrics_namespace

    def expand(self, pcoll: beam.PCollection[TextExample]) -> beam.PCollection[CascadedResult]:
        tier1_results = pcoll | "Tier1Inference" >> RunInference(self.tier1_handler)

        routed = tier1_results | "RouteConfidence" >> beam.ParDo(
            _ConfidenceRouterDoFn(
                confidence_threshold=self.confidence_threshold,
                margin_threshold=self.margin_threshold,
                metrics_namespace=self.metrics_namespace,
            )
        ).with_outputs(TAG_RESOLVED, TAG_ESCALATED)

        resolved: beam.PCollection[CascadedResult] = routed[TAG_RESOLVED]
        escalated: beam.PCollection[tuple[Tier1Output, TextExample]] = routed[TAG_ESCALATED]

        keyed_tier2: KeyedModelHandler[Any, TextExample, PredictionResult, Any] = KeyedModelHandler(
            self.tier2_handler
        )

        if self.fallback_to_tier1:
            tier2_good, tier2_dlq = (
                escalated | "Tier2Inference" >> RunInference(keyed_tier2).with_exception_handling()
            )
            tier2_succeeded = tier2_good | "FormatTier2Success" >> beam.ParDo(
                _FormatTier2SuccessDoFn(self.metrics_namespace)
            )
            tier1_fallback = tier2_dlq.failed_inferences | "FormatTier2Fallback" >> beam.ParDo(
                _UnwrapFailedBatchDoFn(self.metrics_namespace)
            )
            return (resolved, tier2_succeeded, tier1_fallback) | "MergeResults" >> beam.Flatten()

        tier2_succeeded = (
            escalated
            | "Tier2Inference" >> RunInference(keyed_tier2)
            | "FormatTier2Success" >> beam.ParDo(_FormatTier2SuccessDoFn(self.metrics_namespace))
        )
        return (resolved, tier2_succeeded) | "MergeResults" >> beam.Flatten()
