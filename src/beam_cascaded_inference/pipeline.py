"""Reusable Beam pipeline runner, metrics extraction, and cost-estimation helpers."""

from __future__ import annotations

import json
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import apache_beam as beam
from apache_beam.metrics.metric import MetricsFilter
from apache_beam.ml.inference.base import ModelHandler, PredictionResult
from apache_beam.options.pipeline_options import PipelineOptions

from beam_cascaded_inference.cascade import CascadedRunInference
from beam_cascaded_inference.tier1_handler import DEFAULT_METRICS_NAMESPACE
from beam_cascaded_inference.types import CascadedResult, TextExample

DEFAULT_VAL_PATH = "data/splits/val.jsonl"
DEFAULT_ARTIFACTS_DIR = "artifacts/tier1"
DEFAULT_LABELS_PATH = "data/splits/labels.json"
DEFAULT_PRICING_PRESET = "gemini-3.5-flash-lite"

# (input_usd_per_1m_tokens, output_usd_per_1m_tokens)
PRICING_PRESETS: dict[str, tuple[float, float]] = {
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-4-hydrogen": (1.50, 7.50),
}

SUPPORTED_RUNNERS = frozenset({"FnApiRunner", "PrismRunner"})

_TRACKED_COUNTERS = (
    "tier1_resolved",
    "tier2_escalated",
    "tier2_succeeded",
    "tier2_fallbacks",
    "tier1_model_loads",
    "tier2_calls",
    "tier2_cache_hits",
    "num_input_tokens",
    "num_output_tokens",
)
_TRACKED_DISTRIBUTIONS = (
    "tier1_latency_ms",
    "tier2_latency_ms",
)


def is_test_split_path(path: str | Path) -> bool:
    """Return True if the file name refers to a frozen test split."""
    p = Path(path)
    name = p.name.lower()
    stem = p.stem.lower()
    return (
        stem == "test"
        or name == "test.jsonl"
        or name.startswith("test_")
        or name.endswith("_test.jsonl")
    )


def guard_test_split(path: str | Path, *, allow_test_split: bool = False) -> None:
    """Block accidental access to frozen test splits unless explicitly allowed."""
    if is_test_split_path(path) and not allow_test_split:
        raise ValueError(
            f"Refusing to read frozen test split {str(path)!r}. "
            "Pass allow_test_split=True / --allow-test-split only for final evaluation."
        )


def load_examples(
    path: str | Path,
    *,
    limit: int | None = None,
    allow_test_split: bool = False,
) -> list[TextExample]:
    """Load Banking77 JSONL rows into immutable TextExample records."""
    guard_test_split(path, allow_test_split=allow_test_split)
    if limit is not None and limit <= 0:
        raise ValueError(f"limit must be positive when set, got {limit}")

    examples: list[TextExample] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            example_id = row.get("example_id", row.get("id"))
            true_label = row.get("true_label", row.get("label_name"))
            examples.append(
                TextExample(
                    example_id=str(example_id),
                    text=str(row["text"]),
                    true_label=str(true_label) if true_label is not None else None,
                )
            )
            if limit is not None and len(examples) >= limit:
                break
    return examples


def estimate_token_cost_usd(
    input_tokens: int,
    output_tokens: int,
    pricing_preset: str = DEFAULT_PRICING_PRESET,
) -> float:
    """Estimate USD LLM cost from token counts using a named pricing preset."""
    if input_tokens < 0 or output_tokens < 0:
        raise ValueError("Token counts must be non-negative")
    if pricing_preset not in PRICING_PRESETS:
        raise ValueError(
            f"Unknown pricing preset {pricing_preset!r}. Expected one of: {sorted(PRICING_PRESETS)}"
        )
    input_rate, output_rate = PRICING_PRESETS[pricing_preset]
    return (input_tokens / 1_000_000.0) * input_rate + (output_tokens / 1_000_000.0) * output_rate


def _serialize_result(result: CascadedResult) -> str:
    return json.dumps(asdict(result), ensure_ascii=False)


def _deserialize_result(line: str) -> CascadedResult:
    data = json.loads(line)
    return CascadedResult(
        example_id=str(data["example_id"]),
        text=str(data["text"]),
        predicted_label=str(data["predicted_label"]),
        confidence=float(data["confidence"]),
        tier_used=data["tier_used"],
        tier1_label=str(data["tier1_label"]),
        tier1_confidence=float(data["tier1_confidence"]),
        tier1_margin=float(data["tier1_margin"]),
        tier1_latency_ms=float(data["tier1_latency_ms"]),
        tier2_latency_ms=float(data.get("tier2_latency_ms", 0.0)),
        input_tokens=int(data.get("input_tokens", 0)),
        output_tokens=int(data.get("output_tokens", 0)),
        true_label=str(data["true_label"]) if data.get("true_label") is not None else None,
    )


def extract_metrics_summary(
    pipeline_result: Any,
    namespace: str = DEFAULT_METRICS_NAMESPACE,
) -> dict[str, Any]:
    """Extract tracked counters and distributions from a finished Beam PipelineResult."""
    queried = pipeline_result.metrics().query(MetricsFilter().with_namespace(namespace))
    raw_counters = {c.key.metric.name: int(c.committed) for c in queried["counters"]}
    raw_dists = {d.key.metric.name: d.committed for d in queried["distributions"]}

    counters: dict[str, int] = {name: raw_counters.get(name, 0) for name in _TRACKED_COUNTERS}
    distributions: dict[str, dict[str, float | int] | None] = {}
    for name in _TRACKED_DISTRIBUTIONS:
        dist = raw_dists.get(name)
        if dist is None or dist.count == 0:
            distributions[name] = None
        else:
            distributions[name] = {
                "count": int(dist.count),
                "sum": int(dist.sum),
                "mean": float(dist.mean),
                "min": int(dist.min),
                "max": int(dist.max),
            }

    return {
        "namespace": namespace,
        "counters": counters,
        "distributions": distributions,
    }


def compute_evaluation_summary(
    results: Sequence[CascadedResult],
    metrics_summary: Mapping[str, Any],
    wall_clock_s: float,
    *,
    pricing_preset: str = DEFAULT_PRICING_PRESET,
) -> dict[str, Any]:
    """Compute accuracy, routing, latency, throughput, and projected API cost metrics."""
    if pricing_preset not in PRICING_PRESETS:
        raise ValueError(
            f"Unknown pricing preset {pricing_preset!r}. Expected one of: {sorted(PRICING_PRESETS)}"
        )

    total_examples = len(results)
    labeled = [r for r in results if r.true_label is not None]
    correct = sum(1 for r in labeled if r.predicted_label == r.true_label)
    accuracy: float | None = (correct / len(labeled)) if labeled else None

    tier1_resolved = sum(1 for r in results if r.tier_used == "tier1")
    tier2_succeeded = sum(1 for r in results if r.tier_used == "tier2")
    tier2_fallbacks = sum(1 for r in results if r.tier_used == "tier1_fallback")
    tier2_escalated = tier2_succeeded + tier2_fallbacks

    escalation_rate = (tier2_escalated / total_examples) if total_examples else 0.0
    fallback_rate = (tier2_fallbacks / tier2_escalated) if tier2_escalated else 0.0
    throughput_eps = (total_examples / wall_clock_s) if wall_clock_s > 0.0 else 0.0

    counters: Mapping[str, int] = metrics_summary.get("counters", {})
    distributions: Mapping[str, dict[str, float | int] | None] = metrics_summary.get(
        "distributions", {}
    )

    input_tokens = int(counters.get("num_input_tokens", 0))
    output_tokens = int(counters.get("num_output_tokens", 0))

    scale_to_100k = (100_000.0 / total_examples) if total_examples else 0.0
    cost_by_preset: dict[str, dict[str, float]] = {}
    for preset in PRICING_PRESETS:
        total_usd = estimate_token_cost_usd(input_tokens, output_tokens, preset)
        cost_by_preset[preset] = {
            "total_usd": total_usd,
            "per_100k_usd": total_usd * scale_to_100k,
        }

    return {
        "total_examples": total_examples,
        "labeled_examples": len(labeled),
        "accuracy": accuracy,
        "tier1_resolved": tier1_resolved,
        "tier2_escalated": tier2_escalated,
        "tier2_succeeded": tier2_succeeded,
        "tier2_fallbacks": tier2_fallbacks,
        "tier1_model_loads": int(counters.get("tier1_model_loads", 0)),
        "tier2_calls": int(counters.get("tier2_calls", 0)),
        "tier2_cache_hits": int(counters.get("tier2_cache_hits", 0)),
        "escalation_rate": escalation_rate,
        "fallback_rate": fallback_rate,
        "wall_clock_s": float(wall_clock_s),
        "throughput_eps": throughput_eps,
        # Always pull latency from Beam's per-batch distribution metric, never summing rows.
        "tier1_latency_ms": distributions.get("tier1_latency_ms"),
        "tier2_latency_ms": distributions.get("tier2_latency_ms"),
        "num_input_tokens": input_tokens,
        "num_output_tokens": output_tokens,
        "pricing_preset": pricing_preset,
        "estimated_cost_usd": cost_by_preset[pricing_preset]["total_usd"],
        "projected_cost_per_100k_usd": cost_by_preset[pricing_preset]["per_100k_usd"],
        "cost_by_preset": cost_by_preset,
    }


def run_cascade_pipeline(
    examples: Sequence[TextExample],
    tier1_handler: ModelHandler[TextExample, PredictionResult, Any],
    tier2_handler: ModelHandler[TextExample, PredictionResult, Any],
    *,
    runner: str = "FnApiRunner",
    confidence_threshold: float = 0.85,
    margin_threshold: float | None = None,
    fallback_to_tier1: bool = True,
    metrics_namespace: str = DEFAULT_METRICS_NAMESPACE,
) -> tuple[list[CascadedResult], dict[str, Any], float]:
    """Execute CascadedRunInference on a Beam runner and return results, metrics, and runtime."""
    if runner not in SUPPORTED_RUNNERS:
        raise ValueError(
            f"Unsupported runner {runner!r}. Expected one of: {sorted(SUPPORTED_RUNNERS)}"
        )

    with tempfile.TemporaryDirectory(prefix="beam_cascade_") as tmpdir:
        output_prefix = str(Path(tmpdir) / "results")
        options = PipelineOptions([f"--runner={runner}"])

        start = time.perf_counter()
        pipeline = beam.Pipeline(options=options)
        _ = (
            pipeline
            | "CreateExamples" >> beam.Create(list(examples))
            | "CascadedRunInference"
            >> CascadedRunInference(
                tier1_handler=tier1_handler,
                tier2_handler=tier2_handler,
                confidence_threshold=confidence_threshold,
                margin_threshold=margin_threshold,
                fallback_to_tier1=fallback_to_tier1,
                metrics_namespace=metrics_namespace,
            )
            | "SerializeResults" >> beam.Map(_serialize_result)
            | "WriteTempResults"
            >> beam.io.WriteToText(
                output_prefix,
                file_name_suffix=".jsonl",
                shard_name_template="",
            )
        )
        pipeline_result = pipeline.run()
        pipeline_result.wait_until_finish()
        wall_clock_s = time.perf_counter() - start

        output_path = Path(f"{output_prefix}.jsonl")
        results: list[CascadedResult] = []
        if output_path.is_file():
            with output_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        results.append(_deserialize_result(line))

    metrics_summary = extract_metrics_summary(pipeline_result, namespace=metrics_namespace)
    return results, metrics_summary, wall_clock_s
