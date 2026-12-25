"""Unit and Beam runner tests for types.py and Tier1OnnxModelHandler."""

from __future__ import annotations

import json
from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any

import apache_beam as beam
import cloudpickle
import numpy as np
import pytest
from apache_beam.metrics.metric import MetricsFilter
from apache_beam.ml.inference.base import PredictionResult, RunInference
from apache_beam.options.pipeline_options import PipelineOptions
from apache_beam.testing.test_pipeline import TestPipeline
from apache_beam.testing.util import assert_that, equal_to

from beam_cascaded_inference import (
    CascadedResult,
    TextExample,
    Tier1OnnxModelHandler,
    Tier1Output,
    Tier2Output,
)

ARTIFACTS_DIR = Path("artifacts/tier1")
SPLITS_DIR = Path("data/splits")
LABELS_PATH = SPLITS_DIR / "labels.json"
VAL_SPLIT_PATH = SPLITS_DIR / "val.jsonl"


def _load_val_examples(limit: int = 32) -> list[TextExample]:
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


def _softmax_ref(logits: np.ndarray, temperature: float) -> np.ndarray:
    scaled = logits.astype(np.float64) / temperature
    shifted = scaled - np.max(scaled, axis=1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=1, keepdims=True)


def test_types_are_frozen_dataclasses() -> None:
    ex = TextExample(example_id="id_1", text="hi")
    assert ex.true_label is None
    with pytest.raises(FrozenInstanceError):
        ex.text = "changed"  # type: ignore[misc]

    t1 = Tier1Output(predicted_label="a", confidence=0.9, top2_margin=0.5, latency_ms=1.2)
    assert t1.top_k == ()
    with pytest.raises(FrozenInstanceError):
        t1.confidence = 0.5  # type: ignore[misc]

    t2 = Tier2Output(predicted_label="b", latency_ms=12.0)
    assert t2.input_tokens == 0
    assert t2.output_tokens == 0
    assert t2.raw_response is None
    with pytest.raises(FrozenInstanceError):
        t2.predicted_label = "c"  # type: ignore[misc]

    res = CascadedResult(
        example_id="id_1",
        text="hi",
        predicted_label="a",
        confidence=0.9,
        tier_used="tier1",
        tier1_label="a",
        tier1_confidence=0.9,
        tier1_margin=0.5,
        tier1_latency_ms=1.2,
    )
    assert res.tier2_latency_ms == 0.0
    assert res.input_tokens == 0
    assert res.output_tokens == 0
    assert res.true_label is None
    with pytest.raises(FrozenInstanceError):
        res.tier_used = "tier2"  # type: ignore[misc]


def test_handler_validates_constructor_args() -> None:
    with pytest.raises(ValueError, match="top_k must be positive"):
        Tier1OnnxModelHandler(ARTIFACTS_DIR, LABELS_PATH, top_k=0)
    with pytest.raises(ValueError, match="temperature must be positive"):
        Tier1OnnxModelHandler(ARTIFACTS_DIR, LABELS_PATH, temperature=0.0)
    with pytest.raises(ValueError, match="max_length must be positive"):
        Tier1OnnxModelHandler(ARTIFACTS_DIR, LABELS_PATH, max_length=-1)


def test_empty_batch_returns_empty_list() -> None:
    handler = Tier1OnnxModelHandler(ARTIFACTS_DIR, LABELS_PATH)
    model = handler.load_model()
    assert list(handler.run_inference([], model)) == []


def test_tier1_serving_parity_with_week1_val_logits() -> None:
    examples = _load_val_examples(limit=32)
    labels: list[str] = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
    calibration = json.loads((ARTIFACTS_DIR / "calibration.json").read_text(encoding="utf-8"))
    temperature = float(calibration["temperature"])

    with np.load(ARTIFACTS_DIR / "val_logits.npz", allow_pickle=False) as val_data:
        val_ids = val_data["ids"].tolist()
        val_logits = np.asarray(val_data["logits"], dtype=np.float32)

    with np.load(ARTIFACTS_DIR / "linear_head.npz", allow_pickle=False) as head_data:
        classes = np.asarray(head_data["classes"], dtype=np.int64)

    id_to_row = {str(example_id): idx for idx, example_id in enumerate(val_ids)}
    ref_logits = np.stack([val_logits[id_to_row[ex.example_id]] for ex in examples], axis=0)
    ref_probs = _softmax_ref(ref_logits, temperature=temperature)

    handler = Tier1OnnxModelHandler(ARTIFACTS_DIR, LABELS_PATH, top_k=5)
    model = handler.load_model()
    results = list(handler.run_inference(examples, model))

    assert len(results) == len(examples)
    for row_idx, (ex, pred_result) in enumerate(zip(examples, results, strict=True)):
        assert isinstance(pred_result, PredictionResult)
        assert pred_result.example == ex
        out = pred_result.inference
        assert isinstance(out, Tier1Output)

        row_probs = ref_probs[row_idx]
        order = np.argsort(-row_probs)
        ref_label = labels[int(classes[int(order[0])])]
        ref_conf = float(row_probs[int(order[0])])
        ref_margin = float(ref_conf - row_probs[int(order[1])])

        assert out.predicted_label == ref_label
        assert out.confidence == pytest.approx(ref_conf, abs=1e-4)
        assert out.top2_margin == pytest.approx(ref_margin, abs=1e-4)
        assert out.latency_ms >= 0.0
        assert len(out.top_k) == 5
        assert out.top_k[0][0] == out.predicted_label
        top_k_probs = [score for _, score in out.top_k]
        assert top_k_probs == sorted(top_k_probs, reverse=True)


def test_temperature_override_preserves_label_and_changes_confidence() -> None:
    examples = _load_val_examples(limit=16)

    calibrated_handler = Tier1OnnxModelHandler(ARTIFACTS_DIR, LABELS_PATH, temperature=None)
    uncalibrated_handler = Tier1OnnxModelHandler(ARTIFACTS_DIR, LABELS_PATH, temperature=1.0)

    calibrated_out = list(
        calibrated_handler.run_inference(examples, calibrated_handler.load_model())
    )
    uncalibrated_out = list(
        uncalibrated_handler.run_inference(examples, uncalibrated_handler.load_model())
    )

    for cal, uncal in zip(calibrated_out, uncalibrated_out, strict=True):
        assert isinstance(cal.inference, Tier1Output)
        assert isinstance(uncal.inference, Tier1Output)
        assert cal.inference.predicted_label == uncal.inference.predicted_label
        assert cal.inference.confidence != pytest.approx(uncal.inference.confidence, abs=1e-4)


def test_handler_is_cloudpickle_serializable() -> None:
    handler = Tier1OnnxModelHandler(
        ARTIFACTS_DIR,
        LABELS_PATH,
        top_k=5,
        max_batch_size=8,
    )
    restored: Tier1OnnxModelHandler = cloudpickle.loads(cloudpickle.dumps(handler))
    examples = _load_val_examples(limit=4)
    results = list(restored.run_inference(examples, restored.load_model()))
    assert len(results) == 4


def _extract_summary(result: PredictionResult) -> tuple[str, str | None, str, float]:
    assert isinstance(result.example, TextExample)
    assert isinstance(result.inference, Tier1Output)
    ex = result.example
    out = result.inference
    return (ex.example_id, ex.true_label, out.predicted_label, round(out.confidence, 4))


@pytest.mark.parametrize("runner", ["FnApiRunner", "PrismRunner"])
def test_run_inference_on_beam_runners(runner: str) -> None:
    examples = _load_val_examples(limit=12)
    namespace = f"CascadedInferenceTest_{runner}"

    direct_handler = Tier1OnnxModelHandler(
        ARTIFACTS_DIR,
        LABELS_PATH,
        top_k=5,
        max_batch_size=6,
        metrics_namespace=namespace,
    )
    expected = [
        _extract_summary(pred)
        for pred in direct_handler.run_inference(examples, direct_handler.load_model())
    ]

    pipeline_handler = Tier1OnnxModelHandler(
        ARTIFACTS_DIR,
        LABELS_PATH,
        top_k=5,
        max_batch_size=6,
        metrics_namespace=namespace,
    )
    options = PipelineOptions([f"--runner={runner}"])
    with TestPipeline(options=options) as p:
        outputs = (
            p
            | "CreateExamples" >> beam.Create(examples)
            | "Tier1Inference" >> RunInference(pipeline_handler)
            | "Summarize" >> beam.Map(_extract_summary)
        )
        assert_that(outputs, equal_to(expected))

    pipeline_result: Any = p.result
    queried = pipeline_result.metrics().query(MetricsFilter().with_namespace(namespace))
    counters = {c.key.metric.name: c.committed for c in queried["counters"]}
    distributions = {d.key.metric.name: d.committed for d in queried["distributions"]}

    assert "tier1_latency_ms" in distributions
    assert distributions["tier1_latency_ms"].count >= 1
    assert counters.get("tier1_model_loads") == 1
