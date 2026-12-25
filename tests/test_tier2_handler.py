"""Unit and Beam runner tests for Tier-2 model handlers."""

from __future__ import annotations

import json
import sys
import types
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import apache_beam as beam
import cloudpickle
import pytest
from apache_beam.metrics.metric import MetricsFilter
from apache_beam.ml.inference.base import ModelHandler, PredictionResult, RunInference
from apache_beam.options.pipeline_options import PipelineOptions
from apache_beam.testing.test_pipeline import TestPipeline
from apache_beam.testing.util import assert_that, equal_to

from beam_cascaded_inference import (
    CachingTier2ModelHandler,
    GeminiTier2ModelHandler,
    MockTier2ModelHandler,
    TextExample,
    Tier2InferenceError,
    Tier2Output,
)

LABELS_PATH = Path("data/splits/labels.json")
SAMPLE_LABELS = frozenset({"card_arrival", "activate_my_card", "lost_or_stolen_card"})


class _CountingTier2Handler(ModelHandler[TextExample, PredictionResult, list[int]]):
    """Test double that tracks how many examples actually hit the inner backend."""

    def __init__(self, default_label: str = "card_arrival") -> None:
        super().__init__()
        self._default_label = default_label
        self.call_counter: list[str] = []

    def load_model(self) -> list[int]:
        return [0]

    def run_inference(
        self,
        batch: Sequence[TextExample],
        model: list[int],
        inference_args: dict[str, Any] | None = None,
    ) -> Iterable[PredictionResult]:
        model[0] += len(batch)
        results: list[PredictionResult] = []
        for ex in batch:
            self.call_counter.append(ex.example_id)
            results.append(
                PredictionResult(
                    example=ex,
                    inference=Tier2Output(
                        predicted_label=self._default_label,
                        latency_ms=5.0,
                        input_tokens=50,
                        output_tokens=6,
                        raw_response=json.dumps({"label": self._default_label}),
                    ),
                )
            )
        return results


def _install_fake_genai(
    monkeypatch: pytest.MonkeyPatch,
    *,
    responses: list[Any],
    recorded_calls: list[dict[str, Any]],
    recorded_client_kwargs: list[dict[str, Any]],
) -> None:
    response_iter = iter(responses)

    class _FakeModels:
        def generate_content(self, **kwargs: Any) -> Any:
            recorded_calls.append(kwargs)
            item = next(response_iter)
            if isinstance(item, Exception):
                raise item
            return item

    class _FakeClient:
        def __init__(self, **kwargs: Any) -> None:
            recorded_client_kwargs.append(kwargs)
            self.models = _FakeModels()

    fake_google = types.ModuleType("google")
    fake_genai = types.ModuleType("google.genai")
    fake_genai.Client = _FakeClient  # type: ignore[attr-defined]
    fake_google.genai = fake_genai  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai)


def _make_fake_response(
    text: str,
    prompt_tokens: int = 120,
    candidate_tokens: int = 7,
) -> types.SimpleNamespace:
    usage = types.SimpleNamespace(
        prompt_token_count=prompt_tokens,
        candidates_token_count=candidate_tokens,
    )
    return types.SimpleNamespace(text=text, usage_metadata=usage)


def _pred_label(result: PredictionResult) -> str:
    assert isinstance(result.inference, Tier2Output)
    return result.inference.predicted_label


def _example_id(result: PredictionResult) -> str:
    assert isinstance(result.example, TextExample)
    return result.example.example_id


def test_mock_handler_fixed_map_oracle_and_batching_kwargs() -> None:
    handler = MockTier2ModelHandler(
        default_label="card_arrival",
        label_map={"id_map": "activate_my_card", "Where is my lost card?": "lost_or_stolen_card"},
        use_true_label=True,
        valid_labels=SAMPLE_LABELS,
        latency_ms=12.5,
        input_tokens=80,
        output_tokens=5,
        min_batch_size=2,
        max_batch_size=8,
    )
    assert handler.batch_elements_kwargs() == {"min_batch_size": 2, "max_batch_size": 8}

    model = handler.load_model()
    assert list(handler.run_inference([], model)) == []

    examples = [
        TextExample("id_map", "ignored text", true_label="card_arrival"),
        TextExample("id_text", "  where IS  my   lost card? ", true_label="card_arrival"),
        TextExample("id_oracle", "something else", true_label="activate_my_card"),
        TextExample("id_default", "fallback query", true_label=None),
    ]
    results = list(handler.run_inference(examples, model))
    assert [_pred_label(r) for r in results] == [
        "activate_my_card",
        "lost_or_stolen_card",
        "activate_my_card",
        "card_arrival",
    ]
    for pred in results:
        assert isinstance(pred.inference, Tier2Output)
        assert pred.inference.latency_ms == 12.5
        assert pred.inference.input_tokens == 80
        assert pred.inference.output_tokens == 5


def test_mock_handler_failures_and_invalid_labels() -> None:
    fail_handler = MockTier2ModelHandler(
        default_label="card_arrival",
        fail_ids={"bad_1"},
        valid_labels=SAMPLE_LABELS,
    )
    fail_model = fail_handler.load_model()
    with pytest.raises(Tier2InferenceError, match="Simulated Tier-2 failure"):
        list(fail_handler.run_inference([TextExample("bad_1", "boom")], fail_model))

    invalid_handler = MockTier2ModelHandler(
        default_label="card_arrival",
        invalid_label_ids={"halluc_1"},
        labels_path=LABELS_PATH,
    )
    invalid_model = invalid_handler.load_model()
    with pytest.raises(Tier2InferenceError, match="invalid label"):
        list(invalid_handler.run_inference([TextExample("halluc_1", "oops")], invalid_model))

    unconfigured = MockTier2ModelHandler()
    with pytest.raises(Tier2InferenceError, match="No mock label configured"):
        list(unconfigured.run_inference([TextExample("x", "no label")], unconfigured.load_model()))


def test_caching_handler_miss_write_hit_normalization_and_read_only(tmp_path: Path) -> None:
    cache_path = tmp_path / "tier2_cache.jsonl"
    inner = _CountingTier2Handler(default_label="card_arrival")
    caching = CachingTier2ModelHandler(
        inner,
        cache_path=cache_path,
        cache_namespace="b77_v1",
        read_only=False,
    )
    model = caching.load_model()

    # First run: cache miss writes to disk.
    first_batch = [
        TextExample("e1", "Where is my card?"),
        TextExample("e2", "Activate my new card"),
    ]
    first_results = list(caching.run_inference(first_batch, model))
    assert [_pred_label(r) for r in first_results] == ["card_arrival", "card_arrival"]
    assert inner.call_counter == ["e1", "e2"]
    assert cache_path.is_file()

    # Second run with fresh handler + read_only=True: casing/whitespace differences hit cache.
    inner_replay = _CountingTier2Handler(default_label="lost_or_stolen_card")
    replay = CachingTier2ModelHandler(
        inner_replay,
        cache_path=cache_path,
        cache_namespace="b77_v1",
        read_only=True,
    )
    replay_model = replay.load_model()

    # Mixed batch: normalized hit, new miss (not written in read_only mode), second hit.
    mixed_batch = [
        TextExample("e1_renamed", "  where   is MY card? ", true_label="card_arrival"),
        TextExample("e3_new", "I need a refund"),
        TextExample("e2_renamed", "activate my   new card"),
    ]
    mixed_results = list(replay.run_inference(mixed_batch, replay_model))
    assert inner_replay.call_counter == ["e3_new"]
    assert [_example_id(r) for r in mixed_results] == ["e1_renamed", "e3_new", "e2_renamed"]
    assert [_pred_label(r) for r in mixed_results] == [
        "card_arrival",
        "lost_or_stolen_card",
        "card_arrival",
    ]

    # Verify read_only=True did not append e3_new to disk.
    lines = [line for line in cache_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 2


def test_gemini_handler_schema_tokens_retries_and_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded_calls: list[dict[str, Any]] = []
    recorded_client_kwargs: list[dict[str, Any]] = []

    class _RateLimitError(RuntimeError):
        status_code = 429

    _install_fake_genai(
        monkeypatch,
        responses=[
            _RateLimitError("Too many requests"),
            _make_fake_response('{"label": "card_arrival"}', prompt_tokens=140, candidate_tokens=9),
            _make_fake_response('{"label": "not_a_banking77_label"}'),
            _make_fake_response("not valid json"),
            TimeoutError("request timed out"),
            TimeoutError("request timed out"),
        ],
        recorded_calls=recorded_calls,
        recorded_client_kwargs=recorded_client_kwargs,
    )
    monkeypatch.setenv("TEST_GEMINI_KEY", "super-secret-key")

    handler = GeminiTier2ModelHandler(
        model_name="gemini-2.5-flash",
        labels_path=LABELS_PATH,
        api_key_env_var="TEST_GEMINI_KEY",
        timeout_s=5.0,
        max_retries=1,
        initial_backoff_s=0.0,
    )

    # Ensure raw API key is never stored on or pickled with the handler.
    pickled = cloudpickle.dumps(handler)
    assert b"super-secret-key" not in pickled

    model = handler.load_model()
    assert recorded_client_kwargs[0]["api_key"] == "super-secret-key"
    assert recorded_client_kwargs[0]["http_options"] == {"timeout": 5000}

    # First call hits 429, retries once, succeeds, and extracts real tokens.
    results = list(handler.run_inference([TextExample("g1", "where is my card")], model))
    assert len(results) == 1
    out = results[0].inference
    assert isinstance(out, Tier2Output)
    assert out.predicted_label == "card_arrival"
    assert out.input_tokens == 140
    assert out.output_tokens == 9
    assert len(recorded_calls) == 2

    # Structured output schema must constrain enum to all 77 Banking77 labels.
    labels_77 = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
    sent_config = recorded_calls[0]["config"]
    assert sent_config["response_mime_type"] == "application/json"
    assert sent_config["response_schema"]["properties"]["label"]["enum"] == sorted(labels_77)

    # Hallucinated label rejected by strict post-validation.
    with pytest.raises(Tier2InferenceError, match="invalid label"):
        list(handler.run_inference([TextExample("g2", "bad label")], model))

    # Malformed JSON rejected.
    with pytest.raises(Tier2InferenceError, match="invalid JSON"):
        list(handler.run_inference([TextExample("g3", "bad json")], model))

    # Persistent timeout exhausts retries and raises Tier2InferenceError.
    with pytest.raises(Tier2InferenceError, match="after 2 attempt"):
        list(handler.run_inference([TextExample("g4", "slow")], model))


def test_gemini_handler_missing_api_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_genai(monkeypatch, responses=[], recorded_calls=[], recorded_client_kwargs=[])
    monkeypatch.delenv("MISSING_GEMINI_KEY", raising=False)
    handler = GeminiTier2ModelHandler(
        labels_path=LABELS_PATH,
        api_key_env_var="MISSING_GEMINI_KEY",
    )
    with pytest.raises(Tier2InferenceError, match="MISSING_GEMINI_KEY"):
        handler.load_model()


def test_all_handlers_cloudpickle_serializable(tmp_path: Path) -> None:
    mock_h = MockTier2ModelHandler(default_label="card_arrival", valid_labels=SAMPLE_LABELS)
    cache_h = CachingTier2ModelHandler(mock_h, cache_path=tmp_path / "cache.jsonl")
    gemini_h = GeminiTier2ModelHandler(valid_labels=SAMPLE_LABELS)

    for handler in (mock_h, cache_h, gemini_h):
        restored = cloudpickle.loads(cloudpickle.dumps(handler))
        assert type(restored) is type(handler)


def _summarize(result: PredictionResult) -> tuple[str, str, int, int]:
    assert isinstance(result.example, TextExample)
    assert isinstance(result.inference, Tier2Output)
    return (
        result.example.example_id,
        result.inference.predicted_label,
        result.inference.input_tokens,
        result.inference.output_tokens,
    )


@pytest.mark.parametrize("runner", ["FnApiRunner", "PrismRunner"])
def test_tier2_run_inference_and_metrics_on_beam_runners(runner: str, tmp_path: Path) -> None:
    examples = [
        TextExample("b1", "Where is my card?", true_label="card_arrival"),
        TextExample("b2", "Please activate my card", true_label="activate_my_card"),
        TextExample("b3", "My card was stolen", true_label="lost_or_stolen_card"),
        TextExample("b4", "Still waiting on delivery", true_label="card_arrival"),
    ]
    expected = [(ex.example_id, str(ex.true_label), 100, 10) for ex in examples]
    cache_path = tmp_path / f"replay_{runner}.jsonl"

    # Cold pass: populates cache via MockTier2ModelHandler and emits tier2_calls + tokens.
    cold_ns = f"Tier2Cold_{runner}"
    cold_handler = CachingTier2ModelHandler(
        MockTier2ModelHandler(
            use_true_label=True,
            valid_labels=SAMPLE_LABELS,
            latency_ms=8.0,
            input_tokens=100,
            output_tokens=10,
            metrics_namespace=cold_ns,
        ),
        cache_path=cache_path,
        read_only=False,
        max_batch_size=2,
    )
    with TestPipeline(options=PipelineOptions([f"--runner={runner}"])) as p_cold:
        cold_out = (
            p_cold
            | "CreateCold" >> beam.Create(examples)
            | "Tier2Cold" >> RunInference(cold_handler)
            | "SummarizeCold" >> beam.Map(_summarize)
        )
        assert_that(cold_out, equal_to(expected))

    cold_res: Any = p_cold.result
    cold_metrics = cold_res.metrics().query(MetricsFilter().with_namespace(cold_ns))
    cold_counters = {c.key.metric.name: c.committed for c in cold_metrics["counters"]}
    cold_dists = {d.key.metric.name: d.committed for d in cold_metrics["distributions"]}
    assert cold_counters.get("tier2_calls") == 4
    assert cold_counters.get("tier2_cache_hits", 0) == 0
    assert cold_counters.get("num_input_tokens") == 400
    assert cold_counters.get("num_output_tokens") == 40
    assert cold_dists["tier2_latency_ms"].count >= 1

    # Warm replay pass: read_only=True with an inner handler that fails every ID,
    # proving all 4 elements are served strictly from the JSONL cache.
    warm_ns = f"Tier2Warm_{runner}"
    warm_handler = CachingTier2ModelHandler(
        MockTier2ModelHandler(
            fail_ids={ex.example_id for ex in examples},
            metrics_namespace=warm_ns,
        ),
        cache_path=cache_path,
        read_only=True,
        max_batch_size=2,
    )
    with TestPipeline(options=PipelineOptions([f"--runner={runner}"])) as p_warm:
        warm_out = (
            p_warm
            | "CreateWarm" >> beam.Create(examples)
            | "Tier2Warm" >> RunInference(warm_handler)
            | "SummarizeWarm" >> beam.Map(_summarize)
        )
        assert_that(warm_out, equal_to(expected))

    warm_res: Any = p_warm.result
    warm_metrics = warm_res.metrics().query(MetricsFilter().with_namespace(warm_ns))
    warm_counters = {c.key.metric.name: c.committed for c in warm_metrics["counters"]}
    warm_dists = {d.key.metric.name: d.committed for d in warm_metrics["distributions"]}
    assert warm_counters.get("tier2_calls", 0) == 0
    assert warm_counters.get("tier2_cache_hits") == 4
    assert warm_counters.get("num_input_tokens") == 400
    assert warm_counters.get("num_output_tokens") == 40
    assert warm_dists["tier2_latency_ms"].count >= 1
