"""Beam ModelHandler implementations for Tier-2 LLM inference and replay caching."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import threading
import time
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from apache_beam.metrics import Metrics
from apache_beam.ml.inference.base import ModelHandler, PredictionResult

from beam_cascaded_inference.types import TextExample, Tier2Output

DEFAULT_METRICS_NAMESPACE = "CascadedInference"
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
DEFAULT_API_KEY_ENV_VAR = "GEMINI_API_KEY"
RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
_RETRYABLE_MESSAGE_TOKENS = (
    "429",
    "500",
    "502",
    "503",
    "504",
    "rate limit",
    "resource exhausted",
    "temporarily unavailable",
    "timeout",
    "timed out",
)


class Tier2InferenceError(RuntimeError):
    """Raised when a Tier-2 backend fails, times out, or emits an invalid label."""


def _normalize_text(text: str) -> str:
    return " ".join(text.strip().lower().split())


def _make_cache_key(cache_namespace: str, text: str) -> str:
    payload = json.dumps([cache_namespace, _normalize_text(text)], ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _load_labels_file(labels_path: str) -> frozenset[str]:
    raw = json.loads(Path(labels_path).read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not all(isinstance(item, str) for item in raw):
        raise ValueError(f"Expected JSON list of string labels in {labels_path}")
    return frozenset(raw)


def _validate_label(label: str, valid_labels: frozenset[str] | None) -> str:
    if valid_labels is not None and label not in valid_labels:
        raise Tier2InferenceError(
            f"Tier-2 returned invalid label {label!r} outside allowed label set "
            f"({len(valid_labels)} labels)."
        )
    return label


def _emit_tier2_metrics(
    namespace: str,
    *,
    calls: int = 0,
    cache_hits: int = 0,
    input_tokens: int = 0,
    output_tokens: int = 0,
    batch_latency_ms: float | None = None,
) -> None:
    if calls:
        Metrics.counter(namespace, "tier2_calls").inc(calls)
    if cache_hits:
        Metrics.counter(namespace, "tier2_cache_hits").inc(cache_hits)
    if input_tokens:
        Metrics.counter(namespace, "num_input_tokens").inc(input_tokens)
    if output_tokens:
        Metrics.counter(namespace, "num_output_tokens").inc(output_tokens)
    if batch_latency_ms is not None:
        Metrics.distribution(namespace, "tier2_latency_ms").update(round(batch_latency_ms))


def _is_retryable_error(exc: Exception) -> bool:
    if isinstance(exc, TimeoutError):
        return True
    for attr in ("status_code", "code"):
        status = getattr(exc, attr, None)
        if isinstance(status, int) and status in RETRYABLE_STATUS_CODES:
            return True
    message = str(exc).lower()
    return any(token in message for token in _RETRYABLE_MESSAGE_TOKENS)


def _extract_usage_tokens(response: Any) -> tuple[int, int]:
    usage = getattr(response, "usage_metadata", None)
    if usage is None:
        return 0, 0
    if isinstance(usage, Mapping):
        input_tokens = usage.get("prompt_token_count", 0)
        output_tokens = usage.get("candidates_token_count", 0)
    else:
        input_tokens = getattr(usage, "prompt_token_count", 0)
        output_tokens = getattr(usage, "candidates_token_count", 0)
    return int(input_tokens or 0), int(output_tokens or 0)


@dataclass(frozen=True)
class _MockTier2Model:
    id_or_text_map: dict[str, str]
    normalized_text_map: dict[str, str]
    valid_labels: frozenset[str] | None


class MockTier2ModelHandler(ModelHandler[TextExample, PredictionResult, _MockTier2Model]):
    """Deterministic offline Tier-2 handler for unit tests, CI, and fault injection."""

    def __init__(
        self,
        *,
        default_label: str | None = None,
        label_map: Mapping[str, str] | None = None,
        use_true_label: bool = False,
        valid_labels: Collection[str] | None = None,
        labels_path: str | Path | None = None,
        fail_ids: Collection[str] = (),
        invalid_label_ids: Collection[str] = (),
        invalid_label_value: str = "__invalid_label__",
        latency_ms: float = 0.0,
        simulate_sleep: bool = False,
        input_tokens: int = 0,
        output_tokens: int = 0,
        metrics_namespace: str = DEFAULT_METRICS_NAMESPACE,
        **kwargs: Any,
    ) -> None:
        if latency_ms < 0.0:
            raise ValueError(f"latency_ms must be non-negative, got {latency_ms}")
        if input_tokens < 0 or output_tokens < 0:
            raise ValueError("Token counts must be non-negative")

        super().__init__(**kwargs)
        self._default_label = default_label
        self._label_map_items: tuple[tuple[str, str], ...] = (
            tuple(label_map.items()) if label_map is not None else ()
        )
        self._use_true_label = use_true_label
        self._valid_labels: frozenset[str] | None = (
            frozenset(valid_labels) if valid_labels is not None else None
        )
        self._labels_path: str | None = (
            str(Path(labels_path).resolve()) if labels_path is not None else None
        )
        self._fail_ids: frozenset[str] = frozenset(fail_ids)
        self._invalid_label_ids: frozenset[str] = frozenset(invalid_label_ids)
        self._invalid_label_value = invalid_label_value
        self._latency_ms = float(latency_ms)
        self._simulate_sleep = simulate_sleep
        self._input_tokens = input_tokens
        self._output_tokens = output_tokens
        self._metrics_namespace = metrics_namespace

    def get_metrics_namespace(self) -> str:
        return self._metrics_namespace

    def load_model(self) -> _MockTier2Model:
        exact_map = dict(self._label_map_items)
        normalized_map = {_normalize_text(key): value for key, value in self._label_map_items}

        valid_labels = self._valid_labels
        if valid_labels is None and self._labels_path is not None:
            valid_labels = _load_labels_file(self._labels_path)

        return _MockTier2Model(
            id_or_text_map=exact_map,
            normalized_text_map=normalized_map,
            valid_labels=valid_labels,
        )

    def _resolve_label(self, example: TextExample, model: _MockTier2Model) -> str:
        if example.example_id in self._fail_ids:
            raise Tier2InferenceError(f"Simulated Tier-2 failure for id={example.example_id!r}")
        if example.example_id in self._invalid_label_ids:
            return self._invalid_label_value
        if example.example_id in model.id_or_text_map:
            return model.id_or_text_map[example.example_id]
        normalized = _normalize_text(example.text)
        if normalized in model.normalized_text_map:
            return model.normalized_text_map[normalized]
        if self._use_true_label and example.true_label is not None:
            return example.true_label
        if self._default_label is not None:
            return self._default_label
        raise Tier2InferenceError(f"No mock label configured for id={example.example_id!r}")

    def run_inference(
        self,
        batch: Sequence[TextExample],
        model: _MockTier2Model,
        inference_args: dict[str, Any] | None = None,
    ) -> Iterable[PredictionResult]:
        if not batch:
            return []

        start = time.perf_counter()
        if self._simulate_sleep and self._latency_ms > 0.0:
            time.sleep(self._latency_ms / 1000.0)

        results: list[PredictionResult] = []
        for example in batch:
            raw_label = self._resolve_label(example, model)
            label = _validate_label(raw_label, model.valid_labels)
            output = Tier2Output(
                predicted_label=label,
                latency_ms=self._latency_ms,
                input_tokens=self._input_tokens,
                output_tokens=self._output_tokens,
                raw_response=json.dumps({"label": label}),
            )
            results.append(PredictionResult(example=example, inference=output))

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        reported_latency_ms = max(elapsed_ms, self._latency_ms)
        _emit_tier2_metrics(
            self._metrics_namespace,
            calls=len(batch),
            input_tokens=self._input_tokens * len(batch),
            output_tokens=self._output_tokens * len(batch),
            batch_latency_ms=reported_latency_ms,
        )
        return results


@dataclass
class _CachingTier2Model:
    inner_model: Any
    cache: dict[str, Tier2Output]
    write_lock: threading.Lock


class CachingTier2ModelHandler(ModelHandler[TextExample, PredictionResult, _CachingTier2Model]):
    """Disk-backed JSONL replay cache wrapper around any Tier-2 ModelHandler."""

    def __init__(
        self,
        inner_handler: ModelHandler[TextExample, PredictionResult, Any],
        cache_path: str | Path,
        *,
        cache_namespace: str = "default",
        read_only: bool = False,
        metrics_namespace: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._inner_handler = inner_handler
        self._cache_path = str(Path(cache_path).resolve())
        self._cache_namespace = cache_namespace
        self._read_only = read_only
        self._metrics_namespace = (
            metrics_namespace
            if metrics_namespace is not None
            else inner_handler.get_metrics_namespace()
        )

    def get_metrics_namespace(self) -> str:
        return self._metrics_namespace

    def _read_cache_file(self) -> dict[str, Tier2Output]:
        path = Path(self._cache_path)
        cache: dict[str, Tier2Output] = {}
        if not path.is_file():
            return cache
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                record = json.loads(line)
                cache[str(record["cache_key"])] = Tier2Output(
                    predicted_label=str(record["predicted_label"]),
                    latency_ms=float(record["latency_ms"]),
                    input_tokens=int(record.get("input_tokens", 0)),
                    output_tokens=int(record.get("output_tokens", 0)),
                    raw_response=(
                        str(record["raw_response"])
                        if record.get("raw_response") is not None
                        else None
                    ),
                )
        return cache

    def _append_cache_entries(
        self,
        entries: Sequence[tuple[str, str, Tier2Output]],
        lock: threading.Lock,
    ) -> None:
        if not entries or self._read_only:
            return
        path = Path(self._cache_path)
        with lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as fh:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
                try:
                    for cache_key, normalized_text, output in entries:
                        payload = {
                            "cache_key": cache_key,
                            "cache_namespace": self._cache_namespace,
                            "normalized_text": normalized_text,
                            "predicted_label": output.predicted_label,
                            "latency_ms": output.latency_ms,
                            "input_tokens": output.input_tokens,
                            "output_tokens": output.output_tokens,
                            "raw_response": output.raw_response,
                        }
                        fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
                    fh.flush()
                finally:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)

    def load_model(self) -> _CachingTier2Model:
        cache = self._read_cache_file()
        inner_model = self._inner_handler.load_model()
        return _CachingTier2Model(
            inner_model=inner_model,
            cache=cache,
            write_lock=threading.Lock(),
        )

    def run_inference(
        self,
        batch: Sequence[TextExample],
        model: _CachingTier2Model,
        inference_args: dict[str, Any] | None = None,
    ) -> Iterable[PredictionResult]:
        if not batch:
            return []

        start = time.perf_counter()
        results: list[PredictionResult | None] = [None] * len(batch)
        misses: list[tuple[int, str, str, TextExample]] = []
        hit_count = 0
        hit_input_tokens = 0
        hit_output_tokens = 0

        for idx, example in enumerate(batch):
            normalized = _normalize_text(example.text)
            cache_key = _make_cache_key(self._cache_namespace, example.text)
            cached = model.cache.get(cache_key)
            if cached is not None:
                results[idx] = PredictionResult(example=example, inference=cached)
                hit_count += 1
                hit_input_tokens += cached.input_tokens
                hit_output_tokens += cached.output_tokens
            else:
                misses.append((idx, cache_key, normalized, example))

        if misses:
            miss_examples = [example for _, _, _, example in misses]
            inner_results = list(
                self._inner_handler.run_inference(miss_examples, model.inner_model, inference_args)
            )
            if len(inner_results) != len(misses):
                raise Tier2InferenceError(
                    f"Inner Tier-2 handler returned {len(inner_results)} results "
                    f"for {len(misses)} missed examples."
                )

            new_entries: list[tuple[str, str, Tier2Output]] = []
            for (idx, cache_key, normalized, example), pred in zip(
                misses, inner_results, strict=True
            ):
                output = pred.inference
                if not isinstance(output, Tier2Output):
                    raise Tier2InferenceError(
                        f"Expected Tier2Output from inner handler, got {type(output).__name__}"
                    )
                results[idx] = PredictionResult(example=example, inference=output)
                model.cache[cache_key] = output
                new_entries.append((cache_key, normalized, output))

            self._append_cache_entries(new_entries, model.write_lock)

        # For pure cache-hit batches, report lookup latency directly; when misses ran,
        # inner_handler already emitted tier2_latency_ms for this batch.
        lookup_latency_ms = (time.perf_counter() - start) * 1000.0 if not misses else None
        _emit_tier2_metrics(
            self._metrics_namespace,
            cache_hits=hit_count,
            input_tokens=hit_input_tokens,
            output_tokens=hit_output_tokens,
            batch_latency_ms=lookup_latency_ms,
        )

        return [item for item in results if item is not None]


@dataclass(frozen=True)
class _GeminiTier2Model:
    client: Any
    valid_labels: frozenset[str]
    response_schema: dict[str, Any]


class GeminiTier2ModelHandler(ModelHandler[TextExample, PredictionResult, _GeminiTier2Model]):
    """Optional Google AI Studio Gemini adapter with strict schema and label validation."""

    def __init__(
        self,
        model_name: str = DEFAULT_GEMINI_MODEL,
        *,
        labels_path: str | Path | None = None,
        valid_labels: Collection[str] | None = None,
        api_key_env_var: str = DEFAULT_API_KEY_ENV_VAR,
        timeout_s: float = 15.0,
        max_retries: int = 3,
        initial_backoff_s: float = 0.5,
        metrics_namespace: str = DEFAULT_METRICS_NAMESPACE,
        **kwargs: Any,
    ) -> None:
        if not model_name.strip():
            raise ValueError("model_name must be non-empty")
        if labels_path is None and valid_labels is None:
            raise ValueError("Either labels_path or valid_labels must be provided")
        if timeout_s <= 0.0:
            raise ValueError(f"timeout_s must be positive, got {timeout_s}")
        if max_retries < 0:
            raise ValueError(f"max_retries must be non-negative, got {max_retries}")
        if initial_backoff_s < 0.0:
            raise ValueError(f"initial_backoff_s must be non-negative, got {initial_backoff_s}")

        super().__init__(**kwargs)
        self._model_name = model_name
        self._labels_path: str | None = (
            str(Path(labels_path).resolve()) if labels_path is not None else None
        )
        self._valid_labels: frozenset[str] | None = (
            frozenset(valid_labels) if valid_labels is not None else None
        )
        self._api_key_env_var = api_key_env_var
        self._timeout_s = float(timeout_s)
        self._max_retries = max_retries
        self._initial_backoff_s = float(initial_backoff_s)
        self._metrics_namespace = metrics_namespace

    def get_metrics_namespace(self) -> str:
        return self._metrics_namespace

    def load_model(self) -> _GeminiTier2Model:
        try:
            from google import genai
        except ImportError as exc:
            raise ImportError(
                "google-genai is required for GeminiTier2ModelHandler. "
                "Install it with: pip install 'beam-cascaded-inference[gemini]'"
            ) from exc

        api_key = os.environ.get(self._api_key_env_var)
        if not api_key:
            raise Tier2InferenceError(
                f"Environment variable {self._api_key_env_var!r} is not set for Gemini access."
            )

        valid_labels = self._valid_labels
        if valid_labels is None:
            assert self._labels_path is not None
            valid_labels = _load_labels_file(self._labels_path)

        if not valid_labels:
            raise ValueError("valid_labels must not be empty")

        client = genai.Client(
            api_key=api_key,
            http_options={"timeout": int(self._timeout_s * 1000)},
        )
        response_schema: dict[str, Any] = {
            "type": "OBJECT",
            "properties": {
                "label": {
                    "type": "STRING",
                    "enum": sorted(valid_labels),
                }
            },
            "required": ["label"],
        }
        return _GeminiTier2Model(
            client=client,
            valid_labels=valid_labels,
            response_schema=response_schema,
        )

    def _build_prompt(self, text: str, valid_labels: frozenset[str]) -> str:
        labels_list = ", ".join(sorted(valid_labels))
        return (
            "Classify the following banking customer query into exactly one intent label "
            f"from this list: [{labels_list}].\n\n"
            f"Query: {text}\n\n"
            'Respond strictly with JSON matching {"label": "<intent_label>"}.'
        )

    def _generate_one(self, example: TextExample, model: _GeminiTier2Model) -> Tier2Output:
        prompt = self._build_prompt(example.text, model.valid_labels)
        config: dict[str, Any] = {
            "response_mime_type": "application/json",
            "response_schema": model.response_schema,
            "temperature": 0.0,
        }

        last_exc: Exception | None = None
        start = time.perf_counter()
        response: Any = None
        for attempt in range(self._max_retries + 1):
            try:
                response = model.client.models.generate_content(
                    model=self._model_name,
                    contents=prompt,
                    config=config,
                )
                break
            except Exception as exc:
                last_exc = exc
                if _is_retryable_error(exc) and attempt < self._max_retries:
                    backoff_s = self._initial_backoff_s * (2**attempt)
                    if backoff_s > 0.0:
                        time.sleep(backoff_s)
                    continue
                raise Tier2InferenceError(
                    f"Gemini request failed for id={example.example_id!r} "
                    f"after {attempt + 1} attempt(s): {exc}"
                ) from exc
        else:  # pragma: no cover - defensive guard
            raise Tier2InferenceError(
                f"Gemini request exhausted retries for id={example.example_id!r}"
            ) from last_exc

        latency_ms = (time.perf_counter() - start) * 1000.0
        raw_text = getattr(response, "text", None)
        if not isinstance(raw_text, str) or not raw_text.strip():
            raise Tier2InferenceError(
                f"Gemini returned an empty response for id={example.example_id!r}"
            )

        try:
            payload = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise Tier2InferenceError(
                f"Gemini returned invalid JSON for id={example.example_id!r}: {raw_text!r}"
            ) from exc

        if not isinstance(payload, dict) or not isinstance(payload.get("label"), str):
            raise Tier2InferenceError(
                f"Gemini response missing string 'label' field for id={example.example_id!r}: "
                f"{payload!r}"
            )

        label = _validate_label(payload["label"], model.valid_labels)
        input_tokens, output_tokens = _extract_usage_tokens(response)
        return Tier2Output(
            predicted_label=label,
            latency_ms=latency_ms,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            raw_response=raw_text,
        )

    def run_inference(
        self,
        batch: Sequence[TextExample],
        model: _GeminiTier2Model,
        inference_args: dict[str, Any] | None = None,
    ) -> Iterable[PredictionResult]:
        if not batch:
            return []

        batch_start = time.perf_counter()
        results: list[PredictionResult] = []
        total_input_tokens = 0
        total_output_tokens = 0

        for example in batch:
            output = self._generate_one(example, model)
            total_input_tokens += output.input_tokens
            total_output_tokens += output.output_tokens
            results.append(PredictionResult(example=example, inference=output))

        batch_latency_ms = (time.perf_counter() - batch_start) * 1000.0
        _emit_tier2_metrics(
            self._metrics_namespace,
            calls=len(batch),
            input_tokens=total_input_tokens,
            output_tokens=total_output_tokens,
            batch_latency_ms=batch_latency_ms,
        )
        return results
