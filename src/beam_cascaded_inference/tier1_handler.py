"""Beam ModelHandler for the local ONNX + calibrated linear-head Tier-1 classifier."""

from __future__ import annotations

import json
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import onnxruntime as ort
from apache_beam.metrics import Metrics
from apache_beam.ml.inference.base import ModelHandler, PredictionResult
from tokenizers import CompiledTokenizer, Padding, Tokenizer, Truncation

from beam_cascaded_inference.types import TextExample, Tier1Output

DEFAULT_ARTIFACTS_DIR = "artifacts/tier1"
DEFAULT_LABELS_PATH = "data/splits/labels.json"
DEFAULT_ONNX_FILENAME = "onnx/model.onnx"
TOKENIZER_FILENAME = "tokenizer.json"
DEFAULT_METRICS_NAMESPACE = "CascadedInference"


@dataclass
class _Tier1ModelBundle:
    """Loaded Tier-1 runtime state held per worker by Beam's Shared handle."""

    tokenizer: CompiledTokenizer
    session: ort.InferenceSession
    input_names: frozenset[str]
    output_name: str
    coef: npt.NDArray[np.float32]
    intercept: npt.NDArray[np.float32]
    classes: npt.NDArray[np.int64]
    label_names: tuple[str, ...]
    temperature: float
    # Beam runs load_model() during DoFn.setup() outside a bundle metrics container,
    # so flush the load counter on the first run_inference() call (mirroring Beam's
    # _MetricsCollector load-latency cache).
    load_metric_reported: bool = False


def _softmax(logits: npt.NDArray[Any], temperature: float = 1.0) -> npt.NDArray[np.float64]:
    """Compute numerically stable temperature-scaled softmax probabilities."""
    if temperature <= 0.0:
        raise ValueError(f"temperature must be positive, got {temperature}")
    scaled = np.asarray(logits, dtype=np.float64) / temperature
    shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=-1, keepdims=True)


def _encode_batch(
    texts: Sequence[str],
    model: _Tier1ModelBundle,
) -> npt.NDArray[np.float32]:
    """Encode a batch of texts into L2-normalized float32 embeddings."""
    encodings = model.tokenizer.encode_batch(list(texts))

    attention_mask_i64 = np.asarray([enc.attention_mask for enc in encodings], dtype=np.int64)
    feed: dict[str, npt.NDArray[np.int64]] = {}
    if "input_ids" in model.input_names:
        feed["input_ids"] = np.asarray([enc.ids for enc in encodings], dtype=np.int64)
    if "attention_mask" in model.input_names:
        feed["attention_mask"] = attention_mask_i64
    if "token_type_ids" in model.input_names:
        feed["token_type_ids"] = np.asarray([enc.type_ids for enc in encodings], dtype=np.int64)

    raw_hidden = model.session.run([model.output_name], feed)[0]
    last_hidden = np.asarray(raw_hidden, dtype=np.float32)

    mask = attention_mask_i64[:, :, np.newaxis].astype(np.float32)
    summed = np.sum(last_hidden * mask, axis=1)
    counts = np.clip(np.sum(mask, axis=1), a_min=1e-9, a_max=None)
    pooled = summed / counts

    norms = np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12)
    return (pooled / norms).astype(np.float32, copy=False)


class Tier1OnnxModelHandler(ModelHandler[TextExample, PredictionResult, _Tier1ModelBundle]):
    """Apache Beam ModelHandler running frozen MiniLM ONNX + calibrated linear head.

    Produces ``PredictionResult(example=TextExample, inference=Tier1Output)`` for each
    input element. Emits:
      - ``tier1_model_loads`` (counter): incremented once per ``load_model()`` call.
      - ``tier1_latency_ms`` (distribution): per-batch inference latency in milliseconds.
    """

    def __init__(
        self,
        artifacts_dir: str | Path = DEFAULT_ARTIFACTS_DIR,
        labels_path: str | Path = DEFAULT_LABELS_PATH,
        *,
        top_k: int = 5,
        temperature: float | None = None,
        max_length: int | None = None,
        onnx_filename: str | None = None,
        providers: tuple[str, ...] = ("CPUExecutionProvider",),
        metrics_namespace: str = DEFAULT_METRICS_NAMESPACE,
        **kwargs: Any,
    ) -> None:
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")
        if temperature is not None and temperature <= 0.0:
            raise ValueError(f"temperature must be positive, got {temperature}")
        if max_length is not None and max_length <= 0:
            raise ValueError(f"max_length must be positive, got {max_length}")

        super().__init__(**kwargs)
        # Resolve to absolute strings so out-of-process workers (e.g. PrismRunner)
        # locate artifacts regardless of their working directory.
        self._artifacts_dir = str(Path(artifacts_dir).resolve())
        self._labels_path = str(Path(labels_path).resolve())
        self._top_k = top_k
        self._temperature_override = temperature
        self._max_length_override = max_length
        self._onnx_filename_override = onnx_filename
        self._providers = tuple(providers)
        self._metrics_namespace = metrics_namespace

    def get_metrics_namespace(self) -> str:
        return self._metrics_namespace

    def load_model(self) -> _Tier1ModelBundle:
        artifacts_dir = Path(self._artifacts_dir)
        metadata_path = artifacts_dir / "metadata.json"
        metadata: dict[str, Any] = {}
        if metadata_path.is_file():
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

        max_length = (
            self._max_length_override
            if self._max_length_override is not None
            else int(metadata.get("max_length", 128))
        )
        onnx_filename = (
            self._onnx_filename_override
            if self._onnx_filename_override is not None
            else str(metadata.get("onnx_filename", DEFAULT_ONNX_FILENAME))
        )

        if self._temperature_override is not None:
            temperature = float(self._temperature_override)
        else:
            calibration_path = artifacts_dir / "calibration.json"
            if calibration_path.is_file():
                calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
                temperature = float(calibration["temperature"])
            else:
                temperature = 1.0

        if temperature <= 0.0:
            raise ValueError(f"Resolved temperature must be positive, got {temperature}")

        encoder_dir = artifacts_dir / "encoder"
        tokenizer_path = encoder_dir / TOKENIZER_FILENAME
        onnx_path = encoder_dir / onnx_filename

        tokenizer = Tokenizer.from_file(str(tokenizer_path))
        tokenizer.truncation = Truncation(max_length=max_length)
        tokenizer.padding = Padding(length=max_length)
        compiled_tokenizer = tokenizer.compile()

        session = ort.InferenceSession(str(onnx_path), providers=list(self._providers))
        input_names = frozenset(inp.name for inp in session.get_inputs())
        output_names = [out.name for out in session.get_outputs()]
        output_name = (
            "last_hidden_state" if "last_hidden_state" in output_names else output_names[0]
        )

        with np.load(artifacts_dir / "linear_head.npz", allow_pickle=False) as head:
            coef = np.asarray(head["coef"], dtype=np.float32)
            intercept = np.asarray(head["intercept"], dtype=np.float32)
            classes = np.asarray(head["classes"], dtype=np.int64)

        label_names_list = json.loads(Path(self._labels_path).read_text(encoding="utf-8"))
        if not isinstance(label_names_list, list) or not all(
            isinstance(name, str) for name in label_names_list
        ):
            raise ValueError(f"Expected list of string labels in {self._labels_path}")

        return _Tier1ModelBundle(
            tokenizer=compiled_tokenizer,
            session=session,
            input_names=input_names,
            output_name=output_name,
            coef=coef,
            intercept=intercept,
            classes=classes,
            label_names=tuple(label_names_list),
            temperature=temperature,
        )

    def run_inference(
        self,
        batch: Sequence[TextExample],
        model: _Tier1ModelBundle,
        inference_args: dict[str, Any] | None = None,
    ) -> Iterable[PredictionResult]:
        """Run batched Tier-1 ONNX + calibrated linear-head inference.

        ``Tier1Output.latency_ms`` and the ``tier1_latency_ms`` distribution metric
        report per-batch wall-clock latency in milliseconds.
        """
        if not batch:
            return []

        if not model.load_metric_reported:
            Metrics.counter(self._metrics_namespace, "tier1_model_loads").inc()
            model.load_metric_reported = True

        start = time.perf_counter()
        texts = [example.text for example in batch]
        embeddings = _encode_batch(texts, model)
        logits = (embeddings @ model.coef.T + model.intercept).astype(np.float32)
        probs = _softmax(logits, temperature=model.temperature)
        batch_latency_ms = (time.perf_counter() - start) * 1000.0

        Metrics.distribution(self._metrics_namespace, "tier1_latency_ms").update(
            round(batch_latency_ms)
        )

        k = min(self._top_k, probs.shape[1])
        results: list[PredictionResult] = []
        for row_idx, example in enumerate(batch):
            row_probs = probs[row_idx]
            order = np.argsort(-row_probs)

            best_pos = int(order[0])
            best_label = model.label_names[int(model.classes[best_pos])]
            confidence = float(row_probs[best_pos])
            if probs.shape[1] >= 2:
                second_pos = int(order[1])
                top2_margin = float(confidence - row_probs[second_pos])
            else:
                top2_margin = confidence

            top_k_entries = tuple(
                (
                    model.label_names[int(model.classes[int(pos)])],
                    float(row_probs[int(pos)]),
                )
                for pos in order[:k]
            )
            results.append(
                PredictionResult(
                    example=example,
                    inference=Tier1Output(
                        predicted_label=best_label,
                        confidence=confidence,
                        top2_margin=top2_margin,
                        latency_ms=batch_latency_ms,
                        top_k=top_k_entries,
                    ),
                )
            )
        return results
