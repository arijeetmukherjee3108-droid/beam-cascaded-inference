"""Reproducible benchmarks for FnApiRunner vs PrismRunner and calibration sweep."""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from apache_beam.ml.inference.base import ModelHandler, PredictionResult

from beam_cascaded_inference import (
    MockTier2ModelHandler,
    TextExample,
    Tier1OnnxModelHandler,
    Tier1Output,
    compute_evaluation_summary,
    estimate_token_cost_usd,
    load_examples,
    run_cascade_pipeline,
)
from beam_cascaded_inference.pipeline import (
    DEFAULT_ARTIFACTS_DIR,
    DEFAULT_LABELS_PATH,
    DEFAULT_VAL_PATH,
    PRICING_PRESETS,
)

SWEEP_THRESHOLDS: tuple[float, ...] = (
    0.0,
    0.50,
    0.60,
    0.70,
    0.75,
    0.80,
    0.85,
    0.90,
    0.95,
    0.99,
    1.0,
)
RUNNER_BENCHMARK_THRESHOLD = 0.85


class _PrecomputedTier1Handler(ModelHandler[TextExample, PredictionResult, dict[str, Tier1Output]]):
    """Serves already-computed Tier-1 ONNX outputs so threshold sweeps avoid redundant CPU encoding."""

    def __init__(self, outputs_by_id: Mapping[str, Tier1Output], **kwargs: Any) -> None:
        super().__init__(**kwargs)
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


def _run_benchmark_a(
    examples: list[TextExample],
    *,
    artifacts_dir: Path,
    labels_path: Path,
    batch_size: int,
    mock_input_tokens: int,
    mock_output_tokens: int,
) -> tuple[dict[str, Any], dict[str, Tier1Output]]:
    runner_outputs: dict[str, dict[str, tuple[str, str]]] = {}
    summaries: dict[str, dict[str, Any]] = {}
    fn_tier1_map: dict[str, Tier1Output] = {}

    for runner in ("FnApiRunner", "PrismRunner"):
        print(f"[Benchmark A] Running {runner} on {len(examples)} rows...", flush=True)
        namespace = f"BenchA_{runner}"
        tier1_handler = Tier1OnnxModelHandler(
            artifacts_dir=artifacts_dir,
            labels_path=labels_path,
            max_batch_size=batch_size,
            metrics_namespace=namespace,
        )
        tier2_handler = MockTier2ModelHandler(
            use_true_label=True,
            labels_path=labels_path,
            input_tokens=mock_input_tokens,
            output_tokens=mock_output_tokens,
            max_batch_size=batch_size,
            metrics_namespace=namespace,
        )
        results, metrics_summary, wall_clock_s = run_cascade_pipeline(
            examples=examples,
            tier1_handler=tier1_handler,
            tier2_handler=tier2_handler,
            runner=runner,
            confidence_threshold=RUNNER_BENCHMARK_THRESHOLD,
            metrics_namespace=namespace,
        )
        if runner == "FnApiRunner":
            fn_tier1_map = {
                r.example_id: Tier1Output(
                    predicted_label=r.tier1_label,
                    confidence=r.tier1_confidence,
                    top2_margin=r.tier1_margin,
                    latency_ms=r.tier1_latency_ms,
                )
                for r in results
            }
        runner_outputs[runner] = {r.example_id: (r.predicted_label, r.tier_used) for r in results}
        summaries[runner] = compute_evaluation_summary(
            results,
            metrics_summary,
            wall_clock_s,
            pricing_preset="gemini-3.5-flash-lite",
        )
        print(
            f"[Benchmark A] {runner} done in {wall_clock_s:.2f}s "
            f"(acc={summaries[runner]['accuracy']:.4f})",
            flush=True,
        )

    fn_map = runner_outputs["FnApiRunner"]
    prism_map = runner_outputs["PrismRunner"]
    exact_parity = fn_map == prism_map
    if not exact_parity:
        mismatches = [
            eid for eid in set(fn_map) | set(prism_map) if fn_map.get(eid) != prism_map.get(eid)
        ]
        raise AssertionError(
            f"Runner parity mismatch on {len(mismatches)} examples: {mismatches[:5]}"
        )

    return (
        {
            "threshold": RUNNER_BENCHMARK_THRESHOLD,
            "batch_size": batch_size,
            "mock_input_tokens": mock_input_tokens,
            "mock_output_tokens": mock_output_tokens,
            "num_examples": len(examples),
            "exact_parity": exact_parity,
            "runners": summaries,
        },
        fn_tier1_map,
    )


def _compute_tier1_map(
    examples: list[TextExample],
    *,
    artifacts_dir: Path,
    labels_path: Path,
    batch_size: int,
    temperature: float | None,
) -> dict[str, Tier1Output]:
    handler = Tier1OnnxModelHandler(
        artifacts_dir=artifacts_dir,
        labels_path=labels_path,
        temperature=temperature,
        max_batch_size=batch_size,
    )
    model = handler.load_model()
    outputs: dict[str, Tier1Output] = {}
    for start in range(0, len(examples), batch_size):
        batch = examples[start : start + batch_size]
        for pred in handler.run_inference(batch, model):
            if isinstance(pred.example, TextExample) and isinstance(pred.inference, Tier1Output):
                outputs[pred.example.example_id] = pred.inference
    return outputs


def _run_benchmark_b(
    examples: list[TextExample],
    *,
    calibrated_tier1_map: dict[str, Tier1Output],
    artifacts_dir: Path,
    labels_path: Path,
    batch_size: int,
    mock_input_tokens: int,
    mock_output_tokens: int,
) -> dict[str, Any]:
    calibration = json.loads((artifacts_dir / "calibration.json").read_text(encoding="utf-8"))
    calibrated_temp = float(calibration["temperature"])

    print("[Benchmark B] Computing uncalibrated (T=1.0) Tier-1 outputs once...", flush=True)
    uncalibrated_tier1_map = _compute_tier1_map(
        examples,
        artifacts_dir=artifacts_dir,
        labels_path=labels_path,
        batch_size=batch_size,
        temperature=1.0,
    )

    total_n = len(examples)
    baseline_100k_cost: dict[str, float] = {
        preset: estimate_token_cost_usd(
            mock_input_tokens * 100_000,
            mock_output_tokens * 100_000,
            preset,
        )
        for preset in PRICING_PRESETS
    }

    curves: dict[str, list[dict[str, Any]]] = {}
    for mode, t1_map in (
        ("calibrated", calibrated_tier1_map),
        ("uncalibrated", uncalibrated_tier1_map),
    ):
        print(f"[Benchmark B] Sweeping {len(SWEEP_THRESHOLDS)} thresholds ({mode})...", flush=True)
        rows: list[dict[str, Any]] = []
        for threshold in SWEEP_THRESHOLDS:
            namespace = f"BenchB_{mode}_{str(threshold).replace('.', '_')}"
            tier1_handler = _PrecomputedTier1Handler(t1_map, max_batch_size=batch_size)
            tier2_handler = MockTier2ModelHandler(
                use_true_label=True,
                labels_path=labels_path,
                input_tokens=mock_input_tokens,
                output_tokens=mock_output_tokens,
                max_batch_size=batch_size,
                metrics_namespace=namespace,
            )
            results, metrics_summary, wall_clock_s = run_cascade_pipeline(
                examples=examples,
                tier1_handler=tier1_handler,
                tier2_handler=tier2_handler,
                runner="FnApiRunner",
                confidence_threshold=threshold,
                metrics_namespace=namespace,
            )
            summary = compute_evaluation_summary(
                results,
                metrics_summary,
                wall_clock_s,
                pricing_preset="gemini-3.5-flash-lite",
            )
            esc_rate = summary["escalation_rate"]
            savings_pct = (1.0 - esc_rate) * 100.0
            rows.append(
                {
                    "threshold": threshold,
                    "accuracy": summary["accuracy"],
                    "escalation_rate": esc_rate,
                    "savings_vs_all_tier2_pct": savings_pct,
                    "tier1_resolved": summary["tier1_resolved"],
                    "tier2_escalated": summary["tier2_escalated"],
                    "cost_per_100k_flash_lite_usd": summary["cost_by_preset"][
                        "gemini-3.5-flash-lite"
                    ]["per_100k_usd"],
                    "cost_per_100k_hydrogen_usd": summary["cost_by_preset"]["gemini-4-hydrogen"][
                        "per_100k_usd"
                    ],
                }
            )
        curves[mode] = rows

    return {
        "runner": "FnApiRunner",
        "batch_size": batch_size,
        "num_examples": total_n,
        "calibrated_temperature": calibrated_temp,
        "uncalibrated_temperature": 1.0,
        "mock_input_tokens": mock_input_tokens,
        "mock_output_tokens": mock_output_tokens,
        "baseline_100k_all_tier2_usd": baseline_100k_cost,
        "thresholds": list(SWEEP_THRESHOLDS),
        "curves": curves,
    }


def _fmt_dist(dist: dict[str, Any] | None) -> str:
    if dist is None:
        return "n/a"
    return f"{dist['mean']:.1f} (min {dist['min']}, max {dist['max']}, n={dist['count']})"


def _render_markdown(runner_data: dict[str, Any], sweep_data: dict[str, Any]) -> str:
    lines: list[str] = [
        "# Banking77 Cascaded Inference Benchmark Results",
        "",
        f"- Validation split size: **{runner_data['num_examples']}** rows (`test.jsonl` untouched)",
        f"- Batch size: **{runner_data['batch_size']}**",
        (
            f"- Tier-2 mode: deterministic `MockTier2ModelHandler(use_true_label=True, "
            f"input_tokens={runner_data['mock_input_tokens']}, "
            f"output_tokens={runner_data['mock_output_tokens']})`"
        ),
        "",
        f"## Benchmark A: FnApiRunner vs. PrismRunner (tau={runner_data['threshold']:.2f})",
        "",
        (
            f"- Exact prediction & routing parity across all {runner_data['num_examples']} rows: "
            f"**{runner_data['exact_parity']}**"
        ),
        "",
        "| Runner | Wall Clock (s) | Throughput (ex/s) | Model Loads | Tier-1 Batch Lat (ms) | Escalation | Accuracy |",
        "|---|---:|---:|---:|---|---:|---:|",
    ]
    for runner in ("FnApiRunner", "PrismRunner"):
        s = runner_data["runners"][runner]
        lines.append(
            f"| {runner} | {s['wall_clock_s']:.2f} | {s['throughput_eps']:.1f} | "
            f"{s['tier1_model_loads']} | {_fmt_dist(s['tier1_latency_ms'])} | "
            f"{s['escalation_rate']:.2%} | {s['accuracy']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## Benchmark B: Calibrated vs. Uncalibrated Threshold Sweep",
            "",
            (
                f"- Calibrated temperature: **T* = {sweep_data['calibrated_temperature']:.4f}** "
                f"vs. uncalibrated **T = {sweep_data['uncalibrated_temperature']:.1f}**"
            ),
            (
                "- Projected 100% Tier-2 baseline per 100k tickets: "
                f"`gemini-3.5-flash-lite` **${sweep_data['baseline_100k_all_tier2_usd']['gemini-3.5-flash-lite']:.2f}**, "
                f"`gemini-4-hydrogen` **${sweep_data['baseline_100k_all_tier2_usd']['gemini-4-hydrogen']:.2f}**"
            ),
            "",
            "| Mode | tau | Accuracy | Escalation | Savings vs All-T2 | Flash-Lite $/100k | Hydrogen $/100k |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )

    for mode in ("calibrated", "uncalibrated"):
        for row in sweep_data["curves"][mode]:
            lines.append(
                f"| {mode} | {row['threshold']:.2f} | {row['accuracy']:.4f} | "
                f"{row['escalation_rate']:.2%} | {row['savings_vs_all_tier2_pct']:.2f}% | "
                f"${row['cost_per_100k_flash_lite_usd']:.2f} | "
                f"${row['cost_per_100k_hydrogen_usd']:.2f} |"
            )

    cal_by_t = {r["threshold"]: r for r in sweep_data["curves"]["calibrated"]}
    uncal_by_t = {r["threshold"]: r for r in sweep_data["curves"]["uncalibrated"]}
    lines.extend(["", "### Key Calibration Insight", ""])
    for t_key in (0.85, 0.90):
        c = cal_by_t[t_key]
        u = uncal_by_t[t_key]
        direction = (
            "over-escalates" if u["escalation_rate"] > c["escalation_rate"] else "under-escalates"
        )
        lines.append(
            f"- At `tau={t_key:.2f}`, uncalibrated (`T=1.0`) {direction}: "
            f"escalation **{u['escalation_rate']:.2%}** (acc {u['accuracy']:.4f}, "
            f"${u['cost_per_100k_flash_lite_usd']:.2f}/100k Flash-Lite) vs. calibrated "
            f"(`T*={sweep_data['calibrated_temperature']:.4f}`): escalation "
            f"**{c['escalation_rate']:.2%}** (acc {c['accuracy']:.4f}, "
            f"${c['cost_per_100k_flash_lite_usd']:.2f}/100k Flash-Lite)."
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Day 8 Banking77 cascade benchmarks.")
    parser.add_argument("--val-path", type=Path, default=Path(DEFAULT_VAL_PATH))
    parser.add_argument("--allow-test-split", action="store_true")
    parser.add_argument("--artifacts-dir", type=Path, default=Path(DEFAULT_ARTIFACTS_DIR))
    parser.add_argument("--labels-path", type=Path, default=Path(DEFAULT_LABELS_PATH))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/benchmarks"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--mock-input-tokens", type=int, default=650)
    parser.add_argument("--mock-output-tokens", type=int, default=12)
    args = parser.parse_args()

    examples = load_examples(
        args.val_path,
        allow_test_split=args.allow_test_split,
    )

    runner_data, calibrated_tier1_map = _run_benchmark_a(
        examples,
        artifacts_dir=args.artifacts_dir,
        labels_path=args.labels_path,
        batch_size=args.batch_size,
        mock_input_tokens=args.mock_input_tokens,
        mock_output_tokens=args.mock_output_tokens,
    )
    sweep_data = _run_benchmark_b(
        examples,
        calibrated_tier1_map=calibrated_tier1_map,
        artifacts_dir=args.artifacts_dir,
        labels_path=args.labels_path,
        batch_size=args.batch_size,
        mock_input_tokens=args.mock_input_tokens,
        mock_output_tokens=args.mock_output_tokens,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "runner_comparison.json").write_text(
        json.dumps(runner_data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (args.output_dir / "threshold_sweep.json").write_text(
        json.dumps(sweep_data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    markdown = _render_markdown(runner_data, sweep_data)
    (args.output_dir / "BENCHMARK_RESULTS.md").write_text(markdown, encoding="utf-8")
    print(markdown)


if __name__ == "__main__":
    main()
