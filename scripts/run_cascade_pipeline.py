"""CLI to run end-to-end Banking77 cascaded inference on FnApiRunner or PrismRunner."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from beam_cascaded_inference import (
    PRICING_PRESETS,
    CachingTier2ModelHandler,
    GeminiTier2ModelHandler,
    MockTier2ModelHandler,
    Tier1OnnxModelHandler,
    compute_evaluation_summary,
    load_examples,
    run_cascade_pipeline,
)
from beam_cascaded_inference.pipeline import (
    DEFAULT_ARTIFACTS_DIR,
    DEFAULT_LABELS_PATH,
    DEFAULT_PRICING_PRESET,
    DEFAULT_VAL_PATH,
)
from beam_cascaded_inference.tier1_handler import DEFAULT_METRICS_NAMESPACE


def _build_tier2_handler(args: argparse.Namespace) -> Any:
    if args.tier2_mode == "mock_oracle":
        base_handler: Any = MockTier2ModelHandler(
            use_true_label=True,
            labels_path=args.labels_path,
            input_tokens=args.mock_input_tokens,
            output_tokens=args.mock_output_tokens,
            max_batch_size=args.batch_size,
            metrics_namespace=DEFAULT_METRICS_NAMESPACE,
        )
    else:
        base_handler = GeminiTier2ModelHandler(
            model_name=args.gemini_model,
            labels_path=args.labels_path,
            max_batch_size=args.batch_size,
            metrics_namespace=DEFAULT_METRICS_NAMESPACE,
        )

    if args.cache_path is not None:
        return CachingTier2ModelHandler(
            base_handler,
            cache_path=args.cache_path,
            read_only=args.read_only_cache,
            max_batch_size=args.batch_size,
            metrics_namespace=DEFAULT_METRICS_NAMESPACE,
        )
    return base_handler


def _print_summary(summary: dict[str, Any], runner: str, threshold: float) -> None:
    acc = f"{summary['accuracy']:.4f}" if summary["accuracy"] is not None else "n/a"
    t1_dist = summary["tier1_latency_ms"]
    t1_lat = f"mean={t1_dist['mean']:.1f}ms (n={t1_dist['count']})" if t1_dist else "n/a"
    t2_dist = summary["tier2_latency_ms"]
    t2_lat = f"mean={t2_dist['mean']:.1f}ms (n={t2_dist['count']})" if t2_dist else "n/a"

    print(f"\nCascade Pipeline Summary ({runner}, tau={threshold:.2f})")
    print("-" * 60)
    print(f"Examples           : {summary['total_examples']}")
    print(f"Accuracy           : {acc}")
    print(
        f"Routing            : tier1={summary['tier1_resolved']} | "
        f"tier2={summary['tier2_succeeded']} | fallback={summary['tier2_fallbacks']}"
    )
    print(f"Escalation rate    : {summary['escalation_rate']:.2%}")
    print(f"Tier-1 model loads : {summary['tier1_model_loads']}")
    print(f"Tier-1 batch lat   : {t1_lat}")
    print(f"Tier-2 batch lat   : {t2_lat}")
    print(f"Tokens (in/out)    : {summary['num_input_tokens']} / {summary['num_output_tokens']}")
    print(
        f"Cost ({summary['pricing_preset']}): ${summary['estimated_cost_usd']:.4f} total "
        f"(${summary['projected_cost_per_100k_usd']:.2f} / 100k)"
    )
    print(
        f"Wall-clock         : {summary['wall_clock_s']:.2f}s ({summary['throughput_eps']:.1f} ex/s)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run end-to-end Banking77 cascaded inference with Apache Beam."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(DEFAULT_VAL_PATH),
        help="Input JSONL split path (defaults to validation split).",
    )
    parser.add_argument(
        "--allow-test-split",
        action="store_true",
        help="Explicitly allow reading a frozen test split (only for final evaluation).",
    )
    parser.add_argument(
        "--output", type=Path, default=None, help="Optional JSONL predictions path."
    )
    parser.add_argument(
        "--summary-out", type=Path, default=None, help="Optional JSON evaluation summary path."
    )
    parser.add_argument(
        "--artifacts-dir", type=Path, default=Path(DEFAULT_ARTIFACTS_DIR), help="Tier-1 artifacts."
    )
    parser.add_argument(
        "--labels-path", type=Path, default=Path(DEFAULT_LABELS_PATH), help="Path to labels.json."
    )
    parser.add_argument(
        "--runner",
        choices=("FnApiRunner", "PrismRunner"),
        default="FnApiRunner",
        help="Apache Beam runner.",
    )
    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=0.85,
        help="Escalate queries when calibrated Tier-1 confidence < threshold.",
    )
    parser.add_argument(
        "--margin-threshold",
        type=float,
        default=None,
        help="Optional top-2 margin threshold below which queries also escalate.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Optional Tier-1 softmax temperature override (e.g. 1.0 for uncalibrated).",
    )
    parser.add_argument("--batch-size", type=int, default=32, help="Max Beam batch size.")
    parser.add_argument(
        "--tier2-mode",
        choices=("mock_oracle", "gemini"),
        default="mock_oracle",
        help="Tier-2 backend mode.",
    )
    parser.add_argument(
        "--gemini-model",
        type=str,
        default="gemini-3.5-flash-lite",
        help="Gemini model name when --tier2-mode=gemini.",
    )
    parser.add_argument(
        "--mock-input-tokens",
        type=int,
        default=650,
        help="Synthetic input tokens per query for mock_oracle mode.",
    )
    parser.add_argument(
        "--mock-output-tokens",
        type=int,
        default=12,
        help="Synthetic output tokens per query for mock_oracle mode.",
    )
    parser.add_argument(
        "--cache-path", type=Path, default=None, help="Optional Tier-2 JSONL cache."
    )
    parser.add_argument(
        "--read-only-cache",
        action="store_true",
        help="Disable writes to --cache-path.",
    )
    parser.add_argument(
        "--pricing-preset",
        choices=tuple(PRICING_PRESETS.keys()),
        default=DEFAULT_PRICING_PRESET,
        help="Token pricing preset for cost estimation.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional row limit.")
    args = parser.parse_args()

    examples = load_examples(
        args.input,
        limit=args.limit,
        allow_test_split=args.allow_test_split,
    )
    tier1_handler = Tier1OnnxModelHandler(
        artifacts_dir=args.artifacts_dir,
        labels_path=args.labels_path,
        temperature=args.temperature,
        max_batch_size=args.batch_size,
        metrics_namespace=DEFAULT_METRICS_NAMESPACE,
    )
    tier2_handler = _build_tier2_handler(args)

    results, metrics_summary, wall_clock_s = run_cascade_pipeline(
        examples=examples,
        tier1_handler=tier1_handler,
        tier2_handler=tier2_handler,
        runner=args.runner,
        confidence_threshold=args.confidence_threshold,
        margin_threshold=args.margin_threshold,
        metrics_namespace=DEFAULT_METRICS_NAMESPACE,
    )
    summary = compute_evaluation_summary(
        results,
        metrics_summary,
        wall_clock_s,
        pricing_preset=args.pricing_preset,
    )

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as fh:
            for record in results:
                fh.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")

    if args.summary_out is not None:
        args.summary_out.parent.mkdir(parents=True, exist_ok=True)
        args.summary_out.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    _print_summary(summary, runner=args.runner, threshold=args.confidence_threshold)


if __name__ == "__main__":
    main()
