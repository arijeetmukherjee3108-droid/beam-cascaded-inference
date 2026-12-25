"""Cascaded inference primitives for Apache Beam."""

from beam_cascaded_inference.cascade import CascadedRunInference
from beam_cascaded_inference.pipeline import (
    PRICING_PRESETS,
    compute_evaluation_summary,
    estimate_token_cost_usd,
    extract_metrics_summary,
    guard_test_split,
    load_examples,
    run_cascade_pipeline,
)
from beam_cascaded_inference.tier1_handler import Tier1OnnxModelHandler
from beam_cascaded_inference.tier2_handler import (
    CachingTier2ModelHandler,
    GeminiTier2ModelHandler,
    MockTier2ModelHandler,
    Tier2InferenceError,
)
from beam_cascaded_inference.types import (
    CascadedResult,
    TextExample,
    Tier1Output,
    Tier2Output,
    TierUsed,
)

__all__ = [
    "PRICING_PRESETS",
    "CachingTier2ModelHandler",
    "CascadedResult",
    "CascadedRunInference",
    "GeminiTier2ModelHandler",
    "MockTier2ModelHandler",
    "TextExample",
    "Tier1OnnxModelHandler",
    "Tier1Output",
    "Tier2InferenceError",
    "Tier2Output",
    "TierUsed",
    "compute_evaluation_summary",
    "estimate_token_cost_usd",
    "extract_metrics_summary",
    "guard_test_split",
    "load_examples",
    "run_cascade_pipeline",
]
