"""Frozen dataclass schema for cascaded inference pipeline records."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

TierUsed = Literal["tier1", "tier2", "tier1_fallback"]


@dataclass(frozen=True)
class TextExample:
    """Single input record entering the cascaded inference pipeline."""

    example_id: str
    text: str
    true_label: str | None = None


@dataclass(frozen=True)
class Tier1Output:
    """Calibrated output from the local Tier-1 model."""

    predicted_label: str
    confidence: float
    top2_margin: float
    latency_ms: float
    top_k: tuple[tuple[str, float], ...] = ()


@dataclass(frozen=True)
class Tier2Output:
    """Output from the escalated Tier-2 LLM (or mock/replay handler)."""

    predicted_label: str
    latency_ms: float
    input_tokens: int = 0
    output_tokens: int = 0
    raw_response: str | None = None


@dataclass(frozen=True)
class CascadedResult:
    """Final unified record emitted by CascadedRunInference."""

    example_id: str
    text: str
    predicted_label: str
    confidence: float
    tier_used: TierUsed
    tier1_label: str
    tier1_confidence: float
    tier1_margin: float
    tier1_latency_ms: float
    tier2_latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    true_label: str | None = None
