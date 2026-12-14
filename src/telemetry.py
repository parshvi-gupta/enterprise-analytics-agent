"""Privacy-conscious per-request tracing and token/cost telemetry.

Telemetry intentionally records metadata only: never prompts, findings, API keys, or raw
provider exception messages. It is returned to the caller and is not persisted here.
"""
from __future__ import annotations

import math
import os
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4


def _field(value: Any, *names: str) -> Any:
    """Read provider usage fields from either SDK objects or plain dictionaries."""
    for name in names:
        if isinstance(value, dict):
            candidate = value.get(name)
        else:
            candidate = getattr(value, name, None)
        if candidate is not None:
            return candidate
    return None


def _token_estimate(character_count: int) -> int:
    """Rough display-only estimate (~4 characters/token); not a tokenizer result."""
    return max(0, math.ceil(max(0, character_count) / 4))


def normalize_usage(
    usage: Any,
    input_chars: int = 0,
    output_chars: int = 0,
) -> dict[str, Any]:
    """Normalize OpenAI/Gemini-compatible and Anthropic token usage.

    Missing token fields are filled with a character-based estimate and explicitly
    marked. Never label estimated values as provider-reported usage.
    """
    reported_input = _field(usage, "prompt_tokens", "input_tokens")
    reported_output = _field(usage, "completion_tokens", "output_tokens")

    input_tokens = int(reported_input) if reported_input is not None else _token_estimate(input_chars)
    output_tokens = int(reported_output) if reported_output is not None else _token_estimate(output_chars)
    missing = int(reported_input is None) + int(reported_output is None)

    if missing == 0:
        source = "provider_reported"
    elif missing == 2:
        source = "character_estimate"
    else:
        source = "mixed_reported_and_estimated"

    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "source": source,
        "input_estimated": reported_input is None,
        "output_estimated": reported_output is None,
    }


def _configured_rate(env_name: str) -> float | None:
    raw = os.getenv(env_name, "").strip()
    if not raw:
        return None
    try:
        rate = float(raw)
    except ValueError:
        return None
    return rate if math.isfinite(rate) and rate >= 0 else None


def estimate_cost(
    usage: dict[str, Any],
    input_rate_usd_per_million: float | None = None,
    output_rate_usd_per_million: float | None = None,
) -> dict[str, Any]:
    """Estimate cost only when both per-million token rates are configured.

    Rates can be passed explicitly or read from AI_INPUT_USD_PER_1M_TOKENS and
    AI_OUTPUT_USD_PER_1M_TOKENS. These are user-configured estimates, not invoices.
    """
    input_rate = (
        input_rate_usd_per_million
        if input_rate_usd_per_million is not None
        else _configured_rate("AI_INPUT_USD_PER_1M_TOKENS")
    )
    output_rate = (
        output_rate_usd_per_million
        if output_rate_usd_per_million is not None
        else _configured_rate("AI_OUTPUT_USD_PER_1M_TOKENS")
    )
    if input_rate is None or output_rate is None:
        return {
            "cost_usd": None,
            "source": "not_configured",
            "input_rate_usd_per_1m": input_rate,
            "output_rate_usd_per_1m": output_rate,
        }

    cost = (
        usage["input_tokens"] * input_rate
        + usage["output_tokens"] * output_rate
    ) / 1_000_000
    return {
        "cost_usd": round(cost, 8),
        "source": "configured_rate_estimate",
        "input_rate_usd_per_1m": input_rate,
        "output_rate_usd_per_1m": output_rate,
    }


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def build_provider_telemetry(
    provider: str,
    model: str,
    elapsed_ms: float,
    input_chars: int,
    output_chars: int,
    usage: Any = None,
    response_id: str | None = None,
    status: str = "success",
    error_type: str | None = None,
    trace_id: str | None = None,
    events: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build a safe, JSON-serializable trace summary for one provider request."""
    normalized_usage = normalize_usage(usage, input_chars, output_chars)
    cost = estimate_cost(normalized_usage)
    return {
        "trace_id": trace_id or uuid4().hex,
        "provider": provider,
        "model": model,
        "status": status,
        "elapsed_ms": round(max(0.0, elapsed_ms), 2),
        "response_id": response_id,
        "usage": normalized_usage,
        "cost": cost,
        "error_type": error_type,
        "events": list(events or []),
        "privacy": "metadata_only; prompt, findings, API key, and exception message are not recorded",
    }
