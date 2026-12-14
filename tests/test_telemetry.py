import math

from src.telemetry import build_provider_telemetry, estimate_cost, normalize_usage


def test_normalizes_openai_and_gemini_compatible_usage():
    usage = normalize_usage({"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150})

    assert usage == {
        "input_tokens": 120,
        "output_tokens": 30,
        "total_tokens": 150,
        "source": "provider_reported",
        "input_estimated": False,
        "output_estimated": False,
    }


def test_normalizes_anthropic_usage_object():
    class Usage:
        input_tokens = 42
        output_tokens = 8

    usage = normalize_usage(Usage())

    assert usage["input_tokens"] == 42
    assert usage["output_tokens"] == 8
    assert usage["source"] == "provider_reported"


def test_missing_usage_is_explicitly_character_estimated():
    usage = normalize_usage(None, input_chars=101, output_chars=20)

    assert usage["input_tokens"] == math.ceil(101 / 4)
    assert usage["output_tokens"] == 5
    assert usage["source"] == "character_estimate"
    assert usage["input_estimated"] is True
    assert usage["output_estimated"] is True


def test_partial_usage_is_marked_mixed():
    usage = normalize_usage({"prompt_tokens": 16}, input_chars=80, output_chars=41)

    assert usage["input_tokens"] == 16
    assert usage["output_tokens"] == math.ceil(41 / 4)
    assert usage["source"] == "mixed_reported_and_estimated"


def test_cost_requires_both_rates_and_is_labelled_estimate():
    usage = {"input_tokens": 1000, "output_tokens": 500}
    missing = estimate_cost(usage)
    configured = estimate_cost(usage, input_rate_usd_per_million=2.0, output_rate_usd_per_million=8.0)

    assert missing["cost_usd"] is None
    assert missing["source"] == "not_configured"
    assert configured["cost_usd"] == 0.006
    assert configured["source"] == "configured_rate_estimate"


def test_trace_contains_metadata_only_and_configured_cost(monkeypatch):
    monkeypatch.setenv("AI_INPUT_USD_PER_1M_TOKENS", "1.5")
    monkeypatch.setenv("AI_OUTPUT_USD_PER_1M_TOKENS", "3.0")
    telemetry = build_provider_telemetry(
        provider="OpenAI",
        model="gpt-test",
        elapsed_ms=25.4,
        input_chars=100,
        output_chars=20,
        usage={"prompt_tokens": 100, "completion_tokens": 20},
        response_id="response-abc",
        trace_id="trace-abc",
        events=[{"event": "provider_request_completed", "timestamp": "test"}],
    )

    assert telemetry["trace_id"] == "trace-abc"
    assert telemetry["elapsed_ms"] == 25.4
    assert telemetry["response_id"] == "response-abc"
    assert telemetry["cost"]["source"] == "configured_rate_estimate"
    assert telemetry["cost"]["cost_usd"] == 0.00021
    assert "prompt" not in telemetry
    assert "api_key" not in telemetry
