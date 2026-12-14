"""Bring-your-own-key integrations with request tracing and token/cost telemetry.

Keys and prompts are never intentionally persisted. ask_provider() remains a string-returning
compatibility wrapper; the Streamlit UI uses ask_provider_with_telemetry() for observability.
"""
from __future__ import annotations

import json
from time import perf_counter
from uuid import uuid4

from src.telemetry import build_provider_telemetry, utc_timestamp


class ProviderRequestError(RuntimeError):
    """Provider failure with safe metadata-only telemetry attached."""

    def __init__(self, error_type: str, telemetry: dict):
        self.error_type = error_type
        self.telemetry = telemetry
        super().__init__(f"Provider request failed ({error_type}).")


def _default_client(provider: str, api_key: str):
    if provider == "Anthropic Claude":
        from anthropic import Anthropic
        return Anthropic(api_key=api_key)
    if provider == "Google Gemini":
        from openai import OpenAI
        return OpenAI(
            api_key=api_key,
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        )
    if provider == "OpenAI":
        from openai import OpenAI
        return OpenAI(api_key=api_key)
    raise ValueError("Unsupported provider selected.")


def _response_answer(provider: str, response) -> str:
    if provider == "Anthropic Claude":
        answer = "".join(
            block.text
            for block in response.content
            if getattr(block, "type", None) == "text"
        )
    else:
        answer = response.choices[0].message.content
    return answer or "No response returned."


def _response_id(response) -> str | None:
    value = getattr(response, "id", None) or getattr(response, "_request_id", None)
    return str(value) if value is not None else None


def ask_provider_with_telemetry(
    provider: str,
    api_key: str,
    question: str,
    findings: list[dict],
    model: str | None = None,
    client_factory=None,
) -> dict:
    """Call a provider and return its answer plus metadata-only trace and usage summary.

    client_factory is an optional test seam receiving (provider, api_key). Production callers
    should omit it. The trace contains event names/timestamps and never question or evidence.
    """
    selected_model = model or {
        "OpenAI": "gpt-4o-mini",
        "Anthropic Claude": "claude-3-5-haiku-latest",
        "Google Gemini": "gemini-2.0-flash",
    }.get(provider, "unknown")

    evidence = json.dumps(findings, default=str)[:12000]
    prompt = (
        "You are an enterprise analytics assistant. Interpret ONLY the provided deterministic evidence. "
        "Do not invent figures or claim to have directly inspected the dataset. Mention limitations if evidence is insufficient. "
        "Be concise and answer the user's business question.\n\n"
        f"Question: {question}\n\nDeterministic evidence from analytics tools:\n{evidence}"
    )

    trace_id = uuid4().hex
    started = perf_counter()
    events = [{"event": "provider_request_started", "timestamp": utc_timestamp()}]
    response = None
    try:
        client = client_factory(provider, api_key) if client_factory else _default_client(provider, api_key)
        if provider == "Anthropic Claude":
            response = client.messages.create(
                model=selected_model,
                max_tokens=900,
                messages=[{"role": "user", "content": prompt}],
            )
        elif provider in {"OpenAI", "Google Gemini"}:
            response = client.chat.completions.create(
                model=selected_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
            )
        else:
            raise ValueError("Unsupported provider selected.")

        answer = _response_answer(provider, response)
        elapsed_ms = (perf_counter() - started) * 1000
        events.extend([
            {"event": "provider_response_received", "timestamp": utc_timestamp()},
            {"event": "provider_request_completed", "timestamp": utc_timestamp()},
        ])
        telemetry = build_provider_telemetry(
            provider=provider,
            model=selected_model,
            elapsed_ms=elapsed_ms,
            input_chars=len(prompt),
            output_chars=len(answer),
            usage=getattr(response, "usage", None),
            response_id=_response_id(response),
            trace_id=trace_id,
            events=events,
        )
        return {"answer": answer, "telemetry": telemetry}
    except Exception as exc:
        elapsed_ms = (perf_counter() - started) * 1000
        events.append({"event": "provider_request_failed", "timestamp": utc_timestamp()})
        telemetry = build_provider_telemetry(
            provider=provider,
            model=selected_model,
            elapsed_ms=elapsed_ms,
            input_chars=len(prompt),
            output_chars=0,
            usage=getattr(response, "usage", None) if response is not None else None,
            response_id=_response_id(response) if response is not None else None,
            status="error",
            error_type=type(exc).__name__,
            trace_id=trace_id,
            events=events,
        )
        raise ProviderRequestError(type(exc).__name__, telemetry) from exc


def ask_provider(
    provider: str,
    api_key: str,
    question: str,
    findings: list[dict],
    model: str | None = None,
) -> str:
    """Backward-compatible string-only provider call."""
    return ask_provider_with_telemetry(provider, api_key, question, findings, model)["answer"]
