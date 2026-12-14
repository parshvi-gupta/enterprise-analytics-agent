from types import SimpleNamespace

import pytest

from src.provider_llm import ProviderRequestError, ask_provider_with_telemetry


class FakeOpenAIClient:
    def __init__(self, response):
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=lambda **kwargs: response)
        )


class FakeAnthropicClient:
    def __init__(self, response):
        self.messages = SimpleNamespace(create=lambda **kwargs: response)


def test_openai_provider_returns_answer_and_actual_usage_without_logging_prompt():
    response = SimpleNamespace(
        id="chatcmpl-test",
        usage=SimpleNamespace(prompt_tokens=100, completion_tokens=25),
        choices=[SimpleNamespace(message=SimpleNamespace(content="Evidence-based answer"))],
    )
    question = "Private business question"
    api_key = "test-secret-key"

    result = ask_provider_with_telemetry(
        "OpenAI",
        api_key,
        question,
        [{"evidence": "private finding"}],
        model="gpt-test",
        client_factory=lambda provider, key: FakeOpenAIClient(response),
    )

    telemetry = result["telemetry"]
    assert result["answer"] == "Evidence-based answer"
    assert telemetry["provider"] == "OpenAI"
    assert telemetry["model"] == "gpt-test"
    assert telemetry["response_id"] == "chatcmpl-test"
    assert telemetry["usage"]["source"] == "provider_reported"
    assert telemetry["usage"]["input_tokens"] == 100
    assert telemetry["usage"]["output_tokens"] == 25
    assert question not in str(telemetry)
    assert api_key not in str(telemetry)
    assert "private finding" not in str(telemetry)
    assert [event["event"] for event in telemetry["events"]] == [
        "provider_request_started",
        "provider_response_received",
        "provider_request_completed",
    ]


def test_anthropic_provider_usage_and_text_blocks_are_normalized():
    response = SimpleNamespace(
        id="msg-test",
        usage=SimpleNamespace(input_tokens=60, output_tokens=12),
        content=[
            SimpleNamespace(type="text", text="Part one."),
            SimpleNamespace(type="tool_use", text=None),
            SimpleNamespace(type="text", text=" Part two."),
        ],
    )

    result = ask_provider_with_telemetry(
        "Anthropic Claude",
        "key",
        "question",
        [],
        model="claude-test",
        client_factory=lambda provider, key: FakeAnthropicClient(response),
    )

    assert result["answer"] == "Part one. Part two."
    assert result["telemetry"]["usage"]["input_tokens"] == 60
    assert result["telemetry"]["usage"]["output_tokens"] == 12


def test_provider_failure_attaches_safe_error_trace_without_exception_message():
    def fail(**kwargs):
        raise RuntimeError("raw provider response contains a sensitive token")

    fake = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fail)))

    with pytest.raises(ProviderRequestError) as caught:
        ask_provider_with_telemetry(
            "OpenAI",
            "secret",
            "private question",
            [{"evidence": "private data"}],
            client_factory=lambda provider, key: fake,
        )

    error = caught.value
    assert error.error_type == "RuntimeError"
    assert error.telemetry["status"] == "error"
    assert error.telemetry["error_type"] == "RuntimeError"
    assert error.telemetry["events"][-1]["event"] == "provider_request_failed"
    assert "sensitive token" not in str(error)
    assert "private question" not in str(error.telemetry)
    assert "secret" not in str(error.telemetry)
    assert "private data" not in str(error.telemetry)
