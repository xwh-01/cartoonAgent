from __future__ import annotations

from types import SimpleNamespace

from novelforge.llm.deepseek_client import DeepSeekClient


class Completions:
    def __init__(self) -> None:
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        return SimpleNamespace(
            id="request-1",
            model="deepseek-chat",
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="result"),
                    finish_reason="stop",
                )
            ],
            usage=SimpleNamespace(
                prompt_tokens=12,
                completion_tokens=8,
                total_tokens=20,
            ),
        )


def test_deepseek_uses_configured_defaults_and_preserves_usage_metadata() -> None:
    client = DeepSeekClient(
        api_key="test",
        temperature=0.35,
        max_tokens=777,
    )
    completions = Completions()
    client.client = SimpleNamespace(chat=SimpleNamespace(completions=completions))

    result = client.chat_completion_result([{"role": "user", "content": "hello"}])

    assert result.content == "result"
    assert result.total_tokens == 20
    assert result.request_id == "request-1"
    assert completions.kwargs["temperature"] == 0.35
    assert completions.kwargs["max_tokens"] == 777
    assert completions.kwargs["model"] == "deepseek-v4-flash"
    assert completions.kwargs["extra_body"] == {"thinking": {"type": "disabled"}}
    assert client.call_history == [result]


def test_explicit_generation_parameters_override_client_defaults() -> None:
    client = DeepSeekClient(api_key="test", temperature=0.35, max_tokens=777)
    completions = Completions()
    client.client = SimpleNamespace(chat=SimpleNamespace(completions=completions))

    client.chat_completion_result(
        [{"role": "user", "content": "hello"}],
        temperature=0.1,
        max_tokens=123,
    )

    assert completions.kwargs["temperature"] == 0.1
    assert completions.kwargs["max_tokens"] == 123


def test_deepseek_can_explicitly_enable_thinking_mode() -> None:
    client = DeepSeekClient(api_key="test", thinking_enabled=True)
    completions = Completions()
    client.client = SimpleNamespace(chat=SimpleNamespace(completions=completions))

    client.chat_completion_result([{"role": "user", "content": "hello"}])

    assert completions.kwargs["extra_body"] == {"thinking": {"type": "enabled"}}


def test_non_retryable_client_error_fails_after_one_attempt() -> None:
    class BadRequest(Exception):
        status_code = 400

    class InvalidCompletions:
        def __init__(self) -> None:
            self.calls = 0

        def create(self, **_kwargs):
            self.calls += 1
            raise BadRequest("invalid model")

    client = DeepSeekClient(api_key="test", max_retries=3, retry_backoff_seconds=0)
    completions = InvalidCompletions()
    client.client = SimpleNamespace(chat=SimpleNamespace(completions=completions))

    try:
        client.chat_completion_result([{"role": "user", "content": "hello"}])
    except Exception as error:
        assert getattr(error, "attempts", None) == 1
    else:
        raise AssertionError("expected provider failure")

    assert completions.calls == 1
