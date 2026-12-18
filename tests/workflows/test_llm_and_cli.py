import sys
import types

import pytest

from amplitude_lab.workflows.llm import (
    DEFAULT_OPENAI_BASE_URL,
    DEFAULT_OPENAI_MAX_RETRIES,
    DEFAULT_OPENAI_MAX_TOKENS,
    DEFAULT_STREAM_RETRIES,
    LLMError,
    OpenAICompatibleLLM,
    llm_from_env,
)


def test_compatible_provider_config_from_env(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "gateway-secret")
    monkeypatch.setenv("LLM_MODEL", "qwen/qwen-3.7-plus")
    monkeypatch.setenv("OPENAI_BASE_URL", DEFAULT_OPENAI_BASE_URL)
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "180")
    client = llm_from_env(use_dotenv=False)
    assert isinstance(client, OpenAICompatibleLLM)
    assert client.model == "qwen/qwen-3.7-plus"
    assert client.base_url == "https://api.tokens.bd/v1"
    assert client.timeout == 180
    assert client.stream is False
    assert client.max_tokens == DEFAULT_OPENAI_MAX_TOKENS
    assert "gateway-secret" not in repr(client)
    assert "gateway-secret" not in str(client.describe())


def test_explicit_timeout_overrides_environment(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "key")
    monkeypatch.setenv("LLM_MODEL", "model")
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "90")

    client = OpenAICompatibleLLM.from_env(timeout=45, use_dotenv=False)

    assert client.timeout == 45


def test_invalid_explicit_timeout_is_rejected(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "key")
    monkeypatch.setenv("LLM_MODEL", "model")

    with pytest.raises(LLMError, match="finite positive number"):
        OpenAICompatibleLLM.from_env(timeout=0, use_dotenv=False)


def test_openai_max_tokens_from_environment(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "key")
    monkeypatch.setenv("LLM_MODEL", "provider/model")
    monkeypatch.setenv("OPENAI_MAX_TOKENS", "6000")

    client = OpenAICompatibleLLM.from_env(use_dotenv=False)

    assert client.max_tokens == 6000
    assert client.describe()["max_tokens"] == 6000


@pytest.mark.parametrize("bad", ["abc", "0", "-2", "1.5"])
def test_invalid_openai_max_tokens_are_rejected(monkeypatch, bad):
    monkeypatch.setenv("OPENAI_API_KEY", "key")
    monkeypatch.setenv("LLM_MODEL", "provider/model")
    monkeypatch.setenv("OPENAI_MAX_TOKENS", bad)

    with pytest.raises(LLMError, match="OPENAI_MAX_TOKENS must be a positive integer"):
        OpenAICompatibleLLM.from_env(use_dotenv=False)


def test_compatible_provider_requires_api_key_and_model(monkeypatch):
    with pytest.raises(LLMError, match="OPENAI_API_KEY"):
        OpenAICompatibleLLM.from_env(use_dotenv=False)
    monkeypatch.setenv("OPENAI_API_KEY", "key")
    with pytest.raises(LLMError, match="LLM_MODEL"):
        OpenAICompatibleLLM.from_env(use_dotenv=False)


def test_compatible_provider_request_shape(monkeypatch):
    seen = {}

    class Completions:
        def create(self, **kwargs):
            seen["request"] = kwargs
            return types.SimpleNamespace(
                choices=[
                    types.SimpleNamespace(
                        message=types.SimpleNamespace(content="  derived result  "),
                        finish_reason="stop",
                    )
                ]
            )

    class Client:
        def __init__(self, **kwargs):
            seen["client"] = kwargs
            self.chat = types.SimpleNamespace(completions=Completions())

    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=Client))
    client = OpenAICompatibleLLM(
        "secret-token",
        "deepseek/deepseek-4.1-flash",
        temperature=0.1,
        timeout=180,
        reasoning_effort="high",
    )
    result = client.complete(
        "derive carefully",
        [{"role": "user", "text": "derive"}, {"role": "assistant", "text": "audit"}],
    )
    assert result == "derived result"
    assert seen["client"] == {
        "api_key": "secret-token",
        "base_url": "https://api.tokens.bd/v1",
        "timeout": 180,
        "max_retries": DEFAULT_OPENAI_MAX_RETRIES,
    }
    assert seen["request"] == {
        "model": "deepseek/deepseek-4.1-flash",
        "messages": [
            {"role": "system", "content": "derive carefully"},
            {"role": "user", "content": "derive"},
            {"role": "assistant", "content": "audit"},
        ],
        "temperature": 0.1,
        "max_tokens": DEFAULT_OPENAI_MAX_TOKENS,
        "stream": False,
        "reasoning_effort": "high",
    }


def test_compatible_provider_exposes_length_finish_reason(monkeypatch):
    class Completions:
        def create(self, **_kwargs):
            return types.SimpleNamespace(
                choices=[
                    types.SimpleNamespace(
                        message=types.SimpleNamespace(content="partial result"),
                        finish_reason="length",
                    )
                ]
            )

    class Client:
        def __init__(self, **_kwargs):
            self.chat = types.SimpleNamespace(completions=Completions())

    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=Client))
    client = OpenAICompatibleLLM("secret-token", "provider/model")
    assert client.complete("system", [{"role": "user", "text": "prompt"}]) == "partial result"
    assert client.last_finish_reason == "length"


def test_compatible_provider_upstream_error_has_retry_guidance(monkeypatch):
    class APIError(Exception):
        pass

    class Completions:
        def create(self, **_kwargs):
            raise APIError("The upstream AI provider encountered an error. Please retry shortly.")

    class Client:
        def __init__(self, **_kwargs):
            self.chat = types.SimpleNamespace(completions=Completions())

    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=Client))
    client = OpenAICompatibleLLM("secret-token", "provider/model")

    with pytest.raises(LLMError) as error:
        client.complete("system", [{"role": "user", "text": "prompt"}])

    assert "SDK retries eligible transient request errors up to 2 times" in str(
        error.value
    )
    assert "check the provider's status" in str(error.value)
    assert "secret-token" not in str(error.value)


def test_compatible_provider_streaming_joins_content_and_closes_stream(monkeypatch):
    seen = {}

    class Completions:
        def create(self, **kwargs):
            seen["request"] = kwargs
            return iter(
                [
                    types.SimpleNamespace(
                        choices=[
                            types.SimpleNamespace(
                                delta=types.SimpleNamespace(content="derived "),
                                finish_reason=None,
                            )
                        ]
                    ),
                    types.SimpleNamespace(
                        choices=[
                            types.SimpleNamespace(
                                delta=types.SimpleNamespace(content="result"),
                                finish_reason=None,
                            )
                        ]
                    ),
                    types.SimpleNamespace(
                        choices=[
                            types.SimpleNamespace(
                                delta=types.SimpleNamespace(content=None),
                                finish_reason="stop",
                            )
                        ]
                    ),
                ]
            )

    class Client:
        def __init__(self, **kwargs):
            self.chat = types.SimpleNamespace(completions=Completions())

    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=Client))
    client = OpenAICompatibleLLM("secret-token", "provider/model", stream=True)
    tokens = []

    result = client.complete_stream("system", [{"role": "user", "text": "prompt"}], tokens.append)

    assert result == "derived result"
    assert tokens == ["derived ", "result"]
    assert seen["request"]["stream"] is True
    assert client.describe()["stream"] is True


def test_stream_interruption_retries_whole_response_without_leaking_partial_tokens(
    monkeypatch,
):
    class APIError(Exception):
        pass

    def chunk(content, finish_reason=None):
        return types.SimpleNamespace(
            choices=[
                types.SimpleNamespace(
                    delta=types.SimpleNamespace(content=content),
                    finish_reason=finish_reason,
                )
            ]
        )

    class InterruptedStream:
        def __init__(self):
            self.closed = False

        def __iter__(self):
            yield chunk("partial answer")
            raise APIError("upstream stream interrupted")

        def close(self):
            self.closed = True

    first_stream = InterruptedStream()
    request_count = 0

    class Completions:
        def create(self, **_kwargs):
            nonlocal request_count
            request_count += 1
            if request_count == 1:
                return first_stream
            return iter([chunk("complete "), chunk("answer", "stop")])

    class Client:
        def __init__(self, **_kwargs):
            self.chat = types.SimpleNamespace(completions=Completions())

    delays = []
    monkeypatch.setattr("amplitude_lab.workflows.llm.time.sleep", delays.append)
    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=Client))
    client = OpenAICompatibleLLM("key", "provider/model", stream=True)
    tokens = []

    result = client.complete_stream(
        "system",
        [{"role": "user", "text": "prompt"}],
        tokens.append,
    )

    assert result == "complete answer"
    assert tokens == ["complete ", "answer"]
    assert request_count == 2
    assert first_stream.closed
    assert delays == [1]


def test_stream_interruption_stops_after_bounded_retries(monkeypatch):
    class APIError(Exception):
        pass

    request_count = 0

    class InterruptedStream:
        def __iter__(self):
            yield types.SimpleNamespace(
                choices=[
                    types.SimpleNamespace(
                        delta=types.SimpleNamespace(content="incomplete"),
                        finish_reason=None,
                    )
                ]
            )
            raise APIError("upstream stream interrupted")

        def close(self):
            pass

    class Completions:
        def create(self, **_kwargs):
            nonlocal request_count
            request_count += 1
            return InterruptedStream()

    class Client:
        def __init__(self, **_kwargs):
            self.chat = types.SimpleNamespace(completions=Completions())

    monkeypatch.setattr("amplitude_lab.workflows.llm.time.sleep", lambda _delay: None)
    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=Client))
    client = OpenAICompatibleLLM("key", "provider/model", stream=True)

    with pytest.raises(LLMError, match="harness retried this streaming request"):
        client.complete("system", [{"role": "user", "text": "prompt"}])

    assert request_count == DEFAULT_STREAM_RETRIES + 1


def test_non_transient_stream_error_is_not_retried(monkeypatch):
    class APIError(Exception):
        status_code = 400

    request_count = 0

    class Completions:
        def create(self, **_kwargs):
            nonlocal request_count
            request_count += 1
            raise APIError("invalid request")

    class Client:
        def __init__(self, **_kwargs):
            self.chat = types.SimpleNamespace(completions=Completions())

    monkeypatch.setattr("amplitude_lab.workflows.llm.time.sleep", lambda _delay: None)
    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=Client))
    client = OpenAICompatibleLLM("key", "provider/model", stream=True)

    with pytest.raises(LLMError, match="APIError: invalid request"):
        client.complete("system", [{"role": "user", "text": "prompt"}])

    assert request_count == 1


def test_compatible_provider_streaming_uses_finish_reason_for_empty_response(monkeypatch):
    chunks = iter(
        [
            types.SimpleNamespace(
                choices=[
                    types.SimpleNamespace(
                        delta=types.SimpleNamespace(content=None),
                        finish_reason="length",
                    )
                ]
            )
        ]
    )

    class Completions:
        def create(self, **kwargs):
            assert kwargs["stream"] is True
            return chunks

    class Client:
        def __init__(self, **kwargs):
            self.chat = types.SimpleNamespace(completions=Completions())

    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=Client))
    client = OpenAICompatibleLLM("key", "provider/model", stream=True)
    with pytest.raises(LLMError, match="finish reason: length"):
        client.complete("system", [{"role": "user", "text": "prompt"}])


def test_compatible_provider_stream_setting_from_environment(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "key")
    monkeypatch.setenv("LLM_MODEL", "provider/model")
    monkeypatch.setenv("OPENAI_STREAM", "true")

    assert OpenAICompatibleLLM.from_env(use_dotenv=False).stream is True

    monkeypatch.setenv("OPENAI_STREAM", "sometimes")
    with pytest.raises(LLMError, match="OPENAI_STREAM must be a boolean"):
        OpenAICompatibleLLM.from_env(use_dotenv=False)


def test_compatible_provider_redacts_key_from_sdk_error(monkeypatch):
    class Completions:
        def create(self, **kwargs):
            raise RuntimeError("request failed with token secret-token")

    class Client:
        def __init__(self, **kwargs):
            self.chat = types.SimpleNamespace(completions=Completions())

    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=Client))
    client = OpenAICompatibleLLM("secret-token", "qwen-3.7-plus")
    with pytest.raises(LLMError) as exc:
        client.complete("system", [{"role": "user", "text": "prompt"}])
    assert "RuntimeError" in str(exc.value)
    assert "secret-token" not in str(exc.value)


def test_compatible_provider_reports_finish_reason(monkeypatch):
    class Completions:
        def create(self, **kwargs):
            return types.SimpleNamespace(
                choices=[
                    types.SimpleNamespace(
                        message=types.SimpleNamespace(content=None),
                        finish_reason="length",
                    )
                ]
            )

    class Client:
        def __init__(self, **kwargs):
            self.chat = types.SimpleNamespace(completions=Completions())

    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=Client))
    with pytest.raises(LLMError, match="finish reason: length"):
        OpenAICompatibleLLM("key", "qwen-3.7-plus").complete(
            "system", [{"role": "user", "text": "prompt"}]
        )


def test_compatible_provider_exposes_truncated_nonempty_response(monkeypatch):
    class Completions:
        def create(self, **kwargs):
            return types.SimpleNamespace(
                choices=[
                    types.SimpleNamespace(
                        message=types.SimpleNamespace(content="incomplete partial answer"),
                        finish_reason="length",
                    )
                ]
            )

    class Client:
        def __init__(self, **kwargs):
            self.chat = types.SimpleNamespace(completions=Completions())

    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=Client))
    client = OpenAICompatibleLLM("key", "provider/model")
    assert client.complete("system", [{"role": "user", "text": "prompt"}]) == (
        "incomplete partial answer"
    )
    assert client.last_finish_reason == "length"
