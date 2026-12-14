import math
import os
import time


class LLMError(RuntimeError):
    def __init__(self, message, status_code=None):
        super().__init__(message)
        self.status_code = status_code


DEFAULT_OPENAI_BASE_URL = "https://tokens.bd/v1"
DEFAULT_LLM_TIMEOUT = 180.0
DEFAULT_OPENAI_MAX_TOKENS = 128000
DEFAULT_OPENAI_MAX_RETRIES = 2
DEFAULT_STREAM_RETRIES = 2


class ScriptedLLM:
    """Replays fixed replies. For tests and dry runs."""

    name = "scripted"

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []
        self.systems = []

    def describe(self):
        return {"name": self.name}

    def complete(self, system, messages):
        self.systems.append(system)
        self.calls.append([dict(m) for m in messages])
        if not self.replies:
            raise LLMError("scripted replies exhausted")
        return self.replies.pop(0)

    def complete_stream(self, system, messages, on_token):
        response = self.complete(system, messages)
        for start in range(0, len(response), 12):
            on_token(response[start : start + 12])
        return response


def _redact(text, secret):
    if secret:
        text = text.replace(secret, "<REDACTED>")
    return text[:2000]


def _usage_counts(usage) -> dict:
    if usage is None:
        return {}
    input_tokens = getattr(usage, "prompt_tokens", None)
    if input_tokens is None:
        input_tokens = getattr(usage, "input_tokens", None)
    output_tokens = getattr(usage, "completion_tokens", None)
    if output_tokens is None:
        output_tokens = getattr(usage, "output_tokens", None)
    return {"input_tokens": input_tokens, "output_tokens": output_tokens}


def _unsupported_optional_parameter(error: Exception, parameter: str) -> bool:
    message = str(error).lower()
    markers = ("invalid", "unsupported", "unknown", "unrecognized", "unexpected", "not support")
    return parameter.lower() in message or (
        "param" in message and any(marker in message for marker in markers)
    )


def _is_retryable_provider_error(error: Exception) -> bool:
    status_code = getattr(error, "status_code", None)
    if isinstance(status_code, int):
        return status_code in (408, 409, 429) or status_code >= 500

    retryable_types = {
        "APIConnectionError",
        "APITimeoutError",
        "InternalServerError",
        "RateLimitError",
        "ConnectError",
        "ConnectTimeout",
        "ReadError",
        "ReadTimeout",
        "RemoteProtocolError",
        "WriteError",
        "WriteTimeout",
    }
    if type(error).__name__ in retryable_types:
        return True

    message = str(error).lower()
    return any(
        phrase in message
        for phrase in (
            "upstream stream interrupted",
            "upstream ai provider encountered an error",
        )
    )


def _load_dotenv():
    try:
        from dotenv import find_dotenv, load_dotenv

        load_dotenv(find_dotenv(usecwd=True), override=False)
    except ImportError:
        pass


def _timeout_from_env(default=DEFAULT_LLM_TIMEOUT, timeout=None):
    raw_timeout = timeout
    if raw_timeout is None:
        raw_timeout = os.environ.get("LLM_TIMEOUT_SECONDS", str(default))
    try:
        timeout = float(raw_timeout)
    except ValueError as exc:
        raise LLMError("LLM_TIMEOUT_SECONDS must be a number.") from exc
    if not math.isfinite(timeout) or timeout <= 0:
        raise LLMError("LLM_TIMEOUT_SECONDS must be a finite positive number.")
    return timeout


def _bool_from_env(name, default=False):
    raw = os.environ.get(name)
    if raw is None:
        return default
    value = raw.strip().lower()
    if value in ("1", "true", "yes", "on"):
        return True
    if value in ("0", "false", "no", "off"):
        return False
    raise LLMError(f"{name} must be a boolean (true/false).")


def _max_tokens_from_env(default=DEFAULT_OPENAI_MAX_TOKENS):
    raw_tokens = os.environ.get("OPENAI_MAX_TOKENS", str(default))
    try:
        max_tokens = int(raw_tokens)
    except ValueError as exc:
        raise LLMError("OPENAI_MAX_TOKENS must be a positive integer.") from exc
    if max_tokens <= 0:
        raise LLMError("OPENAI_MAX_TOKENS must be a positive integer.")
    return max_tokens


class OpenAICompatibleLLM:
    """Client for OpenAI-compatible chat-completions endpoints."""

    def __init__(
        self,
        api_key,
        model,
        base_url=DEFAULT_OPENAI_BASE_URL,
        temperature=0.2,
        timeout=DEFAULT_LLM_TIMEOUT,
        stream=False,
        max_tokens=DEFAULT_OPENAI_MAX_TOKENS,
        reasoning_effort=None,
        max_retries=DEFAULT_OPENAI_MAX_RETRIES,
        stream_retries=DEFAULT_STREAM_RETRIES,
    ):
        if not api_key:
            raise LLMError("OPENAI_API_KEY is not set.")
        if not model:
            raise LLMError("LLM_MODEL is not set; choose a model ID from the API provider.")
        if not base_url or not base_url.startswith(("https://", "http://")):
            raise LLMError("OPENAI_BASE_URL must be an http:// or https:// URL.")
        self._key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.timeout = timeout
        self.stream = stream
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort
        self.max_retries = max_retries
        self.stream_retries = stream_retries
        self.last_usage = {}
        self.name = f"openai-compatible:{model}"

    @classmethod
    def from_env(cls, model=None, temperature=0.2, timeout=None, use_dotenv=True):
        if use_dotenv:
            _load_dotenv()
        return cls(
            os.environ.get("OPENAI_API_KEY"),
            model or os.environ.get("LLM_MODEL"),
            base_url=os.environ.get("OPENAI_BASE_URL", DEFAULT_OPENAI_BASE_URL),
            temperature=temperature,
            timeout=_timeout_from_env(timeout=timeout),
            stream=_bool_from_env("OPENAI_STREAM"),
            max_tokens=_max_tokens_from_env(),
        )

    def __repr__(self):
        return (
            f"OpenAICompatibleLLM(model={self.model!r}, base_url={self.base_url!r}, "
            "api_key=<redacted>)"
        )

    def describe(self):
        description = {
            "name": self.name,
            "provider": "openai-compatible",
            "model": self.model,
            "base_url": self.base_url,
            "temperature": self.temperature,
            "timeout_s": self.timeout,
            "stream": self.stream,
            "max_tokens": self.max_tokens,
        }
        if self.reasoning_effort:
            description["reasoning_effort"] = self.reasoning_effort
        return description

    def complete(self, system, messages):
        return self.complete_stream(system, messages, lambda token: token)

    def complete_stream(self, system, messages, on_token):
        try:
            from openai import OpenAI
        except ImportError:
            raise LLMError(
                "The OpenAI SDK is not installed. Run: python -m pip install "
                "-e '.[openai-compatible]'."
            ) from None

        try:
            client = OpenAI(
                api_key=self._key,
                base_url=self.base_url,
                timeout=self.timeout,
                max_retries=self.max_retries,
            )
            request = {
                "model": self.model,
                "messages": [{"role": "system", "content": system}]
                + [{"role": message["role"], "content": message["text"]} for message in messages],
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
                "stream": self.stream,
            }
            if self.reasoning_effort:
                request["reasoning_effort"] = self.reasoning_effort
            retry_limit = self.stream_retries if self.stream else 0
            for attempt in range(retry_limit + 1):
                content_parts = []
                finish_reason = None
                self.last_usage = {}
                try:
                    try:
                        response = client.chat.completions.create(**request)
                    except Exception as exc:
                        if (
                            getattr(exc, "status_code", None) == 400
                            and "reasoning_effort" in request
                            and _unsupported_optional_parameter(exc, "reasoning_effort")
                        ):
                            request.pop("reasoning_effort", None)
                            response = client.chat.completions.create(**request)
                        else:
                            raise
                    if self.stream:
                        try:
                            for chunk in response:
                                usage = getattr(chunk, "usage", None)
                                if usage is not None:
                                    self.last_usage = _usage_counts(usage)
                                choices = getattr(chunk, "choices", None) or []
                                if not choices:
                                    continue
                                choice = choices[0]
                                finish_reason = (
                                    getattr(choice, "finish_reason", None) or finish_reason
                                )
                                delta = getattr(choice, "delta", None)
                                chunk_content = getattr(delta, "content", None)
                                if isinstance(chunk_content, str):
                                    content_parts.append(chunk_content)
                                elif isinstance(chunk_content, list):
                                    content_parts.extend(
                                        getattr(part, "text", "")
                                        for part in chunk_content
                                        if getattr(part, "type", None) == "text"
                                    )
                        finally:
                            close = getattr(response, "close", None)
                            if callable(close):
                                close()
                        content = "".join(content_parts)
                    else:
                        self.last_usage = _usage_counts(getattr(response, "usage", None))
                        choices = getattr(response, "choices", None) or []
                        choice = choices[0] if choices else None
                        finish_reason = getattr(choice, "finish_reason", None)
                        message = getattr(choice, "message", None)
                        content = getattr(message, "content", None)
                        if isinstance(content, list):
                            content = "".join(
                                getattr(part, "text", "")
                                for part in content
                                if getattr(part, "type", None) == "text"
                            )
                except Exception as exc:
                    if attempt >= retry_limit or not _is_retryable_provider_error(exc):
                        raise
                    time.sleep(min(2**attempt, 8))
                    continue
                break
        except Exception as exc:
            message = _redact(f"{type(exc).__name__}: {exc}", self._key)
            if self.stream and _is_retryable_provider_error(exc):
                message += (
                    " The harness retried this streaming request up to "
                    f"{self.stream_retries} additional times. If this persists, check "
                    "the provider's status, model availability, and configured endpoint, "
                    "then retry."
                )
            elif _is_retryable_provider_error(exc):
                message += (
                    " The SDK retries eligible transient request errors up to "
                    f"{self.max_retries} times. If this persists, check the "
                    "provider's status, model availability, and configured endpoint, then retry."
                )
            raise LLMError(message, status_code=getattr(exc, "status_code", None)) from None

        if finish_reason == "length":
            raise LLMError(
                "Chat API reached its completion token limit "
                f"(finish reason: length, OPENAI_MAX_TOKENS={self.max_tokens}); "
                "the response may be incomplete. Increase OPENAI_MAX_TOKENS if the "
                "model/provider allows it."
            )
        if not isinstance(content, str) or not content.strip():
            detail = f" (finish reason: {finish_reason})" if finish_reason else ""
            raise LLMError(
                "Chat API returned an empty assistant message"
                + detail
                + "; check model ID and endpoint compatibility."
            )
        if not self.stream:
            on_token(content)
        else:
            for token in content_parts:
                on_token(token)
        return content.strip()


def llm_from_env(provider=None, model=None, temperature=0.2, timeout=None, use_dotenv=True):
    """Create the configured API client; OpenAI-compatible is the default provider."""
    if use_dotenv:
        _load_dotenv()
    selected = (provider or os.environ.get("LLM_PROVIDER", "openai-compatible")).lower()
    if selected in ("openai-compatible", "openai_compatible"):
        return OpenAICompatibleLLM.from_env(
            model=model, temperature=temperature, timeout=timeout, use_dotenv=False
        )
    raise LLMError(f"Unsupported LLM_PROVIDER {selected!r}; use 'openai-compatible'.")
