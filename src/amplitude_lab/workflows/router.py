"""Role-based model routing for OpenAI-compatible gateways."""

from __future__ import annotations

import json
import logging
import os
import random
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .llm import (
    DEFAULT_OPENAI_BASE_URL,
    LLMError,
    OpenAICompatibleLLM,
)

_LOGGER = logging.getLogger(__name__)
_UNSAFE_MODEL_MARKERS = ("abliterated", "uncensored")
_TOKEN_LIMIT_MARKERS = (
    "max_tokens",
    "max tokens",
    "max_output_tokens",
    "context length",
    "context_length",
    "context window",
    "maximum context",
    "token limit",
    "tokens limit",
    "too many tokens",
    "length limit",
    "too long",
)


def _is_token_limit_error(exc: Exception) -> bool:
    message = str(exc).lower()
    return any(marker in message for marker in _TOKEN_LIMIT_MARKERS)
_TRANSIENT_HTTP_STATUS = {408, 409, 429, 502, 503, 504}
DEFAULT_ROUTER_MAX_TOKENS = 65_536
DEFAULT_CONTEXT_WINDOW = 1_000_000
DEFAULT_GATEWAY_URL = "https://api.tokens.bd/v1"


class RouterError(LLMError):
    """Routing/configuration error with any completed call telemetry attached."""

    def __init__(self, message: str, telemetry: list[dict] | None = None):
        super().__init__(message)
        self.telemetry = telemetry or []


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    family: str
    alias_tokens: tuple[str, ...] = ()
    fallback_aliases: tuple[tuple[str, ...], ...] = ()
    max_tokens: int = DEFAULT_ROUTER_MAX_TOKENS
    temperature: float = 0.2
    reasoning_effort: str | None = None
    base_url: str | None = None
    api_key_env: str | None = None
    fallback_roles: tuple[str, ...] = ()
    allow_uncensored: bool = False
    context_window: int = DEFAULT_CONTEXT_WINDOW
    thinking: bool = False

    @classmethod
    def from_dict(cls, value: dict) -> ModelSpec:
        if not isinstance(value, dict):
            raise ValueError("each model specification must be a JSON object")
        aliases = value.get("fallback_aliases", ())
        if aliases and isinstance(aliases[0], str):
            aliases = (aliases,)
        return cls(
            model_id=str(value.get("model_id", "")).strip(),
            family=str(value.get("family", "")).strip(),
            alias_tokens=tuple(str(token).lower() for token in value.get("alias_tokens", ())),
            fallback_aliases=tuple(
                tuple(str(token).lower() for token in group) for group in aliases
            ),
            max_tokens=int(value.get("max_tokens", DEFAULT_ROUTER_MAX_TOKENS)),
            temperature=float(value.get("temperature", 0.2)),
            reasoning_effort=value.get("reasoning_effort"),
            base_url=value.get("base_url"),
            api_key_env=value.get("api_key_env"),
            fallback_roles=tuple(value.get("fallback_roles", ())),
            allow_uncensored=bool(value.get("allow_uncensored", False)),
            context_window=int(value.get("context_window", DEFAULT_CONTEXT_WINDOW)),
            thinking=bool(value.get("thinking", False)),
        )

    def __post_init__(self):
        if not self.model_id:
            raise ValueError("model_id cannot be empty")
        if not self.family:
            raise ValueError(f"family is required for model {self.model_id!r}")
        if self.max_tokens < 1:
            raise ValueError(f"max_tokens must be positive for model {self.model_id!r}")
        if self.context_window < 1:
            raise ValueError(f"context_window must be positive for model {self.model_id!r}")
        if self.temperature < 0:
            raise ValueError(f"temperature cannot be negative for model {self.model_id!r}")


@dataclass(frozen=True)
class RouterConfig:
    roles: dict[str, tuple[ModelSpec, ...]]
    base_url: str = DEFAULT_OPENAI_BASE_URL
    api_key_env: str = "OPENAI_API_KEY"
    timeout_s: float = 180.0
    max_concurrent_requests: int = 2
    retry_attempts: int = 2
    strict_models: bool = False
    max_tokens: int = DEFAULT_ROUTER_MAX_TOKENS
    context_window: int = DEFAULT_CONTEXT_WINDOW

    def __post_init__(self):
        if not self.base_url.startswith(("https://", "http://")):
            raise ValueError("router base_url must be an http(s) URL")
        if not 1 <= self.max_concurrent_requests <= 2:
            raise ValueError("max_concurrent_requests must be 1 or 2")
        if self.retry_attempts < 0:
            raise ValueError("retry_attempts cannot be negative")
        if self.timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        if self.context_window <= 0:
            raise ValueError("context_window must be positive")
        for role in ("deriver_primary", "deriver_escalation", "auditor_pool", "utility"):
            if not self.roles.get(role):
                raise ValueError(f"router config is missing required role {role!r}")

    @classmethod
    def default(cls) -> RouterConfig:
        base_url = (
            os.environ.get("OPENAI_BASE_URL")
            or os.environ.get("TOKENS_BD_BASE_URL")
            or DEFAULT_GATEWAY_URL
        )
        defaults = {
            "deriver_primary": {
                "model_id": "google/gemini-3.8-flash",
                "alias_tokens": ["google", "gemini", "3.8", "flash"],
                "family": "google",
                "max_tokens": 65536,
                "thinking": True,
            },
            "deriver_escalation": {
                "model_id": "deepseek/deepseek-v4.1-flash-1214",
                "alias_tokens": ["deepseek", "v4.1", "flash", "1214"],
                "family": "deepseek",
                "max_tokens": 131072,
                "thinking": True,
            },
            "auditor_pool": [
                {
                    "model_id": "claude-haiku-5-5",
                    "alias_tokens": ["claude", "haiku", "5", "5"],
                    "fallback_aliases": [["anthropic", "claude", "haiku"]],
                    "family": "anthropic",
                    "max_tokens": 65536,
                },
                {
                    "model_id": "qwen/qwen-3.8-flash",
                    "alias_tokens": ["qwen", "3.8", "flash"],
                    "family": "qwen",
                    "max_tokens": 65536,
                },
                {
                    "model_id": "hy4-flash",
                    "alias_tokens": ["hy4", "flash"],
                    "family": "tencent",
                    "max_tokens": 65536,
                },
            ],
            "utility": {
                "model_id": "z-ai/glm-5.3-flash",
                "alias_tokens": ["glm", "5.3", "flash"],
                "family": "zhipu",
                "max_tokens": 8192,
                "temperature": 0.1,
                "thinking": False,
            },
        }
        for role, name in (
            ("deriver_primary", "TOKENS_BD_DERIVER_PRIMARY_MODEL"),
            ("deriver_escalation", "TOKENS_BD_DERIVER_ESCALATION_MODEL"),
            ("utility", "TOKENS_BD_UTILITY_MODEL"),
        ):
            if os.environ.get(name):
                defaults[role]["model_id"] = os.environ[name]
        for index, name in enumerate(
            (
                "TOKENS_BD_AUDITOR_1_MODEL",
                "TOKENS_BD_AUDITOR_2_MODEL",
                "TOKENS_BD_AUDITOR_3_MODEL",
            )
        ):
            if os.environ.get(name):
                defaults["auditor_pool"][index]["model_id"] = os.environ[name]
        return cls.from_dict(
            {
                "base_url": base_url,
                "api_key_env": "OPENAI_API_KEY",
                "roles": defaults,
                "context_window": DEFAULT_CONTEXT_WINDOW,
            }
        )

    @classmethod
    def from_dict(cls, value: dict) -> RouterConfig:
        if not isinstance(value, dict) or not isinstance(value.get("roles"), dict):
            raise ValueError("router config must contain a roles object")
        raw_roles = deepcopy(value["roles"])
        role_envs = (
            ("deriver_primary", "TOKENS_BD_DERIVER_PRIMARY_MODEL", None),
            ("deriver_escalation", "TOKENS_BD_DERIVER_ESCALATION_MODEL", None),
            ("utility", "TOKENS_BD_UTILITY_MODEL", None),
            ("auditor_pool", "TOKENS_BD_AUDITOR_1_MODEL", 0),
            ("auditor_pool", "TOKENS_BD_AUDITOR_2_MODEL", 1),
            ("auditor_pool", "TOKENS_BD_AUDITOR_3_MODEL", 2),
            ("auditor_pool", "TOKENS_BD_AUDITOR_4_MODEL", 3),
        )
        for role, env_name, index in role_envs:
            model_id = os.environ.get(env_name)
            if not model_id or role not in raw_roles:
                continue
            specs = raw_roles[role]
            if index is None and isinstance(specs, dict):
                specs["model_id"] = model_id
            elif index is None and isinstance(specs, list) and specs:
                if isinstance(specs[0], dict):
                    specs[0]["model_id"] = model_id
            elif isinstance(specs, list) and index < len(specs) and isinstance(specs[index], dict):
                specs[index]["model_id"] = model_id
        roles = {}
        for role, raw_specs in raw_roles.items():
            spec_rows = raw_specs if isinstance(raw_specs, list) else [raw_specs]
            roles[str(role)] = tuple(ModelSpec.from_dict(row) for row in spec_rows)
        return cls(
            roles=roles,
            base_url=str(
                os.environ.get("OPENAI_BASE_URL")
                or os.environ.get("TOKENS_BD_BASE_URL")
                or value.get("base_url")
                or DEFAULT_OPENAI_BASE_URL
            ),
            api_key_env=str(value.get("api_key_env", "OPENAI_API_KEY")),
            timeout_s=float(value.get("timeout_s", os.environ.get("LLM_TIMEOUT_SECONDS", 180.0))),
            max_concurrent_requests=int(value.get("max_concurrent_requests", 2)),
            retry_attempts=int(value.get("retry_attempts", 2)),
            strict_models=bool(value.get("strict_models", False)),
            max_tokens=int(value.get("max_tokens", DEFAULT_ROUTER_MAX_TOKENS)),
            context_window=int(value.get("context_window", DEFAULT_CONTEXT_WINDOW)),
        )

    @classmethod
    def load(cls, path: str | Path) -> RouterConfig:
        config_path = Path(path)
        text = config_path.read_text(encoding="utf-8")
        if config_path.suffix.lower() in (".yaml", ".yml"):
            try:
                import yaml
            except ImportError:
                raise ValueError(
                    "YAML router files need PyYAML already installed; use a JSON config "
                    "to avoid adding a dependency."
                ) from None
            payload = yaml.safe_load(text)
        else:
            payload = json.loads(text)
        return cls.from_dict(payload)


@dataclass(frozen=True)
class RoutedCompletion:
    text: str
    telemetry: dict
    attempts: list[dict] = field(default_factory=list)
    truncated: bool = False


@dataclass(frozen=True)
class ConsensusResult:
    candidates: list[RoutedCompletion]
    errors: list[RouterError]


class ModelRouter:
    """Resolve model aliases and route completions with bounded retry/failover."""

    def __init__(
        self,
        config: RouterConfig | None = None,
        *,
        opener: Callable | None = None,
        client_factory: Callable = OpenAICompatibleLLM,
        sleep: Callable[[float], None] = time.sleep,
        jitter: Callable[[float, float], float] = random.uniform,
    ):
        self.config = config or RouterConfig.default()
        self._opener = opener or urllib.request.urlopen
        self._client_factory = client_factory
        self._sleep = sleep
        self._jitter = jitter
        self.available_models: dict[str, list[str]] = {}
        self.resolved_roles: dict[str, tuple[ModelSpec, ...]] = {}
        self.resolution_messages: list[str] = []
        self._unresolved_specs: list[tuple[str, ModelSpec, tuple[str, ...]]] = []
        self._discover_lock = threading.Lock()
        self._request_gate = threading.BoundedSemaphore(self.config.max_concurrent_requests)
        self._executor = ThreadPoolExecutor(
            max_workers=min(2, self.config.max_concurrent_requests),
            thread_name_prefix="model-router",
        )

    def close(self) -> None:
        self._executor.shutdown(wait=True, cancel_futures=True)

    def __enter__(self) -> ModelRouter:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def _base_url(self, spec: ModelSpec) -> str:
        return (spec.base_url or self.config.base_url).rstrip("/")

    def _api_key(self, spec: ModelSpec) -> str:
        if spec.api_key_env:
            key = os.environ.get(spec.api_key_env)
        else:
            key = os.environ.get(self.config.api_key_env)
            if not key:
                key = os.environ.get("TOKENS_BD_API_KEY") or os.environ.get("OPENAI_API_KEY")
        if not key:
            names = spec.api_key_env or f"{self.config.api_key_env} or TOKENS_BD_API_KEY"
            raise RouterError(f"API key is missing; set {names}.")
        return key

    def _get_model_ids(self, spec: ModelSpec) -> list[str]:
        base_url = self._base_url(spec)
        if base_url in self.available_models:
            return self.available_models[base_url]
        headers = {}
        key = self._api_key(spec)
        if key:
            headers["Authorization"] = f"Bearer {key}"
        request = urllib.request.Request(
            f"{base_url}/models",
            headers=headers,
            method="GET",
        )
        try:
            with self._opener(request, timeout=self.config.timeout_s) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except (OSError, urllib.error.URLError, json.JSONDecodeError) as exc:
            raise RouterError(f"Could not discover models from {base_url}/models: {exc}") from None
        rows = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(rows, list):
            raise RouterError(f"Invalid model catalog response from {base_url}/models.")
        model_ids = [
            row["id"] for row in rows if isinstance(row, dict) and isinstance(row.get("id"), str)
        ]
        self.available_models[base_url] = model_ids
        return model_ids

    @staticmethod
    def _is_safe_candidate(spec: ModelSpec, model_id: str) -> bool:
        return not any(marker in model_id.lower() for marker in _UNSAFE_MODEL_MARKERS)

    def _resolve_spec(self, spec: ModelSpec, model_ids: list[str]) -> ModelSpec | None:
        exact = next((item for item in model_ids if item.lower() == spec.model_id.lower()), None)
        if exact and self._is_safe_candidate(spec, exact):
            return ModelSpec(
                **{**spec.__dict__, "model_id": exact}
            )
        for tokens in (spec.alias_tokens, *spec.fallback_aliases):
            if not tokens:
                continue
            matches = [
                model_id
                for model_id in model_ids
                if self._is_safe_candidate(spec, model_id)
                and all(token.lower() in model_id.lower() for token in tokens)
            ]
            if matches:
                resolved = min(matches, key=lambda item: (len(item), item.lower()))
                return ModelSpec(**{**spec.__dict__, "model_id": resolved})
        return None

    def discover_and_resolve_models(self, strict: bool = False) -> dict[str, tuple[ModelSpec, ...]]:
        with self._discover_lock:
            if self.resolved_roles:
                if strict:
                    missing = self._unresolved_roles()
                    if missing:
                        self._raise_unresolved(missing)
                return self.resolved_roles

            unresolved = []
            resolved = {}
            for role, specs in self.config.roles.items():
                role_specs = []
                for spec in specs:
                    model_ids = self._get_model_ids(spec)
                    model = self._resolve_spec(spec, model_ids)
                    if model is None:
                        unresolved.append((role, spec, tuple(model_ids)))
                        continue
                    role_specs.append(model)
                    message = (
                        f"{role}: requested {spec.model_id!r} -> resolved {model.model_id!r}"
                    )
                    self.resolution_messages.append(message)
                    _LOGGER.info(message)
                if role_specs:
                    resolved[role] = tuple(role_specs)

            self.resolved_roles = resolved
            self._unresolved_specs = unresolved
            if strict and unresolved:
                self._raise_unresolved(unresolved)
            return self.resolved_roles

    def _unresolved_roles(self) -> list[tuple[str, ModelSpec, tuple[str, ...]]]:
        return list(self._unresolved_specs)

    @staticmethod
    def _raise_unresolved(unresolved) -> None:
        details = "; ".join(
            f"{role} requested {spec.model_id!r}; available IDs: {', '.join(ids) or '(none)'}"
            for role, spec, ids in unresolved
        )
        raise RouterError(f"Could not resolve configured model(s): {details}")

    def _candidates(
        self,
        role: str,
        avoid_families: set[str] | None = None,
    ) -> list[ModelSpec]:
        if not self.resolved_roles:
            self.discover_and_resolve_models(strict=self.config.strict_models)
        avoid = {family.lower() for family in (avoid_families or set())}
        candidates = list(self.resolved_roles.get(role, ()))
        for spec in self.config.roles.get(role, ()):
            for fallback_role in spec.fallback_roles:
                if fallback_role == "utility" and role != "utility":
                    continue
                candidates.extend(self.resolved_roles.get(fallback_role, ()))
        unique = []
        seen = set()
        for spec in candidates:
            key = (spec.model_id.lower(), spec.family.lower())
            if key not in seen and spec.family.lower() not in avoid:
                unique.append(spec)
                seen.add(key)
        if not unique:
            raise RouterError(
                f"No resolved models available for role {role!r}"
                + (f" outside families {', '.join(sorted(avoid))}" if avoid else "")
            )
        return unique

    def select_model(self, role: str, avoid_families: set[str] | None = None) -> ModelSpec:
        return self._candidates(role, avoid_families)[0]

    def deriver_role_for_attempt(
        self, preferred_role: str, attempt: int
    ) -> tuple[str, set[str] | None, bool]:
        if preferred_role not in ("deriver_primary", "deriver_escalation"):
            raise RouterError(f"Unknown deriver role {preferred_role!r}")
        if attempt < 3:
            return preferred_role, None, False
        preferred_family = self.select_model(preferred_role).family
        alternate_role = (
            "deriver_escalation"
            if preferred_role == "deriver_primary"
            else "deriver_primary"
        )
        return alternate_role, {preferred_family}, True

    @staticmethod
    def _retryable(exc: LLMError) -> bool:
        status = getattr(exc, "status_code", None)
        if status is not None:
            return status in _TRANSIENT_HTTP_STATUS
        message = str(exc).lower()
        return any(
            marker in message
            for marker in ("timeout", "timed out", "connection error", "stream interrupted")
        )

    def complete(
        self,
        role: str,
        system: str,
        messages: list[dict],
        on_token: Callable[[str], None] | None = None,
        *,
        attempt: int = 1,
        avoid_families: set[str] | None = None,
        escalated: bool = False,
        consensus_used: bool = False,
        max_tokens: int | None = None,
        preferred_family: str | None = None,
    ) -> RoutedCompletion:
        token_callback = on_token or (lambda _token: None)
        candidates = self._candidates(role, avoid_families)
        if preferred_family:
            candidates.sort(key=lambda spec: spec.family.lower() != preferred_family.lower())
        telemetry = []
        failed_model = None
        for spec in candidates:
            api_key = self._api_key(spec)
            requested_tokens = spec.max_tokens if max_tokens is None else max_tokens
            if requested_tokens < 1:
                raise RouterError("max_tokens must be positive.")
            requested_tokens = min(requested_tokens, spec.context_window - 1)
            retry_index = 0
            clamp_attempted = False
            while True:
                client = self._client_factory(
                    api_key=api_key,
                    model=spec.model_id,
                    base_url=self._base_url(spec),
                    temperature=spec.temperature,
                    timeout=self.config.timeout_s,
                    stream=True,
                    max_tokens=requested_tokens,
                    reasoning_effort=spec.reasoning_effort
                    or ("medium" if spec.thinking else None),
                    max_retries=0,
                    stream_retries=0,
                )
                started = time.perf_counter()
                try:
                    with self._request_gate:
                        text = client.complete_stream(system, messages, token_callback)
                    usage = getattr(client, "last_usage", {}) or {}
                    truncated = getattr(client, "last_finish_reason", None) == "length"
                    item = {
                        "role": role,
                        "model_id": spec.model_id,
                        "family": spec.family,
                        "attempt": attempt,
                        "escalated": escalated,
                        "consensus_used": consensus_used,
                        "failover_from": failed_model,
                        "input_tokens": usage.get("input_tokens"),
                        "output_tokens": usage.get("output_tokens"),
                        "latency_s": round(time.perf_counter() - started, 6),
                        "max_tokens": requested_tokens,
                        "context_window": spec.context_window,
                        "truncated": truncated,
                    }
                    telemetry.append(item)
                    return RoutedCompletion(text, item, telemetry, truncated)
                except LLMError as exc:
                    latency = round(time.perf_counter() - started, 6)
                    status = getattr(exc, "status_code", None)
                    retryable = self._retryable(exc)
                    should_failover = status in (403, 404) or (
                        retryable and retry_index >= self.config.retry_attempts
                    )
                    failed_attempt = {
                        "role": role,
                        "model_id": spec.model_id,
                        "family": spec.family,
                        "attempt": attempt,
                        "escalated": escalated,
                        "consensus_used": consensus_used,
                        "failover_from": failed_model,
                        "input_tokens": None,
                        "output_tokens": None,
                        "latency_s": latency,
                        "provider_retry": retry_index,
                        "error": str(exc),
                        "status_code": status,
                        "max_tokens": requested_tokens,
                        "context_window": spec.context_window,
                        "truncated": False,
                    }
                    telemetry.append(failed_attempt)
                    if status == 400:
                        if (
                            not clamp_attempted
                            and requested_tokens > 1
                            and _is_token_limit_error(exc)
                        ):
                            requested_tokens = max(1, requested_tokens // 2)
                            clamp_attempted = True
                            continue
                        failed_model = spec.model_id
                        break
                    if retryable and retry_index < self.config.retry_attempts:
                        delay = min(2**retry_index, 16) * self._jitter(0.75, 1.25)
                        self._sleep(delay)
                        retry_index += 1
                        continue
                    if should_failover:
                        failed_model = spec.model_id
                        break
                    raise RouterError(str(exc), telemetry) from None
            continue
        tried = ", ".join(item["model_id"] for item in telemetry)
        raise RouterError(
            f"All models for role {role!r} failed. Tried: {tried}",
            telemetry,
        )

    def run_consensus(
        self,
        system: str,
        messages: list[dict],
        *,
        attempt: int,
        preferred_role: str = "deriver_primary",
    ) -> ConsensusResult:
        if self.config.max_concurrent_requests < 2:
            raise RouterError("blind parallel consensus requires max_concurrent_requests=2")
        other_role = (
            "deriver_escalation"
            if preferred_role == "deriver_primary"
            else "deriver_primary"
        )
        first = self._executor.submit(
            self.complete,
            preferred_role,
            system,
            messages,
            None,
            attempt=attempt,
            escalated=False,
            consensus_used=True,
        )
        second = self._executor.submit(
            self.complete,
            other_role,
            system,
            messages,
            None,
            attempt=attempt,
            escalated=True,
            consensus_used=True,
        )
        candidates = []
        errors = []
        for future in (first, second):
            try:
                candidates.append(future.result())
            except RouterError as exc:
                errors.append(exc)
        if not candidates:
            telemetry = [row for error in errors for row in error.telemetry]
            raise RouterError(
                "Both consensus derivation models failed: "
                + "; ".join(str(error) for error in errors),
                telemetry,
            )
        return ConsensusResult(candidates, errors)
