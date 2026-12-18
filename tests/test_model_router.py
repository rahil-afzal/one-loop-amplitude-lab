import json
import threading
import types
from pathlib import Path

import pytest

from amplitude_lab.workflows.autonomous import run_autonomous_derivation
from amplitude_lab.workflows.llm import LLMError, OpenAICompatibleLLM
from amplitude_lab.workflows.plan_parse import parse_plan
from amplitude_lab.workflows.router import (
    ConsensusResult,
    ModelRouter,
    ModelSpec,
    RoutedCompletion,
    RouterConfig,
    RouterError,
)
from amplitude_lab.workflows.task import Task


class _CatalogResponse:
    def __init__(self, models):
        self.payload = json.dumps({"data": [{"id": item} for item in models]}).encode()

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def read(self):
        return self.payload


def _config(models=None, retry_attempts=1):
    models = models or {
        "deriver_primary": [ModelSpec("primary", "deepseek")],
        "deriver_escalation": [ModelSpec("escalation", "google")],
        "auditor_pool": [
            ModelSpec("audit-deepseek", "deepseek"),
            ModelSpec("audit-google", "google"),
            ModelSpec("audit-qwen", "qwen"),
        ],
        "utility": [ModelSpec("utility", "zhipu")],
    }
    return RouterConfig(
        roles={role: tuple(specs) for role, specs in models.items()},
        base_url="https://tokens.example/v1",
        api_key_env="TOKENS_BD_API_KEY",
        retry_attempts=retry_attempts,
    )


def _router(
    monkeypatch,
    models=None,
    completions=None,
    retry_attempts=1,
    barrier=None,
    catalog_ids=None,
):
    monkeypatch.setenv("TOKENS_BD_API_KEY", "test-key")
    config = _config(models=models, retry_attempts=retry_attempts)
    catalog = list(catalog_ids) if catalog_ids is not None else list(
        dict.fromkeys(spec.model_id for specs in config.roles.values() for spec in specs)
    )
    if models is not None:
        catalog.extend(
            [
                "canonical-primary",
                "safe-gemini-flash",
                "safe-abliterated-gemini-flash",
                "backup",
            ]
        )
    opener_calls = []

    def opener(request, timeout):
        opener_calls.append((request.full_url, timeout))
        return _CatalogResponse(catalog)

    calls = []

    class Client:
        def __init__(self, **kwargs):
            self.model_id = kwargs["model"]
            self.last_usage = {}
            self.last_finish_reason = None

        def complete_stream(self, _system, _messages, _on_token):
            calls.append(self.model_id)
            if barrier:
                barrier.wait(timeout=2)
            response = completions.get(self.model_id, "ok") if completions else "ok"
            if isinstance(response, list):
                response = response.pop(0)
            if isinstance(response, tuple):
                response, self.last_finish_reason = response
            if isinstance(response, Exception):
                raise response
            self.last_usage = {"input_tokens": 12, "output_tokens": 5}
            return response

    router = ModelRouter(
        config,
        opener=opener,
        client_factory=Client,
        sleep=lambda _delay: None,
        jitter=lambda _low, _high: 1.0,
    )
    return router, opener_calls, calls


def test_router_default_and_tokens_bd_config_separate_context_and_output_tokens():
    default = RouterConfig.default()
    assert default.max_tokens == 65_536
    assert default.context_window == 1_000_000
    expected_deepseek = "deepseek/deepseek-v4.1-flash-1214"
    assert default.roles["deriver_primary"][0].model_id == "google/gemini-3.8-flash"
    assert default.roles["deriver_primary"][0].max_tokens == 65_536
    assert default.roles["deriver_primary"][0].thinking is True
    assert default.roles["deriver_escalation"][0].model_id == expected_deepseek
    assert default.roles["deriver_escalation"][0].max_tokens == 131_072
    assert default.roles["deriver_escalation"][0].alias_tokens == (
        "deepseek",
        "v4.1",
        "flash",
        "1214",
    )
    assert [spec.family for spec in default.roles["auditor_pool"]] == [
        "anthropic",
        "qwen",
        "tencent",
    ]
    assert default.roles["utility"][0].model_id == "z-ai/glm-5.3-flash"
    assert default.roles["utility"][0].max_tokens == 8192

    config_path = Path(__file__).resolve().parents[1] / "configs" / "tokens_bd_flash.json"
    configured = RouterConfig.load(config_path)
    assert configured.base_url == "https://api.tokens.bd/v1"
    assert configured.context_window == 1_000_000
    assert configured.roles["deriver_escalation"][0].model_id == expected_deepseek
    assert all(
        spec.max_tokens < configured.context_window
        for specs in configured.roles.values()
        for spec in specs
    )


def test_model_catalog_exact_alias_and_uncensored_filter(monkeypatch):
    roles = {
        "deriver_primary": [
            ModelSpec("canonical-primary", "deepseek", ("deepseek", "flash"))
        ],
        "deriver_escalation": [
            ModelSpec("old-gemini-flash", "google", ("gemini", "flash"))
        ],
        "auditor_pool": [ModelSpec("audit-qwen", "qwen")],
        "utility": [ModelSpec("utility", "zhipu")],
    }
    router, opener_calls, _ = _router(
        monkeypatch,
        roles,
        catalog_ids=[
            "canonical-primary",
            "safe-gemini-flash",
            "safe-abliterated-gemini-flash",
            "audit-qwen",
            "utility",
        ],
    )
    try:
        resolved = router.discover_and_resolve_models()
        assert resolved["deriver_primary"][0].model_id == "canonical-primary"
        assert resolved["deriver_escalation"][0].model_id == "safe-gemini-flash"
        assert router.discover_and_resolve_models(strict=True) == resolved
        assert len(opener_calls) == 1
        assert any("safe-gemini-flash" in message for message in router.resolution_messages)
        assert "safe-abliterated-gemini-flash" not in {
            spec.model_id
            for specs in resolved.values()
            for spec in specs
        }
    finally:
        router.close()


def test_router_skips_exact_uncensored_alias_even_when_explicitly_allowed(monkeypatch):
    models = {
        "deriver_primary": [ModelSpec("safe-abliterated-primary", "google", allow_uncensored=True)],
        "deriver_escalation": [ModelSpec("escalation", "deepseek")],
        "auditor_pool": [ModelSpec("auditor", "anthropic")],
        "utility": [ModelSpec("utility", "zhipu")],
    }
    router, _, _ = _router(
        monkeypatch,
        models,
        catalog_ids=[
            "safe-abliterated-primary",
            "escalation",
            "auditor",
            "utility",
        ],
    )
    try:
        resolved = router.discover_and_resolve_models()
        assert "deriver_primary" not in resolved
    finally:
        router.close()


def test_http_400_clamps_output_tokens_once_without_sending_context_window(monkeypatch):
    monkeypatch.setenv("TOKENS_BD_API_KEY", "test-key")
    models = {
        "deriver_primary": [ModelSpec("primary", "google", max_tokens=8192)],
        "deriver_escalation": [ModelSpec("escalation", "deepseek")],
        "auditor_pool": [ModelSpec("auditor", "anthropic")],
        "utility": [ModelSpec("utility", "zhipu")],
    }
    config = _config(models, retry_attempts=0)
    requested = []

    class Client:
        def __init__(self, **kwargs):
            requested.append(kwargs)

        def complete_stream(self, *_args):
            if len(requested) == 1:
                raise LLMError("invalid max_tokens", status_code=400)
            return "recovered"

    router = ModelRouter(config, client_factory=Client, sleep=lambda _delay: None)
    router.resolved_roles = config.roles
    try:
        completion = router.complete("deriver_primary", "system", [])
    finally:
        router.close()
    assert completion.text == "recovered"
    assert [item["max_tokens"] for item in requested] == [8192, 4096]
    assert all("context_window" not in item for item in requested)
    assert completion.attempts[0]["status_code"] == 400
    assert completion.telemetry["max_tokens"] == 4096


def test_http_400_model_failure_fails_over_without_clamping_tokens(monkeypatch):
    monkeypatch.setenv("TOKENS_BD_API_KEY", "test-key")
    models = {
        "deriver_primary": [
            ModelSpec(
                "primary",
                "google",
                max_tokens=8192,
                fallback_roles=("deriver_escalation",),
            )
        ],
        "deriver_escalation": [ModelSpec("escalation", "deepseek")],
        "auditor_pool": [ModelSpec("auditor", "anthropic")],
        "utility": [ModelSpec("utility", "zhipu")],
    }
    config = _config(models, retry_attempts=0)
    requested = []

    class Client:
        def __init__(self, **kwargs):
            self.model = kwargs["model"]
            requested.append(kwargs)

        def complete_stream(self, *_args):
            if self.model == "primary":
                raise LLMError("model primary is not supported", status_code=400)
            return "recovered"

    router = ModelRouter(config, client_factory=Client, sleep=lambda _delay: None)
    router.resolved_roles = config.roles
    try:
        completion = router.complete("deriver_primary", "system", [])
    finally:
        router.close()
    assert completion.text == "recovered"
    assert [item["max_tokens"] for item in requested] == [8192, 65_536]
    assert [item["model_id"] for item in completion.attempts] == ["primary", "escalation"]
    assert completion.attempts[0]["status_code"] == 400
    assert completion.telemetry["model_id"] == "escalation"


def test_truncated_completion_is_reported_instead_of_raised(monkeypatch):
    router, _, _ = _router(
        monkeypatch,
        completions={"primary": ("partial", "length")},
    )
    try:
        completion = router.complete("deriver_primary", "system", [])
    finally:
        router.close()
    assert completion.text == "partial"
    assert completion.truncated is True
    assert completion.telemetry["truncated"] is True


def test_utility_is_never_a_deriver_fallback_and_qwen_can_be_referee_preferred(monkeypatch):
    models = {
        "deriver_primary": [
            ModelSpec("primary", "google", fallback_roles=("utility",)),
        ],
        "deriver_escalation": [ModelSpec("escalation", "deepseek")],
        "auditor_pool": [
            ModelSpec("claude", "anthropic"),
            ModelSpec("qwen", "qwen"),
            ModelSpec("hy4", "tencent"),
        ],
        "utility": [ModelSpec("glm", "zhipu")],
    }
    router, _, calls = _router(monkeypatch, models)
    try:
        router.discover_and_resolve_models(strict=True)
        assert [spec.model_id for spec in router._candidates("deriver_primary")] == ["primary"]
        router.complete(
            "auditor_pool",
            "referee",
            [],
            preferred_family="qwen",
        )
        assert calls[0] == "qwen"
    finally:
        router.close()


def test_example_router_config_loads_and_supports_gateway_overrides(monkeypatch):
    source = Path(__file__).parents[1] / "configs" / "tokens_bd_flash.json"
    monkeypatch.setenv("OPENAI_BASE_URL", "https://gateway-override.example/v1")
    monkeypatch.setenv("TOKENS_BD_DERIVER_PRIMARY_MODEL", "custom/deriver")
    config = RouterConfig.load(source)
    assert config.base_url == "https://gateway-override.example/v1"
    assert config.max_concurrent_requests == 2
    assert config.roles["deriver_primary"][0].model_id == "custom/deriver"
    assert config.roles["auditor_pool"][0].family == "anthropic"


def test_strict_model_discovery_lists_available_ids(monkeypatch):
    roles = {
        "deriver_primary": [ModelSpec("missing-model", "deepseek", ("not-present",))],
        "deriver_escalation": [ModelSpec("escalation", "google")],
        "auditor_pool": [ModelSpec("audit-qwen", "qwen")],
        "utility": [ModelSpec("utility", "zhipu")],
    }
    router, _, _ = _router(
        monkeypatch,
        roles,
        catalog_ids=["escalation", "audit-qwen", "utility"],
    )
    try:
        with pytest.raises(RouterError, match="available IDs:.*escalation"):
            router.discover_and_resolve_models(strict=True)
    finally:
        router.close()


def test_attempt_escalation_and_auditor_are_cross_family(monkeypatch):
    router, _, _ = _router(monkeypatch)
    try:
        router.discover_and_resolve_models(strict=True)
        assert router.deriver_role_for_attempt("deriver_primary", 1) == (
            "deriver_primary",
            None,
            False,
        )
        assert router.deriver_role_for_attempt("deriver_primary", 2) == (
            "deriver_primary",
            None,
            False,
        )
        role, excluded_families, escalated = router.deriver_role_for_attempt(
            "deriver_primary", 3
        )
        assert role == "deriver_escalation"
        assert excluded_families == {"deepseek"}
        assert escalated is True
        auditor = router.select_model("auditor_pool", {"deepseek"})
        assert auditor.family != "deepseek"
    finally:
        router.close()


def test_retry_429_then_failover_records_telemetry(monkeypatch):
    roles = {
        "deriver_primary": [
            ModelSpec("primary", "deepseek"),
            ModelSpec("backup", "tencent"),
        ],
        "deriver_escalation": [ModelSpec("escalation", "google")],
        "auditor_pool": [ModelSpec("audit-qwen", "qwen")],
        "utility": [ModelSpec("utility", "zhipu")],
    }
    responses = {
        "primary": [
            LLMError("rate limited", status_code=429),
            LLMError("rate limited", status_code=429),
        ],
        "backup": "recovered",
    }
    router, _, calls = _router(monkeypatch, roles, responses)
    try:
        completion = router.complete("deriver_primary", "system", [])
        assert completion.text == "recovered"
        assert calls == ["primary", "primary", "backup"]
        assert completion.telemetry["failover_from"] == "primary"
        assert [row["status_code"] for row in completion.attempts[:2]] == [429, 429]
        assert completion.telemetry["input_tokens"] == 12
    finally:
        router.close()


def test_consensus_uses_two_parallel_candidates_and_third_family_is_selectable(monkeypatch):
    barrier = threading.Barrier(2)
    router, _, calls = _router(monkeypatch, barrier=barrier)
    try:
        router.discover_and_resolve_models(strict=True)
        consensus = router.run_consensus(
            "derive",
            [{"role": "user", "text": "step"}],
            attempt=1,
        )
        assert len(consensus.candidates) == 2
        assert set(calls) == {"primary", "escalation"}
        assert all(candidate.telemetry["consensus_used"] for candidate in consensus.candidates)
        referee = router.select_model(
            "auditor_pool",
            {
                consensus.candidates[0].telemetry["family"],
                consensus.candidates[1].telemetry["family"],
            },
        )
        assert referee.family not in {
            candidate.telemetry["family"] for candidate in consensus.candidates
        }
    finally:
        router.close()


def test_reasoning_effort_400_is_retried_without_optional_parameter(monkeypatch):
    requests = []

    class BadRequest(Exception):
        status_code = 400

    class Completions:
        def create(self, **kwargs):
            requests.append(kwargs)
            if "reasoning_effort" in kwargs:
                raise BadRequest("Unknown parameter: reasoning_effort")
            return types.SimpleNamespace(
                choices=[
                    types.SimpleNamespace(
                        message=types.SimpleNamespace(content="answer"),
                        finish_reason="stop",
                    )
                ]
            )

    class Client:
        def __init__(self, **_kwargs):
            self.chat = types.SimpleNamespace(completions=Completions())

    monkeypatch.setitem(__import__("sys").modules, "openai", types.SimpleNamespace(OpenAI=Client))
    client = OpenAICompatibleLLM("key", "provider/model", reasoning_effort="high")
    assert client.complete("system", [{"role": "user", "text": "prompt"}]) == "answer"
    assert "reasoning_effort" in requests[0]
    assert "reasoning_effort" not in requests[1]


def test_router_is_documented_as_the_default_cli_path(capsys):
    from amplitude_lab.cli import main

    with pytest.raises(SystemExit) as exit_info:
        main(["derive", "--help"])
    assert exit_info.value.code == 0
    help_text = capsys.readouterr().out
    assert "built-in tokens.bd profile" in help_text


def test_plan_supports_optional_role_and_consensus_fields():
    plan = parse_plan(
        json.dumps(
            {
                "steps": [
                    {
                        "id": "track_a",
                        "goal": "Establish and justify the Lagrangian",
                        "depends_on": [],
                        "preferred_deriver_role": "deriver_primary",
                        "consensus": True,
                    }
                ]
            }
        )
    )
    assert plan[0].preferred_deriver_role == "deriver_primary"
    assert plan[0].consensus is True


def test_workflow_uses_third_family_referee_on_consensus_disagreement(tmp_path):
    class FakeRouter:
        config = types.SimpleNamespace(
            base_url="https://tokens.example/v1",
            roles={
                "deriver_primary": (ModelSpec("primary", "deepseek"),),
                "deriver_escalation": (ModelSpec("escalation", "google"),),
                "auditor_pool": (
                    ModelSpec("referee", "qwen"),
                    ModelSpec("audit", "tencent"),
                ),
                "utility": (ModelSpec("utility", "zhipu"),),
            },
        )

        def __init__(self):
            self.calls = []
            self.plan = json.dumps(
                {
                    "interpretation": "A simple scalar derivation.",
                    "lagrangian": "L = (d phi)^2 / 2",
                    "strategy": "Derive one expression.",
                    "assumptions": [],
                    "steps": [
                        {
                            "id": "consensus",
                            "goal": "Establish and justify the Lagrangian",
                            "depends_on": [],
                            "consensus": True,
                        }
                    ],
                }
            )

        def deriver_role_for_attempt(self, role, _attempt):
            return role, None, False

        @staticmethod
        def _completion(text, role, family, attempt, **extra):
            telemetry = {
                "role": role,
                "model_id": {
                    "deepseek": "primary",
                    "google": "escalation",
                    "qwen": "qwen-flash",
                    "tencent": "audit-model",
                }.get(family, role),
                "family": family,
                "attempt": attempt,
                "escalated": False,
                "consensus_used": extra.get("consensus_used", False),
                "failover_from": None,
                "input_tokens": 1,
                "output_tokens": 1,
                "latency_s": 0.01,
            }
            return RoutedCompletion(text, telemetry, [telemetry])

        def complete(
            self,
            role,
            system,
            _messages,
            _on_token=None,
            *,
            attempt=1,
            avoid_families=None,
            consensus_used=False,
            **_kwargs,
        ):
            self.calls.append((role, system, avoid_families, consensus_used))
            if role == "deriver_primary":
                return self._completion(self.plan, role, "deepseek", attempt)
            if role == "auditor_pool" and "third-family derivation referee" in system:
                return self._completion(
                    "Referee selected the consistent result.\nFINAL_EXPR: A = 3",
                    role,
                    "qwen",
                    attempt,
                    consensus_used=True,
                )
            if role == "auditor_pool":
                return self._completion(
                    json.dumps(
                        {
                            "verdict": "ACCEPT",
                            "faithfulness_label": 1,
                            "error_category": None,
                            "contradiction_quote": None,
                            "feedback": "",
                        }
                    ),
                    role,
                    "tencent",
                    attempt,
                )
            raise AssertionError(f"Unexpected model role {role!r}")

        def run_consensus(self, _system, _messages, *, attempt, preferred_role):
            candidates = [
                self._completion(
                    "Independent derivation A.\nFINAL_EXPR: A = 1",
                    "deriver_primary",
                    "deepseek",
                    attempt,
                    consensus_used=True,
                ),
                self._completion(
                    "Independent derivation B.\nFINAL_EXPR: A = 2",
                    "deriver_escalation",
                    "google",
                    attempt,
                    consensus_used=True,
                ),
            ]
            assert preferred_role == "deriver_primary"
            return ConsensusResult(candidates, [])

    router = FakeRouter()
    result = run_autonomous_derivation(
        Task("router_consensus", "Derive a simple scalar expression."),
        None,
        None,
        runs_dir=tmp_path,
        model_router=router,
    )
    referee_calls = [
        call for call in router.calls if "third-family derivation referee" in call[1]
    ]
    assert len(referee_calls) == 1
    assert referee_calls[0][2] == {"deepseek", "google"}
    audit_calls = [call for call in router.calls if call[0] == "auditor_pool"]
    assert audit_calls[-1][2] == {"qwen"}
    assert result.status == "completed_unverified"
    telemetry = result.model_telemetry
    expected_fields = {
        "role",
        "model_id",
        "family",
        "attempt",
        "escalated",
        "consensus_used",
        "failover_from",
        "input_tokens",
        "output_tokens",
        "latency_s",
    }
    assert telemetry
    assert all(expected_fields <= row.keys() for row in telemetry)
    assert any(row.get("selected_as_derivation") for row in telemetry)
    run_dir = Path(result.run_dir)
    run_json = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert run_json["model_telemetry"]
    assert run_json["models"]["router"] == "role-based"
    metadata = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    assert "model_router" in metadata
    assert "derivation_model" not in metadata
    assert "Model routing: **role-based router**" in (
        run_dir / "result.md"
    ).read_text(encoding="utf-8")
    assert "qwen" in (run_dir / "report.html").read_text(encoding="utf-8")
