import sys

import pytest

from amplitude_lab.physics.benchmarks import resolve


@pytest.fixture
def problem():
    return resolve("yhg_dim4")


@pytest.fixture(autouse=True)
def _no_real_keys(monkeypatch):
    # tests must never pick up a real key, from the environment or from a local .env
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("TOKENS_BD_API_KEY", raising=False)
    monkeypatch.delenv("TOKENS_BD_BASE_URL", raising=False)
    monkeypatch.delenv("MODEL_ROUTER_CONFIG", raising=False)
    monkeypatch.delenv("TOKENS_BD_DERIVER_PRIMARY_MODEL", raising=False)
    monkeypatch.delenv("TOKENS_BD_DERIVER_ESCALATION_MODEL", raising=False)
    monkeypatch.delenv("TOKENS_BD_AUDITOR_1_MODEL", raising=False)
    monkeypatch.delenv("TOKENS_BD_AUDITOR_2_MODEL", raising=False)
    monkeypatch.delenv("TOKENS_BD_AUDITOR_3_MODEL", raising=False)
    monkeypatch.delenv("TOKENS_BD_AUDITOR_4_MODEL", raising=False)
    monkeypatch.delenv("TOKENS_BD_UTILITY_MODEL", raising=False)
    monkeypatch.delenv("MAX_STEP_RETRIES", raising=False)
    monkeypatch.delenv("STREAMING_ENABLED", raising=False)
    monkeypatch.delenv("LLM_TIMEOUT_SECONDS", raising=False)
    monkeypatch.setitem(sys.modules, "dotenv", None)
