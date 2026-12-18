"""Profile-keyed checker registry. Checkers are plain callables; no CAS is required."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from types import MappingProxyType
from typing import Callable, Iterable, Mapping


@dataclass
class CheckResult:
    name: str
    passed: bool
    message: str
    quantity: str = ""
    details: dict = field(default_factory=dict)
    status: str = ""

    def __post_init__(self):
        if not self.status:
            self.status = "passed" if self.passed else "failed"
        if self.status not in ("passed", "failed", "skipped"):
            raise ValueError(f"invalid check status {self.status!r}")
        if self.status != "skipped" and self.passed != (self.status == "passed"):
            raise ValueError("CheckResult.passed must agree with its status")


@dataclass(frozen=True)
class CheckContext:
    profile: object
    proposal: str
    ledger: object
    contract: str
    prompt: str = ""
    hard_constraints: dict = field(default_factory=dict)
    accepted_checkpoints: dict[str, dict] = field(default_factory=dict)
    conventions: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "accepted_checkpoints", dict(self.accepted_checkpoints))
        object.__setattr__(
            self, "conventions", MappingProxyType(dict(self.conventions))
        )


Checker = Callable[[dict, CheckContext], list]
_REGISTRY: dict[str, Checker] = {}


def register(checker_id: str):
    def decorator(func: Checker) -> Checker:
        _REGISTRY[checker_id] = func
        return func

    return decorator


def get_checkers(ids: Iterable[str]) -> list[Checker]:
    missing = [i for i in ids if i not in _REGISTRY]
    if missing:
        raise KeyError(f"unknown checker id(s): {', '.join(missing)}")
    return [_REGISTRY[i] for i in ids]


def run_checks(
    profile,
    proposal: str,
    ledger,
    contract: str = "",
    prompt: str = "",
    hard_constraints: dict | None = None,
    accepted_checkpoints: dict[str, dict] | None = None,
    conventions: Mapping[str, object] | None = None,
) -> dict:
    """Run the profile's checkers on the proposal's FINAL_EXPR / final block."""
    from ..ledger import extract_final_expr

    ids = tuple(getattr(profile, "checker_ids", ()))
    ctx = CheckContext(
        profile,
        proposal,
        ledger,
        contract,
        prompt,
        hard_constraints if hard_constraints is not None else {},
        accepted_checkpoints if accepted_checkpoints is not None else {},
        conventions if conventions is not None else {},
    )
    final = extract_final_expr(proposal)
    final_blocks = re.findall(r"```final\s*\n(.*?)```", proposal or "", re.DOTALL | re.IGNORECASE)
    for block in final_blocks:
        for line in block.splitlines():
            key, separator, expression = line.partition("=")
            if separator and key.strip().isidentifier() and expression.strip():
                final[key.strip()] = expression.strip()
    results: list[CheckResult] = []
    for checker in get_checkers(ids):
        results.extend(checker(final, ctx))
    executed = [result for result in results if result.status != "skipped"]
    if not executed:
        results.append(
            CheckResult(
                "no_checks_executed",
                False,
                "No applicable deterministic physics checks actually executed; "
                "cannot mark verified.",
                status="failed",
            )
        )
        executed = [results[-1]]
    passed = bool(executed) and all(
        result.status == "passed" and result.passed for result in executed
    )
    return {
        "available": bool(ids),
        "passed": passed,
        "kind": "deterministic" if ids else "not_configured_for_task",
        "checks": [asdict(r) for r in results],
    }
