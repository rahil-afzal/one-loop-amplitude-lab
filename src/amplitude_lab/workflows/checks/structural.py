"""Profile-agnostic structural checks on FINAL_EXPR output (stdlib only)."""

from __future__ import annotations

import re

from .base import CheckResult, register
from .numeric_eval import CheckParseError, free_names, parse_expr

# Floats like 0.5 or 1e-3 must pass; only "name.name" dot products are rejected.
_MOMENTA = (
    re.compile(r"\bp\d+\b"),
    re.compile(r"\bk\d*\b"),
    re.compile(r"\beps\w*\b"),
    re.compile(r"[A-Za-z]\w*\.[A-Za-z]"),
)
ALLOWED_QED_NAMES = {"s", "t", "u", "m", "M", "e", "pi"}
_MASTER_FUNCS = {
    "A0": (lambda *args: 0j, (1, 2)),
    "B0": (lambda *args: 0j, (3, 4)),
    "C0": (lambda *args: 0j, (6, 7)),
    "D0": (lambda *args: 0j, (10, 11)),
}
_CONSTANT_NAMES = {"pi", "I", "gamma_E", "zeta2"}


def momenta_in(text: str) -> list[str]:
    return [m.group(0) for rx in _MOMENTA for m in rx.finditer(text or "")]


def check_no_momenta(expr: str, key: str = "M2_avg") -> CheckResult:
    found = momenta_in(expr)
    return CheckResult(
        "no_momenta",
        not found,
        "no momentum/polarization symbols left"
        if not found
        else f"{key} still contains {sorted(set(found))}; express it in s,t,u and masses",
        quantity=key,
    )


@register("structural")
def structural(final: dict, ctx) -> list:
    results = []
    for key in ctx.profile.final_keys:
        if key not in final:
            results.append(CheckResult(f"present_{key}", False, "missing FINAL_EXPR", key))
            continue
        results.append(CheckResult(f"present_{key}", True, "present", key))
        expr = final[key]
        results.append(check_no_momenta(expr, key))
        try:
            parse_expr(expr, _MASTER_FUNCS)
        except CheckParseError as exc:
            results.append(CheckResult(f"parse_{key}", False, str(exc), key))
            continue
        results.append(CheckResult(f"parse_{key}", True, "parses", key))
        allowed = (
            set(ctx.profile.allowed_symbols) if ctx.profile.allowed_symbols else ALLOWED_QED_NAMES
        )
        extra = free_names(expr, _MASTER_FUNCS) - allowed - _CONSTANT_NAMES
        results.append(
            CheckResult(
                f"names_{key}",
                not extra,
                "only profile-allowed symbols used"
                if not extra
                else f"unexpected symbols {sorted(extra)}",
                key,
            )
        )
    return results
