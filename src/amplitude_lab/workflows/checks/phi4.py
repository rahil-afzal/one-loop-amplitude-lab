"""phi4 reference checker: wraps the existing SymPy/mpmath verification (kept confined here)."""

from __future__ import annotations

from ..invariants import (
    Conventions,
    conventions_from_prompt,
    lagrangian_sign_from_text,
    verify_invariants,
)
from ..verification import CHECK_QUANTITY, parsed_expressions, verify_final_answer
from .base import CheckResult, register


@register("phi4_reference")
def phi4_reference(final: dict, ctx) -> list:
    report = verify_final_answer(ctx.proposal)
    results = [
        CheckResult(c.name, c.passed, c.message, CHECK_QUANTITY.get(c.name, c.name), c.details)
        for c in report.checks
    ]
    conv = conventions_from_prompt(ctx.prompt)
    if conv is None:
        sign = lagrangian_sign_from_text(
            ctx.hard_constraints.get("lagrangian_interaction", "")
        )
        conv = Conventions(sign) if sign is not None else None
    for row in verify_invariants(parsed_expressions(ctx.proposal), conv):
        results.append(
            CheckResult(row["name"], row["passed"], row["message"], row["name"], row["details"])
        )
    return results
