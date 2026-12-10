"""Pluggable checker registry. Importing this package registers all built-in checkers."""

from __future__ import annotations

from . import one_loop, phi4, qed_tree, structural  # noqa: F401  (register on import)
from .base import (  # noqa: F401
    CheckContext,
    CheckResult,
    get_checkers,
    register,
    run_checks,
)

try:  # optional CAS hook, a placeholder until a SymPy-based checker is integrated
    import sympy as _sympy  # noqa: F401

    @register("cas_sympy")
    def cas_sympy(final: dict, ctx) -> list:
        return []

except ImportError:  # pragma: no cover
    pass
