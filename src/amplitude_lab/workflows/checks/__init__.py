"""Pluggable checker registry. Importing this package registers all built-in checkers."""

from __future__ import annotations

from . import cas_sympy, one_loop, phi4, qed_tree, scalar_eft_amplitude, structural  # noqa: F401
from .base import (  # noqa: F401
    CheckContext,
    CheckResult,
    get_checkers,
    register,
    run_checks,
)
