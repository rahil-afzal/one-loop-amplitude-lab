import math

import pytest

from amplitude_lab.integrals import A0
from amplitude_lab.workflows.checks.numeric_eval import (
    CheckParseError,
    eval_expr,
    eval_numeric,
    free_names,
    parse_expr,
)


def test_one_loop_constants_and_dilogarithm_values():
    assert eval_expr("I", {}) == 1j
    assert eval_expr("gamma_E", {}).real == pytest.approx(0.5772156649015329)
    assert eval_expr("zeta2", {}).real == pytest.approx(math.pi**2 / 6)
    assert eval_expr("Li2(1)", {}).real == pytest.approx(math.pi**2 / 6)
    assert eval_expr("Li2(-1)", {}).real == pytest.approx(-(math.pi**2) / 12)


def test_dilogarithm_uses_upper_boundary_on_its_branch_cut():
    value = eval_expr("Li2(2)", {})
    assert value.real == pytest.approx(math.pi**2 / 4)
    assert value.imag == pytest.approx(math.pi * math.log(2))


def test_multi_argument_functions_are_explicit_and_safe():
    functions = {"B0": lambda p2, m12, m22, mu2: p2 + m12 + m22 + mu2}
    assert eval_expr("B0(s, 1, 2, 3)", {"s": 4}, functions) == 10
    assert free_names("B0(s, 1, 2, 3)", functions) == {"s"}
    with pytest.raises(CheckParseError, match="disallowed syntax"):
        parse_expr("B0(s, 1, 2)", functions)
    master_funcs = {"A0": lambda m2, mu2: A0(m2, mu2).finite}
    assert eval_expr("A0(2, 1)", {}, master_funcs).real == pytest.approx(2 * (1 - math.log(2)))


def test_eval_numeric_extracts_laurent_components_and_binds_eps():
    funcs = {"B0": (lambda _a, _b, _c: A0(2), 3)}
    assert eval_numeric("(1-2*eps)*B0(1,2,3)", {}, funcs, "finite") == pytest.approx(
        A0(2).finite - 4
    )
    assert eval_numeric("B0(1,2,3)", {}, funcs, "pole1") == pytest.approx(2)


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os')",
        "x.real",
        "[x for x in (1, 2)]",
        "(lambda x: x)(1)",
        "log(x, 2)",
        "sqrt(x, y)",
    ],
)
def test_ast_allowlist_rejects_unsafe_or_wrong_arity_syntax(expression):
    with pytest.raises(CheckParseError):
        parse_expr(expression)
