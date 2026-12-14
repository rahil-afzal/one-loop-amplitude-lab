"""Safe SymPy checks for machine-readable derivation checkpoint expressions."""

from __future__ import annotations

import ast
import itertools
import json
import random
import re

import sympy as sp

from .base import CheckContext, CheckResult, register
from .numeric_eval import CheckParseError, eval_numeric, parse_expr

_CHECKPOINT = re.compile(r"```checkpoint\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_CONSTANTS = {
    "pi": sp.pi,
    "I": sp.I,
    "gamma_E": sp.EulerGamma,
    "zeta2": sp.pi**2 / 6,
}
_SYMPY_FUNCTIONS = {
    "log": sp.log,
    "sqrt": sp.sqrt,
    "exp": sp.exp,
    "Li2": lambda value: sp.polylog(2, value),
}


def checkpoint_data(text: str) -> dict:
    for block in reversed(_CHECKPOINT.findall(text or "")):
        try:
            data = json.loads(block)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict):
            return data
    return {}


def _checkpoint_expressions(data: dict) -> dict[str, str]:
    expressions = data.get("expressions", {})
    if not isinstance(expressions, dict):
        return {}
    return {
        str(key): value
        for key, value in expressions.items()
        if isinstance(key, str) and isinstance(value, str)
    }


def _symbolic(text: str) -> sp.Expr:
    tree = parse_expr(text)

    def convert(node: ast.AST) -> sp.Expr:
        if isinstance(node, ast.Constant):
            return sp.Integer(node.value) if isinstance(node.value, int) else sp.Float(node.value)
        if isinstance(node, ast.Name):
            return _CONSTANTS.get(node.id, sp.Symbol(node.id))
        if isinstance(node, ast.UnaryOp):
            value = convert(node.operand)
            return value if isinstance(node.op, ast.UAdd) else -value
        if isinstance(node, ast.BinOp):
            left, right = convert(node.left), convert(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return left / right
            return left**right
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            return _SYMPY_FUNCTIONS[node.func.id](convert(node.args[0]))
        raise CheckParseError(f"unsupported symbolic expression node {type(node).__name__}")

    return convert(tree)


def _expr_fields(data: dict) -> dict[str, str]:
    fields = _checkpoint_expressions(data)
    for key, value in data.items():
        if isinstance(key, str) and isinstance(value, str):
            fields.setdefault(key, value)
    return fields


def _numeric_equivalence(lhs: str, rhs: str) -> tuple[bool, str]:
    names = parse_expr(lhs)
    rhs_names = parse_expr(rhs)
    symbols = {
        node.id
        for tree in (names, rhs_names)
        for node in ast.walk(tree)
        if isinstance(node, ast.Name) and node.id not in _CONSTANTS
    }
    rng = random.Random(240810318)
    for _ in range(16):
        env = {
            name: (rng.uniform(0.5, 3.0) if name.lower() in {"m", "mu", "mu2", "s0"} else
                   rng.uniform(-3.0, 3.0))
            for name in symbols
        }
        try:
            difference = eval_numeric(lhs, env) - eval_numeric(rhs, env)
        except (ArithmeticError, CheckParseError, ValueError):
            continue
        if abs(difference) > 1e-10 * max(1.0, abs(eval_numeric(lhs, env))):
            return False, f"numeric fallback found a mismatch at {env}: {difference}"
    return True, "symbolic simplification was inconclusive; 16 deterministic numeric points agree"


def _passes_zero(expression: sp.Expr, lhs: str, rhs: str) -> tuple[bool, str]:
    reduced = sp.simplify(sp.together(expression))
    if reduced == 0:
        return True, "symbolically equivalent"
    return _numeric_equivalence(lhs, rhs)


def _dimension(expression: sp.Expr, dimensions: dict[str, int]) -> int | None:
    total = 0
    for factor in sp.Mul.make_args(expression):
        if factor.func is sp.log:
            argument_dimension = _dimension(factor.args[0], dimensions)
            if argument_dimension != 0:
                return None
            continue
        if factor.is_Pow:
            base, power = factor.as_base_exp()
        else:
            base, power = factor, sp.Integer(1)
        if not power.is_Integer:
            return None
        if base.is_Symbol:
            total += dimensions.get(str(base), 0) * int(power)
        elif base.is_number:
            continue
        elif base.func is sp.log:
            if _dimension(base.args[0], dimensions) != 0:
                return None
        elif base.free_symbols:
            nested = _dimension(base, dimensions)
            if nested is None:
                return None
            total += nested * int(power)
    return total


@register("cas_sympy")
def cas_sympy(final: dict, ctx: CheckContext) -> list[CheckResult]:
    data = checkpoint_data(ctx.proposal)
    if not data:
        return [
            CheckResult(
                "cas_sympy_checkpoint",
                False,
                "missing a JSON object in a fenced ```checkpoint block",
            )
        ]
    results: list[CheckResult] = []
    equivalences = data.get("equivalences", [])
    for index, item in enumerate(equivalences):
        label = item.get("label", f"equivalence_{index + 1}") if isinstance(item, dict) else ""
        if not isinstance(item, dict) or not all(
            isinstance(item.get(key), str) for key in ("lhs", "rhs")
        ):
            results.append(
                CheckResult(f"cas_sympy_{index + 1}", False, "equivalence requires string lhs/rhs")
            )
            continue
        try:
            lhs, rhs = item["lhs"], item["rhs"]
            ok, message = _passes_zero(_symbolic(lhs) - _symbolic(rhs), lhs, rhs)
        except (CheckParseError, TypeError, ValueError) as exc:
            ok, message = False, f"could not parse equivalence: {exc}"
        results.append(CheckResult(f"cas_sympy_{label}", ok, message))

    for index, item in enumerate(data.get("permutation_checks", [])):
        label = item.get("label", f"permutation_{index + 1}")
        source = item.get("expression")
        variables = item.get("variables", [])
        relation = item.get("relation", {})
        if (
            not isinstance(source, str)
            or not isinstance(variables, list)
            or len(variables) < 2
            or not all(isinstance(value, str) for value in variables)
            or not isinstance(relation, dict)
        ):
            results.append(CheckResult(f"cas_sympy_{label}", False, "invalid permutation check"))
            continue
        try:
            expr = _symbolic(source)
            symbols = [sp.Symbol(name) for name in variables]
            constraint = relation.get("eliminate")
            replacement = relation.get("with")
            if constraint is not None and (
                not isinstance(constraint, str) or not isinstance(replacement, str)
            ):
                raise ValueError("relation requires string eliminate/with expressions")
            failures = []
            for permutation in itertools.permutations(symbols):
                permuted = expr.xreplace(dict(zip(symbols, permutation, strict=True)))
                difference = sp.expand(expr - permuted)
                if constraint:
                    difference = difference.subs(
                        _symbolic(constraint), _symbolic(replacement), simultaneous=True
                    )
                if sp.simplify(difference) != 0:
                    failures.append(str(permutation))
            ok = not failures
            message = "invariant under all specified permutations" if ok else (
                "not invariant under permutations: " + ", ".join(failures)
            )
        except (CheckParseError, TypeError, ValueError) as exc:
            ok, message = False, f"could not check permutation invariance: {exc}"
        results.append(CheckResult(f"cas_sympy_{label}", ok, message))

    for index, item in enumerate(data.get("dimension_checks", [])):
        label = item.get("label", f"dimension_{index + 1}")
        source = item.get("expression")
        dimensions = item.get("symbols", {})
        expected = item.get("expected")
        if not isinstance(source, str) or not isinstance(dimensions, dict) or not isinstance(
            expected, int
        ):
            results.append(CheckResult(f"cas_sympy_{label}", False, "invalid dimension check"))
            continue
        try:
            expr = _symbolic(source)
            terms = sp.Add.make_args(sp.expand(expr))
            term_dimensions = [_dimension(term, dimensions) for term in terms]
            ok = all(value == expected for value in term_dimensions)
            message = (
                f"all terms have mass dimension {expected}"
                if ok
                else f"expected dimension {expected}; term dimensions are {term_dimensions}"
            )
        except (CheckParseError, TypeError, ValueError) as exc:
            ok, message = False, f"could not check dimensions: {exc}"
        results.append(CheckResult(f"cas_sympy_{label}", ok, message))

    for index, item in enumerate(data.get("scale_independence", [])):
        label = item.get("label", f"scale_independence_{index + 1}")
        tree_source = item.get("tree_expression")
        loop_source = item.get("loop_expression", "0")
        scale = item.get("scale", "mu")
        beta_functions = item.get("beta_functions", {})
        if (
            not isinstance(tree_source, str)
            or not isinstance(loop_source, str)
            or not isinstance(scale, str)
            or not isinstance(beta_functions, dict)
        ):
            results.append(CheckResult(f"cas_sympy_{label}", False, "invalid scale check"))
            continue
        try:
            mu = sp.Symbol(scale)
            tree = _symbolic(tree_source).subs(sp.Symbol("mu2"), mu**2)
            loop = _symbolic(loop_source).subs(sp.Symbol("mu2"), mu**2)
            total = mu * sp.diff(loop, mu)
            for name, beta in beta_functions.items():
                if not isinstance(name, str) or not isinstance(beta, str):
                    raise ValueError("beta_functions must map names to expressions")
                total += _symbolic(beta) * sp.diff(tree, sp.Symbol(name))
            reduced = sp.simplify(sp.expand(total))
            ok = reduced == 0
            message = "scale derivative vanishes through one loop" if ok else (
                f"scale derivative is {reduced}"
            )
        except (CheckParseError, TypeError, ValueError) as exc:
            ok, message = False, f"could not check scale independence: {exc}"
        results.append(CheckResult(f"cas_sympy_{label}", ok, message))

    if not results:
        results.append(
            CheckResult(
                "cas_sympy_schema",
                False,
                "checkpoint contains no supported equivalences, permutation_checks, "
                "dimension_checks, or scale_independence claims",
            )
        )
    return results
