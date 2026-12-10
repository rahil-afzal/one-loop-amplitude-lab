"""Tiny safe arithmetic evaluator (ast allowlist, stdlib only; never uses eval)."""

from __future__ import annotations

import ast
import cmath
import inspect
import operator
from collections.abc import Callable, Mapping

from ...integrals.masters import LaurentSeries

try:
    import mpmath as mp
except ImportError:  # pragma: no cover - used only in minimal installations
    mp = None

_BIN = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_CONSTS = {
    "pi": cmath.pi,
    "I": 1j,
    "gamma_E": 0.5772156649015329,
    "zeta2": cmath.pi**2 / 6,
}


def _li2_series(z: complex) -> complex:
    if z == 1:
        return cmath.pi**2 / 6
    if z == -1:
        return -(cmath.pi**2) / 12
    if abs(z) > 1:
        log_minus = cmath.log(complex(-z.real, -1e-300) if z.imag == 0 else -z)
        return -_li2_series(1 / z) - cmath.pi**2 / 6 - 0.5 * log_minus**2
    total = 0j
    power = complex(z)
    for n in range(1, 100000):
        term = power / (n * n)
        total += term
        if abs(term) < 1e-16 * max(1.0, abs(total)):
            return total
        power *= z
    raise ArithmeticError("Li2 series did not converge")


def _li2(z: complex) -> complex:
    if mp is None:
        return _li2_series(z)
    argument = mp.mpc(z.real, 1e-40) if z.imag == 0 and z.real > 1 else z
    return complex(mp.polylog(2, argument))


_FUNCS: dict[str, tuple[Callable, int]] = {
    "log": (cmath.log, 1),
    "sqrt": (cmath.sqrt, 1),
    "exp": (cmath.exp, 1),
    "Li2": (_li2, 1),
}


class CheckParseError(ValueError):
    """The expression is outside the allowed arithmetic grammar."""


def _callables(extra_funcs: Mapping | None) -> dict[str, tuple[Callable, tuple[int, ...]]]:
    funcs = {name: (function, (arity,)) for name, (function, arity) in _FUNCS.items()}
    for name, value in (extra_funcs or {}).items():
        if not name.isidentifier() or name.startswith("_"):
            raise CheckParseError(f"invalid function name {name!r}")
        if isinstance(value, tuple) and len(value) == 2:
            func, arity = value
            arities = (arity,) if isinstance(arity, int) else tuple(arity)
        else:
            func = value
            try:
                signature = inspect.signature(func)
            except (TypeError, ValueError):
                raise CheckParseError(f"function {name!r} must declare a fixed arity") from None
            positional = [
                parameter
                for parameter in signature.parameters.values()
                if parameter.kind
                in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]
            if any(
                parameter.kind == inspect.Parameter.VAR_POSITIONAL
                for parameter in signature.parameters.values()
            ):
                raise CheckParseError(f"function {name!r} must have a fixed arity")
            arities = (len(positional),)
        if (
            not callable(func)
            or not arities
            or not all(isinstance(arity, int) and arity >= 0 for arity in arities)
        ):
            raise CheckParseError(f"invalid callable or arity for function {name!r}")
        funcs[name] = (func, tuple(arities))
    return funcs


def parse_expr(text: str, extra_funcs: Mapping | None = None) -> ast.AST:
    try:
        tree = ast.parse((text or "").strip(), mode="eval")
    except SyntaxError as exc:
        raise CheckParseError(f"syntax error: {exc.msg}") from None
    _validate(tree.body, _callables(extra_funcs))
    return tree.body


def _validate(node: ast.AST, funcs: Mapping[str, tuple[Callable, tuple[int, ...]]]) -> None:
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
        _validate(node.left, funcs)
        _validate(node.right, funcs)
    elif isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        _validate(node.operand, funcs)
    elif isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        if isinstance(node.value, bool):
            raise CheckParseError("boolean constants are not allowed")
    elif isinstance(node, ast.Name):
        pass
    elif (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in funcs
        and len(node.args) in funcs[node.func.id][1]
        and not node.keywords
    ):
        for arg in node.args:
            _validate(arg, funcs)
    else:
        raise CheckParseError(f"disallowed syntax: {type(node).__name__}")


def free_names(text: str, extra_funcs: Mapping | None = None) -> set[str]:
    funcs = _callables(extra_funcs)
    names = {
        n.id
        for n in ast.walk(parse_expr(text, extra_funcs))
        if isinstance(n, ast.Name) and n.id not in funcs
    }
    return names - set(_CONSTS)


def eval_expr(text: str, env: dict, funcs: Mapping | None = None) -> complex | LaurentSeries:
    available = _callables(funcs)
    node = parse_expr(text, funcs)

    def go(n):
        if isinstance(n, ast.BinOp):
            return _BIN[type(n.op)](go(n.left), go(n.right))
        if isinstance(n, ast.UnaryOp):
            return _UNARY[type(n.op)](go(n.operand))
        if isinstance(n, ast.Constant):
            return n.value
        if isinstance(n, ast.Name):
            if n.id in env:
                return env[n.id]
            if n.id in _CONSTS:
                return _CONSTS[n.id]
            raise CheckParseError(f"unknown name {n.id!r}")
        function = available[n.func.id][0]
        return function(*(go(arg) for arg in n.args))

    try:
        value = go(node)
        return value if isinstance(value, LaurentSeries) else complex(value)
    except ZeroDivisionError:
        raise CheckParseError("division by zero") from None
    except OverflowError:
        raise CheckParseError("overflow") from None


def eval_numeric(
    text: str,
    env: dict,
    funcs: Mapping | None = None,
    component: str = "finite",
) -> complex:
    """Evaluate an expression and select a coefficient if it remains Laurent-valued."""
    env = dict(env)
    env.setdefault("eps", LaurentSeries(order1=1))
    value = eval_expr(text, env, funcs)
    if not isinstance(value, LaurentSeries):
        return complex(value)
    components = {
        "pole2": value.pole2,
        "pole1": value.pole1,
        "finite": value.finite,
        "order1": value.order1,
    }
    if component not in components:
        raise ValueError(f"unknown Laurent component {component!r}")
    return complex(components[component])
