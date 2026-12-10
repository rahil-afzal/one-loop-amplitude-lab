"""Oracle-free numerical checks for one-loop expressions in FINAL_EXPR and ledgers."""

from __future__ import annotations

import math
import random
import re
from collections.abc import Callable
from functools import lru_cache

from ...integrals.masters import LaurentSeries, master_function_map
from .base import CheckResult, register
from .numeric_eval import CheckParseError, eval_numeric, free_names

_SEED = 419_027
_FINAL_BLOCK = re.compile(r"```final\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_FINAL_LINE = re.compile(r"(?m)^\s*([A-Za-z]\w*)\s*=\s*(.+?)\s*$")
_POLE_PAIR = re.compile(r"^(.+)_bare_pole1$")
_ENV_KEYS = ("e", "g", "c4", "q2", "s", "t", "u", "m2", "M2", "m", "M", "mu2", "xi")
_CONSTANTS = {"pi", "I", "gamma_E", "zeta2"}


def _expressions(final: dict, ctx) -> dict[str, str]:
    expressions = {}
    ledger = ctx.ledger
    for entry in getattr(ledger, "entries", ()):
        expressions[entry.key] = entry.rhs
    if isinstance(ledger, dict):
        expressions.update(ledger)
    expressions.update(final)
    for block in _FINAL_BLOCK.findall(ctx.proposal or ""):
        for key, rhs in _FINAL_LINE.findall(block):
            expressions[key] = rhs.strip()
    return expressions


def _rng() -> random.Random:
    return random.Random(_SEED)


def _env(index: int, *, complex_kinematics: bool = False) -> dict[str, complex]:
    rng = _rng()
    for _ in range(index + 1):
        values = {
            "e": rng.uniform(0.45, 1.4),
            "g": rng.uniform(0.45, 1.4),
            "c4": rng.uniform(0.3, 0.9),
            "lambda": rng.uniform(0.3, 0.9),
            "m2": rng.uniform(0.2, 1.5),
            "M2": rng.uniform(0.3, 1.8),
            "m": rng.uniform(0.45, 1.2),
            "M": rng.uniform(0.5, 1.3),
            "mu2": rng.uniform(0.7, 3.0),
            "xi": rng.uniform(0.4, 4.0),
            "q2": rng.uniform(0.4, 8.0),
            "s": rng.uniform(1.0, 9.0),
            "t": rng.uniform(-5.0, -0.3),
            "u": rng.uniform(-4.0, 0.4),
        }
    if complex_kinematics:
        values["s"] = complex(values["s"], 0.17 + index * 0.03)
        values["t"] = complex(values["t"], -0.11 - index * 0.02)
        values["u"] = complex(values["u"], 0.07 + index * 0.01)
        values["q2"] = values["s"]
    return values


def _value(expression: str, env: dict, funcs: dict[str, Callable] | None = None) -> complex:
    evaluation_env = dict(env)
    evaluation_env.setdefault("eps", LaurentSeries(order1=1))
    mu2 = complex(evaluation_env.get("mu2", 1.0)).real
    available = master_function_map(mu2)
    if funcs:
        available.update(funcs)
    try:
        return eval_numeric(expression, evaluation_env, available, component="finite")
    except (NotImplementedError, ValueError, ArithmeticError, OverflowError) as exc:
        raise CheckParseError(
            f"master/numeric evaluation failed: {type(exc).__name__}: {exc}"
        ) from None


def _free_names(expression: str, env: dict | None = None) -> set[str]:
    mu2 = complex((env or {}).get("mu2", 1.0)).real
    return free_names(expression, master_function_map(mu2))


def _result(
    name: str, passed: bool, message: str, quantity: str = "", *, status: str = ""
) -> CheckResult:
    return CheckResult(name, passed, message, quantity, status=status)


def _eval_error(name: str, exc: Exception, quantity: str = "") -> CheckResult:
    return _result(name, False, f"evaluation failed: {type(exc).__name__}: {exc}", quantity)


def _renormalized(expressions: dict[str, str]) -> dict[str, str]:
    selected = {
        key: expr
        for key, expr in expressions.items()
        if (
            "_ren_" in key
            or key.endswith("_fin")
            or key in ("Pi_massless", "Pi_imag", "A_loop", "M1", "M_loop")
        )
        and "_bare_" not in key
        and "_ct_" not in key
        and not key.endswith("_pole1")
        and not key.endswith("_pole2")
    }
    return selected


def one_loop_uv_cancel(final: dict, ctx) -> list[CheckResult]:
    expressions = _expressions(final, ctx)
    pairs = []
    for key, bare in expressions.items():
        match = _POLE_PAIR.match(key)
        if match and f"{match.group(1)}_ct_pole1" in expressions:
            pairs.append((match.group(1), bare, expressions[f"{match.group(1)}_ct_pole1"]))
    if not pairs:
        return [
            _result("one_loop_uv_cancel", False, "no matching *_bare_pole1 / *_ct_pole1 pair found")
        ]
    worst = (0.0, "")
    try:
        for index in range(4):
            env = _env(index)
            for quantity, bare, counterterm in pairs:
                total = _value(bare, env) + _value(counterterm, env)
                relative = abs(total) / max(
                    1.0, abs(_value(bare, env)), abs(_value(counterterm, env))
                )
                if relative > worst[0]:
                    worst = relative, quantity
    except CheckParseError as exc:
        return [_eval_error("one_loop_uv_cancel", exc)]
    return [
        _result(
            "one_loop_uv_cancel",
            worst[0] < 1e-9,
            "UV pole pairs cancel across four kinematic points "
            f"(worst relative residual {worst[0]:.3e})"
            if worst[0] < 1e-9
            else f"UV pole pair {worst[1]} leaves relative residual {worst[0]:.3e}",
            worst[1],
        )
    ]


def one_loop_ward(final: dict, ctx) -> list[CheckResult]:
    expressions = _expressions(final, ctx)
    expr = expressions.get("WARD_EXPR")
    if expr is None:
        return [
            _result("one_loop_ward", False, "missing contracted FINAL_EXPR: WARD_EXPR", "WARD_EXPR")
        ]
    if expr.strip() in ("0", "+0", "-0", "0.0"):
        return [
            _result(
                "one_loop_ward",
                False,
                "WARD_EXPR must contain the contracted expression, not a hardcoded zero",
                "WARD_EXPR",
            )
        ]
    try:
        values = []
        for index in range(4):
            env = _env(index)
            env["q2"] = complex(4 * env["m2"].real * (1.2 + 0.1 * index), 0.0)
            values.append(_value(expr, env))
    except CheckParseError as exc:
        return [_eval_error("one_loop_ward", exc, "WARD_EXPR")]
    maximum = max(abs(value) for value in values)
    return [
        _result(
            "one_loop_ward",
            maximum < 1e-8,
            "contracted Ward expression vanishes at four on-shell points "
            f"(max |WARD_EXPR|={maximum:.3e})"
            if maximum < 1e-8
            else f"contracted Ward expression is nonzero (max |WARD_EXPR|={maximum:.3e})",
            "WARD_EXPR",
        )
    ]


def one_loop_xi_independence(final: dict, ctx) -> list[CheckResult]:
    expressions = _renormalized(_expressions(final, ctx))
    worst, quantity = 0.0, ""
    try:
        xi_expressions = {
            key: value for key, value in expressions.items() if "xi" in _free_names(value)
        }
        if not xi_expressions:
            if "xi" not in set(getattr(ctx.profile, "allowed_symbols", ())):
                return [
                    _result(
                        "one_loop_xi_independence",
                        False,
                        "xi-independence is not applicable because xi is absent from "
                        "both the profile and outputs",
                        status="skipped",
                    )
                ]
            return [
                _result(
                    "one_loop_xi_independence",
                    True,
                    "renormalized outputs do not depend on xi",
                )
            ]
        for index in range(3):
            env = _env(index)
            for key, expr in xi_expressions.items():
                env1, env2 = dict(env, xi=1.0), dict(env, xi=3.7)
                a, b = _value(expr, env1), _value(expr, env2)
                residual = abs(a - b) / max(1.0, abs(a), abs(b))
                if residual > worst:
                    worst, quantity = residual, key
    except CheckParseError as exc:
        return [_eval_error("one_loop_xi_independence", exc)]
    return [
        _result(
            "one_loop_xi_independence",
            worst < 1e-8,
            "renormalized outputs are xi-independent at three points"
            if worst < 1e-8
            else f"{quantity} varies with xi (relative change {worst:.3e})",
            quantity,
        )
    ]


def _mass_scaled(env: dict, lam: float) -> dict:
    scaled = dict(env)
    for key in ("q2", "s", "t", "u", "mu2", "m2", "M2"):
        if key in scaled:
            scaled[key] *= lam**2
    for key in ("m", "M"):
        if key in scaled:
            scaled[key] *= lam
    return scaled


def one_loop_mass_dimension(final: dict, ctx) -> list[CheckResult]:
    expressions = _renormalized(_expressions(final, ctx))
    if not expressions:
        return [
            _result(
                "one_loop_mass_dimension", False, "no renormalized final expression is available"
            )
        ]
    dimension = int(getattr(ctx.profile, "mass_dimension", 0))
    worst, quantity = 0.0, ""
    try:
        for index in range(3):
            env = _env(index)
            for key, expr in expressions.items():
                base = _value(expr, env)
                for lam in (2.0, 3.0):
                    got = _value(expr, _mass_scaled(env, lam))
                    expected = lam**dimension * base
                    residual = abs(got - expected) / max(1.0, abs(got), abs(expected))
                    if residual > worst:
                        worst, quantity = residual, key
    except (CheckParseError, ValueError, OverflowError) as exc:
        return [_eval_error("one_loop_mass_dimension", exc)]
    return [
        _result(
            "one_loop_mass_dimension",
            worst < 1e-7,
            f"renormalized outputs scale with mass dimension {dimension}"
            if worst < 1e-7
            else f"{quantity} violates mass dimension {dimension} (relative residual {worst:.3e})",
            quantity,
        )
    ]


def _sum_value(profile, env: dict) -> complex:
    expression = str(getattr(profile, "mandelstam_sum", "0"))
    return _value(expression, env)


def _crossings(spec: str) -> list[tuple[str, str]]:
    aliases = {"s<->t": [("s", "t")], "s<->u": [("s", "u")], "t<->u": [("t", "u")]}
    if spec == "all_stu":
        return [("s", "t"), ("s", "u"), ("t", "u")]
    if spec in aliases:
        return aliases[spec]
    return []


def one_loop_crossing(final: dict, ctx) -> list[CheckResult]:
    return _one_loop_crossing(final, ctx, composite=False)


def _one_loop_crossing(final: dict, ctx, *, composite: bool) -> list[CheckResult]:
    profile = ctx.profile
    expressions = _renormalized(_expressions(final, ctx))
    spec = str(getattr(profile, "crossing", "none"))
    swaps = _crossings(spec)
    if spec in ("", "none"):
        if composite:
            return [
                _result(
                    "one_loop_crossing",
                    False,
                    "crossing is not configured for this profile",
                    status="skipped",
                )
            ]
        return [
            _result(
                "one_loop_crossing",
                False,
                f"crossing rule {spec!r} is not configured for a direct check",
            )
        ]
    if not swaps:
        return [
            _result(
                "one_loop_crossing",
                False,
                f"unsupported crossing rule {spec!r}; supported rules are "
                "s<->t, s<->u, t<->u, and all_stu",
            )
        ]
    if not expressions:
        return [
            _result("one_loop_crossing", False, "no renormalized expression available for crossing")
        ]
    worst, quantity = 0.0, ""
    try:
        for index in range(4):
            env = _env(index, complex_kinematics=True)
            env["u"] = _sum_value(profile, env) - env["s"] - env["t"]
            original_sum = _sum_value(profile, env)
            for key, expr in expressions.items():
                base = _value(expr, env)
                for left, right in swaps:
                    transformed = dict(env)
                    transformed[left], transformed[right] = env[right], env[left]
                    remaining = ({"s", "t", "u"} - {left, right}).pop()
                    transformed[remaining] = original_sum - transformed[left] - transformed[right]
                    got = _value(expr, transformed)
                    residual = abs(got - base) / max(1.0, abs(got), abs(base))
                    if residual > worst:
                        worst, quantity = residual, key
    except CheckParseError as exc:
        return [_eval_error("one_loop_crossing", exc)]
    return [
        _result(
            "one_loop_crossing",
            worst < 1e-8,
            f"renormalized outputs satisfy {spec} crossing on off-axis points"
            if worst < 1e-8
            else f"{quantity} violates {spec} crossing (relative residual {worst:.3e})",
            quantity,
        )
    ]


def one_loop_rg(final: dict, ctx) -> list[CheckResult]:
    profile = ctx.profile
    expressions = _expressions(final, ctx)
    if profile.renormalization_scheme == "on_shell":
        physical = _renormalized(expressions)
        if not physical:
            return [_result("one_loop_rg", False, "missing on-shell renormalized output key(s)")]
        try:
            worst = 0.0
            for expr in physical.values():
                env = _env(0)
                a = _value(expr, dict(env, mu2=0.8))
                b = _value(expr, dict(env, mu2=2.4))
                worst = max(worst, abs(a - b) / max(1.0, abs(a), abs(b)))
        except CheckParseError as exc:
            return [_eval_error("one_loop_rg", exc)]
        return [
            _result(
                "one_loop_rg",
                worst < 1e-8,
                f"on-shell mu2-independence residual {worst:.3e}",
            )
        ]
    renormalized = {
        key: value
        for key, value in _renormalized(expressions).items()
        if "_ren_" in key or key.endswith("_ren_fin") or key in ("A_loop", "M_loop", "Pi_massless")
    }
    if not renormalized:
        return [
            _result(
                "one_loop_rg",
                False,
                "missing renormalized output key ending in *_ren_* or *_fin",
            )
        ]
    beta_key = next((key for key in expressions if key.startswith("beta_")), None)
    tree_key = next(
        (
            key
            for key in expressions
            if key in ("A_tree", "M_tree", "M0") or key.endswith("_tree") or key.endswith("_bare")
        ),
        None,
    )
    missing = []
    if profile.renormalization_scheme != "MSbar":
        missing.append("MSbar scheme")
    if beta_key is None:
        missing.append("beta_*")
    if tree_key is None:
        missing.append("tree-amplitude key")
    if missing:
        return [_result("one_loop_rg", False, f"missing RG prerequisite(s): {', '.join(missing)}")]
    worst, quantity = 0.0, ""
    try:
        for key, expr in renormalized.items():
            total_expr = f"({expressions[tree_key]}) + ({expr})"
            names = _free_names(total_expr)
            if "mu2" not in names and "mu2" not in expressions:
                raise CheckParseError(
                    f"RG expression {tree_key}+{key} is missing the renormalization scale mu2"
                )
            couplings = sorted(
                name
                for name in names
                if name in ("e", "g", "c4", "lambda") and f"beta_{name}" in expressions
            )
            if not couplings:
                raise CheckParseError(
                    f"RG expression {tree_key}+{key} is missing a matching beta_* "
                    "for its running coupling(s)"
                )
            step = 1e-5
            for index in range(3):
                env = _env(index)
                plus = dict(env, mu2=env["mu2"] * math.exp(step))
                minus = dict(env, mu2=env["mu2"] * math.exp(-step))
                for coupling in couplings:
                    beta = _value(expressions[f"beta_{coupling}"], env).real
                    plus[coupling] = env[coupling] + beta * step / 2
                    minus[coupling] = env[coupling] - beta * step / 2
                derivative = (_value(total_expr, plus) - _value(total_expr, minus)) / (2 * step)
                residual = abs(derivative) / max(1.0, abs(_value(total_expr, env)))
                if residual > worst:
                    worst, quantity = residual, key
    except CheckParseError as exc:
        return [_eval_error("one_loop_rg", exc)]
    return [
        _result(
            "one_loop_rg",
            worst < 2e-4,
            f"MSbar RG derivative cancels at three points (worst scaled residual {worst:.3e})"
            if worst < 2e-4
            else f"{quantity} has nonzero RG derivative (scaled residual {worst:.3e})",
            quantity,
        )
    ]


def _external_mass_squares(profile, env: dict) -> tuple[float, float, float, float] | None:
    masses = getattr(profile, "masses", {}) or {}
    configured = masses.get("external_mass_squared")
    if configured is not None:
        if not isinstance(configured, (list, tuple)) or len(configured) != 4:
            raise CheckParseError("masses.external_mass_squared must contain four entries")
        values = tuple(
            float(_value(str(value), env).real) if isinstance(value, str) else float(value)
            for value in configured
        )
        if any(value < 0 or not math.isfinite(value) for value in values):
            raise CheckParseError("external mass-squared values must be finite and nonnegative")
        return values

    def species(particle: str) -> str:
        name = particle.lower().replace("+", "").replace("-", "")
        if name in ("photon", "gamma", "gluon", "gaugeboson"):
            return name
        return name

    particles = tuple(getattr(profile, "particles", ()))
    if len(particles) != 4:
        return None
    result = []
    for particle in particles:
        name = species(particle)
        symbol = next(
            (key for key in masses if key.lower() == name or name.startswith(key.lower())),
            None,
        )
        if symbol is None:
            result.append(0.0 if name in ("photon", "gamma", "gluon") else None)
            continue
        expression = str(masses[symbol])
        value = _value(expression, env)
        is_squared = expression.strip().endswith("2") or "**2" in expression
        mass_squared = value.real if is_squared else abs(value) ** 2
        result.append(float(mass_squared))
    if any(value is None or value < 0 or not math.isfinite(value) for value in result):
        return None
    return tuple(result)


def _bind_profile_masses(profile, env: dict) -> dict:
    bound = dict(env)
    masses = getattr(profile, "masses", {}) or {}
    for symbol in ("m", "M", "m2", "M2"):
        if symbol in masses and isinstance(masses[symbol], (int, float, str)):
            value = _value(str(masses[symbol]), bound)
            if abs(value.imag) < 1e-10:
                bound[symbol] = value.real
    external = masses.get("external_mass_squared")
    if isinstance(external, (list, tuple)) and len(external) == 4:
        values = [float(value) for value in external]
        if len(set(values)) == 1:
            mass = math.sqrt(values[0])
            bound.setdefault("m", mass)
            bound.setdefault("M", mass)
            bound.setdefault("m2", values[0])
            bound.setdefault("M2", values[0])
    return bound


def _threshold_squared(profile, env: dict, external: tuple | None) -> float:
    configured = str(getattr(profile, "cut_threshold", "") or "").strip()
    if configured:
        threshold_mass = _value(configured, env)
        if abs(threshold_mass.imag) > 1e-10 or threshold_mass.real < 0:
            raise CheckParseError("profile.cut_threshold must evaluate to a nonnegative real mass")
        return threshold_mass.real**2
    if external is not None:
        return (math.sqrt(external[0]) + math.sqrt(external[1])) ** 2
    if getattr(profile, "output_target", "") == "vacuum_polarization":
        internal_masses = []
        for key, raw_value in (getattr(profile, "masses", {}) or {}).items():
            if key == "external_mass_squared":
                continue
            values = raw_value if isinstance(raw_value, (list, tuple)) else (raw_value,)
            for raw in values:
                expression = str(raw)
                value = _value(expression, env)
                if abs(value.imag) > 1e-10 or value.real < 0:
                    raise CheckParseError(
                        f"profile mass {key!r} must evaluate to a nonnegative real"
                    )
                squared = expression.endswith("2") or "**2" in expression
                internal_masses.append(math.sqrt(value.real) if squared else value.real)
        if internal_masses:
            threshold_mass = (
                2 * internal_masses[0] if len(internal_masses) == 1 else sum(internal_masses[:2])
            )
            return threshold_mass**2
    raise CheckParseError(
        "missing profile.cut_threshold and no external-mass threshold can be inferred"
    )


def _loop_expression(expressions: dict[str, str], output_target: str) -> tuple[str | None, str]:
    if output_target == "vacuum_polarization":
        keys = ("Pi_ren_fin", "Pi_fin")
    else:
        keys = ("A_loop", "M1_ren_fin", "M1_fin", "M_loop", "F1_ren_fin", "F2_ren_fin")
    key = next((name for name in keys if name in expressions), None)
    return (key, expressions[key]) if key else (None, "")


@lru_cache(maxsize=1)
def _angular_gauss_legendre() -> tuple[tuple[float, float], ...]:
    order = 20
    rows = []
    for index in range(1, order + 1):
        root = math.cos(math.pi * (index - 0.25) / (order + 0.5))
        for _ in range(32):
            p0, p1 = 1.0, root
            for degree in range(2, order + 1):
                p0, p1 = p1, ((2 * degree - 1) * root * p1 - (degree - 1) * p0) / degree
            derivative = order * (root * p1 - p0) / (root * root - 1)
            delta = p1 / derivative
            root -= delta
            if abs(delta) < 1e-15:
                break
        weight = 2 / ((1 - root * root) * derivative * derivative)
        rows.append((root, weight))
    return tuple(sorted(rows))


def _two_body_optical_value(
    profile, expressions: dict[str, str], loop_key: str, env: dict
) -> CheckResult:
    env = _bind_profile_masses(profile, env)
    tree_key = next(
        (key for key in ("M_tree", "A_tree", "M0") if key in expressions),
        None,
    )
    if tree_key is None:
        return _result(
            "one_loop_optical",
            False,
            "missing tree amplitude key (expected M_tree, A_tree, or M0) for the 2-body cut",
            loop_key,
        )
    external = _external_mass_squares(profile, env)
    if external is None:
        return _result(
            "one_loop_optical",
            False,
            "missing inferable external masses; configure masses.external_mass_squared",
            loop_key,
        )
    try:
        threshold = _threshold_squared(profile, env, external)
        s = max(threshold + max(1.0, threshold * 0.5), 1.0)
        root_s = math.sqrt(s)
        ma2, mb2, mc2, md2 = external
        lambda_in = (s - ma2 - mb2) ** 2 - 4 * ma2 * mb2
        lambda_out = (s - mc2 - md2) ** 2 - 4 * mc2 * md2
        if lambda_in <= 0 or lambda_out <= 0:
            return _result(
                "one_loop_optical",
                False,
                "selected s is not above both initial- and final-state thresholds",
                loop_key,
            )
        identical = int(getattr(profile, "identical_final_factor", 1))
        if identical < 1:
            return _result(
                "one_loop_optical",
                False,
                "profile.identical_final_factor must be a positive integer",
                loop_key,
            )
        momentum = math.sqrt(lambda_out) / (2 * root_s)
        angular_factor = math.sqrt(lambda_in * lambda_out)
        kinematic_sum = sum(external)
        tree_integral = 0.0
        for cosine, weight in _angular_gauss_legendre():
            t = ma2 + mc2 - ((s + ma2 - mb2) * (s + mc2 - md2) - angular_factor * cosine) / (2 * s)
            u = ma2 + md2 - ((s + ma2 - mb2) * (s + md2 - mc2) + angular_factor * cosine) / (2 * s)
            point = dict(env, s=complex(s), t=complex(t), u=complex(u))
            tree = _value(expressions[tree_key], point)
            tree_integral += weight * abs(tree) ** 2
        expected = momentum / (16 * math.pi * root_s * identical) * tree_integral

        # A small spacelike transfer approximates the forward limit while avoiding
        # singular massless t-channel logarithms at exactly t=0.
        t_forward = -max(1e-10, s * 1e-10)
        loop_point = dict(
            env,
            s=complex(s, 1e-12 * max(1.0, s)),
            t=complex(t_forward),
            u=complex(kinematic_sum - s - t_forward, -1e-12 * max(1.0, s)),
        )
        got = _value(expressions[loop_key], loop_point).imag
    except (CheckParseError, ValueError, OverflowError) as exc:
        return _eval_error("one_loop_optical", exc, loop_key)
    relative = abs(got - expected) / max(abs(expected), 1e-12)
    return _result(
        "one_loop_optical",
        expected > 0 and relative < 1e-5,
        f"forward 2-body optical theorem relative residual {relative:.3e}"
        if expected > 0 and relative < 1e-5
        else f"Im(loop)={got:.8g}, phase-space prediction={expected:.8g} "
        f"(relative residual {relative:.3e})",
        loop_key,
    )


def one_loop_optical(final: dict, ctx, *, _composite: bool = False) -> list[CheckResult]:
    profile = ctx.profile
    expressions = _expressions(final, ctx)
    key, expr = _loop_expression(expressions, profile.output_target)
    if key is None:
        if (
            _composite
            and profile.output_target == "vacuum_polarization"
            and "Pi_imag" in expressions
        ):
            return [
                _result(
                    "one_loop_optical",
                    False,
                    "generic dispersion check skipped: only benchmark discontinuity "
                    "data is available",
                    "Pi_imag",
                    status="skipped",
                )
            ]
        return [
            _result(
                "one_loop_optical",
                False,
                "missing full one-loop amplitude/self-energy expression "
                "(expected A_loop, M1_ren_fin, Pi_ren_fin, or Pi_fin)",
            )
        ]
    try:
        results = []
        for index in range(3):
            env = _bind_profile_masses(profile, _env(index))
            external = _external_mass_squares(profile, env)
            threshold2 = _threshold_squared(profile, env, external)
            variable = (
                "q2" if profile.output_target in ("vacuum_polarization", "form_factors") else "s"
            )
            scale = max(1.0, threshold2)
            euclidean = dict(env, **{variable: -scale})
            if variable == "s":
                euclidean.update(t=-scale / 3, u=-scale / 5)
            euclidean_value = _value(expr, euclidean)
            if abs(euclidean_value.imag) > 1e-7 * max(1.0, abs(euclidean_value)):
                return [
                    _result(
                        "one_loop_optical",
                        False,
                        "one-loop expression is not real in the Euclidean region",
                        key,
                    )
                ]

            if threshold2 > 0:
                below_point = dict(env, **{variable: complex(0.5 * threshold2, 1e-12)})
                if variable == "s":
                    below_point.update(t=-scale / 3, u=-scale / 5)
                below_value = _value(expr, below_point)
                if abs(below_value.imag) > 1e-7 * max(1.0, abs(below_value)):
                    return [
                        _result(
                            "one_loop_optical",
                            False,
                            "one-loop expression has an imaginary part below its "
                            "configured threshold",
                            key,
                        )
                    ]
                above_s = threshold2 * 1.5
            else:
                above_s = 3.0 * scale

            eta = 1e-11 * max(1.0, above_s)
            plus_point = dict(env, **{variable: complex(above_s, eta)})
            minus_point = dict(env, **{variable: complex(above_s, -eta)})
            if variable == "s":
                plus_point.update(t=-scale / 3, u=-above_s + scale / 3)
                minus_point.update(t=-scale / 3, u=-above_s + scale / 3)
            plus_value = _value(expr, plus_point)
            minus_value = _value(expr, minus_point)
            if not all(
                math.isfinite(component)
                for value in (plus_value, minus_value)
                for component in (value.real, value.imag)
            ):
                return [_result("one_loop_optical", False, "cut boundary value is non-finite", key)]
            reflection = abs(plus_value - minus_value.conjugate()) / max(
                1.0, abs(plus_value), abs(minus_value)
            )
            if reflection > 2e-6:
                return [
                    _result(
                        "one_loop_optical",
                        False,
                        "causal boundary values violate Schwarz reflection "
                        f"(residual {reflection:.3e})",
                        key,
                    )
                ]
            if max(abs(plus_value.imag), abs(minus_value.imag)) < 1e-10:
                return [
                    _result(
                        "one_loop_optical",
                        False,
                        "one-loop expression has no nonzero cut above the configured threshold",
                        key,
                    )
                ]
            results.append((env, above_s))

        if profile.output_target == "vacuum_polarization":
            threshold_values = []
            if threshold2 > 0:
                for delta in (1e-4, 4e-4):
                    point = dict(
                        env,
                        q2=complex(threshold2 * (1 + delta), 1e-12 * threshold2),
                    )
                    threshold_values.append(abs(_value(expr, point).imag))
                if min(threshold_values) <= 0:
                    return [
                        _result(
                            "one_loop_optical",
                            False,
                            "vacuum-polarization cut does not turn on above threshold",
                            key,
                        )
                    ]
                ratio = threshold_values[1] / threshold_values[0]
                if abs(ratio - 2.0) > 0.25:
                    return [
                        _result(
                            "one_loop_optical",
                            False,
                            "threshold onset does not scale as sqrt(delta) "
                            f"(ratio {ratio:.4g}, expected 2)",
                            key,
                        )
                    ]
            else:
                results.append((None, None))
        if profile.output_target in ("amplitude_A", "renormalized_1loop") and any(
            name in expressions for name in ("M_tree", "A_tree", "M0")
        ):
            return [_two_body_optical_value(profile, expressions, key, _env(0))]
    except CheckParseError as exc:
        return [_eval_error("one_loop_optical", exc, key)]
    return [
        _result(
            "one_loop_optical",
            True,
            "Euclidean reality, nonzero causal cut, and Schwarz reflection verified"
            + (
                "; square-root threshold onset verified"
                if profile.output_target == "vacuum_polarization" and threshold2 > 0
                else ""
            ),
            key,
        )
    ]


@register("qed_vacpop_optical")
def qed_vacpop_optical(final: dict, ctx) -> list[CheckResult]:
    """Benchmark-specific QED fermion-pair discontinuity check."""
    expressions = _expressions(final, ctx)
    key = "Pi_imag"
    if key not in expressions:
        return [_result("qed_vacpop_optical", False, "missing benchmark key Pi_imag", key)]
    try:
        for index in range(3):
            env = _env(index)
            m2 = env["m2"].real
            q2 = 6 * m2
            value = _value(expressions[key], dict(env, q2=q2))
            expected = (
                env["e"].real ** 2 / (12 * math.pi) * (1 + 2 * m2 / q2) * math.sqrt(1 - 4 * m2 / q2)
            )
            if abs(value.imag) > 1e-8 or abs(value.real - expected) > 2e-5:
                return [
                    _result(
                        "qed_vacpop_optical",
                        False,
                        f"{key}={value:.6g}, expected QED benchmark discontinuity {expected:.6g}",
                        key,
                    )
                ]
    except CheckParseError as exc:
        return [_eval_error("qed_vacpop_optical", exc, key)]
    return [
        _result(
            "qed_vacpop_optical",
            True,
            "QED benchmark discontinuity matches the fermion-pair cut",
            key,
        )
    ]


_CHECKS = (
    one_loop_uv_cancel,
    one_loop_ward,
    one_loop_xi_independence,
    one_loop_mass_dimension,
    one_loop_crossing,
    one_loop_rg,
    one_loop_optical,
)


@register("one_loop_uv_cancel")
def _registered_uv(final: dict, ctx) -> list[CheckResult]:
    return one_loop_uv_cancel(final, ctx)


@register("one_loop_ward")
def _registered_ward(final: dict, ctx) -> list[CheckResult]:
    return one_loop_ward(final, ctx)


@register("one_loop_xi_independence")
def _registered_xi(final: dict, ctx) -> list[CheckResult]:
    return one_loop_xi_independence(final, ctx)


@register("one_loop_mass_dimension")
def _registered_dimension(final: dict, ctx) -> list[CheckResult]:
    return one_loop_mass_dimension(final, ctx)


@register("one_loop_crossing")
def _registered_crossing(final: dict, ctx) -> list[CheckResult]:
    return one_loop_crossing(final, ctx)


@register("one_loop_rg")
def _registered_rg(final: dict, ctx) -> list[CheckResult]:
    return one_loop_rg(final, ctx)


@register("one_loop_optical")
def _registered_optical(final: dict, ctx) -> list[CheckResult]:
    return one_loop_optical(final, ctx)


@register("qed_vacpop_optical")
def _registered_qed_vacpop_optical(final: dict, ctx) -> list[CheckResult]:
    return qed_vacpop_optical(final, ctx)


@register("one_loop_invariants")
def one_loop_invariants(final: dict, ctx) -> list[CheckResult]:
    expressions = _expressions(final, ctx)
    results = []
    if any(_POLE_PAIR.match(key) for key in expressions):
        results.extend(one_loop_uv_cancel(final, ctx))
    else:
        results.append(
            _result(
                "one_loop_uv_cancel",
                False,
                "UV-pole cancellation is not applicable because no bare/counterterm "
                "pole pair is present",
                status="skipped",
            )
        )
    if "WARD_EXPR" in expressions:
        results.extend(one_loop_ward(final, ctx))
    else:
        results.append(
            _result(
                "one_loop_ward",
                False,
                "Ward check is not applicable because WARD_EXPR is absent",
                status="skipped",
            )
        )
    try:
        has_xi = any("xi" in _free_names(expr) for expr in _renormalized(expressions).values())
    except CheckParseError as exc:
        results.append(_eval_error("one_loop_invariants", exc))
        has_xi = False
    if has_xi or "xi" in set(getattr(ctx.profile, "allowed_symbols", ())):
        results.extend(one_loop_xi_independence(final, ctx))
    else:
        results.append(
            _result(
                "one_loop_xi_independence",
                False,
                "xi-independence is not applicable because xi is absent from both the "
                "profile and outputs",
                status="skipped",
            )
        )
    if _renormalized(expressions):
        results.extend(one_loop_mass_dimension(final, ctx))
    else:
        results.append(
            _result(
                "one_loop_mass_dimension",
                False,
                "mass-dimension check is not applicable because no renormalized output is present",
                status="skipped",
            )
        )
    results.extend(_one_loop_crossing(final, ctx, composite=True))
    beta_key = next((key for key in expressions if key.startswith("beta_")), None)
    tree_key = next(
        (
            key
            for key in expressions
            if key in ("A_tree", "M_tree", "M0") or key.endswith("_tree") or key.endswith("_bare")
        ),
        None,
    )
    if ctx.profile.renormalization_scheme == "on_shell" or (beta_key and tree_key):
        results.extend(one_loop_rg(final, ctx))
    elif ctx.profile.output_target == "vacuum_polarization":
        results.append(
            _result(
                "one_loop_rg",
                False,
                "RG check is not applicable to the isolated self-energy output without "
                "a tree-amplitude key",
                status="skipped",
            )
        )
    elif beta_key or _renormalized(expressions):
        results.extend(one_loop_rg(final, ctx))
    else:
        results.append(
            _result(
                "one_loop_rg",
                False,
                "RG check is not applicable because no renormalized output or beta key is present",
                status="skipped",
            )
        )
    if ctx.profile.output_target in (
        "amplitude_A",
        "renormalized_1loop",
        "vacuum_polarization",
        "form_factors",
    ):
        results.extend(one_loop_optical(final, ctx, _composite=True))
    executed_count = sum(result.status != "skipped" for result in results)
    if executed_count == 0:
        return [
            *results,
            _result(
                "one_loop_invariants",
                False,
                "no applicable one-loop physics invariants actually executed",
            ),
        ]
    return results
