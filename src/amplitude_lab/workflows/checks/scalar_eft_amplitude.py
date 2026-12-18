"""Deterministic checks for the two-channel scalar EFT amplitude benchmark."""

from __future__ import annotations

import itertools

import sympy as sp

from .base import CheckContext, CheckResult, register
from .cas_sympy import _symbolic, checkpoint_data
from .numeric_eval import CheckParseError, eval_numeric

_A1_KEYS = ("A1_4", "A1_6", "A1_8")
_A12_KEYS = ("A12_4", "A12_6", "A12_8")
_EXPECTED_BETAS = {
    "beta1_4": "-3*(c1_4**2+c12_4**2)/(16*pi**2)",
    "beta12_4": "-c12_4*(c1_4+c2_4+4*c12_4)/(16*pi**2)",
    "beta12_6": "-c12_6*(c1_4+c2_4+2*c12_4)/(16*pi**2)",
    "beta1_8": (
        "-(4*c12_4*c12_su_8/3+2*c12_4*c12_t_8"
        "+10*c1_4*c1_8/3+c12_6**2)/(16*pi**2)"
    ),
    "beta12_su_8": (
        "-(16*c12_4*c12_su_8/3+4*c12_4*c12_t_8/3"
        "+2*c12_6**2/3)/(16*pi**2)"
    ),
    "beta12_t_8": (
        "-(2*(c1_4+c2_4)*c12_su_8/3+(c1_4+c2_4)*c12_t_8"
        "+5*c12_4*(c1_8+c2_8)/3-c12_6**2/3)/(16*pi**2)"
    ),
}
_NUMERIC_ENV = {
    "c1_4": 0.23,
    "c2_4": -0.37,
    "c12_4": 0.41,
    "c12_6": -0.19,
    "c1_8": 0.17,
    "c2_8": -0.11,
    "c12_su_8": 0.07,
    "c12_t_8": -0.13,
    "mu2": 1.7 + 0.2j,
}
_KINEMATIC_POINTS = (
    (1.2 + 0.7j, -0.4 + 1.1j),
    (-0.8 + 1.3j, 0.6 - 0.9j),
    (1.7 - 0.4j, -1.1 + 0.8j),
)


def _checkpoint_expressions(ctx: CheckContext) -> dict[str, str]:
    result: dict[str, str] = {}
    for checkpoint in ctx.accepted_checkpoints.values():
        if not isinstance(checkpoint, dict):
            continue
        fields = checkpoint.get("expressions", {})
        if isinstance(fields, dict):
            result.update(
                {
                    key: value
                    for key, value in fields.items()
                    if isinstance(key, str) and isinstance(value, str)
                }
            )
        result.update(
            {
                key: value
                for key, value in checkpoint.items()
                if isinstance(key, str) and isinstance(value, str)
            }
        )
    current = checkpoint_data(ctx.proposal)
    fields = current.get("expressions", {})
    if isinstance(fields, dict):
        result.update(
            {
                key: value
                for key, value in fields.items()
                if isinstance(key, str) and isinstance(value, str)
            }
        )
    result.update(
        {
            key: value
            for key, value in current.items()
            if isinstance(key, str) and isinstance(value, str)
        }
    )
    return result


def _selected_channels(ctx: CheckContext) -> tuple[str, ...]:
    selected = ctx.conventions.get(
        "selected_channel",
        getattr(ctx.profile, "conventions", {}).get("selected_channel", "both"),
    )
    return {
        "both": ("A1", "A12"),
        "A1": ("A1",),
        "A12": ("A12",),
    }.get(selected, ())


def _symbol(name: str) -> sp.Symbol:
    return sp.Symbol(name)


def _on_shell(expression: sp.Expr) -> sp.Expr:
    return sp.simplify(
        sp.expand(expression).subs(_symbol("u"), -_symbol("s") - _symbol("t"))
    )


def _missing_result(check: str, names: list[str]) -> CheckResult:
    return CheckResult(
        check,
        False,
        "structured checkpoints are missing expression(s): " + ", ".join(names),
    )


def _crossing_check(
    source: str, label: str, permutations: tuple[tuple[str, ...], ...]
) -> CheckResult:
    try:
        expression = _symbolic(source)
        variables = tuple(_symbol(name) for name in ("s", "t", "u"))
        for permutation in permutations:
            substituted = expression.xreplace(
                dict(zip(variables, (_symbol(name) for name in permutation), strict=True))
            )
            if _on_shell(expression - substituted) != 0:
                return CheckResult(
                    label,
                    False,
                    f"{label} is not invariant under permutation {permutation} on s+t+u=0",
                )
        for s_value, t_value in _KINEMATIC_POINTS:
            point = (s_value, t_value, -s_value - t_value)
            reference = eval_numeric(
                source,
                {**_NUMERIC_ENV, "s": point[0], "t": point[1], "u": point[2]},
            )
            for permutation in permutations:
                values = tuple(point[("s", "t", "u").index(name)] for name in permutation)
                value = eval_numeric(
                    source,
                    {
                        **_NUMERIC_ENV,
                        **dict(zip(("s", "t", "u"), values, strict=True)),
                    },
                )
                if abs(value - reference) > 1e-10 * max(1.0, abs(reference), abs(value)):
                    return CheckResult(
                        label,
                        False,
                        f"{label} failed a generic complex-point check for {permutation}",
                        details={"point": point, "reference": reference, "permuted": value},
                    )
    except (ArithmeticError, CheckParseError, TypeError, ValueError) as exc:
        return CheckResult(label, False, f"{label} could not be checked: {exc}")
    return CheckResult(
        label,
        True,
        f"{label} is invariant on s+t+u=0 (symbolic and generic complex-point checks)",
    )


def _channel_crossing(
    expressions: dict[str, str],
    keys: tuple[str, ...],
    label: str,
    selected: tuple[str, ...],
) -> list[CheckResult]:
    if label not in selected:
        return [
            CheckResult(
                f"crossing_{label}",
                False,
                f"{label} was not selected for this run",
                status="skipped",
            )
        ]
    missing = [key for key in keys if key not in expressions]
    if missing:
        return [_missing_result(f"crossing_{label}", missing)]
    if label == "A1":
        permutations = tuple(itertools.permutations(("s", "t", "u")))
    else:
        permutations = (("s", "t", "u"), ("u", "t", "s"))
    return [
        _crossing_check(expressions[key], f"crossing_{key}", permutations)
        for key in keys
    ]


@register("check_crossing_A1")
def check_crossing_A1(final: dict, ctx: CheckContext) -> list[CheckResult]:
    return _channel_crossing(
        _checkpoint_expressions(ctx), _A1_KEYS, "A1", _selected_channels(ctx)
    )


@register("check_crossing_A12")
def check_crossing_A12(final: dict, ctx: CheckContext) -> list[CheckResult]:
    expressions = _checkpoint_expressions(ctx)
    selected = _selected_channels(ctx)
    results = _channel_crossing(expressions, _A12_KEYS, "A12", selected)
    if "A12" not in selected or any(not item.passed for item in results):
        return results
    flavor_swaps = {
        _symbol("c1_4"): _symbol("c2_4"),
        _symbol("c2_4"): _symbol("c1_4"),
        _symbol("c1_8"): _symbol("c2_8"),
        _symbol("c2_8"): _symbol("c1_8"),
    }
    for name in _A12_KEYS:
        try:
            difference = sp.simplify(
                _symbolic(expressions[name])
                - _symbolic(expressions[name]).xreplace(flavor_swaps)
            )
            if difference != 0:
                results.append(
                    CheckResult(
                        f"flavor_symmetry_{name}",
                        False,
                        f"{name} is not invariant under simultaneous phi1/phi2 coefficient exchange",
                        details={"difference": str(difference)},
                    )
                )
                continue
        except (CheckParseError, TypeError, ValueError) as exc:
            results.append(
                CheckResult(f"flavor_symmetry_{name}", False, f"{name} could not be checked: {exc}")
            )
            continue
        results.append(
            CheckResult(
                f"flavor_symmetry_{name}",
                True,
                f"{name} is invariant under simultaneous phi1/phi2 coefficient exchange",
            )
        )
    return results


def _tree_expression(channel: str, order: int) -> sp.Expr:
    s, t, u = (_symbol(name) for name in ("s", "t", "u"))
    if channel == "A1":
        if order == 4:
            return _symbol("c1_4")
        if order == 6:
            return sp.Integer(0)
        return _symbol("c1_8") * (s**2 + t**2 + u**2)
    if order == 4:
        return _symbol("c12_4")
    if order == 6:
        return _symbol("c12_6") * t
    return _symbol("c12_su_8") * (s**2 + u**2) + _symbol("c12_t_8") * t**2


def _beta_source(expressions: dict[str, str], name: str) -> str | None:
    aliases = {
        "beta12_su_8": ("beta12_su_8", "beta12,su_8", "beta_c12_su_8"),
        "beta12_t_8": ("beta12_t_8", "beta12,t_8", "beta_c12_t_8"),
    }
    return next((expressions[key] for key in aliases.get(name, (name,)) if key in expressions), None)


def _expected_beta_check(expressions: dict[str, str], name: str) -> CheckResult:
    source = _beta_source(expressions, name)
    if source is None:
        return CheckResult(f"rg_{name}", False, f"structured checkpoints are missing {name}")
    try:
        difference = sp.simplify(_symbolic(source) - _symbolic(_EXPECTED_BETAS[name]))
    except (CheckParseError, TypeError, ValueError) as exc:
        return CheckResult(f"rg_{name}", False, f"{name} could not be parsed: {exc}")
    return CheckResult(
        f"rg_{name}",
        difference == 0,
        f"{name} matches the one-loop beta function"
        if difference == 0
        else f"{name} differs from the one-loop beta function by {difference}",
        details={"difference": str(difference)},
    )


def _rg_residual(
    full_source: str,
    channel: str,
    order: int,
    beta_sources: dict[str, str],
) -> sp.Expr:
    full = _symbolic(full_source)
    tree = _tree_expression(channel, order)
    loop = full - tree
    mu2 = _symbol("mu2")
    residual = 2 * mu2 * sp.diff(loop, mu2)
    for coefficient, beta in beta_sources.items():
        residual += _symbolic(beta) * sp.diff(tree, _symbol(coefficient))
    return _on_shell(sp.simplify(sp.expand(residual)))


@register("check_amplitude_rg_invariance")
def check_amplitude_rg_invariance(final: dict, ctx: CheckContext) -> list[CheckResult]:
    expressions = _checkpoint_expressions(ctx)
    selected = _selected_channels(ctx)
    if not selected:
        return [CheckResult("amplitude_rg", False, "conventions contain an invalid selected_channel")]
    results: list[CheckResult] = []
    specifications = {
        "A1": (
            (4, "beta1_4", {"c1_4": "beta1_4"}),
            (6, None, {}),
            (8, "beta1_8", {"c1_8": "beta1_8"}),
        ),
        "A12": (
            (4, "beta12_4", {"c12_4": "beta12_4"}),
            (6, "beta12_6", {"c12_6": "beta12_6"}),
            (
                8,
                ("beta12_su_8", "beta12_t_8"),
                {
                    "c12_su_8": "beta12_su_8",
                    "c12_t_8": "beta12_t_8",
                },
            ),
        ),
    }
    for channel in selected:
        keys = _A1_KEYS if channel == "A1" else _A12_KEYS
        present = [key in expressions for key in keys]
        if not any(present):
            results.append(
                CheckResult(
                    f"rg_{channel}",
                    False,
                    f"{channel} amplitude checks are pending until that channel is derived",
                    status="skipped",
                )
            )
            continue
        if not all(present):
            results.append(
                _missing_result("amplitude_rg", [key for key in keys if key not in expressions])
            )
            continue
        for order, beta_names, beta_coefficients in specifications[channel]:
            key = f"{channel}_{order}"
            if key not in expressions:
                continue
            required_betas = (
                ()
                if beta_names is None
                else (beta_names if isinstance(beta_names, tuple) else (beta_names,))
            )
            beta_results = [
                _expected_beta_check(expressions, name) for name in required_betas
            ]
            results.extend(beta_results)
            if any(not item.passed for item in beta_results):
                continue
            beta_sources = {
                coefficient: _beta_source(expressions, beta_name)
                for coefficient, beta_name in beta_coefficients.items()
            }
            if any(value is None for value in beta_sources.values()):
                continue
            try:
                residual = _rg_residual(
                    expressions[key],
                    channel,
                    order,
                    {name: value for name, value in beta_sources.items() if value is not None},
                )
            except (CheckParseError, TypeError, ValueError) as exc:
                results.append(
                    CheckResult(
                        f"rg_{key}",
                        False,
                        f"RG derivative for {key} could not be evaluated: {exc}",
                    )
                )
                continue
            results.append(
                CheckResult(
                    f"rg_{key}",
                    residual == 0,
                    f"mu*d({key})/d(mu) vanishes through one loop"
                    if residual == 0
                    else f"one-loop RG derivative of {key} is nonzero: {residual}",
                    quantity=key,
                    details={"residual": str(residual)},
                )
            )
    return results


@register("check_dimensional_consistency")
def check_dimensional_consistency(final: dict, ctx: CheckContext) -> list[CheckResult]:
    expressions = _checkpoint_expressions(ctx)
    selected = _selected_channels(ctx)
    alpha = sp.Symbol("alpha", positive=True)
    scale_map = {
        _symbol("s"): alpha**2 * _symbol("s"),
        _symbol("t"): alpha**2 * _symbol("t"),
        _symbol("u"): alpha**2 * _symbol("u"),
        _symbol("mu2"): alpha**2 * _symbol("mu2"),
        _symbol("c12_6"): alpha**-2 * _symbol("c12_6"),
        _symbol("c1_8"): alpha**-4 * _symbol("c1_8"),
        _symbol("c2_8"): alpha**-4 * _symbol("c2_8"),
        _symbol("c12_su_8"): alpha**-4 * _symbol("c12_su_8"),
        _symbol("c12_t_8"): alpha**-4 * _symbol("c12_t_8"),
    }
    results: list[CheckResult] = []
    for channel in selected:
        keys = _A1_KEYS if channel == "A1" else _A12_KEYS
        if not any(key in expressions for key in keys):
            results.append(
                CheckResult(
                    f"dimension_{channel}",
                    False,
                    f"{channel} dimensional checks are pending until that channel is derived",
                    status="skipped",
                )
            )
            continue
        for key in keys:
            source = expressions.get(key)
            if source is None:
                results.append(_missing_result("dimensional_consistency", [key]))
                continue
            try:
                expression = _symbolic(source)
                scaled = expression.xreplace(scale_map)
                difference = sp.simplify(_on_shell(scaled - expression))
            except (CheckParseError, TypeError, ValueError) as exc:
                results.append(
                    CheckResult(
                        f"dimension_{key}",
                        False,
                        f"mass-dimension scaling for {key} could not be checked: {exc}",
                    )
                )
                continue
            results.append(
                CheckResult(
                    f"dimension_{key}",
                    difference == 0,
                    f"{key} is dimensionless under the stated EFT scaling"
                    if difference == 0
                    else f"{key} violates the stated EFT scaling: {difference}",
                    quantity=key,
                    details={"scaled_difference": str(difference)},
                )
            )
    if not results:
        results.append(CheckResult("dimensional_consistency", False, "no selected amplitudes"))
    return results


@register("check_intermediate_consistency")
def check_intermediate_consistency(final: dict, ctx: CheckContext) -> list[CheckResult]:
    checkpoint = checkpoint_data(ctx.proposal)
    expressions = checkpoint.get("expressions", {})
    if not isinstance(expressions, dict):
        expressions = {}
    expressions = {
        **expressions,
        **{
            key: value
            for key, value in checkpoint.items()
            if isinstance(key, str) and isinstance(value, str)
        },
    }
    component_keys = ("tree", "loop_s", "loop_t", "loop_u", "counterterm_msbar")
    pole_keys = ("uv_pole_bare", "counterterm_uv_pole")
    if not any(key in expressions for key in (*component_keys, *pole_keys)):
        return [
            CheckResult(
                "intermediate_consistency",
                True,
                "optional intermediate expressions were not supplied",
                status="skipped",
            )
        ]

    results = []
    present_components = [key in expressions for key in component_keys]
    if any(present_components):
        missing = [key for key, present in zip(component_keys, present_components, strict=True) if not present]
        selected = _selected_channels(ctx)
        channel_keys = tuple(
            key
            for channel, keys in (("A1", _A1_KEYS), ("A12", _A12_KEYS))
            if channel in selected
            for key in keys
        )
        targets = [key for key in ("amplitude", *channel_keys) if key in expressions]
        active_targets = [key for key in targets if key in final]
        if active_targets:
            targets = active_targets
        elif "amplitude" in targets:
            targets = ["amplitude"]
        if missing:
            results.append(_missing_result("intermediate_amplitude", missing))
        elif not targets:
            results.append(
                CheckResult(
                    "intermediate_amplitude",
                    False,
                    "intermediate components were supplied without an amplitude expression",
                )
            )
        else:
            try:
                total = _on_shell(
                    sum((_symbolic(expressions[key]) for key in component_keys), sp.Integer(0))
                )
                for target in targets:
                    difference = sp.simplify(
                        _on_shell(_symbolic(expressions[target]) - total)
                    )
                    results.append(
                        CheckResult(
                            f"intermediate_{target}",
                            difference == 0,
                            f"{target} matches the supplied tree and loop components"
                            if difference == 0
                            else f"{target} differs from its components by {difference}",
                            quantity=target,
                            details={"difference": str(difference)},
                        )
                    )
            except (ArithmeticError, CheckParseError, TypeError, ValueError) as exc:
                results.append(
                    CheckResult(
                        "intermediate_amplitude",
                        False,
                        f"intermediate amplitude could not be checked: {exc}",
                    )
                )

    present_poles = [key in expressions for key in pole_keys]
    if any(present_poles):
        missing = [key for key, present in zip(pole_keys, present_poles, strict=True) if not present]
        if missing:
            results.append(_missing_result("intermediate_uv_pole", missing))
        else:
            try:
                residual = sp.simplify(
                    _symbolic(expressions["uv_pole_bare"])
                    + _symbolic(expressions["counterterm_uv_pole"])
                )
            except (ArithmeticError, CheckParseError, TypeError, ValueError) as exc:
                results.append(
                    CheckResult(
                        "intermediate_uv_pole",
                        False,
                        f"UV pole cancellation could not be checked: {exc}",
                    )
                )
            else:
                results.append(
                    CheckResult(
                        "intermediate_uv_pole",
                        residual == 0,
                        "bare UV pole is cancelled by the MSbar counterterm"
                        if residual == 0
                        else f"UV pole residual is nonzero: {residual}",
                        details={"residual": str(residual)},
                    )
                )
    return results
