"""QED tree-level numeric gates for M2_avg (stdlib only, no reference amplitude)."""

from __future__ import annotations

import math
import random

from .base import CheckResult, register
from .numeric_eval import CheckParseError, eval_expr

KEY = "M2_avg"
_SEED = 20260726


def _rng() -> random.Random:
    return random.Random(_SEED)


def physical_points(profile, n: int = 4) -> list[dict]:
    """Physical-region points: ee->mumu (m, M) or Compton (m), with s+t+u fixed by the profile."""
    rng = _rng()
    compton = profile.has_external_gauge_boson
    points = []
    while len(points) < n:
        m = rng.uniform(0.3, 1.0)
        e = rng.uniform(0.5, 1.5)
        if compton:
            s = m * m + rng.uniform(1.0, 6.0)
            lo = -((s - m * m) ** 2) / s
            t = rng.uniform(0.05, 0.95) * lo
            u = 2 * m * m - s - t
            points.append({"s": s, "t": t, "u": u, "m": m, "M": 0.0, "e": e})
        else:
            M = rng.uniform(0.3, 1.0)
            s = 4 * max(m * m, M * M) * rng.uniform(1.5, 4.0)
            pe = math.sqrt(s / 4 - m * m)
            pm = math.sqrt(s / 4 - M * M)
            cos = rng.uniform(-0.9, 0.9)
            t = M * M + m * m - s / 2 + 2 * pe * pm * cos
            u = 2 * m * m + 2 * M * M - s - t
            points.append({"s": s, "t": t, "u": u, "m": m, "M": M, "e": e})
    return points


def _value(expr: str, env: dict) -> complex:
    return eval_expr(expr, env)


def _fail(name: str, exc: Exception) -> CheckResult:
    return CheckResult(name, False, f"evaluation failed: {exc}", KEY)


def check_positivity(expr: str, profile) -> CheckResult:
    try:
        vals = [_value(expr, p) for p in physical_points(profile)]
    except CheckParseError as exc:
        return _fail("positivity", exc)
    bad = [v for v in vals if abs(v.imag) > 1e-9 * max(1.0, abs(v)) or v.real <= 0]
    return CheckResult(
        "positivity",
        not bad,
        f"M2_avg > 0 at {len(vals)} physical points"
        if not bad
        else f"M2_avg not positive at {len(bad)} of {len(vals)} physical points (e.g. {bad[0]:.4g})",
        KEY,
    )


def check_mass_dimension(expr: str, profile) -> CheckResult:
    worst = 0.0
    try:
        for p in physical_points(profile, 3):
            base = _value(expr, p)
            for lam in (2.0, 3.0):
                q = {
                    "s": lam**2 * p["s"],
                    "t": lam**2 * p["t"],
                    "u": lam**2 * p["u"],
                    "m": lam * p["m"],
                    "M": lam * p["M"],
                    "e": p["e"],
                }
                diff = abs(_value(expr, q) - base)
                worst = max(worst, diff / (1e-9 * max(1.0, abs(base))))
    except CheckParseError as exc:
        return _fail("mass_dimension", exc)
    return CheckResult(
        "mass_dimension",
        worst <= 1.0,
        "M2_avg is dimensionless under s,t,u->lam^2, m,M->lam"
        if worst <= 1.0
        else "M2_avg is not dimensionless: rescaling s,t,u by lam^2 and masses by lam changes it",
        KEY,
    )


def _close(a: complex, b: complex) -> bool:
    return abs(a - b) <= 1e-9 * max(1.0, abs(a), abs(b))


def check_crossing(expr: str, profile) -> CheckResult:
    """Compton: f(s,t,u)=f(u,t,s). ee->mumu: f(s,t,u)=f(s,u,t)."""
    compton = profile.has_external_gauge_boson
    try:
        for p in physical_points(profile, 3):
            swapped = dict(p)
            if compton:
                swapped["s"], swapped["u"] = p["u"], p["s"]
            else:
                swapped["t"], swapped["u"] = p["u"], p["t"]
            if not _close(_value(expr, p), _value(expr, swapped)):
                label = "s<->u" if compton else "t<->u"
                return CheckResult("crossing", False, f"M2_avg is not symmetric under {label}", KEY)
    except CheckParseError as exc:
        return _fail("crossing", exc)
    return CheckResult("crossing", True, "crossing symmetric", KEY)


def check_mass_exchange(expr: str, profile) -> CheckResult:
    """ee->mumu is symmetric under (m, M) with (t, u) exchanged consistently: (m<->M, s,t,u fixed)."""
    try:
        for p in physical_points(profile, 3):
            swapped = dict(p)
            swapped["m"], swapped["M"] = p["M"], p["m"]
            # tree-level ee->mumu |M|^2 depends on (t-m^2-M^2)^2-type combos symmetric in m<->M
            if not _close(_value(expr, p), _value(expr, swapped)):
                return CheckResult("mass_exchange", False, "M2_avg is not symmetric under m<->M", KEY)
    except CheckParseError as exc:
        return _fail("mass_exchange", exc)
    return CheckResult("mass_exchange", True, "m<->M symmetric", KEY)


def check_massless_limit(expr: str, profile) -> CheckResult:
    rng = _rng()
    try:
        for _ in range(3):
            s = rng.uniform(1.0, 6.0)
            t = -s * rng.uniform(0.1, 0.9)
            env = {"s": s, "t": t, "u": -s - t, "m": 0.0, "M": 0.0, "e": rng.uniform(0.5, 1.5)}
            value = _value(expr, env)
            if not (math.isfinite(value.real) and math.isfinite(value.imag)) or abs(value) < 1e-12:
                return CheckResult(
                    "massless_limit", False, "M2_avg is zero or not finite when m=M=0", KEY
                )
    except CheckParseError as exc:
        return _fail("massless_limit", exc)
    return CheckResult("massless_limit", True, "finite and nonzero at m=M=0, s+t+u=0", KEY)


def check_ward_zero(ledger) -> CheckResult:
    rhs = ledger.get("WARD") if ledger is not None else None
    if rhs is None:
        return CheckResult("ward_zero", False, "no accepted FINAL_EXPR: WARD = 0 in the ledger", "WARD")
    try:
        value = _value(rhs, {"s": 1.3, "t": -0.4, "u": -0.2, "m": 0.7, "M": 0.0, "e": 0.9})
    except CheckParseError as exc:
        return _fail("ward_zero", exc)
    ok = abs(value) < 1e-9
    return CheckResult(
        "ward_zero", ok, "WARD = 0" if ok else f"k_mu M^mu does not vanish: WARD = {rhs}", "WARD"
    )


@register("qed_tree")
def qed_tree(final: dict, ctx) -> list:
    profile = ctx.profile
    if KEY not in final:
        return [CheckResult("present_M2_avg", False, "missing FINAL_EXPR: M2_avg", KEY)]
    expr = final[KEY]
    results = [
        check_positivity(expr, profile),
        check_mass_dimension(expr, profile),
        check_crossing(expr, profile),
        check_massless_limit(expr, profile),
    ]
    if not profile.has_external_gauge_boson:
        results.append(check_mass_exchange(expr, profile))
    else:
        results.append(check_ward_zero(ctx.ledger))
    return results

