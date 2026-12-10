"""Deterministic Passarino-Veltman reductions with explicit dimensional dependence."""

from __future__ import annotations

import sympy as sp

from .masters import B0, C0, LaurentSeries


def _sym(value, name):
    return sp.sympify(value) if value is not None else sp.Symbol(name)


def reduce_B1(p2=None, m12=None, m22=None) -> dict[str, sp.Expr]:
    """Return B1 coefficients in B^mu=p^mu*B1, multiplying A0(m12), A0(m22), B0."""
    p2s, m1, m2 = _sym(p2, "p2"), _sym(m12, "m12"), _sym(m22, "m22")
    if p2s == 0:
        raise ValueError("reduce_B1 is singular at p2=0")
    return {
        "A0_m12": sp.Rational(1, 2) / p2s,
        "A0_m22": -sp.Rational(1, 2) / p2s,
        "B0": (m2 - m1 - p2s) / (2 * p2s),
    }


def reduce_B00_B11(p2=None, m12=None, m22=None, d=None) -> dict[str, dict[str, sp.Expr]]:
    """Return exact-d coefficients, defaulting to d=4-2*eps, for B00 and B11."""
    p2s, m1, m2 = _sym(p2, "p2"), _sym(m12, "m12"), _sym(m22, "m22")
    dimension = _sym(d, "d") if d is not None else 4 - 2 * sp.Symbol("eps")
    if p2s == 0:
        raise ValueError("reduce_B00_B11 is singular at p2=0")
    c = m2 - m1 - p2s
    rg = {"A0_m22": 1, "B0": m1}
    rpp = {
        "A0_m12": c / 4,
        "A0_m22": (3 * p2s + m1 - m2) / 4,
        "B0": c**2 / 4,
    }
    b00, b11 = {}, {}
    for key in ("A0_m12", "A0_m22", "B0"):
        rg_value = rg.get(key, 0)
        rpp_value = rpp.get(key, 0)
        b00[key] = sp.factor((p2s * rg_value - rpp_value) / ((dimension - 1) * p2s))
        b11[key] = sp.factor((dimension * rpp_value - p2s * rg_value) / ((dimension - 1) * p2s**2))
    return {"B00": b00, "B11": b11}


def qed_vacuum_polarization_ward_identity(p2=None, m2=None, d=None) -> sp.Expr:
    """Symbolic q_mu Pi^{mu nu} coefficient; zero for any d after exact reduction."""
    p2s, mass2 = _sym(p2, "p2"), _sym(m2, "m2")
    dimension = _sym(d, "d") if d is not None else 4 - 2 * sp.Symbol("eps")
    if p2s == 0:
        raise ValueError("Ward identity reduction requires nonzero p2")
    coeffs = reduce_B00_B11(p2s, mass2, mass2, dimension)
    b1 = -sp.Rational(1, 2)  # equal-mass B1
    a0_coefficient = sp.Integer(0)
    b0_coefficient = sp.Integer(0)
    for master, value in coeffs["B00"].items():
        if master.startswith("A0_"):
            # Equal masses identify both tadpole masters as the same A0.
            a0_coefficient += 2 * value
        else:
            b0_coefficient += 2 * value
    for master, value in coeffs["B11"].items():
        if master.startswith("A0_"):
            a0_coefficient += 2 * p2s * value
        else:
            b0_coefficient += 2 * p2s * value
    a0_coefficient -= 1
    b0_coefficient += p2s * b1
    return sp.factor(a0_coefficient * sp.Symbol("A0") + b0_coefficient * sp.Symbol("B0"))


def _gram(p12, p22, p32):
    dot = (p32 - p12 - p22) / 2
    return p12 * p22 - dot**2, dot


def _check_gram(p12, p22, p32) -> tuple[complex, complex]:
    gram, dot = _gram(complex(p12), complex(p22), complex(p32))
    scale = max(1.0, abs(p12), abs(p22), abs(p32)) ** 2
    if abs(gram) <= 1e-12 * scale:
        raise ValueError("three-point Gram determinant is zero or numerically unsafe")
    return complex(gram), complex(dot)


def reduce_C1_C2(
    p12: complex,
    p22: complex,
    p32: complex,
    m12: complex,
    m22: complex,
    m32: complex,
    mu2: float = 1.0,
) -> dict[str, LaurentSeries]:
    """Reduce C^mu=C1*p1^mu+C2*p2^mu to scalar B0/C0 masters."""
    gram, dot = _check_gram(p12, p22, p32)
    c1 = complex(m22) - complex(m12) - complex(p12)
    c2 = complex(m32) - complex(m22) - complex(p22) - 2 * dot
    b03 = B0(p32, m12, m32, mu2)
    b02 = B0(p22, m22, m32, mu2)
    b01 = B0(p12, m12, m22, mu2)
    triangle = C0(p12, p22, p32, m12, m22, m32, mu2)
    projection1 = 0.5 * (b03 - b02 + c1 * triangle)
    projection2 = 0.5 * (b01 - b03 + c2 * triangle)
    p1sq, p2sq = complex(p12), complex(p22)
    return {
        "C1": (p2sq * projection1 - dot * projection2) * (1 / gram),
        "C2": (p1sq * projection2 - dot * projection1) * (1 / gram),
    }


def reduce_C00(
    p12=None, p22=None, p32=None, m12=None, m22=None, m32=None, mu2=None, d=None
) -> sp.Expr:
    """Exact-d Feynman-parameter representation of the metric coefficient C00.

    The unevaluated integral intentionally retains d=4-2*eps and its 1/eps_bar
    factor; expanding 1/d before pole multiplication would discard a rational term.
    """
    x, y = sp.symbols("x y", nonnegative=True)
    p1, p2, p3 = (
        _sym(value, name)
        for value, name in (
            (p12, "p12"),
            (p22, "p22"),
            (p32, "p32"),
        )
    )
    m1, m2, m3 = (
        _sym(value, name)
        for value, name in (
            (m12, "m12"),
            (m22, "m22"),
            (m32, "m32"),
        )
    )
    scale = _sym(mu2, "mu2")
    dimension = _sym(d, "d") if d is not None else 4 - 2 * sp.Symbol("eps")
    eps = sp.Symbol("eps")
    eta = sp.Symbol("i0", positive=True)
    z = 1 - x - y
    delta = x * m1 + y * m2 + z * m3 - x * y * p1 - y * z * p2 - z * x * p3 - sp.I * eta
    integrand = 2 * (1 / eps - sp.Rational(1, 2) - sp.log(delta / scale)) / dimension
    return sp.Integral(integrand, (y, 0, 1 - x), (x, 0, 1))
