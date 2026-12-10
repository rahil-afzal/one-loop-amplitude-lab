"""Scalar one-loop master integrals in the repository's MSbar bubble convention.

The loop factor 1/(16*pi**2) is not included. The UV pole is the coefficient of
1/eps_bar, where eps_bar includes the usual MSbar constants. For massless B0 this
normalization gives pole1=1 and finite=2-log((-p2-i0)/mu2), exactly as bubble.py.
"""

from __future__ import annotations

import cmath
import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache

import mpmath as mp


@dataclass(frozen=True)
class LaurentSeries:
    pole2: complex = 0j
    pole1: complex = 0j
    finite: complex = 0j
    order1: complex = 0j

    @staticmethod
    def _coerce(value):
        if isinstance(value, LaurentSeries):
            return value
        if isinstance(value, int | float | complex):
            return LaurentSeries(finite=complex(value))
        return NotImplemented

    def __add__(self, other):
        other = self._coerce(other)
        if other is NotImplemented:
            return NotImplemented
        return LaurentSeries(
            self.pole2 + other.pole2,
            self.pole1 + other.pole1,
            self.finite + other.finite,
            self.order1 + other.order1,
        )

    __radd__ = __add__

    def __sub__(self, other):
        other = self._coerce(other)
        if other is NotImplemented:
            return NotImplemented
        return LaurentSeries(
            self.pole2 - other.pole2,
            self.pole1 - other.pole1,
            self.finite - other.finite,
            self.order1 - other.order1,
        )

    def __rsub__(self, other):
        other = self._coerce(other)
        if other is NotImplemented:
            return NotImplemented
        return other - self

    def __neg__(self):
        return LaurentSeries(-self.pole2, -self.pole1, -self.finite, -self.order1)

    def __pos__(self):
        return self

    def __mul__(self, other):
        other = self._coerce(other)
        if other is NotImplemented:
            return NotImplemented
        left = {-2: self.pole2, -1: self.pole1, 0: self.finite, 1: self.order1}
        right = {-2: other.pole2, -1: other.pole1, 0: other.finite, 1: other.order1}
        product = {}
        for left_power, left_value in left.items():
            for right_power, right_value in right.items():
                power = left_power + right_power
                product[power] = product.get(power, 0j) + left_value * right_value
        if any(product.get(power, 0j) != 0 for power in (-4, -3)):
            raise ArithmeticError(
                "Laurent product exceeds the supported eps^-2 through eps^1 range"
            )
        return LaurentSeries(
            product.get(-2, 0j),
            product.get(-1, 0j),
            product.get(0, 0j),
            product.get(1, 0j),
        )

    __rmul__ = __mul__

    def __truediv__(self, other):
        if isinstance(other, int | float | complex):
            if other == 0:
                raise ZeroDivisionError("division by zero")
            return LaurentSeries(
                self.pole2 / other,
                self.pole1 / other,
                self.finite / other,
                self.order1 / other,
            )
        other = self._coerce(other)
        if other is NotImplemented:
            return NotImplemented
        numerator = {-2: self.pole2, -1: self.pole1, 0: self.finite, 1: self.order1}
        denominator = {-2: other.pole2, -1: other.pole1, 0: other.finite, 1: other.order1}
        denominator_lead = next(
            (power for power in (-2, -1, 0, 1) if denominator[power] != 0), None
        )
        if denominator_lead is None:
            raise ZeroDivisionError("division by the zero Laurent series")
        numerator_lead = next((power for power in (-2, -1, 0, 1) if numerator[power] != 0), None)
        if numerator_lead is None:
            return LaurentSeries()
        quotient_lead = numerator_lead - denominator_lead
        if quotient_lead < -2 or quotient_lead > 1:
            raise ArithmeticError(
                "Laurent quotient exceeds the supported eps^-2 through eps^1 range"
            )

        quotient = {}
        for quotient_power in range(quotient_lead, 2):
            total_power = quotient_power + denominator_lead
            known = sum(
                coefficient * quotient.get(total_power - power, 0j)
                for power, coefficient in denominator.items()
                if power > denominator_lead
            )
            quotient[quotient_power] = (numerator.get(total_power, 0j) - known) / denominator[
                denominator_lead
            ]
        return LaurentSeries(
            quotient.get(-2, 0j),
            quotient.get(-1, 0j),
            quotient.get(0, 0j),
            quotient.get(1, 0j),
        )

    def __rtruediv__(self, other):
        other = self._coerce(other)
        if other is NotImplemented:
            return NotImplemented
        return other / self


def _validate_mu2(mu2: float) -> None:
    if not math.isfinite(float(mu2)) or float(mu2) <= 0:
        raise ValueError("mu2 must be finite and positive")


def _log_minus(value: complex, mu2: float) -> complex:
    z = complex(value)
    if z.imag == 0 and z.real > 0:
        return complex(math.log(z.real / mu2), -math.pi)
    return cmath.log(-z / mu2)


def _li2_upper(value: complex) -> complex:
    z = complex(value)
    if z.imag == 0 and z.real > 1:
        z = complex(z.real, 1e-40)
    return complex(mp.polylog(2, z))


@lru_cache(maxsize=1)
def _unit_gauss_legendre(order: int) -> tuple[tuple[float, float], ...]:
    """Gauss-Legendre nodes and weights mapped from [-1, 1] to [0, 1]."""
    rows = []
    for index in range(1, order + 1):
        root = math.cos(math.pi * (index - 0.25) / (order + 0.5))
        for _ in range(32):
            p0, p1 = 1.0, root
            for degree in range(2, order + 1):
                p0, p1 = p1, ((2 * degree - 1) * root * p1 - (degree - 1) * p0) / degree
            derivative = order * (root * p1 - p0) / (root * root - 1)
            update = p1 / derivative
            root -= update
            if abs(update) < 1e-15:
                break
        weight = 2 / ((1 - root * root) * derivative * derivative)
        rows.append(((root + 1) / 2, weight / 2))
    return tuple(sorted(rows))


def _triangle_parameter_integral(p: tuple[complex, ...], masses: tuple[complex, ...]) -> complex:
    with mp.workdps(40):
        p1, p2, p3 = (mp.mpc(value) for value in p)
        m1, m2, m3 = (mp.mpc(value) for value in masses)
        scale = max(1.0, *(abs(value) for value in (*p, *masses)))
        eta = mp.mpf("1e-25") * scale
        total = mp.mpc(0)
        nodes = _unit_gauss_legendre(32)
        for x, wx in nodes:
            for v, wv in nodes:
                y = (1 - x) * v
                z = (1 - x) * (1 - v)
                delta = x * m1 + y * m2 + z * m3 - x * y * p1 - y * z * p2 - z * x * p3 - 1j * eta
                total += wx * wv * (1 - x) * (-1 / delta)
        return complex(total)


def _box_parameter_integral(
    s: complex,
    t: complex,
    p: tuple[complex, ...],
    masses: tuple[complex, ...],
) -> complex:
    with mp.workdps(40):
        s_mp, t_mp = mp.mpc(s), mp.mpc(t)
        p1, p2, p3, p4 = (mp.mpc(value) for value in p)
        m1, m2, m3, m4 = (mp.mpc(value) for value in masses)
        scale = max(1.0, *(abs(value) for value in (s, t, *p, *masses)))
        eta = mp.mpf("1e-25") * scale
        total = mp.mpc(0)
        nodes = _unit_gauss_legendre(16)
        for x1, w1 in nodes:
            for v, wv in nodes:
                x2 = (1 - x1) * v
                for w, ww in nodes:
                    x3 = (1 - x1) * (1 - v) * w
                    x4 = (1 - x1) * (1 - v) * (1 - w)
                    delta = (
                        x1 * m1
                        + x2 * m2
                        + x3 * m3
                        + x4 * m4
                        - x1 * x2 * p1
                        - x2 * x3 * p2
                        - x3 * x4 * p3
                        - x4 * x1 * p4
                        - x1 * x3 * s_mp
                        - x2 * x4 * t_mp
                        - 1j * eta
                    )
                    jacobian = (1 - x1) ** 2 * (1 - v)
                    total += w1 * wv * ww * jacobian / (delta * delta)
        return complex(total)


def _master_call(
    function: Callable, mu2: float, args: tuple, arities: tuple[int, ...]
) -> LaurentSeries:
    if len(args) == max(arities):
        return function(*args)
    return function(*args, mu2)


def master_function_map(mu2: float = 1.0) -> dict[str, tuple[Callable, tuple[int, ...]]]:
    """Safe evaluator map; masters accept their explicit mu2 argument or this bound default."""
    _validate_mu2(mu2)

    def full(function, arities):
        return (
            lambda *args: _master_call(function, mu2, args, arities),
            arities,
        )

    def component(function, attribute, arities):
        def evaluate(*args):
            return getattr(_master_call(function, mu2, args, arities), attribute)

        return evaluate, arities

    mapping = {
        "A0": full(A0, (1, 2)),
        "B0": full(B0, (3, 4)),
        "C0": full(C0, (6, 7)),
        "D0": full(D0, (10, 11)),
    }
    for name, function, arities, parts in (
        ("A0", A0, (1, 2), {"pole1": "pole1", "fin": "finite"}),
        ("B0", B0, (3, 4), {"pole1": "pole1", "fin": "finite"}),
        ("C0", C0, (6, 7), {"pole2": "pole2", "pole1": "pole1", "fin": "finite"}),
        ("D0", D0, (10, 11), {"pole2": "pole2", "pole1": "pole1", "fin": "finite"}),
    ):
        for suffix, attribute in parts.items():
            mapping[f"{name}_{suffix}"] = component(function, attribute, arities)
    return mapping


def A0(m2: complex, mu2: float = 1.0) -> LaurentSeries:
    """Massive tadpole: m2*(1/eps_bar + 1 - log(m2/mu2)); A0(0)=0."""
    _validate_mu2(mu2)
    mass2 = complex(m2)
    if mass2 == 0:
        return LaurentSeries()
    return LaurentSeries(pole1=mass2, finite=mass2 * (1 - cmath.log(mass2 / mu2)))


def _roots_for_bubble(p2: float, m12: float, m22: float) -> list[float]:
    # D(x) = m12 + (m22-m12-p2)*x + p2*x*x.
    if p2 == 0:
        slope = m22 - m12
        return [-m12 / slope] if slope else []
    b = m22 - m12 - p2
    disc = b * b - 4 * p2 * m12
    if disc < 0:
        return []
    root = math.sqrt(max(0.0, disc))
    return sorted(x for x in ((-b - root) / (2 * p2), (-b + root) / (2 * p2)) if 0 < x < 1)


def B0(p2: complex, m12: complex, m22: complex, mu2: float = 1.0) -> LaurentSeries:
    """General scalar bubble with causal p2+i0 continuation and UV pole 1/eps_bar."""
    _validate_mu2(mu2)
    p2c, m1, m2 = complex(p2), complex(m12), complex(m22)
    if p2c == 0 and m1 == 0 and m2 == 0:
        raise ValueError("scaleless B0(0,0,0) has cancelling UV and IR poles")

    with mp.workdps(50):
        scale = mp.mpf(mu2)
        boundary_tolerance = 1e-10 * max(1.0, abs(p2c.real), abs(m1.real), abs(m2.real))
        if abs(p2c.imag) <= boundary_tolerance and m1.imag == 0 and m2.imag == 0:
            p, a, b = float(p2c.real), float(m1.real), float(m2.real)

            def denominator(x):
                return a + (b - a - p) * x + p * x * x

            roots = _roots_for_bubble(p, a, b)
            cuts = [0.0, *roots, 1.0]
            real_part = mp.mpf("0")
            for lo, hi in zip(cuts[:-1], cuts[1:], strict=True):
                real_part -= mp.quad(lambda x: mp.log(abs(denominator(x)) / scale), [lo, hi])
            intervals = list(zip(cuts[:-1], cuts[1:], strict=True))
            midpoints = [(lo + hi) / 2 for lo, hi in intervals]
            causal_side = 1 if p2c.imag >= 0 else -1
            imag_part = (
                causal_side
                * math.pi
                * sum(
                    hi - lo
                    for (lo, hi), mid in zip(intervals, midpoints, strict=True)
                    if denominator(mid) < 0
                )
            )
            finite = complex(real_part, imag_part)
        else:
            p, a, b = mp.mpc(p2c), mp.mpc(m1), mp.mpc(m2)
            eta = mp.mpf("1e-40") * max(1, abs(p), abs(a), abs(b))

            def integrand(x):
                delta = (1 - x) * a + x * b - x * (1 - x) * (p + 1j * eta)
                return -mp.log(delta / scale)

            finite = complex(mp.quad(integrand, [0, 0.5, 1]))
        return LaurentSeries(pole1=1.0, finite=finite)


def _massless_triangle_one_mass(p2: complex, mu2: float) -> LaurentSeries:
    if p2 == 0:
        raise ValueError("massless one-mass triangle requires a nonzero invariant")
    log_scale = cmath.log(mu2 / (-complex(p2) - 1e-40j))
    return LaurentSeries(
        pole2=1 / complex(p2),
        pole1=log_scale / complex(p2),
        finite=(0.5 * log_scale**2 - math.pi**2 / 12) / complex(p2),
    )


def _massless_triangle_two_mass(p2: complex, p3: complex, mu2: float) -> LaurentSeries:
    if p2 == p3:
        # The equal-invariant limit is continuous and has a single infrared pole.
        log_scale = cmath.log(mu2 / (-complex(p2) - 1e-40j))
        return LaurentSeries(pole1=-1 / complex(p2), finite=-log_scale / complex(p2))

    def regularized(eps):
        eta = mp.mpf("1e-40")
        a = mp.mpc(p2) + 1j * eta
        b = mp.mpc(p3) + 1j * eta
        mu = mp.mpf(mu2)
        prefactor = (
            -(mu**eps)
            * mp.gamma(1 + eps)
            * mp.gamma(-eps)
            * mp.gamma(1 - eps)
            / mp.gamma(1 - 2 * eps)
        )
        divided_difference = (mp.power(-a, -eps) - mp.power(-b, -eps)) / (eps * (a - b))
        return eps * prefactor * divided_difference

    with mp.workdps(70):
        pole1 = complex(regularized(mp.mpf("1e-25")))
        finite = complex(mp.diff(regularized, 0))
    return LaurentSeries(pole1=pole1, finite=finite)


def C0(
    p12: complex,
    p22: complex,
    p32: complex,
    m12: complex,
    m22: complex,
    m32: complex,
    mu2: float = 1.0,
) -> LaurentSeries:
    """Triangle master; analytic massless IR cases, otherwise parameter quadrature."""
    _validate_mu2(mu2)
    p = tuple(complex(v) for v in (p12, p22, p32))
    masses = tuple(complex(v) for v in (m12, m22, m32))
    if masses == (0j, 0j, 0j):
        zero_indices = [i for i, value in enumerate(p) if value == 0]
        if len(zero_indices) == 3:
            raise ValueError("scaleless massless C0 has cancelling infrared singularities")
        if len(zero_indices) == 2:
            invariant = next(value for value in p if value != 0)
            return _massless_triangle_one_mass(invariant, mu2)
        if len(zero_indices) == 1:
            nonzero = [value for value in p if value != 0]
            return _massless_triangle_two_mass(nonzero[0], nonzero[1], mu2)
    elif any(mass == 0 for mass in masses) and any(value == 0 for value in p):
        raise NotImplementedError(
            "C0 with mixed internal masses and an on-shell external leg may be IR divergent"
        )

    return LaurentSeries(finite=_triangle_parameter_integral(p, masses))


def D0(
    s: complex,
    t: complex,
    p12: complex,
    p22: complex,
    p32: complex,
    p42: complex,
    m12: complex,
    m22: complex,
    m32: complex,
    m42: complex,
    mu2: float = 1.0,
) -> LaurentSeries:
    """Massless IR boxes or numerically integrated IR-finite massive boxes."""
    _validate_mu2(mu2)
    invariants = tuple(complex(v) for v in (s, t, p12, p22, p32, p42))
    masses = tuple(complex(v) for v in (m12, m22, m32, m42))
    external_zero = [value == 0 for value in invariants[2:]]
    all_internal_massless = all(mass == 0 for mass in masses)
    if all_internal_massless and sum(not value for value in external_zero) <= 1:
        if s == 0 or t == 0:
            raise ValueError("massless box channel invariants s and t must be nonzero")
        ls = cmath.log(mu2 / (-complex(s) - 1e-40j))
        lt = cmath.log(mu2 / (-complex(t) - 1e-40j))
        st = complex(s) * complex(t)
        if all(external_zero):
            return LaurentSeries(
                pole2=4 / st,
                pole1=2 * (ls + lt) / st,
                finite=(2 * ls * lt - math.pi**2) / st,
            )
        mass2 = next(value for value in invariants[2:] if value != 0)
        lm = cmath.log(mu2 / (-mass2 - 1e-40j))
        dilog_s = _li2_upper(1 - complex(mass2) / complex(s))
        dilog_t = _li2_upper(1 - complex(mass2) / complex(t))
        return LaurentSeries(
            pole2=2 / st,
            pole1=2 * (ls + lt - lm) / st,
            finite=2 / st * (ls * lt - 0.5 * lm**2 - dilog_s - dilog_t - math.pi**2 / 6),
        )

    partially_massless = any(mass == 0 for mass in masses) and not all_internal_massless
    has_on_shell_leg = any(external_zero)
    if partially_massless and has_on_shell_leg:
        raise NotImplementedError(
            "D0 with mixed internal masses and on-shell external legs may have an "
            "unhandled IR divergence"
        )
    if all_internal_massless and has_on_shell_leg:
        raise NotImplementedError(
            "D0 with massless internal lines and multiple off-shell legs is not "
            "analytically implemented"
        )

    return LaurentSeries(
        finite=_box_parameter_integral(
            complex(s),
            complex(t),
            tuple(complex(value) for value in invariants[2:]),
            masses,
        )
    )
