import cmath
import math

import pytest
import sympy as sp

from amplitude_lab.integrals import (
    A0,
    B0,
    C0,
    D0,
    LaurentSeries,
    master_function_map,
    reduce_B00_B11,
    reduce_C00,
    reduce_C1_C2,
)
from amplitude_lab.integrals.bubble import bubble_analytic
from amplitude_lab.integrals.pv_reduce import qed_vacuum_polarization_ward_identity


def test_tadpole_laurent_parts_and_massless_limit():
    assert A0(0, 2) == A0(0)
    result = A0(4, 1)
    assert result.pole2 == 0
    assert result.pole1 == 4
    assert result.finite == pytest.approx(4 * (1 - math.log(4)))


def test_bubble_matches_existing_massless_convention_and_uv_pole():
    for p2 in (-3.0, 2.0):
        result = B0(p2, 0, 0, 1)
        assert result.pole1 == 1
        assert result.finite == pytest.approx(bubble_analytic(p2, 1))


def test_bubble_causal_threshold_cut_and_below_threshold_reality():
    below = B0(3.0, 1.0, 1.0, 1.0)
    assert below.finite.imag == pytest.approx(0.0, abs=1e-10)
    above = B0(5.0, 1.0, 1.0, 1.0)
    assert above.finite.imag == pytest.approx(math.pi * math.sqrt(1 - 4 / 5))


def test_unequal_and_single_mass_bubbles_are_finite_below_threshold():
    assert math.isfinite(B0(-2, 1, 0, 1).finite.real)
    assert math.isfinite(B0(-2, 1, 4, 1).finite.real)


def test_tensor_bubble_reduction_keeps_exact_d_and_is_transverse():
    d = sp.Symbol("d")
    reduction = reduce_B00_B11(sp.Symbol("p2"), sp.Symbol("m2"), sp.Symbol("m2"), d)
    assert any(value.has(d) for row in reduction.values() for value in row.values())
    assert qed_vacuum_polarization_ward_identity() == 0
    eps = sp.Symbol("eps")
    expanded = reduce_B00_B11(3, 1, 2, 4 - 2 * eps)["B00"]["A0_m12"] / eps
    assert sp.series(expanded, eps, 0, 1).removeO().has(sp.Rational(1, 27))


def test_triangle_reductions_return_scalar_masters_and_guard_gram_determinants():
    coefficients = reduce_C1_C2(1, -2, -1, 1, 1, 1)
    assert set(coefficients) == {"C1", "C2"}
    assert coefficients["C1"].pole1 == 0
    with pytest.raises(ValueError, match="Gram determinant"):
        reduce_C1_C2(1, 1, 4, 1, 1, 1)
    c00 = reduce_C00(1, -2, -1, 1, 1, 1)
    assert c00.has(sp.Symbol("eps"))
    assert c00.has(sp.Symbol("mu2"))


def test_massless_one_mass_triangle_has_expected_double_pole():
    result = C0(0, 0, -4, 0, 0, 0, 1)
    assert result.pole2 == pytest.approx(-0.25)
    assert result.pole1 == pytest.approx(cmath.log(0.25) / -4)
    assert math.isfinite(result.finite.real)


def test_massless_two_mass_triangle_has_single_pole():
    result = C0(0, -2, -3, 0, 0, 0, 1)
    assert result.pole2 == 0
    assert result.pole1 == pytest.approx(math.log(3 / 2))
    assert math.isfinite(result.finite.real)


def test_finite_equal_mass_triangle_matches_zero_momentum_benchmark():
    result = C0(0, 0, 0, 2, 2, 2, 1)
    assert result.pole2 == 0
    assert result.pole1 == 0
    assert result.finite.real == pytest.approx(-0.25)


def test_massless_box_zero_and_one_mass_pole_coefficients():
    zero_mass = D0(-2, -3, 0, 0, 0, 0, 0, 0, 0, 0, 1)
    assert zero_mass.pole2 == pytest.approx(4 / 6)
    assert math.isfinite(zero_mass.finite.real)
    one_mass = D0(-2, -3, -1, 0, 0, 0, 0, 0, 0, 0, 1)
    assert one_mass.pole2 == pytest.approx(2 / 6)
    assert math.isfinite(one_mass.pole1.real)


def test_laurent_arithmetic_retains_eps_times_poles_and_scalar_division():
    eps = LaurentSeries(order1=1)
    bubble = B0(-2, 1, 1)
    expanded = (1 - 2 * eps) * bubble
    assert expanded.finite == pytest.approx(bubble.finite - 2)
    assert (eps / eps).finite == pytest.approx(1)
    assert (LaurentSeries(pole1=2) / 2).pole1 == pytest.approx(1)


def test_general_massive_triangle_and_box_parameter_integrals():
    triangle = C0(0, 0, 0, 2, 2, 2)
    assert triangle.finite == pytest.approx(-0.25, abs=1e-8)
    box = D0(0, 0, 0, 0, 0, 0, 2, 2, 2, 2)
    assert box.finite == pytest.approx(1 / 24, abs=1e-8)
    with pytest.raises(NotImplementedError, match="mixed internal masses"):
        D0(-2, -3, 0, 0, 0, 0, 0, 1, 1, 1)


def test_master_function_map_accepts_bound_and_explicit_mu2():
    from amplitude_lab.workflows.checks.numeric_eval import eval_numeric

    funcs = master_function_map(3)
    env = {"q2": -2, "m": 1, "mu2": 3}
    assert eval_numeric("B0_pole1(q2,m**2,m**2,mu2)", env, funcs) == pytest.approx(1)
    assert eval_numeric("B0_pole1(q2,m**2,m**2)", env, funcs) == pytest.approx(1)
