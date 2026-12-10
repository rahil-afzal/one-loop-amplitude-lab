from types import SimpleNamespace

from amplitude_lab.integrals import master_function_map
from amplitude_lab.workflows.checks.base import CheckContext, register, run_checks
from amplitude_lab.workflows.checks.one_loop import (
    one_loop_crossing,
    one_loop_invariants,
    one_loop_mass_dimension,
    one_loop_optical,
    one_loop_rg,
    one_loop_uv_cancel,
    one_loop_ward,
    one_loop_xi_independence,
    qed_vacpop_optical,
)
from amplitude_lab.workflows.profile import load_profile
from amplitude_lab.workflows.task import Task


def context(
    *,
    output_target="renormalized_1loop",
    mass_dimension=0,
    crossing="none",
    mandelstam_sum="0",
    renormalization_scheme="MSbar",
    proposal="",
    cut_threshold="2*sqrt(m2)",
    masses=None,
    allowed_symbols=(),
    particles=(),
    identical_final_factor=1,
):
    profile = SimpleNamespace(
        output_target=output_target,
        mass_dimension=mass_dimension,
        crossing=crossing,
        mandelstam_sum=mandelstam_sum,
        renormalization_scheme=renormalization_scheme,
        cut_threshold=cut_threshold,
        masses=masses or {},
        allowed_symbols=allowed_symbols,
        particles=particles,
        identical_final_factor=identical_final_factor,
    )
    return CheckContext(profile, proposal, None, "")


def result(checks):
    return checks[0]


def test_uv_pole_cancellation_passes_and_fails():
    good = {
        "M1_bare_pole1": "e**2",
        "M1_ct_pole1": "-e**2",
    }
    bad = {**good, "M1_ct_pole1": "e**2"}
    assert result(one_loop_uv_cancel(good, context())).passed
    assert not result(one_loop_uv_cancel(bad, context())).passed


def test_ward_uses_a_nontrivial_contracted_expression():
    good = {"WARD_EXPR": "q2-q2"}
    bad = {"WARD_EXPR": "q2"}
    assert result(one_loop_ward(good, context())).passed
    assert not result(one_loop_ward(bad, context())).passed
    assert not result(one_loop_ward({"WARD_EXPR": "0"}, context())).passed
    assert not result(one_loop_ward({"WARD": "0"}, context())).passed


def test_xi_independence_passes_and_detects_gauge_dependence():
    assert result(one_loop_xi_independence({"Pi_ren_fin": "xi/xi"}, context())).passed
    assert not result(one_loop_xi_independence({"Pi_ren_fin": "xi"}, context())).passed


def test_mass_dimension_passes_and_fails():
    assert result(
        one_loop_mass_dimension({"M1_ren_fin": "s/mu2"}, context(mass_dimension=0))
    ).passed
    assert not result(
        one_loop_mass_dimension({"M1_ren_fin": "s"}, context(mass_dimension=0))
    ).passed
    assert result(one_loop_mass_dimension({"M1_ren_fin": "s"}, context(mass_dimension=2))).passed


def test_crossing_on_off_axis_kinematics_passes_and_fails():
    ctx = context(crossing="s<->t", mandelstam_sum="0")
    assert result(one_loop_crossing({"M1_ren_fin": "s+t"}, ctx)).passed
    assert not result(one_loop_crossing({"M1_ren_fin": "s"}, ctx)).passed


def test_rg_derivative_passes_and_detects_scale_dependence():
    good = {
        "Pi_ren_fin": "0*log(mu2)",
        "beta_e": "0",
        "e_tree": "e**2",
    }
    bad = {**good, "Pi_ren_fin": "log(mu2)"}
    assert result(one_loop_rg(good, context())).passed
    assert not result(one_loop_rg(bad, context())).passed
    on_shell = context(renormalization_scheme="on_shell")
    assert result(one_loop_rg({"Pi_ren_fin": "e**2"}, on_shell)).passed
    assert not result(one_loop_rg({"Pi_ren_fin": "e**2*log(mu2)"}, on_shell)).passed


def test_vacuum_polarization_optical_cut_and_bad_discontinuity():
    expression = "B0(q2,m2,m2,mu2)"
    good = {"Pi_ren_fin": expression}
    bad = {"Pi_ren_fin": "0"}
    ctx = context(output_target="vacuum_polarization")
    assert result(one_loop_optical(good, ctx)).passed
    assert not result(one_loop_optical(bad, ctx)).passed
    reported_cut = {"Pi_imag": "e**2/(12*pi)*(1+2*m2/q2)*sqrt(1-4*m2/q2)"}
    assert result(qed_vacpop_optical(reported_cut, ctx)).passed
    assert not result(qed_vacpop_optical({"Pi_imag": "e**2"}, ctx)).passed
    assert not result(one_loop_optical(reported_cut, ctx)).passed


def test_scattering_optical_check_uses_euclidean_and_physical_regions():
    ctx = context(output_target="renormalized_1loop", cut_threshold="0")
    assert result(one_loop_optical({"M1_ren_fin": "log(-s)"}, ctx)).passed
    assert not result(one_loop_optical({"M1_ren_fin": "0"}, ctx)).passed


def test_composite_checker_runs_applicable_checks_only():
    ctx = context(output_target="vacuum_polarization")
    checks = one_loop_invariants({"WARD_EXPR": "q2-q2"}, ctx)
    assert result(checks).name == "one_loop_uv_cancel"
    assert any(item.name == "one_loop_ward" and item.passed for item in checks)
    assert any(item.name == "one_loop_optical" and not item.passed for item in checks)


def test_master_calls_are_wired_through_every_numerical_checker():
    expr = "B0(q2,m**2,m**2,mu2)"
    assert result(
        one_loop_uv_cancel(
            {
                "M1_bare_pole1": "B0_pole1(q2,m**2,m**2,mu2)",
                "M1_ct_pole1": "-B0_pole1(q2,m**2,m**2,mu2)",
            },
            context(),
        )
    ).passed
    assert not result(
        one_loop_uv_cancel(
            {
                "M1_bare_pole1": "B0_pole1(q2,m**2,m**2,mu2)",
                "M1_ct_pole1": "B0_pole1(q2,m**2,m**2,mu2)",
            },
            context(),
        )
    ).passed
    assert result(one_loop_mass_dimension({"M1_ren_fin": expr}, context())).passed
    assert not result(
        one_loop_mass_dimension(
            {"M1_ren_fin": "B0(q2,m**2,m**2,mu2)+m**2"},
            context(),
        )
    ).passed
    assert result(
        one_loop_ward(
            {"WARD_EXPR": "B0_fin(q2,m**2,m**2,mu2)-B0_fin(q2,m**2,m**2,mu2)"},
            context(),
        )
    ).passed
    assert not result(
        one_loop_ward(
            {"WARD_EXPR": "B0_fin(q2,m**2,m**2,mu2)"},
            context(),
        )
    ).passed
    assert result(
        one_loop_optical(
            {"Pi_ren_fin": "(1-2*eps)*B0(q2,m2,m2,mu2)"},
            context(output_target="vacuum_polarization"),
        )
    ).passed
    assert not result(
        one_loop_optical(
            {"Pi_ren_fin": "0"},
            context(output_target="vacuum_polarization"),
        )
    ).passed


def test_fail_closed_crossing_rg_optical_and_zero_invariants():
    unsupported = one_loop_crossing(
        {"M1_ren_fin": "s+t"},
        context(crossing="s<->q"),
    )[0]
    assert not unsupported.passed and "unsupported crossing" in unsupported.message

    missing_rg = one_loop_rg({"M1_ren_fin": "e**2"}, context())[0]
    assert not missing_rg.passed and "beta_*" in missing_rg.message
    missing_scale = one_loop_rg(
        {"M1_ren_fin": "e**2", "beta_e": "0", "e_tree": "e**2"},
        context(),
    )[0]
    assert not missing_scale.passed and "mu2" in missing_scale.message

    missing_optical = one_loop_optical(
        {},
        context(output_target="vacuum_polarization"),
    )[0]
    assert not missing_optical.passed and "missing full" in missing_optical.message
    missing_threshold = one_loop_optical(
        {"Pi_ren_fin": "B0(q2,m2,m2,mu2)"},
        context(output_target="vacuum_polarization", cut_threshold="", masses={}),
    )[0]
    assert (
        not missing_threshold.passed
        and "missing profile.cut_threshold" in missing_threshold.message
    )
    inferred_threshold = one_loop_optical(
        {"Pi_ren_fin": "B0(q2,m2,m2,mu2)"},
        context(
            output_target="vacuum_polarization",
            cut_threshold="",
            masses={"f": "m2"},
            particles=("gamma", "gamma"),
        ),
    )[0]
    assert inferred_threshold.passed

    zero = one_loop_invariants({}, context(output_target="spin_avg_M2"))
    assert any(item.name == "one_loop_invariants" and not item.passed for item in zero)


def test_run_checks_fails_when_all_configured_checks_are_skipped():
    @register("test_all_skipped")
    def all_skipped(_final, _ctx):
        from amplitude_lab.workflows.checks.base import CheckResult

        return [CheckResult("optional", False, "not applicable", status="skipped")]

    profile = SimpleNamespace(checker_ids=("test_all_skipped",))
    result = run_checks(profile, "", None)
    assert result["passed"] is False
    assert any(check["name"] == "no_checks_executed" for check in result["checks"])


def test_process_independent_two_body_optical_theorem_for_massless_and_massive_scalars():
    phi4 = load_profile(Task.load("phi4_dim4"))
    phi4_ctx = CheckContext(phi4, "", None, "")
    loop = "c4**2/(32*pi**2)*(6-log(-s/mu2)-log(-t/mu2)-log(-u/mu2))"
    assert result(one_loop_optical({"A_tree": "c4", "A_loop": loop}, phi4_ctx)).passed

    massive = load_profile(Task.load("massive_scalar_2to2"))
    massive_ctx = CheckContext(massive, "", None, "")
    massive_loop = "g**2/(32*pi**2)*B0(s,m**2,m**2,mu2)"
    assert result(one_loop_optical({"A_tree": "g", "A_loop": massive_loop}, massive_ctx)).passed

    for wrong in (
        f"-({loop})",
        f"2*({loop})",
        "c4**2/(32*pi**2)*(6-log(s/mu2)-log(-t/mu2)-log(-u/mu2))",
    ):
        assert not result(one_loop_optical({"A_tree": "c4", "A_loop": wrong}, phi4_ctx)).passed


def test_phi4_benchmark_passes_oracle_free_invariants():
    profile = load_profile(Task.load("phi4_dim4"))
    proposal = (
        "```final\n"
        "A_tree = c4\n"
        "A_loop = c4**2/(32*pi**2)*(6-log(-s/mu2)-log(-t/mu2)-log(-u/mu2))\n"
        "beta_c4 = -3*c4**2/(16*pi**2)\n"
        "```"
    )
    report = run_checks(profile, proposal, None)
    assert report["passed"] is True
    checks = {check["name"]: check for check in report["checks"]}
    for name in (
        "one_loop_mass_dimension",
        "one_loop_crossing",
        "one_loop_rg",
        "one_loop_optical",
    ):
        assert checks[name]["passed"] is True
    for name in ("one_loop_uv_cancel", "one_loop_ward", "one_loop_xi_independence"):
        assert checks[name]["status"] == "skipped"


def test_master_function_map_is_used_for_loop_calls_without_eval_errors():
    functions = master_function_map(1.0)
    assert functions["B0"][1] == (3, 4)
