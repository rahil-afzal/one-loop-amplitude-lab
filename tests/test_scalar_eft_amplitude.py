import json
from types import SimpleNamespace

import pytest

from amplitude_lab.cli import main
from amplitude_lab.workflows.autonomous import _scalar_eft_plan, _step_nodes
from amplitude_lab.workflows.checks.base import CheckContext
from amplitude_lab.workflows.checks.scalar_eft_amplitude import (
    check_amplitude_rg_invariance,
    check_crossing_A1,
    check_crossing_A12,
    check_dimensional_consistency,
    check_intermediate_consistency,
)
from amplitude_lab.workflows.profile import load_profile
from amplitude_lab.workflows.task import Task


def _a1_amplitudes():
    channel = (
        "x**2*(-log(-x/mu2)*(c12_6**2/2+2*c12_4*c12_su_8/3"
        "+c12_4*c12_t_8+5*c1_4*c1_8/3)+(c12_6**2"
        "+13*c12_4*c12_su_8/9+2*c12_4*c12_t_8"
        "+31*c1_4*c1_8/9))"
    )
    return {
        "A1_4": (
            "c1_4+(c1_4**2+c12_4**2)/(32*pi**2)*"
            "(-log(-s/mu2)-log(-t/mu2)-log(-u/mu2)+6)"
        ),
        "A1_6": (
            "c12_4*c12_6/(16*pi**2)*"
            "(-s*log(-s/mu2)-t*log(-t/mu2)-u*log(-u/mu2))"
        ),
        "A1_8": (
            "c1_8*(s**2+t**2+u**2)+1/(16*pi**2)*("
            + channel.replace("x", "s")
            + "+"
            + channel.replace("x", "t")
            + "+"
            + channel.replace("x", "u")
            + ")"
        ),
        "beta1_4": "-3*(c1_4**2+c12_4**2)/(16*pi**2)",
        "beta1_8": (
            "-(4*c12_4*c12_su_8/3+2*c12_4*c12_t_8"
            "+10*c1_4*c1_8/3+c12_6**2)/(16*pi**2)"
        ),
    }


def _a12_amplitudes():
    common = "(c1_4+c2_4)"
    su = "c12_su_8"
    ct = "c12_t_8"
    c6 = "c12_6"
    x_terms = []
    for x in ("s", "u"):
        x_terms.append(
            f"{x}**2*(-log(-{x}/mu2)*(8*c12_4*{su}/3+2*c12_4*{ct}/3"
            f"+{c6}**2/3)+49*c12_4*{su}/9+13*c12_4*{ct}/9"
            f"+13*{c6}**2/18)"
            f"+{x}*t*{c6}**2*(-log(-{x}/mu2)/6+8/3)"
        )
    t_term = (
        "t**2*(-log(-t/mu2)*("
        f"{common}*{su}/3+{common}*{ct}/2"
        "+5*c12_4*(c1_8+c2_8)/6)"
        f"+13*{common}*{su}/18+{common}*{ct}"
        "+31*c12_4*(c1_8+c2_8)/18)"
    )
    return {
        "A12_4": (
            "c12_4+c12_4**2/(16*pi**2)*"
            "(-log(-s/mu2)-log(-u/mu2)+4)"
            f"+{common}*c12_4/(32*pi**2)*(-log(-t/mu2)+2)"
        ),
        "A12_6": (
            "c12_6*t+1/(16*pi**2)*("
            "c12_4*c12_6*(s*log(-s/mu2)+u*log(-u/mu2)+2*t)"
            f"+{common}*c12_6*(-t*log(-t/mu2)/2+t))"
        ),
        "A12_8": (
            f"{su}*(s**2+u**2)+{ct}*t**2+1/(16*pi**2)*("
            + "+".join(x_terms)
            + "+"
            + t_term
            + ")"
        ),
        "beta12_4": "-c12_4*(c1_4+c2_4+4*c12_4)/(16*pi**2)",
        "beta12_6": "-c12_6*(c1_4+c2_4+2*c12_4)/(16*pi**2)",
        "beta12_su_8": (
            "-(16*c12_4*c12_su_8/3+4*c12_4*c12_t_8/3"
            "+2*c12_6**2/3)/(16*pi**2)"
        ),
        "beta12_t_8": (
            "-(2*(c1_4+c2_4)*c12_su_8/3+(c1_4+c2_4)*c12_t_8"
            "+5*c12_4*(c1_8+c2_8)/3-c12_6**2/3)/(16*pi**2)"
        ),
    }


def _all_amplitudes():
    return {**_a1_amplitudes(), **_a12_amplitudes()}


def _context(expressions, selected="both"):
    proposal = "Derivation.\n```checkpoint\n"
    proposal += json.dumps({"expressions": expressions})
    proposal += "\n```"
    profile = SimpleNamespace(conventions={"selected_channel": selected})
    return CheckContext(profile, proposal, None, "", conventions={"selected_channel": selected})


def test_channel_aliases_build_exact_selected_phase_dags():
    cases = (
        ("both", ("eft_basis_and_lagrangian", "one_loop_amplitude_A1", "one_loop_amplitude_A12"), 7),
        ("A1", ("eft_basis_and_lagrangian", "one_loop_amplitude_A1"), 4),
        ("phi1phi2", ("eft_basis_and_lagrangian", "one_loop_amplitude_A12"), 4),
    )
    for channel, expected_phases, expected_nodes in cases:
        task = Task.load("scalar_eft_one_loop_amplitudes", channel=channel)
        profile = load_profile(task)
        assert profile is not None
        assert profile.canonical_substeps == expected_phases
        plan = _scalar_eft_plan(profile)
        assert tuple(step.id for step in plan) == expected_phases
        nodes = _step_nodes(plan)
        assert len(nodes) == expected_nodes
        assert {node["step_id"] for node in nodes} == set(expected_phases)
        assert {
            node["substep_id"]
            for node in nodes
            if node["consensus"]
        } == ({"A1_dim8", "A12_dim8"} & {node["substep_id"] for node in nodes})
        assert task.run_name == f"scalar_eft_amplitudes_{task.channel}"


def test_cli_channel_alias_default_and_invalid_choice(monkeypatch, capsys):
    import amplitude_lab.cli as cli

    captured = []

    class FakeRouter:
        def __init__(self, _config):
            pass

        def discover_and_resolve_models(self, strict=False):
            return {}

        def close(self):
            pass

    monkeypatch.setattr(cli, "ModelRouter", FakeRouter)
    monkeypatch.setattr(
        cli,
        "run_autonomous_derivation",
        lambda task, *_args, **_kwargs: (
            captured.append(task) or SimpleNamespace(status="completed_verified", run_dir="")
        ),
    )
    assert main(
        ["derive", "--task", "scalar_eft_one_loop_amplitudes", "--jsonl-events"]
    ) == 0
    assert captured[-1].channel == "both"
    assert captured[-1].run_name == "scalar_eft_amplitudes_both"
    assert main(
        [
            "derive",
            "--task",
            "scalar_eft_one_loop_amplitudes",
            "--channel",
            "1",
            "--jsonl-events",
        ]
    ) == 0
    assert captured[-1].channel == "A1"
    with pytest.raises(SystemExit) as exc:
        main(
            [
                "derive",
                "--task",
                "scalar_eft_one_loop_amplitudes",
                "--channel",
                "invalid",
            ]
        )
    assert exc.value.code == 2
    assert "invalid" in capsys.readouterr().err


def test_all_five_amplitude_checkers_accept_paper_equations():
    context = _context(_all_amplitudes())
    results = (
        check_crossing_A1({}, context)
        + check_crossing_A12({}, context)
        + check_amplitude_rg_invariance({}, context)
        + check_dimensional_consistency({}, context)
        + check_intermediate_consistency({}, context)
    )
    failures = [f"{result.name}: {result.message}" for result in results if not result.passed]
    assert failures == []


def test_crossing_checks_report_perturbed_channel_structures():
    expressions = _all_amplitudes()
    expressions["A1_8"] += "+c1_8*s**2"
    expressions["A12_8"] += "+c12_t_8*s*t"
    results = check_crossing_A1({}, _context(expressions))
    assert any(not item.passed and item.name == "crossing_A1_8" for item in results)
    results = check_crossing_A12({}, _context(expressions))
    assert any(not item.passed and item.name == "crossing_A12_8" for item in results)


def test_rg_check_reports_wrong_log_sign_and_beta_coefficient():
    expressions = _all_amplitudes()
    expressions["A12_8"] = expressions["A12_8"].replace(
        "-log(-s/mu2)/6", "+log(-s/mu2)/6"
    )
    results = check_amplitude_rg_invariance({}, _context(expressions))
    assert any(not item.passed and item.name == "rg_A12_8" for item in results)

    expressions = _all_amplitudes()
    expressions["beta12_t_8"] = expressions["beta12_t_8"].replace(
        "5*c12_4*(c1_8+c2_8)/3", "4*c12_4*(c1_8+c2_8)/3"
    )
    results = check_amplitude_rg_invariance({}, _context(expressions))
    assert any(not item.passed and item.name == "rg_beta12_t_8" for item in results)


def test_dimensional_checker_reports_mismatched_coefficient_scaling():
    expressions = _all_amplitudes()
    expressions["A1_8"] += "+c1_4*s**2"
    results = check_dimensional_consistency({}, _context(expressions))
    assert any(not item.passed and item.name == "dimension_A1_8" for item in results)


def test_intermediate_checker_checks_component_sum_and_uv_pole():
    expressions = {
        "A1_4": "c1_4",
        "tree": "c1_4",
        "loop_s": "0",
        "loop_t": "0",
        "loop_u": "0",
        "counterterm_msbar": "0",
        "uv_pole_bare": "s",
        "counterterm_uv_pole": "-s",
    }
    results = check_intermediate_consistency({}, _context(expressions))
    assert results
    assert all(item.passed for item in results)

    expressions["loop_s"] = "1"
    expressions["counterterm_uv_pole"] = "s"
    results = check_intermediate_consistency({}, _context(expressions))
    assert any(not item.passed and item.name == "intermediate_A1_4" for item in results)
    assert any(not item.passed and item.name == "intermediate_uv_pole" for item in results)


def test_amplitude_checkers_skip_unselected_channel():
    results = check_crossing_A12({}, _context(_a1_amplitudes(), selected="A1"))
    assert len(results) == 1
    assert results[0].status == "skipped"


def test_intermediate_checker_skips_when_optional_keys_absent():
    results = check_intermediate_consistency({}, _context({"A1_4": "c1_4"}))
    assert len(results) == 1
    assert results[0].name == "intermediate_consistency"
    assert results[0].status == "skipped"
    assert results[0].passed is True


def test_intermediate_checker_scopes_component_sum_to_active_target_only():
    expressions = {
        "A1_4": "c1_4",
        "A12_4": "0",
        "tree": "c1_4",
        "loop_s": "0",
        "loop_t": "0",
        "loop_u": "0",
        "counterterm_msbar": "0",
    }
    context = _context(expressions, selected="both")
    results = check_intermediate_consistency({"A1_4": "c1_4"}, context)
    assert [result.name for result in results] == ["intermediate_A1_4"]
    assert all(result.passed for result in results)
