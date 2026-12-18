from pathlib import Path

import pytest

from amplitude_lab.workflows import prompts
from amplitude_lab.workflows.autonomous import _planner_message
from amplitude_lab.workflows.plan_parse import PlanError
from amplitude_lab.workflows.profile import (
    TheoryProfile,
    build_notation_contract,
    classify_profile,
    load_profile,
)
from amplitude_lab.workflows.task import Task

TASKS = (
    "phi4_dim4",
    "qed_ee_mumu",
    "qed_compton",
    "qed_vacpop_dim4",
    "scalar_eft_one_loop_amplitudes",
)


def _profile(name):
    path = Path(prompts.__file__).resolve().parents[2] / "tasks" / name / "profile.json"
    return load_profile(Task(name, "x", profile_path=path))


class _Boom:
    def complete(self, *_a, **_k):
        raise AssertionError("LLM must not be called")


class _Fake:
    def __init__(self, text):
        self.text = text

    def complete(self, *_a, **_k):
        return self.text


def test_modules_per_task():
    assert _profile("phi4_dim4").modules == ("scalar_1loop",)
    assert _profile("qed_compton").modules == ("qed_tree", "gauge_ward")
    assert _profile("qed_ee_mumu").modules == ("qed_tree",)
    assert _profile("scalar_eft_one_loop_amplitudes").modules == ("scalar_eft_amplitude",)


def test_scalar_eft_profile_pins_amplitude_conventions_and_three_phases():
    profile = _profile("scalar_eft_one_loop_amplitudes")

    assert profile.canonical_substeps == (
        "eft_basis_and_lagrangian",
        "one_loop_amplitude_A1",
        "one_loop_amplitude_A12",
    )
    assert profile.conventions["MANDELSTAM"].endswith("s+t+u=0")
    assert profile.conventions["FIELD_CONTENT"].startswith("two massless real scalars")
    assert profile.checker_ids == (
        "check_crossing_A1",
        "check_crossing_A12",
        "check_amplitude_rg_invariance",
        "check_dimensional_consistency",
        "check_intermediate_consistency",
    )
    planner_prompt = _planner_message("planner", profile)
    assert "Required top-level phases, in order" in planner_prompt
    assert "Required canonical substeps" not in planner_prompt
    contract = build_notation_contract(profile)
    assert "RENORMALIZATION_SCHEME: overline-MS" in contract
    for removed in ("s0", "Phi", "Sigma", "UV_MODEL", "DISPERSION"):
        assert removed not in contract


def test_contract_deterministic_and_bounded():
    for name in ("qed_ee_mumu", "qed_compton"):
        p = _profile(name)
        text = build_notation_contract(p)
        assert text == build_notation_contract(p)
        assert len(text) <= 900
        assert "METRIC" in text and "AVERAGE" in text and "MOMENTA" in text
    assert "POL_SUM" in build_notation_contract(_profile("qed_compton"))
    assert "POL_SUM" not in build_notation_contract(_profile("qed_ee_mumu"))
    assert "e-(p1)+e+(p2)->mu-(p3)+mu+(p4)" in build_notation_contract(_profile("qed_ee_mumu"))
    assert "k1<->-k2" in build_notation_contract(_profile("qed_compton"))


def test_classify_regex_no_llm():
    p = classify_profile("Tree-level QED Compton scattering of an electron and photon", _Boom())
    assert p.external_gauge_bosons == ("gamma",)
    assert "ward_check" in p.canonical_substeps
    assert "to_mandelstam" in p.canonical_substeps
    ee = classify_profile("Tree-level QED electron positron to muon pair", _Boom())
    assert "to_mandelstam" in ee.canonical_substeps
    assert classify_profile("one-loop phi^4 scalar", _Boom()).modules == ("scalar_1loop",)


def test_classify_ambiguous_uses_llm():
    good = (
        '{"particles":["e-","gamma"],"loop_order":0,"gauge_group":"U(1)",'
        '"output_target":"spin_avg_M2"}'
    )
    assert classify_profile("something odd", _Fake(good)).has_external_gauge_boson
    with pytest.raises(PlanError):
        classify_profile("something odd", _Fake("not json"))


def test_prompt_budget_and_isolation():
    for name in TASKS[:1] + TASKS[1:]:
        p = _profile(name)
        for role in prompts.ROLES:
            assert len(prompts.assemble(role, p)) <= 4000
    for module in ("scalar_1loop", "qed_tree", "gauge_ward"):
        assert len(prompts._read(module)) <= 1200
    assert len(prompts._read("scalar_eft_amplitude")) <= 3000
    phi = prompts.assemble("derive", _profile("phi4_dim4"))
    assert "Ward" not in phi and "gamma^mu" not in phi
    qed = prompts.assemble("derive", _profile("qed_compton"))
    assert "MS-bar" not in qed and "mu^{2 eps}" not in qed


def test_profile_roundtrip():
    p = _profile("qed_compton")
    assert TheoryProfile.from_dict(p.to_dict()) == p


def test_vacuum_polarization_composes_one_loop_modules_and_locks_conventions():
    profile = _profile("qed_vacpop_dim4")
    assert profile.modules == (
        "dimreg_1loop",
        "dirac_d_dim",
        "pv_reduction",
        "renormalization",
        "gauge_ward",
    )
    assert profile.checker_ids == (
        "structural",
        "one_loop_invariants",
        "qed_vacpop_optical",
    )
    assert profile.substep_checkers["ward_check"] == ("one_loop_ward",)
    assert profile.substep_checkers["counterterms"] == ("one_loop_uv_cancel",)
    contract = build_notation_contract(profile)
    assert "d = 4 - 2*eps" in contract
    assert "mu^(2*eps)" in contract
    assert "MSbar" in contract
    assert "R_xi gauge" in contract
    assert "LAURENT_KEYS" in contract


def test_classifier_accepts_sun_one_loop_profiles():
    response = (
        '{"particles":["q","qbar"],"loop_order":1,"gauge_group":"SU(N)",'
        '"output_target":"renormalized_1loop"}'
    )
    profile = classify_profile("ambiguous gauge theory", _Fake(response))
    assert profile.modules == (
        "dimreg_1loop",
        "dirac_d_dim",
        "pv_reduction",
        "renormalization",
    )
    assert profile.checker_ids == ("structural", "one_loop_invariants")


def test_classifier_accepts_non_qed_couplings_and_external_gluons():
    response = (
        '{"particles":["q","qbar","g","g"],"loop_order":1,"gauge_group":"SU(N)",'
        '"output_target":"renormalized_1loop","coupling":"g"}'
    )
    profile = classify_profile("ambiguous gauge theory", _Fake(response))
    assert profile.external_gauge_bosons == ("g", "g")
    assert profile.final_keys[-1] == "beta_g"
    assert "gauge_ward" in profile.modules


def test_all_one_loop_prompt_fragments_assemble_without_changing_legacy_profiles():
    profile = _profile("qed_vacpop_dim4")
    for role in prompts.ROLES:
        assembled = prompts.assemble(role, profile)
        for module in ("dimreg_1loop", "dirac_d_dim", "pv_reduction", "renormalization"):
            assert prompts._module_section(module, role)
        assert len(assembled) <= 4000
    assert "mu^{2 eps}" not in prompts.assemble("derive", _profile("qed_compton"))


def test_massive_scalar_profile_has_general_two_body_threshold_metadata():
    profile = load_profile(Task.load("massive_scalar_2to2"))
    assert profile.output_target == "amplitude_A"
    assert profile.cut_threshold == "2*m"
    assert profile.identical_final_factor == 2
    assert profile.checker_ids == ("structural", "one_loop_invariants")
