import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import amplitude_lab.workflows.autonomous as autonomous
import amplitude_lab.workflows.reporting as reporting
from amplitude_lab.workflows.audit_format import decide, parse_audit
from amplitude_lab.workflows.autonomous import (
    AUDIT_SYSTEM,
    DERIVATION_SYSTEM,
    PlanError,
    _format_audit_response,
    _plan_overview,
    parse_plan,
    run_autonomous_derivation,
)
from amplitude_lab.workflows.llm import LLMError, ScriptedLLM
from amplitude_lab.workflows.profile import TheoryProfile, build_notation_contract
from amplitude_lab.workflows.task import Task

GOOD = (
    "Derivation and checks.\n"
    "```final\n"
    "A_tree = c4\n"
    "A_loop = c4**2/(32*pi**2) * "
    "(6 - log(-s/mu2) - log(-t/mu2) - log(-u/mu2))\n"
    "beta_c4 = -3*c4**2/(16*pi**2)\n"
    "```"
)
BAD = GOOD.replace("6 -", "3 -")


def plan(*rows):
    return json.dumps(
        {
            "interpretation": "The task requests a massless scalar 2-to-2 amplitude.",
            "lagrangian": "$\\mathcal{L}=\\frac12(\\partial\\phi)^2+\\frac{c_4}{4!}\\phi^4$",
            "strategy": (
                "Derive rules, enumerate contributing diagrams, then evaluate the amplitude."
            ),
            "assumptions": ["All external particles are on shell."],
            "steps": [
                {
                    "id": step_id,
                    "goal": (
                        f"Establish and justify the Lagrangian; {goal}"
                        if index == 0 and "lagrangian" not in goal.casefold()
                        else goal
                    ),
                    "depends_on": dependencies,
                }
                for index, (step_id, goal, dependencies) in enumerate(rows)
            ],
        }
    )


def nested_plan(*rows):
    return json.dumps(
        {
            "interpretation": "A nested checkpoint test.",
            "lagrangian": "$L = \\frac12(\\partial\\phi)^2$",
            "strategy": "Derive and audit each bounded substep.",
            "assumptions": [],
            "steps": [
                {
                    "id": step_id,
                    "goal": parent_goal,
                    "depends_on": parent_dependencies,
                    "substeps": substeps,
                }
                for step_id, parent_goal, parent_dependencies, substeps in rows
            ],
        }
    )


def audit(
    verdict="ACCEPT",
    target="final",
    diagnostic="The equations are consistent.",
    previous=None,
    *,
    category=None,
    faithfulness_label=None,
    contradiction_quote=None,
    insert_substep=None,
):
    if previous is None:
        previous = (
            [["B1", "RESOLVED", "corrected"]] if verdict == "ACCEPT" else []
        )
    payload = {
        "verdict": verdict,
        "faithfulness_label": 1 if faithfulness_label is None else faithfulness_label,
        "error_category": category,
        "contradiction_quote": contradiction_quote,
        "feedback": diagnostic if verdict == "REJECT" else "",
        "previous": previous,
        "invalidate": target,
    }
    if insert_substep is not None:
        payload["insert_substep"] = insert_substep
    return json.dumps(payload)


def execute(tmp_path, derivation_replies, audit_replies, retries=3, on_event=None):
    return run_autonomous_derivation(
        Task.load("phi4_dim4"),
        ScriptedLLM(derivation_replies),
        ScriptedLLM(audit_replies),
        runs_dir=tmp_path,
        max_step_retries=retries,
        on_event=on_event,
    )


def _unconfigured_profile_task(tmp_path):
    profile_path = tmp_path / "profile.json"
    profile = TheoryProfile(
        "audit_resolution",
        ("scalar",),
        (),
        0,
        "none",
        "other",
    )
    profile_path.write_text(json.dumps(profile.to_dict()), encoding="utf-8")
    return Task("audit_resolution", "Derive a simple expression.", profile_path)


def test_plan_requires_a_valid_dependency_order():
    steps = parse_plan(plan(("rules", "derive rules", []), ("final", "derive answer", ["rules"])))
    assert [step.id for step in steps] == ["rules", "final"]
    try:
        parse_plan(plan(("first", "derive", ["later"]), ("later", "derive", [])))
    except ValueError as exc:
        assert "earlier steps" in str(exc)
    else:
        raise AssertionError("forward dependency was accepted")


def test_planner_prompt_includes_binding_lagrangian_conventions():
    profile = TheoryProfile("test", (), (), 0, "none", "other")
    message = autonomous._planner_message(
        "Derive the requested result.",
        profile,
        {
            "lagrangian_interaction": "+1 * c4 * phi^4/4!",
            "vertex_factor": "+1 * I * c4",
            "A_tree": "c4",
        },
    )

    assert "Binding conventions from the original problem" in message
    assert "+1 * c4 * phi^4/4!" in message
    assert "+1 * I * c4" in message
    assert "Tree amplitude: c4" in message


def test_blocking_python_check_skips_audit_and_pass_report_is_injected(tmp_path):
    profile_path = tmp_path / "profile.json"
    profile = TheoryProfile(
        "pre_audit_check",
        ("phi",),
        (),
        0,
        "none",
        "other",
        substep_checkers={"final": ("cas_sympy",)},
        conventions={"METRIC": "(+,-,-,-)"},
    )
    profile_path.write_text(json.dumps(profile.to_dict()), encoding="utf-8")
    task = Task("pre_audit_check", "Derive a simple expression.", profile_path)
    invalid = (
        "Derived candidate.\n```checkpoint\n"
        '{"equivalences":[{"lhs":"s+t","rhs":"s-t"}]}\n```'
    )
    valid = (
        "Corrected candidate.\n```checkpoint\n"
        '{"equivalences":[{"lhs":"s+t","rhs":"t+s"}]}\n```'
    )
    derivation = ScriptedLLM(
        [
            plan(("final", "Establish the Lagrangian and derive the expression", [])),
            invalid,
            valid,
        ]
    )
    auditor = ScriptedLLM([audit("ACCEPT", "final")])

    result = run_autonomous_derivation(
        task, derivation, auditor, runs_dir=tmp_path, max_step_retries=1
    )

    assert result.status == "completed_unverified"
    assert len(derivation.calls) == 3
    assert len(auditor.calls) == 1
    audit_payload = json.loads(auditor.calls[0][0]["text"])
    assert "Deterministic Checker Report (Verified in Python)" in (
        audit_payload["deterministic_checker_report"]
    )
    assert result.attempts[0].status == "deterministic_rejection"


def test_nested_plan_validates_child_schema_and_legacy_rows_remain_permissive():
    valid = nested_plan(
        (
            "rules",
            "Derive the rules",
            [],
            [
                {"id": "lagrangian", "goal": "Establish the Lagrangian"},
                {"id": "sign", "goal": "Fix the sign", "depends_on": ["lagrangian"]},
            ],
        )
    )
    steps = parse_plan(valid)
    assert steps[0].explicit_substeps
    assert [child.id for child in steps[0].substeps] == ["lagrangian", "sign"]
    assert steps[0].substeps[1].depends_on == ("lagrangian",)

    legacy = json.loads(plan(("rules", "derive rules", [])))
    legacy["steps"][0]["unrelated_legacy_field"] = True
    assert not parse_plan(json.dumps(legacy))[0].explicit_substeps

    malformed = json.loads(valid)
    malformed["steps"][0]["substeps"][1]["extra"] = "rejected"
    try:
        parse_plan(json.dumps(malformed))
    except PlanError as exc:
        assert "exact child schema" in str(exc)
    else:
        raise AssertionError("unknown nested fields were accepted")

    malformed = json.loads(valid)
    malformed["steps"][0]["substeps"][0]["depends_on"] = ["sign"]
    try:
        parse_plan(json.dumps(malformed))
    except PlanError as exc:
        assert "earlier substeps" in str(exc)
    else:
        raise AssertionError("a forward child dependency was accepted")


def test_invalid_top_level_substep_dependency_retries_the_plan(tmp_path):
    task = _unconfigured_profile_task(tmp_path)
    invalid_plan = nested_plan(
        (
            "lagrangian",
            "Establish the Lagrangian",
            [],
            [{"id": "fields", "goal": "Establish the field content"}],
        ),
        (
            "result",
            "Derive the requested result",
            ["fields"],
            [{"id": "main", "goal": "Compute the requested result"}],
        ),
    )
    valid_plan = plan(
        ("lagrangian", "Establish the Lagrangian", []),
        ("result", "Derive the requested result", ["lagrangian"]),
    )
    derivation = ScriptedLLM(
        [
            invalid_plan,
            valid_plan,
            "Lagrangian checkpoint.",
            "The requested result is 1.",
        ]
    )
    auditor = ScriptedLLM([audit("ACCEPT", "lagrangian"), audit("ACCEPT", "result")])

    result = run_autonomous_derivation(task, derivation, auditor, runs_dir=tmp_path)

    assert result.status == "completed_unverified"
    assert len(derivation.calls) == 4
    assert "Top-level depends_on entries" in derivation.calls[1][0]["text"]


def test_rejected_substep_retries_locally_and_consumes_dependencies_once(tmp_path):
    task = Task("substep_retry", "Derive a simple scalar expression.")
    derivation = ScriptedLLM(
        [
            nested_plan(
                (
                    "rules",
                    "Derive the rule",
                    [],
                    [
                        {"id": "lagrangian", "goal": "Establish the Lagrangian"},
                        {
                            "id": "factor",
                            "goal": "Derive the finite factor",
                            "depends_on": ["lagrangian"],
                        },
                    ],
                )
            ),
            "Lagrangian checkpoint.",
            "An incorrect factor.",
            "The corrected factor.",
        ]
    )
    auditor = ScriptedLLM(
        [
            audit("ACCEPT", "rules"),
            audit("REJECT", "current", "Re-derive the finite factor."),
            audit("ACCEPT", "rules"),
        ]
    )
    result = run_autonomous_derivation(
        task, derivation, auditor, runs_dir=tmp_path, max_substep_retries=1
    )
    assert result.status == "completed_unverified"
    assert len(derivation.calls) == 4
    assert [item.substep_id for item in result.attempts] == [
        "lagrangian",
        "factor",
        "factor",
    ]
    assert result.accepted_steps[0]["content"] == (
        "Lagrangian checkpoint.\n\nThe corrected factor."
    )
    final_audit_prompt = json.loads(auditor.calls[-1][0]["text"])
    assert "original_problem" not in final_audit_prompt
    assert [item["substep_id"] for item in final_audit_prompt["accepted_checkpoints"]] == [
        "lagrangian"
    ]


def test_valid_inserted_substep_gates_only_its_rejected_target(tmp_path):
    task = Task("insert_substep", "Derive a scalar expression.")
    events = []
    derivation = ScriptedLLM(
        [
            nested_plan(
                (
                    "rules",
                    "Derive the result",
                    [],
                    [
                        {"id": "lagrangian", "goal": "Establish the Lagrangian"},
                        {
                            "id": "answer",
                            "goal": "Derive the final expression",
                            "depends_on": ["lagrangian"],
                        },
                    ],
                )
            ),
            "Lagrangian checkpoint.",
            "Incomplete answer.",
            "Derivation of the omitted factor.",
            "Corrected answer using the factor.",
        ]
    )
    auditor = ScriptedLLM(
        [
            audit("ACCEPT", "rules"),
            audit(
                "REJECT",
                "current",
                "missing | omitted factor | derive it",
                insert_substep={
                    "id": "factor",
                    "goal": "Derive the omitted factor",
                    "depends_on": ["lagrangian"],
                },
            ),
            audit("ACCEPT", "rules"),
            audit("ACCEPT", "rules"),
        ]
    )
    result = run_autonomous_derivation(
        task, derivation, auditor, runs_dir=tmp_path, on_event=events.append
    )
    assert result.status == "completed_unverified"
    assert [attempt.substep_id for attempt in result.attempts] == [
        "lagrangian",
        "answer",
        "factor",
        "answer",
    ]
    answer = next(step for step in result.plan if step["id"] == "rules")
    inserted = next(child for child in answer["substeps"] if child["id"] == "factor")
    assert inserted["depends_on"] == ("lagrangian",)
    update = next(event for event in events if event["type"] == "plan.updated")
    assert update["reason"] == "substep_inserted"
    assert any(child["id"] == "factor" for child in update["steps"][0]["substeps"])
    outcome = json.loads((Path(result.run_dir) / "outcome.json").read_text())
    assert "child_statuses" in outcome


def test_child_invalidation_preserves_independent_sibling_checkpoints(tmp_path):
    task = Task("child_invalidation", "Derive dependent scalar results.")
    derivation = ScriptedLLM(
        [
            nested_plan(
                (
                    "rules",
                    "Establish the rule set",
                    [],
                    [
                        {"id": "lagrangian", "goal": "Establish the Lagrangian"},
                        {
                            "id": "sign",
                            "goal": "Fix the interaction sign",
                            "depends_on": ["lagrangian"],
                        },
                        {"id": "aux", "goal": "Derive an independent check"},
                    ],
                ),
                (
                    "final",
                    "Derive the requested result",
                    ["rules"],
                    [{"id": "answer", "goal": "Derive the final expression"}],
                ),
            ),
            "Lagrangian.",
            "Independent auxiliary result.",
            "Initial sign.",
            "Initial final expression.",
            "Corrected sign.",
            "Recomputed final expression.",
        ]
    )
    auditor = ScriptedLLM(
        [
            audit("ACCEPT", "rules"),
            audit("ACCEPT", "rules"),
            audit("ACCEPT", "rules"),
            audit("REJECT", "rules.sign", "sign | interaction sign | re-derive it"),
            audit("ACCEPT", "rules"),
            audit("ACCEPT", "final"),
        ]
    )
    result = run_autonomous_derivation(task, derivation, auditor, runs_dir=tmp_path)
    assert result.status == "completed_unverified"
    assert [attempt.substep_id for attempt in result.attempts].count("lagrangian") == 1
    assert [attempt.substep_id for attempt in result.attempts].count("aux") == 1
    assert [attempt.substep_id for attempt in result.attempts].count("sign") == 2
    assert [attempt.substep_id for attempt in result.attempts].count("answer") == 2
    assert result.backtracking[0].invalidated_steps == ["rules.sign", "final.answer"]
    assert result.child_statuses["rules.aux"]["status"] == "accepted"


def test_parent_target_from_nested_audit_retries_parent_prerequisite(tmp_path):
    task = Task("parent_target", "Derive dependent scalar results.")
    derivation = ScriptedLLM(
        [
            nested_plan(
                (
                    "rules",
                    "Establish the rule set",
                    [],
                    [
                        {"id": "lagrangian", "goal": "Establish the Lagrangian"},
                        {
                            "id": "sign",
                            "goal": "Fix the interaction sign",
                            "depends_on": ["lagrangian"],
                        },
                    ],
                )
            ),
            "Initial Lagrangian.",
            "Initial sign.",
            "Corrected Lagrangian.",
            "Corrected sign.",
        ]
    )
    auditor = ScriptedLLM(
        [
            audit("ACCEPT", "rules"),
            audit("REJECT", "rules", "convention | sign | re-check the parent derivation"),
            audit("ACCEPT", "rules"),
            audit("ACCEPT", "rules"),
        ]
    )

    result = run_autonomous_derivation(
        task, derivation, auditor, runs_dir=tmp_path, max_substep_retries=1
    )

    assert result.status == "completed_unverified"
    assert [attempt.substep_id for attempt in result.attempts] == [
        "lagrangian",
        "sign",
        "lagrangian",
        "sign",
    ]
    assert result.backtracking[0].target_step_id == "rules"
    assert result.backtracking[0].invalidated_steps == [
        "rules.lagrangian",
        "rules.sign",
    ]


def test_vacuum_polarization_substep_checks_retry_before_audit(tmp_path):
    task = Task.load("qed_vacpop_dim4")
    derivation = ScriptedLLM(
        [
            nested_plan(
                (
                    "derive",
                    "Establish the Lagrangian and derive the renormalized vacuum polarization",
                    [],
                    [
                        {"id": "lagrangian", "goal": "Establish and justify the Lagrangian"},
                        {
                            "id": "ward_check",
                            "goal": (
                                "Contract the photon two-point tensor and verify the Ward identity"
                            ),
                            "depends_on": ["lagrangian"],
                        },
                        {
                            "id": "counterterms",
                            "goal": "Cancel the bare ultraviolet pole with its counterterm",
                            "depends_on": ["ward_check"],
                        },
                        {
                            "id": "final",
                            "goal": "State the renormalized finite result and required limits",
                            "depends_on": ["counterterms"],
                        },
                    ],
                )
            ),
            (
                "The QED Lagrangian and vertex follow from the stated covariant derivative.\n"
                "FINAL_EXPR: lagrangian_marker = e**2"
            ),
            "FINAL_EXPR: WARD_EXPR = q2",
            "FINAL_EXPR: WARD_EXPR = q2-q2\nFINAL_EXPR: WARD = 0",
            "FINAL_EXPR: Pi_bare_pole1 = e**2\nFINAL_EXPR: Pi_ct_pole1 = 0",
            "FINAL_EXPR: Pi_bare_pole1 = e**2\nFINAL_EXPR: Pi_ct_pole1 = -e**2",
            (
                "FINAL_EXPR: Pi_pole = e**2/(12*pi**2)\n"
                "FINAL_EXPR: Pi_massless = e**2/(12*pi**2)*log(-q2/mu2)\n"
                "FINAL_EXPR: Pi_imag = e**2/(12*pi)*(1+2*m2/q2)*sqrt(1-4*m2/q2)\n"
                "FINAL_EXPR: beta_e = e**3/(12*pi**2)\n"
                "```final\n"
                "Pi_pole = e**2/(12*pi**2)\n"
                "Pi_massless = e**2/(12*pi**2)*log(-q2/mu2)\n"
                "Pi_imag = e**2/(12*pi)*(1+2*m2/q2)*sqrt(1-4*m2/q2)\n"
                "beta_e = e**3/(12*pi**2)\n"
                "```"
            ),
        ]
    )
    auditor = ScriptedLLM([audit("ACCEPT", "derive") for _ in range(4)])

    result = run_autonomous_derivation(task, derivation, auditor, runs_dir=tmp_path)

    assert result.status == "completed_verified"
    assert len(derivation.calls) == 7
    assert len(auditor.calls) == 4
    local_rejections = [
        attempt for attempt in result.attempts if attempt.status == "deterministic_rejection"
    ]
    assert [attempt.substep_id for attempt in local_rejections] == [
        "ward_check",
        "counterterms",
    ]
    assert all(attempt.deterministic_checks["passed"] is False for attempt in local_rejections)
    assert result.verification["passed"] is True
    assert any(
        check["name"] == "qed_vacpop_optical" and check["passed"]
        for check in result.verification["checks"]
    )
    assert any(
        check["name"] == "one_loop_optical" and check["status"] == "skipped"
        for check in result.verification["checks"]
    )
    assert "DIMREG" in result.notation_contract
    assert "LAURENT_KEYS" in result.notation_contract


def test_repeated_open_issue_does_not_trigger_plan_replacement(tmp_path):
    task = Task("local_only_retry", "Derive a simple expression.")
    derivation = ScriptedLLM(
        [
            plan(("final", "derive final expression", [])),
            "First proposal.",
            "Second proposal.",
        ]
    )
    auditor = ScriptedLLM(
        [
            audit("REJECT", "none", "sign | wrong sign | re-derive"),
            audit(
                "REJECT",
                "none",
                "B1 | sign | still wrong | re-derive",
                previous=[["B1", "OPEN", "still inconsistent"]],
            ),
        ]
    )
    result = run_autonomous_derivation(
        task, derivation, auditor, runs_dir=tmp_path, max_step_retries=1, max_replans=2
    )
    assert result.status == "retry_exhausted"
    assert len(derivation.calls) == 3  # One planner call; no implicit replanning.
    assert "Checkpoint 'final'/'main' exhausted" in result.error


def test_explicit_rejected_plan_target_replans_once_and_preserves_accepted_child(tmp_path):
    task = Task("explicit_replan", "Derive dependent scalar results.")
    events = []
    initial_plan = nested_plan(
        (
            "rules",
            "Establish rules",
            [],
            [
                {"id": "lagrangian", "goal": "Establish the Lagrangian"},
                {"id": "factor", "goal": "Derive a factor", "depends_on": ["lagrangian"]},
            ],
        )
    )
    revised_plan = nested_plan(
        (
            "rules",
            "Establish rules",
            [],
            [
                {"id": "lagrangian", "goal": "Establish the Lagrangian"},
                {
                    "id": "factor",
                    "goal": "Derive the corrected factor",
                    "depends_on": ["lagrangian"],
                },
            ],
        )
    )
    derivation = ScriptedLLM(
        [
            initial_plan,
            "Lagrangian checkpoint.",
            "Initial factor.",
            revised_plan,
            "Corrected factor.",
        ]
    )
    auditor = ScriptedLLM(
        [
            audit("ACCEPT", "rules"),
            audit("REJECT", "PLAN", "factor | wrong factor | re-derive"),
            audit("ACCEPT", "rules"),
        ]
    )
    result = run_autonomous_derivation(
        task,
        derivation,
        auditor,
        runs_dir=tmp_path,
        max_replans=1,
        max_substep_retries=1,
        on_event=events.append,
    )
    assert result.status == "completed_unverified"
    assert len(derivation.calls) == 5
    assert [attempt.substep_id for attempt in result.attempts].count("lagrangian") == 1
    assert [attempt.substep_id for attempt in result.attempts].count("factor") == 2
    assert any(event["type"] == "plan.updated" and event["reason"] == "replan" for event in events)
    update = next(
        event for event in events if event["type"] == "plan.updated" and event["reason"] == "replan"
    )
    assert update["steps"][0]["substeps"][1]["goal"] == "Derive the corrected factor"


def test_snapshot_replace_failure_stops_before_derivation(monkeypatch, tmp_path):
    task = Task(
        "snapshot_failure",
        "Derive a simple expression.",
    )
    derivation = ScriptedLLM(
        [
            nested_plan(
                (
                    "rules",
                    "Derive the result",
                    [],
                    [{"id": "lagrangian", "goal": "Establish the Lagrangian"}],
                )
            ),
            "Must not be requested.",
        ]
    )

    def fail_replace(_source, _destination):
        raise OSError("injected replace failure")

    monkeypatch.setattr(autonomous.os, "replace", fail_replace)
    result = run_autonomous_derivation(task, derivation, ScriptedLLM([]), runs_dir=tmp_path)
    assert result.status == "failed"
    assert result.error_code == "snapshot_write_failed"
    assert len(derivation.calls) == 1
    assert not (Path(result.run_dir) / "checkpoints.json").exists()
    assert json.loads((Path(result.run_dir) / "outcome.json").read_text())["status"] == "failed"


@pytest.mark.skipif(autonomous.os.name != "nt", reason="Windows replacement locking behavior")
def test_checkpoint_replace_retries_transient_windows_access_denied(monkeypatch, tmp_path):
    class WindowsAccessDenied(PermissionError):
        @property
        def winerror(self):
            return 5

    real_replace = autonomous.os.replace
    replace_count = 0

    def replace_with_transient_lock(source, destination):
        nonlocal replace_count
        replace_count += 1
        if replace_count < 3:
            raise WindowsAccessDenied("temporary destination lock")
        real_replace(source, destination)

    monkeypatch.setattr(autonomous.os, "replace", replace_with_transient_lock)
    monkeypatch.setattr(autonomous.time, "sleep", lambda _seconds: None)
    checkpoint = tmp_path / "checkpoints.json"

    autonomous._atomic_checkpoint(checkpoint, {"status": "running"})

    assert replace_count == 3
    assert json.loads(checkpoint.read_text(encoding="utf-8")) == {"status": "running"}


def test_failed_transition_snapshot_keeps_last_committed_graph(monkeypatch, tmp_path):
    task = Task(
        "snapshot_accept_failure",
        "Derive a simple expression.",
    )
    derivation = ScriptedLLM(
        [
            nested_plan(
                (
                    "rules",
                    "Derive the result",
                    [],
                    [{"id": "lagrangian", "goal": "Establish the Lagrangian"}],
                )
            ),
            "Accepted output must not become committed.",
            "Must not be requested after the failed commit.",
        ]
    )
    auditor = ScriptedLLM([audit("ACCEPT", "rules")])
    real_replace = autonomous.os.replace
    replace_count = 0

    def fail_acceptance_replace(source, destination):
        nonlocal replace_count
        if Path(destination).name == "checkpoints.json":
            replace_count += 1
        if Path(destination).name == "checkpoints.json" and replace_count == 6:
            raise OSError("injected checkpoint transition replace failure")
        return real_replace(source, destination)

    monkeypatch.setattr(autonomous.os, "replace", fail_acceptance_replace)
    result = run_autonomous_derivation(task, derivation, auditor, runs_dir=tmp_path)
    assert result.status == "failed"
    assert result.error_code == "snapshot_write_failed"
    assert len(derivation.calls) == 2
    assert len(auditor.calls) == 1
    assert not result.accepted_steps
    assert replace_count == 6
    snapshot = json.loads((Path(result.run_dir) / "checkpoints.json").read_text())
    assert snapshot["accepted"] == {}
    assert snapshot["status"] == "running"


def test_synthetic_main_id_collision_does_not_commit_an_insertion(tmp_path):
    task = Task("insert_collision", "Derive a simple expression.")
    derivation = ScriptedLLM(
        [
            plan(("final", "Establish the Lagrangian and derive the result", [])),
            "Initial proposal.",
            "Corrected proposal.",
        ]
    )
    insertion = audit(
        "REJECT",
        "current",
        "missing | derive an omitted prerequisite",
        insert_substep={"id": "main", "goal": "Derive the missing prerequisite", "depends_on": []},
    )
    auditor = ScriptedLLM([insertion, insertion, insertion, audit("ACCEPT", "final")])
    result = run_autonomous_derivation(
        task, derivation, auditor, runs_dir=tmp_path, max_step_retries=1
    )
    assert result.status == "completed_unverified"
    assert "substeps" not in result.plan[0]
    snapshot = json.loads((Path(result.run_dir) / "checkpoints.json").read_text())
    assert snapshot["insertion_count"] == 0
    assert snapshot["retry_counts"]["final.main"] == 1


def test_unready_queue_terminates_with_scheduler_stalled(monkeypatch, tmp_path):
    task = Task("scheduler_stall", "Derive a simple expression.")
    derivation = ScriptedLLM([plan(("final", "Establish the Lagrangian", []))])
    monkeypatch.setattr(
        autonomous,
        "_node_dependencies",
        lambda _node, _nodes, _steps: ["missing-dependency"],
    )
    result = run_autonomous_derivation(task, derivation, ScriptedLLM([]), runs_dir=tmp_path)
    assert result.status == "failed"
    assert result.error_code == "scheduler_stalled"
    assert len(derivation.calls) == 1


def test_derivation_prompt_requests_checkable_intermediate_explanations():
    assert "essential intermediate equations" in DERIVATION_SYSTEM
    assert "Avoid repeating the problem" in DERIVATION_SYSTEM
    assert "dimensional or limiting-case sanity check" in DERIVATION_SYSTEM
    assert "notation contract in the accepted checkpoints" in DERIVATION_SYSTEM
    assert "checkpoint" in DERIVATION_SYSTEM
    assert "Revision notes" in DERIVATION_SYSTEM
    assert "Do not provide private chain-of-thought" in DERIVATION_SYSTEM


def test_audit_prompt_and_response_use_strict_json_format():
    assert "Audit only the current checkpoint" in AUDIT_SYSTEM
    assert '"faithfulness_label"' in AUDIT_SYSTEM
    assert '"verdict"' in AUDIT_SYSTEM
    response = audit(
        "REJECT",
        "current",
        "sign | eq. (3) | sign conflicts with convention | re-derive sign",
    )
    parsed = parse_audit(response)
    assert decide(parsed) == "REJECT"
    assert parsed.invalidate == "current"
    assert "sign conflicts with convention" in parsed.blocking[0]


def test_audit_json_rejects_acceptance_with_error_category_and_legacy_text():
    response = audit("ACCEPT", "none", category="calculation")
    assert decide(parse_audit(response)) == "CONTRADICTORY"
    legacy = "VERDICT: ACCEPT\nPREVIOUS: none\nBLOCKING: none\n"
    assert decide(parse_audit(legacy)) == "CONTRADICTORY"


def test_plan_requires_agent_defined_lagrangian():
    payload = json.loads(plan(("final", "derive final amplitude", [])))
    del payload["lagrangian"]
    try:
        _plan_overview(json.dumps(payload))
    except PlanError as exc:
        assert "explicit Lagrangian" in str(exc)
    else:
        raise AssertionError("planner response without a Lagrangian was accepted")


def test_first_plan_step_must_establish_lagrangian(tmp_path):
    payload = json.loads(plan(("rules", "derive Feynman rules", [])))
    payload["steps"][0]["goal"] = "Derive Feynman rules"
    result = execute(tmp_path, [json.dumps(payload)], [])
    assert result.status == "failed"
    assert "first plan step must establish" in result.error
    assert "Derive Feynman rules" in result.error
    assert (Path(result.run_dir) / "plan_raw.md").exists()


def test_first_plan_step_accepts_action_phrasing(tmp_path):
    payload = json.loads(plan(("rules", "derive Feynman rules", [])))
    payload["steps"][0]["goal"] = (
        "Write the action S = int(1/2 (dphi)^2 - c4/4! phi^4) and fix conventions"
    )
    result = execute(tmp_path, [json.dumps(payload)], [])
    assert "first plan step must establish" not in (result.error or "")


def test_nested_first_plan_step_can_establish_lagrangian_across_substeps(tmp_path):
    task = Task("nested_lagrangian", "Derive a simple scalar expression.")
    derivation = ScriptedLLM(
        [
            nested_plan(
                (
                    "theory",
                    "Establish and justify the theory's Lagrangian",
                    [],
                    [
                        {"id": "fields", "goal": "State the field content and kinetic term"},
                        {
                            "id": "interaction",
                            "goal": "Determine the interaction and complete Lagrangian",
                            "depends_on": ["fields"],
                        },
                    ],
                ),
                (
                    "final",
                    "Derive the requested result",
                    ["theory"],
                    [{"id": "answer", "goal": "Derive the final expression"}],
                ),
            ),
            "One real scalar with a canonical kinetic term.",
            "The complete Lagrangian is the kinetic term plus the stated interaction.",
            GOOD,
        ]
    )
    auditor = ScriptedLLM(
        [audit("ACCEPT", "theory"), audit("ACCEPT", "theory"), audit("ACCEPT", "final")]
    )

    result = run_autonomous_derivation(task, derivation, auditor, runs_dir=tmp_path)

    assert result.status == "completed_unverified"


@pytest.mark.parametrize(
    ("task_name", "expression"),
    [
        ("qed_compton", "-2*e**4*(s/u+u/s)"),
        ("qed_ee_mumu", "e**4*(t**2+u**2)/s**2"),
    ],
)
def test_qed_profiles_complete_markovian_workflow(tmp_path, task_name, expression):
    task = Task.load(task_name)
    profile = autonomous.load_profile(task)
    assert profile is not None
    children = []
    previous = []
    for substep in profile.canonical_substeps:
        children.append(
            {
                "id": substep,
                "goal": (
                    "Establish the QED Lagrangian"
                    if substep == "lagrangian"
                    else f"Derive {substep}"
                ),
                "depends_on": list(previous),
            }
        )
        previous = [substep]
    plan_text = nested_plan(
        (
            "qed_derivation",
            "Establish and justify the Lagrangian, then derive the requested QED quantity",
            [],
            children,
        )
    )
    derivation_replies = [plan_text]
    for substep in profile.canonical_substeps:
        if substep == "lagrangian":
            derivation_replies.append(
                "QED Lagrangian established.\n"
                "FINAL_EXPR: SETUP = 1\n"
                '```checkpoint\n{"status": "established"}\n```'
            )
        elif substep == "ward_check":
            derivation_replies.append(
                "Replacing the polarization by its momentum gives zero.\n"
                "WARD = 0\nFINAL_EXPR: WARD = 0"
            )
        elif substep == "final":
            derivation_replies.append(f"FINAL_EXPR: M2_avg = {expression}")
        else:
            derivation_replies.append(f"Derived {substep}.\nFINAL_EXPR: AUX_{substep} = 1")
    auditor = ScriptedLLM([audit("ACCEPT", "current") for _ in profile.canonical_substeps])
    derivation = ScriptedLLM(derivation_replies)

    result = autonomous.run_autonomous_derivation(task, derivation, auditor, runs_dir=tmp_path)

    assert result.status == "completed_verified", result.error
    assert result.verification["passed"] is True
    checks = result.verification["checks"]
    assert any(check["name"] == "positivity" and check["passed"] for check in checks)
    assert any(check["name"] == "crossing" and check["passed"] for check in checks)
    assert all(substep in derivation.calls[0][0]["text"] for substep in profile.canonical_substeps)
    audit_payload = json.loads(auditor.calls[0][0]["text"])
    assert "problem_context" not in audit_payload
    assert result.notation_contract == build_notation_contract(profile)
    assert json.loads(derivation.calls[2][0]["text"])["contract"] == result.notation_contract
    if task_name == "qed_compton":
        final_prompt = json.loads(derivation.calls[-1][0]["text"])
        assert any(row["key"] == "WARD" and row["rhs"] == "0" for row in final_prompt["ledger"])
        assert any(check["name"] == "ward_zero" and check["passed"] for check in checks)


@pytest.mark.parametrize(
    "previous",
    ["none", "B1: OPEN: issue remains unresolved"],
)
def test_accept_with_open_blocking_issue_is_reaudited(tmp_path, previous):
    task = _unconfigured_profile_task(tmp_path)
    plan_text = nested_plan(
        (
            "derivation",
            "Establish the Lagrangian and derive the result",
            [],
            [
                {"id": "lagrangian", "goal": "Establish the Lagrangian"},
                {"id": "result", "goal": "Derive the result", "depends_on": ["lagrangian"]},
            ],
        )
    )
    previous_rows = (
        [] if previous == "none" else [["B1", "OPEN", "issue remains unresolved"]]
    )
    invalid_accept = audit("ACCEPT", "current", previous=previous_rows)
    resolved_accept = audit(
        "ACCEPT",
        "current",
        previous=[
            ["B1", "RESOLVED", "corrected"],
            ["B2", "RESOLVED", "validation issue corrected"],
        ],
    )
    derivation = ScriptedLLM(
        [
            plan_text,
            "The Lagrangian.",
            "Initial result.",
            "Revision after the contradictory audits.",
            "Final corrected result.",
        ]
    )
    auditor = ScriptedLLM(
        [
            audit("ACCEPT", "current"),
            audit("REJECT", "current", "Missing a required factor."),
            invalid_accept,
            invalid_accept,
            invalid_accept,
            resolved_accept,
        ]
    )

    result = autonomous.run_autonomous_derivation(
        task, derivation, auditor, runs_dir=tmp_path, max_step_retries=2
    )

    assert result.status == "completed_unverified", result.error
    assert len(auditor.calls) == 6
    repeated = [json.loads(call[0]["text"]) for call in auditor.calls[2:5]]
    assert len({item["current_step"]["proposal"] for item in repeated}) == 1
    assert all("B1" in item["instruction"] for item in repeated[1:])


def test_workflow_preserves_configured_llm_timeout(tmp_path):
    class TimedScriptedLLM(ScriptedLLM):
        def __init__(self, replies):
            super().__init__(replies)
            self.timeout = 300.0

        def describe(self):
            return {"name": self.name, "timeout": self.timeout}

    task = _unconfigured_profile_task(tmp_path)
    derivation = TimedScriptedLLM(
        [plan(("final", "Establish the Lagrangian and derive the result", [])), "Result."]
    )
    auditor = TimedScriptedLLM([audit("ACCEPT", "current")])

    result = autonomous.run_autonomous_derivation(task, derivation, auditor, runs_dir=tmp_path)

    metadata = json.loads((Path(result.run_dir) / "meta.json").read_text())
    assert result.status == "completed_unverified"
    assert metadata["derivation_client"]["timeout"] == 300.0
    assert metadata["audit_client"]["timeout"] == 300.0


def test_json_audit_is_a_format_error_not_an_accept():
    parsed = autonomous._audit_payload('{"verdict":"ACCEPT"}', "rules.main")
    assert decide(parsed) == "CONTRADICTORY"
    assert parsed.format_errors


def test_actually_is_not_a_retraction_but_wait_is():
    assert autonomous._hygiene_problem("Actually, the trace vanishes here.", False) == ""
    assert autonomous._hygiene_problem("Wait, the sign is wrong.", False)
    assert autonomous._hygiene_problem("Let me redo this.", False)


def test_dead_legacy_audit_parsers_are_removed():
    for name in (
        "_audit_response",
        "_structured_audit_response",
        "_issue_ids",
        "_ledger_update",
        "_descendants",
        "_ancestors",
    ):
        assert not hasattr(autonomous, name), name


def test_audit_json_is_rendered_as_readable_markdown():
    response = (
        '```json\n{"verdict":"REJECT","target_step_id":"rules",'
        '"diagnostic":"The sign in $S_0$ is inconsistent. Re-derive it."}\n```'
    )

    rendered = _format_audit_response(response)

    assert "**Verdict:** REJECT" in rendered
    assert "**Review target:** `rules`" in rendered
    assert "**Auditor's explanation:**" in rendered
    assert "The sign in $S_0$ is inconsistent. Re-derive it." in rendered
    assert "```json" not in rendered


def test_success_streams_and_saves_audited_deterministic_result(tmp_path):
    events = []
    result = execute(
        tmp_path,
        [
            plan(
                ("rules", "derive Feynman rules", []),
                ("final", "derive final amplitude", ["rules"]),
            ),
            "The rules follow by differentiating the interaction and kinetic terms.",
            GOOD,
        ],
        [audit("ACCEPT", "rules"), audit("ACCEPT", "final")],
        on_event=events.append,
    )

    assert result.status == "completed_verified"
    assert result.verification["passed"] is True
    assert result.verification["kind"] == "deterministic"
    assert any(
        check["name"] == "tree_convention" and check["passed"]
        for check in result.verification["checks"]
    )
    assert result.interpretation.startswith("The task requests")
    assert result.lagrangian.startswith("$\\mathcal{L}")
    assert result.strategy.startswith("Derive rules")
    assert result.assumptions == ["All external particles are on shell."]
    assert "A_loop =" in result.final_amplitude
    assert [step["step_id"] for step in result.accepted_steps] == ["rules", "final"]
    assert any(event["type"] == "token" for event in events)
    assert any(event["state"] == "awaiting_audit" for event in events)
    assert any(event["type"] == "verification.finished" for event in events)
    saved = Path(result.run_dir)
    assert not (saved / "events.jsonl").exists()
    assert json.loads((saved / "outcome.json").read_text())["status"] == "completed_verified"
    report = (saved / "result.md").read_text()
    assert "## Problem interpretation" in report
    assert "## Selected approach" in report
    assert "All external particles are on shell." in report
    assert "Attempts and audit history" in report
    assert "Deterministic verification" in report
    assert "**Verdict:** ACCEPT" in report
    assert "```json" not in report
    response = (saved / "response.md").read_text()
    assert "## Proposed Lagrangian and conventions" in response
    assert "## Derivation" in response
    assert "## Result" in response
    assert "A_loop =" in response
    assert (saved / "steps.md").is_file()


def test_step_prompts_reuse_compact_context_and_only_relevant_checkpoints(tmp_path):
    task = Task(
        "context_reuse",
        "UNIQUE_RAW_REQUIREMENT: derive the scalar amplitude with the stated convention.",
    )
    derivation_llm = ScriptedLLM(
        [
            plan(
                ("rules", "derive the Lagrangian and Feynman rules", []),
                ("unrelated", "derive an independent auxiliary result", []),
                ("final", "derive the final amplitude", ["rules"]),
            ),
            "Lagrangian and rules checkpoint.",
            "Independent auxiliary checkpoint.",
            GOOD,
        ]
    )
    audit_llm = ScriptedLLM(
        [
            audit("ACCEPT", "rules"),
            audit("ACCEPT", "unrelated"),
            audit("ACCEPT", "final"),
        ]
    )

    result = run_autonomous_derivation(task, derivation_llm, audit_llm, runs_dir=tmp_path)

    assert result.status == "completed_unverified"
    first_step_prompt = json.loads(derivation_llm.calls[1][0]["text"])
    later_step_prompt = json.loads(derivation_llm.calls[3][0]["text"])
    assert first_step_prompt["original_problem"] == task.derivation_prompt
    assert "original_problem" not in later_step_prompt
    assert "UNIQUE_RAW_REQUIREMENT" not in derivation_llm.calls[3][0]["text"]

    final_audit_prompt = json.loads(audit_llm.calls[2][0]["text"])
    assert "UNIQUE_RAW_REQUIREMENT" not in audit_llm.calls[2][0]["text"]
    assert [row["step_id"] for row in final_audit_prompt["accepted_checkpoints"]] == ["rules"]


def test_rejection_returns_diagnostic_and_derivation_corrects_it(tmp_path):
    result = execute(
        tmp_path,
        [plan(("final", "derive final amplitude", [])), BAD, GOOD],
        [audit("ACCEPT", "final")],
        retries=1,
    )
    assert result.status == "completed_verified"
    assert [attempt.status for attempt in result.attempts] == [
        "deterministic_rejection",
        "accepted",
    ]
    assert not (Path(result.run_dir) / "events.jsonl").exists()
    steps = (Path(result.run_dir) / "steps.md").read_text()
    assert "deterministic_rejection" in steps
    assert "A_loop" in steps


def test_earlier_checkpoint_invalidates_dependent_work_and_backtracks(tmp_path):
    result = execute(
        tmp_path,
        [
            plan(
                ("rules", "derive rules", []),
                ("diagrams", "enumerate diagrams", ["rules"]),
                ("final", "derive final amplitude", ["diagrams"]),
            ),
            "Incorrect initial convention.",
            "Diagram count based on the initial convention.",
            GOOD,
            "Corrected convention derived from the Lagrangian.",
            "Recomputed diagrams from corrected rules.",
            GOOD,
        ],
        [
            audit("ACCEPT", "rules"),
            audit("ACCEPT", "diagrams"),
            audit("REJECT", "rules", "The vertex sign conflicts with the stated Lagrangian."),
            audit("ACCEPT", "rules"),
            audit("ACCEPT", "diagrams"),
            audit("ACCEPT", "final"),
        ],
    )
    assert result.status == "completed_verified"
    assert len(result.backtracking) == 1
    assert result.backtracking[0].target_step_id == "rules"
    assert result.backtracking[0].invalidated_steps == ["rules", "diagrams", "final"]
    assert [row["content"] for row in result.accepted_steps] == [
        "Corrected convention derived from the Lagrangian.",
        "Recomputed diagrams from corrected rules.",
        GOOD,
    ]


def test_retry_exhaustion_does_not_accept_unresolved_step(tmp_path):
    result = execute(
        tmp_path,
        [plan(("final", "derive final amplitude", [])), BAD, BAD],
        [
            audit("REJECT", "final", "Unresolved coefficient mismatch."),
            audit("REJECT", "final", "The same coefficient mismatch remains."),
        ],
        retries=1,
    )
    assert result.status == "retry_exhausted"
    assert not result.accepted_steps
    assert len(result.attempts) == 2
    assert result.error


def test_repeated_backtracking_obeys_retry_limit(tmp_path):
    result = execute(
        tmp_path,
        [
            plan(
                ("rules", "derive rules", []),
                ("final", "derive final amplitude", ["rules"]),
            ),
            "Initial rules.",
            GOOD,
            "Revised rules.",
            GOOD,
        ],
        [
            audit("ACCEPT", "rules"),
            audit("REJECT", "rules", "The earlier vertex sign is inconsistent."),
            audit("ACCEPT", "rules"),
            audit("REJECT", "rules", "The revised vertex sign is still inconsistent."),
        ],
        retries=1,
    )
    assert result.status == "retry_exhausted"
    assert "rules" in result.error
    assert len(result.backtracking) == 2
    assert not result.accepted_steps


def test_deterministic_failure_rejects_auditor_accepted_final_and_retries(tmp_path):
    result = execute(
        tmp_path,
        [plan(("final", "derive final amplitude", [])), BAD, GOOD],
        [audit("ACCEPT", "final"), audit("ACCEPT", "final")],
        retries=1,
    )
    assert result.status == "completed_verified", result.error
    assert result.attempts[0].status == "deterministic_rejection"
    assert result.attempts[0].deterministic_checks["passed"] is False
    assert result.attempts[1].deterministic_checks["passed"] is True


def test_deterministic_rejection_recomputes_descendants_only(monkeypatch, tmp_path):
    task = Task.load("phi4_dim4")
    derivation = ScriptedLLM(
        [
            nested_plan(
                (
                    "rules",
                    "Derive the result",
                    [],
                    [
                        {"id": "lagrangian", "goal": "Establish the Lagrangian"},
                        {
                            "id": "formula",
                            "goal": "Derive the final formula",
                            "depends_on": ["lagrangian"],
                        },
                        {
                            "id": "dependent",
                            "goal": "Check the formula",
                            "depends_on": ["formula"],
                        },
                        {"id": "aux", "goal": "Derive an independent check"},
                    ],
                )
            ),
            "Lagrangian checkpoint.",
            "Independent auxiliary checkpoint.",
            "Initial formula.\n```final\nA_loop = 1\n```",
            "Check based on the initial formula.",
            "Corrected formula.\n```final\nA_loop = 2\n```",
            "Check based on the corrected formula.",
        ]
    )
    auditor = ScriptedLLM([audit("ACCEPT", "rules") for _ in range(6)])
    reports = iter(
        [
            {
                "available": True,
                "passed": False,
                "kind": "deterministic",
                "checks": [
                    {
                        "name": "loop_value",
                        "passed": False,
                        "message": "A_loop did not match the reference.",
                        "quantity": "A_loop",
                    }
                ],
            },
            {"available": True, "passed": True, "kind": "deterministic", "checks": []},
            {"available": True, "passed": True, "kind": "deterministic", "checks": []},
        ]
    )

    monkeypatch.setattr(
        autonomous,
        "_hygiene_problem",
        lambda _proposal, _is_last_step: "",
    )
    monkeypatch.setattr(autonomous, "lint_final_block", lambda _proposal: [])
    monkeypatch.setattr(
        autonomous,
        "run_checks",
        lambda *_args, **_kwargs: next(reports),
    )

    result = run_autonomous_derivation(
        task,
        derivation,
        auditor,
        runs_dir=tmp_path,
        max_substep_retries=1,
    )

    assert result.status == "completed_verified"
    assert [attempt.substep_id for attempt in result.attempts].count("formula") == 2
    assert [attempt.substep_id for attempt in result.attempts].count("dependent") == 2
    assert [attempt.substep_id for attempt in result.attempts].count("lagrangian") == 1
    assert [attempt.substep_id for attempt in result.attempts].count("aux") == 1
    assert result.child_statuses["rules.aux"]["status"] == "accepted"


def test_stream_callback_failure_is_reported_and_run_is_persisted(tmp_path):
    class BrokenStream:
        name = "broken-stream"
        stream = True

        def complete_stream(self, _system, _messages, on_token):
            on_token("partial")
            raise LLMError("provider stream disconnected")

    events = []

    def broken_sink(event):
        events.append(event)
        if event["type"] == "token":
            raise RuntimeError("UI disconnected")

    result = run_autonomous_derivation(
        Task.load("phi4_dim4"),
        BrokenStream(),
        ScriptedLLM([]),
        runs_dir=tmp_path,
        on_event=broken_sink,
    )
    assert result.status == "failed"
    assert "event stream callback failed" in result.error
    assert (Path(result.run_dir) / "outcome.json").is_file()


def test_provider_stream_failure_preserves_partial_attempt(tmp_path):
    class BrokenStream:
        name = "broken-provider"
        stream = True

        def __init__(self):
            self.calls = 0

        def complete_stream(self, _system, _messages, on_token):
            self.calls += 1
            if self.calls == 1:
                return plan(("final", "derive final amplitude", []))
            on_token("partial derivation")
            raise LLMError("provider stream disconnected")

    derivation = BrokenStream()
    result = run_autonomous_derivation(
        Task.load("phi4_dim4"),
        derivation,
        ScriptedLLM([]),
        runs_dir=tmp_path,
    )
    assert result.status == "failed"
    assert "provider stream disconnected" in result.error
    assert result.attempts[0].status == "generation_failed"
    assert result.attempts[0].proposal == "partial derivation"


def test_reports_publish_partial_children_under_their_parent_before_event(monkeypatch, tmp_path):
    task = Task("partial_report", "Derive dependent scalar results.")
    derivation = ScriptedLLM(
        [
            nested_plan(
                (
                    "rules",
                    "Establish the rule set",
                    [],
                    [
                        {"id": "lagrangian", "goal": "Establish the Lagrangian"},
                        {"id": "shared", "goal": "Derive the shared rule"},
                    ],
                ),
                (
                    "checks",
                    "Derive independent checks",
                    [],
                    [
                        {"id": "shared", "goal": "Derive the distinct shared check"},
                        {"id": "pending", "goal": "Derive the pending check"},
                    ],
                ),
            ),
            "RULES_LAGRANGIAN_ACCEPTED",
            "RULES_SHARED_ACCEPTED",
            "CHECKS_SHARED_ACCEPTED",
            "CHECKS_PENDING",
        ]
    )
    auditor = ScriptedLLM([audit("ACCEPT", "current")] * 4)
    original_writer = autonomous._write_markdown_reports
    written_results = []

    def record_writer(result, accepted_children=None, rendered=None):
        written_results.append(result)
        return original_writer(result, accepted_children, rendered)

    monkeypatch.setattr(autonomous, "_write_markdown_reports", record_writer)
    callback_views = []

    def on_event(event):
        if (
            event["type"] == "substep.accepted"
            and event.get("step_id") == "checks"
            and event.get("substep_id") == "shared"
        ):
            current = written_results[-1]
            assert current is written_results[0]
            assert [row["step_id"] for row in current.accepted_steps] == ["rules"]
            assert current.child_statuses["checks.shared"]["status"] == "accepted"
            assert current.child_statuses["checks.pending"]["status"] == "pending"
            reports = {
                name: (Path(current.run_dir) / name).read_text(encoding="utf-8")
                for name in ("result.md", "steps.md", "response.md")
            }
            callback_views.append(reports)

    result = run_autonomous_derivation(
        task, derivation, auditor, runs_dir=tmp_path, on_event=on_event
    )
    assert result.status == "completed_unverified"
    assert len(callback_views) == 1
    for name, report in callback_views[0].items():
        assert "CHECKS_SHARED_ACCEPTED" in report, name
        assert "CHECKS_PENDING" not in report, name
    result_report = callback_views[0]["result.md"]
    assert "RULES_LAGRANGIAN_ACCEPTED" in result_report
    assert "RULES_SHARED_ACCEPTED" in result_report
    parent_heading = "checks: Derive independent checks (parent not accepted)"
    assert result_report.index(parent_heading) < result_report.index("CHECKS_SHARED_ACCEPTED")
    accepted_section = result_report.split("## Accepted derivation", 1)[1].split(
        "## Attempts and audit history", 1
    )[0]
    assert accepted_section.count("CHECKS_SHARED_ACCEPTED") == 1
    assert "Derive the pending check" not in accepted_section
    steps_report = callback_views[0]["steps.md"]
    assert "- Status: **accepted**" in steps_report
    assert "Status: **pending**" in steps_report


def test_rejection_report_is_current_before_callback_and_keeps_retry_history(monkeypatch, tmp_path):
    task = Task("rejection_report", "Derive a simple scalar expression.")
    events = []
    written_results = []
    original_writer = autonomous._write_markdown_reports

    def capture_writer(result, accepted_children=None, rendered=None):
        written_results.append(result)
        return original_writer(result, accepted_children, rendered)

    monkeypatch.setattr(autonomous, "_write_markdown_reports", capture_writer)

    def on_event(event):
        events.append(event)
        if event["type"] not in ("step.rejected", "step.accepted"):
            return
        current = written_results[-1]
        result_report = (Path(current.run_dir) / "result.md").read_text(encoding="utf-8")
        steps_report = (Path(current.run_dir) / "steps.md").read_text(encoding="utf-8")
        if event["type"] == "step.rejected":
            assert current.attempts[-1].status == "rejected"
            assert "REJECTED_PROPOSAL_UNIQUE" in result_report
            assert "REJECTION_DIAGNOSTIC_UNIQUE" in result_report
            assert "REJECTED_PROPOSAL_UNIQUE" in steps_report
            assert "REJECTION_DIAGNOSTIC_UNIQUE" in steps_report
        else:
            assert [attempt.status for attempt in current.attempts] == [
                "rejected",
                "accepted",
            ]
            assert "REJECTED_PROPOSAL_UNIQUE" in result_report
            assert "ACCEPTED_RETRY_UNIQUE" in result_report
            assert "REJECTION_DIAGNOSTIC_UNIQUE" in result_report

    result = run_autonomous_derivation(
        task,
        ScriptedLLM(
            [
                nested_plan(
                    (
                        "rules",
                        "Establish the rule",
                        [],
                        [{"id": "lagrangian", "goal": "Establish the Lagrangian"}],
                    )
                ),
                "REJECTED_PROPOSAL_UNIQUE",
                "ACCEPTED_RETRY_UNIQUE",
            ]
        ),
        ScriptedLLM(
            [
                audit("REJECT", "current", "REJECTION_DIAGNOSTIC_UNIQUE"),
                audit("ACCEPT", "rules"),
            ]
        ),
        runs_dir=tmp_path,
        max_substep_retries=1,
        on_event=on_event,
    )
    rejected = next(event for event in events if event["type"] == "step.rejected")
    assert rejected["diagnostic"] == "REJECTION_DIAGNOSTIC_UNIQUE"
    result_report = (Path(result.run_dir) / "result.md").read_text(encoding="utf-8")
    steps_report = (Path(result.run_dir) / "steps.md").read_text(encoding="utf-8")
    attempts = result_report.split("## Attempts and audit history", 1)[1]
    assert attempts.index("REJECTED_PROPOSAL_UNIQUE") < attempts.index("ACCEPTED_RETRY_UNIQUE")
    assert "REJECTION_DIAGNOSTIC_UNIQUE" in result_report
    assert "REJECTED_PROPOSAL_UNIQUE" in steps_report
    assert "REJECTION_DIAGNOSTIC_UNIQUE" in steps_report
    assert "ACCEPTED_RETRY_UNIQUE" in steps_report
    assert [attempt.status for attempt in result.attempts] == ["rejected", "accepted"]
    assert result.status == "completed_unverified"


def test_provider_failure_report_is_current_before_failed_event(monkeypatch, tmp_path):
    class BrokenStream:
        name = "broken-provider"
        stream = True

        def __init__(self):
            self.calls = 0

        def complete_stream(self, _system, _messages, on_token):
            self.calls += 1
            if self.calls == 1:
                return nested_plan(
                    (
                        "rules",
                        "Establish the rule",
                        [],
                        [{"id": "lagrangian", "goal": "Establish the Lagrangian"}],
                    )
                )
            on_token("PARTIAL_PROVIDER_PROPOSAL_UNIQUE")
            raise LLMError("PROVIDER_DIAGNOSTIC_UNIQUE")

    result_ref = []
    original_writer = autonomous._write_markdown_reports

    def capture_result(result, accepted_children=None, rendered=None):
        result_ref.append(result)
        return original_writer(result, accepted_children, rendered)

    monkeypatch.setattr(autonomous, "_write_markdown_reports", capture_result)

    def on_event(event):
        if event["type"] != "derivation.failed":
            return
        current = result_ref[-1]
        assert current.status == "failed"
        assert "PROVIDER_DIAGNOSTIC_UNIQUE" in current.error
        for name in ("result.md", "steps.md", "response.md"):
            report = (Path(current.run_dir) / name).read_text(encoding="utf-8")
            assert "Status: **failed**" in report, name
            assert "PROVIDER_DIAGNOSTIC_UNIQUE" in report, name
        for name in ("result.md", "steps.md"):
            report = (Path(current.run_dir) / name).read_text(encoding="utf-8")
            assert "PARTIAL_PROVIDER_PROPOSAL_UNIQUE" in report, name

    result = run_autonomous_derivation(
        Task("provider_report", "Derive a simple expression."),
        BrokenStream(),
        ScriptedLLM([]),
        runs_dir=tmp_path,
        on_event=on_event,
    )
    assert result.status == "failed"
    assert result.attempts[0].status == "generation_failed"
    outcome = json.loads((Path(result.run_dir) / "outcome.json").read_text())
    assert outcome["status"] == result.status
    assert outcome["error"] == result.error
    snapshot = json.loads((Path(result.run_dir) / "checkpoints.json").read_text())
    assert snapshot["attempts"][0]["status"] == "generation_failed"


def test_replaced_checkpoint_error_does_not_publish_attempted_candidate(monkeypatch, tmp_path):
    task = Task("post_replace_report", "Derive a simple expression.")
    original_checkpoint = autonomous._atomic_checkpoint
    callback_states = []

    def replace_then_fail(path, payload):
        original_checkpoint(path, payload)
        if payload["accepted"]:
            raise autonomous._SnapshotError(
                "injected post-replace durability failure",
                "snapshot_durability_uncertain",
                replaced=True,
            )

    monkeypatch.setattr(autonomous, "_atomic_checkpoint", replace_then_fail)

    def on_event(event):
        if event["type"] == "derivation.failed":
            callback_states.append(
                (
                    event,
                    (Path(event["run_dir"]) / "result.md").read_text(encoding="utf-8"),
                )
            )

    result = run_autonomous_derivation(
        task,
        ScriptedLLM(
            [
                nested_plan(
                    (
                        "rules",
                        "Establish the rule",
                        [],
                        [{"id": "lagrangian", "goal": "Establish the Lagrangian"}],
                    )
                ),
                "UNCOMMITTED_ACCEPTED_CONTENT",
            ]
        ),
        ScriptedLLM([audit("ACCEPT", "rules")]),
        runs_dir=tmp_path,
        on_event=on_event,
    )
    assert result.status == "failed"
    assert result.error_code == "snapshot_durability_uncertain"
    assert not result.accepted_steps
    assert len(callback_states) == 1
    accepted_section = (
        callback_states[0][1]
        .split("## Accepted derivation", 1)[1]
        .split("## Attempts and audit history", 1)[0]
    )
    assert "UNCOMMITTED_ACCEPTED_CONTENT" not in accepted_section


def test_report_write_failure_is_isolated_and_retried_at_finalization(
    monkeypatch, caplog, tmp_path
):
    task = Task("report_write_failure", "Derive a simple expression.")
    original_atomic_write = reporting._atomic_write
    original_writer = autonomous._write_markdown_reports
    report_writes = []
    checkpoint_observations = []
    checkpoint_at_failure = []
    workflow_observations = []
    failed_write_position = None
    failed_once = False

    def flaky_atomic_write(path, data):
        nonlocal failed_once, failed_write_position
        if path.name in ("result.md", "steps.md", "response.md"):
            report_writes.append(path.name)
            if (
                path.name == "result.md"
                and "IO_FAILURE_ACCEPTED_UNIQUE" in data
                and not failed_once
            ):
                failed_once = True
                failed_write_position = len(report_writes) - 1
                checkpoint = path.parent / "checkpoints.json"
                checkpoint_at_failure.append(checkpoint.read_bytes())
                raise OSError("injected Markdown write failure")
        return original_atomic_write(path, data)

    monkeypatch.setattr(reporting, "_atomic_write", flaky_atomic_write)

    def observe_writer(result, accepted_children=None, rendered=None):
        run_dir = Path(result.run_dir)
        if rendered and "IO_FAILURE_ACCEPTED_UNIQUE" in rendered.get("result.md", ""):
            checkpoint_path = run_dir / "checkpoints.json"
            before_checkpoint = checkpoint_path.read_bytes()
            before_result = (
                result.status,
                result.error,
                result.error_code,
                list(result.attempts),
                list(result.accepted_steps),
            )
            succeeded = original_writer(result, accepted_children, rendered)
            checkpoint_observations.append((before_checkpoint, checkpoint_path.read_bytes()))
            workflow_observations.append(
                (
                    before_result,
                    (
                        result.status,
                        result.error,
                        result.error_code,
                        list(result.attempts),
                        list(result.accepted_steps),
                    ),
                )
            )
            return succeeded
        return original_writer(result, accepted_children, rendered)

    monkeypatch.setattr(autonomous, "_write_markdown_reports", observe_writer)
    callback_results = []

    def on_event(event):
        if event["type"] == "substep.accepted":
            callback_results.append(event)

    result = run_autonomous_derivation(
        task,
        ScriptedLLM(
            [
                nested_plan(
                    (
                        "rules",
                        "Establish the rule",
                        [],
                        [{"id": "lagrangian", "goal": "Establish the Lagrangian"}],
                    )
                ),
                "IO_FAILURE_ACCEPTED_UNIQUE",
            ]
        ),
        ScriptedLLM([audit("ACCEPT", "rules")]),
        runs_dir=tmp_path,
        on_event=on_event,
    )
    assert result.status == "completed_unverified"
    assert failed_once
    assert callback_results
    assert "result.md" in report_writes
    assert "steps.md" in report_writes
    assert "response.md" in report_writes
    assert report_writes[failed_write_position : failed_write_position + 3] == [
        "result.md",
        "steps.md",
        "response.md",
    ]
    assert "Could not refresh autonomous report" in caplog.text
    assert "IO_FAILURE_ACCEPTED_UNIQUE" in (Path(result.run_dir) / "result.md").read_text(
        encoding="utf-8"
    )
    assert result.error == ""
    assert result.error_code is None
    assert len(result.attempts) == 1
    assert result.accepted_steps[0]["content"] == "IO_FAILURE_ACCEPTED_UNIQUE"
    snapshot = json.loads((Path(result.run_dir) / "checkpoints.json").read_text())
    assert snapshot["accepted"]["rules.lagrangian"]["content"] == "IO_FAILURE_ACCEPTED_UNIQUE"
    assert checkpoint_at_failure
    assert checkpoint_observations
    assert all(before == after for before, after in checkpoint_observations)
    assert all(before == after for before, after in workflow_observations)


def test_report_refresh_coalesces_tokens_and_queue_only_checkpoint(monkeypatch, tmp_path):
    task = Task("report_coalescing", "Derive a simple scalar expression.")
    original_writer = autonomous._write_markdown_reports
    original_checkpoint = autonomous._atomic_checkpoint
    writer_calls = []
    previous_payload = None
    pending_queue_only_count = None
    queue_only_transitions = []

    def observe_writer(result, accepted_children=None, rendered=None):
        writer_calls.append(rendered)
        return original_writer(result, accepted_children, rendered)

    def observe_checkpoint(path, payload):
        nonlocal previous_payload, pending_queue_only_count
        normalized_payload = json.loads(json.dumps(payload))
        if pending_queue_only_count is not None:
            assert len(writer_calls) == pending_queue_only_count
            pending_queue_only_count = None
        if previous_payload is not None:
            previous_without_queue = {
                key: value for key, value in previous_payload.items() if key != "queue"
            }
            current_without_queue = {
                key: value for key, value in normalized_payload.items() if key != "queue"
            }
            if (
                previous_payload["queue"] != normalized_payload["queue"]
                and previous_without_queue == current_without_queue
            ):
                queue_only_transitions.append(normalized_payload["queue"])
                pending_queue_only_count = len(writer_calls)
        previous_payload = normalized_payload
        return original_checkpoint(path, payload)

    monkeypatch.setattr(autonomous, "_write_markdown_reports", observe_writer)
    monkeypatch.setattr(autonomous, "_atomic_checkpoint", observe_checkpoint)
    token_writer_counts = []
    accepted_writer_count = []
    visible_writer_count = []

    def on_event(event):
        if event["type"] == "token":
            token_writer_counts.append(
                (
                    event.get("state"),
                    event.get("step_id"),
                    event.get("substep_id"),
                    len(writer_calls),
                )
            )
        elif event["type"] == "substep.accepted" and event.get("substep_id") == "lagrangian":
            accepted_writer_count.append(len(writer_calls))
        elif event["type"] == "step.generating" and event.get("substep_id") == "sign":
            visible_writer_count.append(len(writer_calls))

    result = run_autonomous_derivation(
        task,
        ScriptedLLM(
            [
                nested_plan(
                    (
                        "rules",
                        "Establish the rules",
                        [],
                        [
                            {"id": "lagrangian", "goal": "Establish the Lagrangian"},
                            {
                                "id": "sign",
                                "goal": "Fix the interaction sign",
                                "depends_on": ["lagrangian"],
                            },
                        ],
                    )
                ),
                "LAGRANGIAN_TOKEN_STREAM_CONTENT",
                "SIGN_TOKEN_STREAM_CONTENT",
            ]
        ),
        ScriptedLLM([audit("ACCEPT", "current"), audit("ACCEPT", "current")]),
        runs_dir=tmp_path,
        on_event=on_event,
    )
    assert result.status == "completed_unverified"
    assert queue_only_transitions
    assert accepted_writer_count and visible_writer_count
    assert visible_writer_count[0] > accepted_writer_count[0]
    sign_tokens = [
        row[3] for row in token_writer_counts if row[:3] == ("generating", "rules", "sign")
    ]
    assert len(sign_tokens) > 1
    assert len(set(sign_tokens)) == 1
    assert pending_queue_only_count is None


def test_report_writer_renders_when_pre_rendered_content_is_omitted(tmp_path):
    from amplitude_lab.workflows.autonomous import (
        AutonomousResult,
        _write_markdown_reports,
    )

    result = AutonomousResult(
        task="report_writer",
        status="running",
        run_dir=str(tmp_path),
        derivation_model="scripted",
        audit_model="scripted",
    )

    assert _write_markdown_reports(result)
    assert (tmp_path / "result.md").exists()
    assert (tmp_path / "steps.md").exists()
    assert (tmp_path / "response.md").exists()


def test_truncated_response_requeues_without_audit_and_uses_remaining_budget(tmp_path):
    class FakeRouter:
        config = SimpleNamespace(
            base_url="https://example.test/v1",
            roles={
                "deriver_primary": [
                    SimpleNamespace(
                        model_id="model-deriver", family="fam-deriver", max_tokens=64
                    )
                ],
                "auditor_pool": [
                    SimpleNamespace(
                        model_id="model-auditor", family="fam-auditor", max_tokens=64
                    )
                ],
            },
            max_tokens=64,
            context_window=100,
        )

        def __init__(self, replies):
            self.replies = replies
            self.calls = []

        def deriver_role_for_attempt(self, preferred, _attempt):
            return preferred, None, False

        def complete(
            self,
            role,
            system,
            messages,
            on_token,
            *,
            attempt=1,
            avoid_families=None,
            escalated=False,
            max_tokens=None,
        ):
            self.calls.append(
                {
                    "role": role,
                    "max_tokens": max_tokens,
                    "escalated": escalated,
                    "avoid": avoid_families,
                    "attempt": attempt,
                }
            )
            text, truncated = self.replies[role].pop(0)
            row = {
                "role": role,
                "family": f"fam-{role}",
                "model_id": f"model-{role}",
                "error": None,
                "selected_as_derivation": True,
            }
            return SimpleNamespace(
                text=text, attempts=[row], truncated=truncated, telemetry=row
            )

    router = FakeRouter(
        {
            "deriver_primary": [
                (plan(("final", "Establish the Lagrangian and derive the result", [])), False),
                ("partial derivation that hit the output limit", True),
                (GOOD, False),
            ],
            "auditor_pool": [(audit("ACCEPT", "final"), False)],
        }
    )
    result = run_autonomous_derivation(
        Task.load("phi4_dim4"),
        ScriptedLLM([]),
        ScriptedLLM([]),
        runs_dir=tmp_path,
        max_step_retries=2,
        model_router=router,
    )

    assert result.status == "completed_verified", result.error
    assert [attempt.status for attempt in result.attempts] == [
        "truncated_rejected",
        "accepted",
    ]
    assert result.attempts[0].truncated is True
    assert [call["role"] for call in router.calls].count("auditor_pool") == 1
    generation_calls = [
        call for call in router.calls if call["role"] == "deriver_primary"
    ][1:]
    assert [call["max_tokens"] for call in generation_calls] == [None, 99]


def test_audit_rejection_records_telemetry_and_escalates_after_faithfulness_2(tmp_path):
    task = Task("audit_telemetry", "Derive a simple scalar expression.")
    result = run_autonomous_derivation(
        task,
        ScriptedLLM(
            [
                plan(("final", "Derive the requested expression", [])),
                "First draft.\nFINAL_EXPR: A = 1",
                "Second draft.\nFINAL_EXPR: A = 2",
            ]
        ),
        ScriptedLLM(
            [
                audit(
                    "REJECT",
                    "final",
                    "The quoted result was replaced by the author.",
                    faithfulness_label=2,
                    contradiction_quote="A = 1",
                    category="conceptual",
                ),
                audit("ACCEPT", "final"),
            ]
        ),
        runs_dir=tmp_path,
        max_step_retries=1,
    )

    assert result.status == "completed_unverified"
    rejected = result.attempts[0]
    assert rejected.status == "rejected"
    assert rejected.faithfulness_label == 2
    assert rejected.error_category == "conceptual"
    assert rejected.contradiction_quote == "A = 1"
    snapshot = json.loads((Path(result.run_dir) / "checkpoints.json").read_text())
    assert snapshot["routing"] == {}


def test_route_after_rejection_maps_error_categories_and_faithfulness():
    parsed = SimpleNamespace

    def audit_result(category=None, label=1, quote=None):
        return parsed(
            error_category=category,
            faithfulness_label=label,
            contradiction_quote=quote,
        )

    assert autonomous._route_after_rejection(
        None, audit_result(category="conceptual")
    ) == {"action": "escalate", "category": "conceptual"}
    assert autonomous._route_after_rejection(
        None, audit_result(label=2, quote="A_loop = old result")
    ) == {"action": "escalate", "category": "faithfulness"}

    first = autonomous._route_after_rejection(
        None, audit_result(category="instruction_following")
    )
    assert first == {"action": "repair_utility", "category": "instruction_following"}
    assert autonomous._route_after_rejection(
        first, audit_result(category="instruction_following")
    ) == {"action": "escalate", "category": "instruction_following"}

    first = autonomous._route_after_rejection(
        None, audit_result(category="strong_prior")
    )
    assert first == {"action": "convention_lock", "category": "strong_prior"}
    assert autonomous._route_after_rejection(
        first, audit_result(category="strong_prior")
    ) == {"action": "escalate", "category": "strong_prior"}

    first = autonomous._route_after_rejection(
        None, audit_result(category="calculation")
    )
    assert first == {"action": "calculation_retry", "category": "calculation"}
    assert autonomous._route_after_rejection(
        first, audit_result(category="calculation")
    ) == {"action": "escalate", "category": "calculation"}


def test_escalated_token_budget_doubles_and_clamps_to_context_window():
    class Router:
        config = SimpleNamespace(
            roles={"deriver_primary": [SimpleNamespace(max_tokens=100)]},
            max_tokens=100,
            context_window=350,
        )

    router = Router()
    assert autonomous._escalated_token_budget(router, "deriver_primary", 0) is None
    assert autonomous._escalated_token_budget(router, "deriver_primary", 1) == 200
    assert autonomous._escalated_token_budget(router, "deriver_primary", 2) == 349
    assert autonomous._escalated_token_budget(None, "deriver_primary", 2) is None

