import json

from amplitude_lab.workflows.audit_format import IssueLedger, decide, parse_audit


def _json(**overrides):
    payload = {
        "verdict": "ACCEPT",
        "faithfulness_label": 1,
        "error_category": None,
        "contradiction_quote": None,
        "feedback": "",
    }
    payload.update(overrides)
    return json.dumps(payload)


def test_accept_with_optional_minor_and_invalidate_is_accepted_not_blocked():
    parsed = parse_audit(
        _json(
            minor=["M1 | tidy notation", "M2 | add a reference"],
            invalidate="none",
            previous=[["B1", "RESOLVED", "corrected"]],
        )
    )
    assert decide(parsed) == "ACCEPT"
    assert parsed.minor == ["M1 | tidy notation", "M2 | add a reference"]
    assert parsed.invalidate == "none"
    assert parsed.previous == [("B1", "RESOLVED", "corrected")]
    assert parsed.previous_provided is True


def test_reject_passes_only_feedback_to_the_work_list():
    parsed = parse_audit(
        _json(
            verdict="REJECT",
            faithfulness_label=0,
            error_category="calculation",
            feedback="eq3 | eq. (3) | sign flipped | re-derive the sign",
            minor=["m1 | wording", "m2 | spacing"],
            invalidate="none",
        )
    )
    assert decide(parsed) == "REJECT"
    assert parsed.blocking == ["eq3 | eq. (3) | sign flipped | re-derive the sign"]
    assert len(parsed.minor) == 2
    assert parsed.error_category == "calculation"


def test_legacy_line_format_is_rejected_as_contradictory():
    text = (
        "VERDICT: ACCEPT\nPREVIOUS: none\nBLOCKING: none\n"
        "MINOR: none\nINVALIDATE: none\n"
    )
    parsed = parse_audit(text)
    assert parsed.verdict == "MISSING"
    assert decide(parsed) == "CONTRADICTORY"


def test_accept_with_error_category_is_contradictory():
    parsed = parse_audit(_json(error_category="calculation"))
    assert decide(parsed) == "CONTRADICTORY"


def test_reject_without_feedback_uses_fallback_and_label2_requires_quote():
    parsed = parse_audit(_json(verdict="REJECT", faithfulness_label=0, feedback=""))
    assert decide(parsed) == "REJECT"

    unquoted = parse_audit(
        _json(verdict="REJECT", faithfulness_label=2, feedback="replaced result")
    )
    assert decide(unquoted) == "CONTRADICTORY"

    quoted = parse_audit(
        _json(
            verdict="REJECT",
            faithfulness_label=2,
            contradiction_quote="S = -S",
            feedback="replaced result",
        )
    )
    assert decide(quoted) == "REJECT"


def test_garbage_text_is_contradictory_not_a_diagnostic():
    parsed = parse_audit("The derivation looks plausible to me, cheers.")
    assert parsed.verdict == "MISSING"
    assert decide(parsed) == "CONTRADICTORY"


def test_extra_or_duplicate_fields_are_contradictory():
    extra = parse_audit(_json(blocking="legacy"))
    assert decide(extra) == "CONTRADICTORY"

    duplicate = parse_audit(
        '{"verdict":"ACCEPT","verdict":"REJECT","faithfulness_label":1,'
        '"error_category":null,"contradiction_quote":null,"feedback":""}'
    )
    assert decide(duplicate) == "CONTRADICTORY"


def test_ledger_assigns_harness_ids_even_when_auditor_reuses_l1():
    ledger = IssueLedger()
    first = ledger.add_blocking(["L1 | eq (1) | wrong sign | fix"], attempt=1)
    assert first[0].harness_id == "B1"
    unmentioned = ledger.apply_previous([("B1", "OPEN", "still wrong")])
    assert unmentioned == []
    assert ledger.issues["B1"].open_rounds == 1
    second = ledger.add_blocking(["L1 | eq (9) | missing factor of i | fix"], attempt=2)
    assert second[0].harness_id == "B2"
    assert ledger.issues["B2"].text.startswith("L1")


def test_unmentioned_previous_issue_stays_open_and_counts_a_round():
    ledger = IssueLedger()
    ledger.add_blocking(["a | eq | x | fix", "b | eq | y | fix"], attempt=1)
    unmentioned = ledger.apply_previous([("B1", "RESOLVED", "fixed")])
    assert unmentioned == ["B2"]
    assert ledger.issues["B1"].status == "RESOLVED"
    assert ledger.issues["B2"].status == "OPEN"
    assert ledger.issues["B2"].open_rounds == 1


def test_accept_closes_all_open_items():
    ledger = IssueLedger()
    ledger.add_blocking(["a | eq | x | fix"], attempt=1)
    ledger.close_all()
    assert ledger.open_issues() == []


def test_acceptance_requires_each_open_harness_id_resolved():
    ledger = IssueLedger()
    issue = ledger.add_blocking(["L1 | eq. (1) | wrong sign | fix"], attempt=1)[0]
    assert issue.harness_id == "B1"
    assert issue.text.startswith("L1")
    assert ledger.unresolved_acceptance_ids([]) == ["B1"]
    assert ledger.unresolved_acceptance_ids([("B1", "OPEN", "still wrong")]) == ["B1"]
    assert ledger.unresolved_acceptance_ids([("B1", "RESOLVED", "corrected")]) == []
    assert ledger.unresolved_acceptance_ids(
        [("B1", "OPEN", "still wrong"), ("B1", "RESOLVED", "corrected")]
    ) == ["B1"]


def test_insert_substep_is_typed_and_duplicate_metadata_is_contradictory():
    parsed = parse_audit(
        _json(
            verdict="REJECT",
            faithfulness_label=0,
            error_category="instruction_following",
            feedback="missing | omitted factor | derive it",
            invalidate="current",
            insert_substep={
                "id": "factor",
                "goal": "Derive the missing factor",
                "depends_on": ["lagrangian"],
            },
        )
    )
    assert decide(parsed) == "REJECT"
    assert parsed.insert_substep == {
        "id": "factor",
        "goal": "Derive the missing factor",
        "depends_on": ["lagrangian"],
    }

    duplicate = parse_audit(
        '{"verdict":"REJECT","faithfulness_label":0,"error_category":null,'
        '"contradiction_quote":null,"feedback":"issue",'
        '"invalidate":"current","invalidate":"PLAN"}'
    )
    assert decide(duplicate) == "CONTRADICTORY"
    assert "duplicate JSON key" in duplicate.format_errors[0]


def test_malformed_insertion_is_not_silently_discarded():
    parsed = parse_audit(
        json.dumps(
            {
                "verdict": "REJECT",
                "faithfulness_label": 0,
                "error_category": "instruction_following",
                "contradiction_quote": None,
                "feedback": "missing prerequisite",
                "insert_substep": {"id": "factor", "goal": "derive it", "unexpected": True},
            }
        )
    )
    assert parsed.insert_substep is None
    assert decide(parsed) == "CONTRADICTORY"
    assert parsed.format_errors
