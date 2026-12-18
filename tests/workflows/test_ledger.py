import json

from amplitude_lab.workflows import autonomous
from amplitude_lab.workflows.ledger import EqLedger, extract_final_expr, markovian_prompt
from amplitude_lab.workflows.llm import ScriptedLLM
from amplitude_lab.workflows.profile import TheoryProfile
from amplitude_lab.workflows.task import Task

QED = TheoryProfile(
    "qed_x", ("e-",), (), 0, "U(1)", "spin_avg_M2", final_keys=("M2_avg",)
)
PHI = TheoryProfile("phi", ("phi",), (), 1, "none", "amplitude_A", final_keys=("A_tree",))


def test_extract_final_expr_last_duplicate_wins():
    text = "x\nFINAL_EXPR: a = 1\nFINAL_EXPR: b = 2*s\nFINAL_EXPR: a = 3\n"
    assert extract_final_expr(text) == {"a": "3", "b": "2*s"}


def test_drop_removes_node():
    ledger = EqLedger()
    ledger.add_from("a.x", "FINAL_EXPR: k = 1")
    ledger.add_from("b.y", "FINAL_EXPR: j = 2")
    ledger.drop({"a.x"})
    assert [e.node for e in ledger.entries] == ["b.y"]
    assert ledger.for_deps(["b.y"]) == [{"key": "j", "rhs": "2", "node": "b.y"}]


def test_roundtrip_and_v1_tolerance():
    ledger = EqLedger()
    ledger.add_from("a.x", "FINAL_EXPR: k = 1")
    assert EqLedger.from_dict(ledger.to_dict()).entries == ledger.entries
    assert EqLedger.from_dict(None).entries == []  # v1 snapshot has no eq_ledger


def test_markovian_prompt_keys_and_no_prose_leak():
    node = {"step_id": "s", "substep_id": "c"}
    rows = [{"key": "k", "rhs": "1", "node": "a.x"}]
    payload = markovian_prompt(QED, "METRIC: x", rows, node, "goal", "sub", is_last=True)
    assert set(payload) == {"contract", "ledger", "task", "final_keys"}
    plain = markovian_prompt(QED, "METRIC: x", rows, node, "goal", "sub")
    assert set(plain) == {"contract", "ledger", "task"}
    with_rev = markovian_prompt(QED, "c", rows, node, "g", "s", revision={"diagnostic": "d"})
    assert "revision" in with_rev
    assert "SENTINEL_PROSE" not in json.dumps(payload)


def test_final_expr_problem_only_for_qed():
    assert autonomous._final_expr_problem("no lines", QED)
    assert not autonomous._final_expr_problem("FINAL_EXPR: M2_avg = 1", QED)
    assert autonomous._final_expr_problem("no lines", PHI) == ""


def test_snapshot_is_v2_with_ledger(tmp_path):
    from pathlib import Path

    task = Task("ledger_snap", "Derive a simple scalar expression.")
    plan = json.dumps(
        {
            "interpretation": "x",
            "lagrangian": "$L=1$",
            "strategy": "s",
            "assumptions": [],
            "steps": [
                {"id": "rules", "goal": "Establish the Lagrangian", "depends_on": []},
                {"id": "aux", "goal": "Derive an aux result", "depends_on": ["rules"]},
            ],
        }
    )
    ok = json.dumps(
        {
            "verdict": "ACCEPT",
            "faithfulness_label": 1,
            "error_category": None,
            "contradiction_quote": None,
            "feedback": "",
        }
    )
    result = autonomous.run_autonomous_derivation(
        task,
        ScriptedLLM([plan, "Rules.\nFINAL_EXPR: q = 2*s", "Aux."]),
        ScriptedLLM([ok, ok]),
        runs_dir=tmp_path,
    )
    snapshot = json.loads((Path(result.run_dir) / "checkpoints.json").read_text())
    assert snapshot["schema_version"] == 2
    assert snapshot["eq_ledger"]["entries"][0]["key"] == "q"
