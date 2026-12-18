"""Audited, checkpointed derivation with deterministic final-answer verification."""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
import threading
import time
from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Callable

from .audit_format import IssueLedger, ParsedAudit, decide, parse_audit
from .checks import CheckContext, get_checkers, run_checks
from .invariants import conventions_from_prompt, lagrangian_sign_from_text
from .ledger import EqLedger, extract_final_expr, markovian_prompt
from .llm import LLMError
from .plan_parse import (
    _STEP_ID,
    DerivationStep,
    DerivationSubstep,
    PlanError,
    _json_object,
    _plan_overview,
    parse_plan,
)
from .profile import TheoryProfile, build_notation_contract, classify_profile, load_profile
from .prompts import assemble
from .reporting import (
    _format_audit_response as _format_audit_response,
)
from .reporting import (
    _render_markdown_reports,
    _write_markdown_reports,
    _write_shareable_reports,
)
from .verification import (
    lint_final_block,
    safe_syntax_spec,
)

_LOGGER = logging.getLogger(__name__)

_DEFAULT_PROFILE = TheoryProfile.from_dict(
    {
        "task_id": "phi4_dim4",
        "particles": ["phi", "phi", "phi", "phi"],
        "loop_order": 1,
        "gauge_group": "none",
        "output_target": "amplitude_A",
        "final_keys": ["A_tree", "A_loop", "beta_c4"],
        "checker_ids": ["phi4_reference"],
    }
)
PLAN_SYSTEM = assemble("plan", _DEFAULT_PROFILE)
DERIVATION_SYSTEM = assemble("derive", _DEFAULT_PROFILE)
AUDIT_SYSTEM = assemble("audit", _DEFAULT_PROFILE)


_FINAL_BLOCK = re.compile(r"```final\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_CHECKPOINT_BLOCK = re.compile(r"```checkpoint\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_RETRACTION = re.compile(
    r"\b(?:wait[,.!]|let me (?:redo|recompute|start over)|scratch that|i made an error)",
    re.IGNORECASE,
)


@dataclass
class StepAttempt:
    step_id: str
    attempt: int
    proposal: str
    verdict: str
    diagnostic: str
    status: str
    audit_response: str = ""
    deterministic_checks: dict | None = None
    substep_id: str | None = None
    model_telemetry: list[dict] = field(default_factory=list)
    faithfulness_label: int | None = None
    error_category: str | None = None
    contradiction_quote: str | None = None
    truncated: bool = False


@dataclass
class Backtrack:
    target_step_id: str
    invalidated_steps: list[str]
    diagnostic: str


@dataclass
class AutonomousResult:
    task: str
    status: str
    run_dir: str
    derivation_model: str
    audit_model: str
    plan: list[dict] = field(default_factory=list)
    interpretation: str = ""
    lagrangian: str = ""
    strategy: str = ""
    assumptions: list[str] = field(default_factory=list)
    attempts: list[StepAttempt] = field(default_factory=list)
    accepted_steps: list[dict] = field(default_factory=list)
    backtracking: list[Backtrack] = field(default_factory=list)
    verification: dict = field(default_factory=dict)
    final_amplitude: str = ""
    error: str = ""
    notation_contract: str = ""
    issue_ledger: dict = field(default_factory=dict)
    open_issues: dict = field(default_factory=dict)
    minor_notes: list[str] = field(default_factory=list)
    error_code: str | None = None
    child_statuses: dict[str, dict] = field(default_factory=dict)
    model_telemetry: list[dict] = field(default_factory=list)
    model_router_enabled: bool = False

    def to_dict(self) -> dict:
        value = asdict(self)
        for attempt in value["attempts"]:
            if attempt.get("substep_id") is None:
                attempt.pop("substep_id", None)
        if self.error_code is None:
            value.pop("error_code", None)
        if not self.child_statuses:
            value.pop("child_statuses", None)
        return value


def _hygiene_problem(proposal: str, is_last_step: bool) -> str:
    """Harness-level output checks that run before any audit call."""
    if not is_last_step and _FINAL_BLOCK.search(proposal):
        return "Intermediate step emitted a final block; only the last step may do so."
    match = _RETRACTION.search(proposal)
    if match:
        return (
            f"Step contains a retraction ({match.group(0)!r}); "
            "re-derive and show only the clean chain."
        )
    return ""


def _complete(llm, system, messages, on_token: Callable[[str], None]) -> str:
    stream = getattr(llm, "complete_stream", None)
    if callable(stream):
        return stream(system, messages, on_token)
    response = llm.complete(system, messages)
    if response:
        on_token(response)
    return response


def _routed_complete(
    llm,
    router,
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
    if router is None:
        return (
            _complete(llm, system, messages, on_token),
            [],
            False,
        )
    kwargs = {
        "attempt": attempt,
        "avoid_families": avoid_families,
        "escalated": escalated,
    }
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens
    completion = router.complete(
        role,
        system,
        messages,
        on_token,
        **kwargs,
    )
    return (
        completion.text,
        completion.attempts,
        bool(getattr(completion, "truncated", False)),
    )


def _token_handler(
    log,
    state: str,
    agent: str,
    step_id: str | None = None,
    parts=None,
    substep_id: str | None = None,
):
    collected = parts if parts is not None else []

    def receive(token: str) -> None:
        collected.append(token)
        log.emit(
            "token",
            state,
            agent=agent,
            step_id=step_id,
            **({"substep_id": substep_id} if substep_id else {}),
            text=token,
        )

    return receive


class _RunLog:
    def __init__(self, on_event: Callable[[dict], None] | None):
        self.on_event = on_event
        self.lock = threading.Lock()

    def emit(self, event_type: str, state: str, **data) -> None:
        event = {
            "type": event_type,
            "state": state,
            "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
            **data,
        }
        with self.lock:
            if self.on_event is not None:
                try:
                    self.on_event(event)
                except Exception as exc:
                    self.on_event = None
                    message = f"event stream callback failed: {type(exc).__name__}: {exc}"
                    raise LLMError(message) from None


class _SnapshotError(OSError):
    def __init__(self, message: str, code: str, replaced: bool = False):
        super().__init__(message)
        self.code = code
        self.replaced = replaced


def _step_dict(step: DerivationStep) -> dict:
    row = {
        "id": step.id,
        "goal": step.goal,
        "depends_on": step.depends_on,
    }
    if step.explicit_substeps:
        row["substeps"] = []
        for child in step.substeps:
            substep = {
                "id": child.id,
                "goal": child.goal,
                "depends_on": child.depends_on,
            }
            if child.consensus:
                substep["consensus"] = True
            row["substeps"].append(substep)
    if step.preferred_deriver_role:
        row["preferred_deriver_role"] = step.preferred_deriver_role
    if step.consensus:
        row["consensus"] = True
    return row


def _step_establishes_lagrangian(step: DerivationStep) -> bool:
    goals = [step.goal]
    goals.extend(substep.goal for substep in step.substeps)
    return any(re.search(r"lagrangian|action|\bL\s*=", goal, re.IGNORECASE) for goal in goals)


def _planner_message(
    prompt: str,
    profile: TheoryProfile,
    hard_constraints: dict | None = None,
    router_enabled: bool = False,
) -> str:
    if hard_constraints:
        prompt += (
            "\n\nBinding conventions from the original problem (mandatory; do not replace "
            "with a standard or stability-preferred sign):"
            f"\n- Lagrangian interaction: {hard_constraints['lagrangian_interaction']}"
            f"\n- Vertex factor: {hard_constraints['vertex_factor']}"
            f"\n- Tree amplitude: {hard_constraints['A_tree']}"
        )
    if profile.canonical_substeps:
        canonical = "\n".join(f"- {step}" for step in profile.canonical_substeps)
        if profile.output_target == "scalar_eft_amplitudes":
            prompt = f"{prompt}\n\nRequired top-level phases, in order:\n{canonical}"
        else:
            prompt = f"{prompt}\n\nRequired canonical substeps, in order:\n{canonical}"
    if router_enabled:
        prompt += (
            "\n\nOptional router plan fields: a top-level step may include "
            '"preferred_deriver_role" with value "deriver_primary" or '
            '"deriver_escalation", and may set "consensus": true when blind parallel '
            "derivation is useful. For independent top-down tracks, prefer "
            '"deriver_escalation".'
        )
    return prompt


def _final_answer_text(content: str, final_keys: tuple[str, ...]) -> str:
    blocks = _FINAL_BLOCK.findall(content or "")
    if blocks:
        return blocks[-1]
    expressions = extract_final_expr(content)
    if final_keys and all(key in expressions for key in final_keys):
        return "\n".join(f"FINAL_EXPR: {key} = {expressions[key]}" for key in final_keys)
    return content


def _check_failure_feedback(verification: dict) -> str:
    failed = [check for check in verification.get("checks", []) if not check.get("passed")]
    lines = ["Deterministic checks failed:"]
    lines.extend(f"- {check['name']}: {check['message']}" for check in failed)
    quantities = sorted({check.get("quantity", "") for check in failed if check.get("quantity")})
    if quantities:
        lines.extend(["", "Quantities implicated: " + ", ".join(quantities)])
    return "\n".join(lines)


def _scalar_eft_plan(profile: TheoryProfile) -> list[DerivationStep]:
    phase_ids = profile.canonical_substeps
    phase_children = {
        "eft_basis_and_lagrangian": (
            ("tree_basis", "Establish the EFT Lagrangian and derive the tree-level amplitude basis."),
        ),
        "one_loop_amplitude_A1": (
            ("A1_dim4", "Derive the A1 dim-4 tree and one-loop amplitude and beta function."),
            ("A1_dim6", "Derive the A1 dim-6 one-loop amplitude and verify its UV finiteness."),
            (
                "A1_dim8",
                "Derive the A1 dim-8 tree and one-loop amplitude, finite terms, and beta function.",
            ),
        ),
        "one_loop_amplitude_A12": (
            ("A12_dim4", "Derive the A12 dim-4 tree and one-loop amplitude and beta function."),
            ("A12_dim6", "Derive the A12 dim-6 tree and one-loop amplitude and beta function."),
            (
                "A12_dim8",
                "Derive the A12 dim-8 tree and one-loop amplitude, finite terms, and beta functions.",
            ),
        ),
    }
    result = []
    previous_phase = None
    for phase_id in phase_ids:
        rows = phase_children[phase_id]
        children = []
        previous_child = None
        for child_id, goal in rows:
            dependencies = (previous_child,) if previous_child else ()
            children.append(
                DerivationSubstep(
                    child_id,
                    goal,
                    dependencies,
                    consensus=child_id in ("A1_dim8", "A12_dim8"),
                )
            )
            previous_child = child_id
        phase_dependencies = ()
        if previous_phase is not None:
            phase_dependencies = (previous_phase,)
        result.append(
            DerivationStep(
                phase_id,
                (
                    "Establish and justify the two-scalar EFT Lagrangian, then derive "
                    "the requested tree-level amplitude basis."
                    if phase_id == "eft_basis_and_lagrangian"
                    else f"Derive the selected one-loop amplitudes for {phase_id}."
                ),
                phase_dependencies,
                tuple(children),
                explicit_substeps=True,
            )
        )
        previous_phase = phase_id
    return result


def _evaluate_step_candidate(proposal, profile, state, result, task, node, key, last_node):
    hygiene = "" if proposal.strip() else "Derivation agent returned an empty step."
    if not hygiene:
        hygiene = _hygiene_problem(proposal, key == last_node)
    if not hygiene and _checkpoint_block_invalid(proposal):
        hygiene = "The checkpoint block is not a valid JSON object; repair it."
    if not hygiene:
        hygiene = _final_expr_problem(proposal, profile)
    if not hygiene and key == last_node and "phi4_reference" in profile.checker_ids:
        lint_problems = lint_final_block(proposal)
        if lint_problems:
            hygiene = (
                "Final block failed local checks. Fix exactly these; the physics need "
                "not be re-derived unless a check says so:\n"
                + "\n".join(f"- {item}" for item in lint_problems)
            )
    elif not hygiene and key == last_node and "structural" in profile.checker_ids:
        context = CheckContext(
            profile,
            proposal,
            _ledger_from_accepted(state),
            result.notation_contract,
            task.derivation_prompt,
            state.get("hard_constraints", {}),
            _accepted_checkpoint_objects(state["accepted"]),
            state.get("conventions", {}),
        )
        structural = get_checkers(("structural",))[0]
        structural_results = structural(_final_expression_values(proposal), context)
        failed = [check for check in structural_results if not check.passed]
        if failed:
            hygiene = "Final expressions failed structural checks:\n" + "\n".join(
                f"- {check.name}: {check.message}" for check in failed
            )
    step_checker_ids = tuple(
        dict.fromkeys(
            (
                *profile.substep_checkers.get(node["substep_id"] or "", ()),
                *profile.substep_checkers.get(node["step_id"], ()),
                *(
                    profile.checker_ids
                    if key == last_node and _contains_profile_final_result(proposal, profile)
                    else ()
                ),
            )
        )
    )
    verification = None
    if not hygiene and step_checker_ids:
        temporary_ledger = _ledger_from_accepted(state)
        temporary_ledger.add_from(key, proposal)
        step_profile = replace(profile, checker_ids=step_checker_ids)
        verification = run_checks(
            step_profile,
            proposal,
            temporary_ledger,
            contract=result.notation_contract,
            prompt=task.derivation_prompt,
            hard_constraints=state.get("hard_constraints", {}),
            accepted_checkpoints=_accepted_checkpoint_objects(state["accepted"]),
            conventions=state.get("conventions", {}),
        )
        if not verification["passed"]:
            hygiene = _check_failure_feedback(verification)
    return hygiene, step_checker_ids, verification


def _consensus_expression_diff(left: str, right: str) -> dict[str, dict[str, str]]:
    left_values = _final_expression_values(left)
    right_values = _final_expression_values(right)
    differing = {}
    for name in sorted(set(left_values) | set(right_values)):
        left_value = re.sub(r"\s+", "", left_values.get(name, ""))
        right_value = re.sub(r"\s+", "", right_values.get(name, ""))
        if left_value != right_value:
            differing[name] = {
                "deriver_primary": left_values.get(name, "<missing>"),
                "deriver_escalation": right_values.get(name, "<missing>"),
            }
    if not left_values and not right_values:
        left_text = re.sub(r"\s+", " ", left).strip()
        right_text = re.sub(r"\s+", " ", right).strip()
        if left_text != right_text:
            differing["proposal"] = {
                "deriver_primary": left_text[:1200],
                "deriver_escalation": right_text[:1200],
            }
    return differing


def _step_nodes(steps: list[DerivationStep]) -> list[dict]:
    result = []
    for step in steps:
        for child in step.substeps:
            result.append(
                {
                    "key": f"{step.id}.{child.id}",
                    "step_id": step.id,
                    "substep_id": child.id if step.explicit_substeps else None,
                    "goal": child.goal,
                    "local_dependencies": [
                        f"{step.id}.{dependency}" for dependency in child.depends_on
                    ],
                    "parent_dependencies": list(step.depends_on),
                    "preferred_deriver_role": step.preferred_deriver_role,
                    "consensus": child.consensus or step.consensus,
                }
            )
    return result


def _node_dependencies(
    node: dict, nodes_by_key: dict[str, dict], steps: list[DerivationStep]
) -> list[str]:
    dependencies = list(node["local_dependencies"])
    for parent_id in node["parent_dependencies"]:
        dependencies.extend(
            item["key"] for item in nodes_by_key.values() if item["step_id"] == parent_id
        )
    return list(dict.fromkeys(dependencies))


def _node_signatures(steps: list[DerivationStep]) -> dict[str, tuple]:
    signatures = {}
    for node in _step_nodes(steps):
        step = next(item for item in steps if item.id == node["step_id"])
        signatures[node["key"]] = (
            node["key"],
            node["goal"],
            tuple(node["local_dependencies"]),
            step.goal,
            tuple(step.depends_on),
        )
    return signatures


def _atomic_checkpoint(path: Path, payload: dict) -> None:
    temporary = None
    replaced = False
    try:
        descriptor, name = tempfile.mkstemp(
            prefix=".checkpoints-", suffix=".tmp", dir=str(path.parent)
        )
        temporary = Path(name)
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
            handle.flush()
            os.fsync(handle.fileno())
        for attempt in range(6):
            try:
                os.replace(temporary, path)
                break
            except PermissionError as exc:
                if os.name != "nt" or getattr(exc, "winerror", None) not in (5, 32, 33):
                    raise
                if attempt == 5:
                    raise
                time.sleep(0.1 * (2**attempt))
        replaced = True
        if os.name != "nt" and hasattr(os, "O_DIRECTORY"):
            directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
    except OSError as exc:
        raise _SnapshotError(
            f"checkpoint snapshot persistence failed: {exc}",
            "snapshot_durability_uncertain" if replaced else "snapshot_write_failed",
            replaced=replaced,
        ) from exc
    finally:
        if temporary is not None and temporary.exists():
            try:
                temporary.unlink()
            except OSError:
                pass


def _audit_payload(text: str, current_key: str) -> ParsedAudit:
    """Parse the strict JSON audit object; malformed replies trigger a re-audit."""
    return parse_audit(text)


def _ledger_from_accepted(state: dict) -> EqLedger:
    """Rebuild the equation ledger from accepted nodes (v1 snapshots have no ledger)."""
    ledger = EqLedger()
    for key, row in state.get("accepted", {}).items():
        ledger.add_from(key, row.get("content", ""))
    return ledger


def _final_expr_problem(proposal: str, profile) -> str:
    """QED profiles require FINAL_EXPR lines on every substep; phi4 does not."""
    if getattr(profile, "output_target", "") not in {
        "spin_avg_M2",
        "renormalized_1loop",
        "vacuum_polarization",
        "form_factors",
    }:
        return ""
    if not extract_final_expr(proposal):
        return "Add FINAL_EXPR lines: `FINAL_EXPR: name = <python arithmetic>` (use ** and *)."
    return ""


def _final_expression_values(proposal: str) -> dict[str, str]:
    values = extract_final_expr(proposal)
    for block in _FINAL_BLOCK.findall(proposal or ""):
        for line in block.splitlines():
            key, separator, expression = line.partition("=")
            if separator and key.strip().isidentifier() and expression.strip():
                values[key.strip()] = expression.strip()
    return values


def _contains_profile_final_result(proposal: str, profile) -> bool:
    if _FINAL_BLOCK.search(proposal or ""):
        return True
    expressions = _final_expression_values(proposal)
    return bool(profile.final_keys) and set(profile.final_keys) <= set(expressions)


def _checkpoint_object(content: str) -> dict:
    for block in reversed(_CHECKPOINT_BLOCK.findall(content or "")):
        try:
            value = json.loads(block)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    return {}


def _repair_checkpoint_with_utility(
    router, proposal: str, attempt_number: int, *, force: bool = False
):
    matches = list(_CHECKPOINT_BLOCK.finditer(proposal or ""))
    if not matches:
        return proposal, []
    match = matches[-1]
    try:
        parsed_checkpoint = json.loads(match.group(1))
    except json.JSONDecodeError:
        parsed_checkpoint = None
    if isinstance(parsed_checkpoint, dict) and not force:
        return proposal, []
    completion = router.complete(
        "utility",
        (
            "Repair the JSON checkpoint only. Preserve its intended fields and values, "
            "return one valid JSON object, and do not add prose or markdown fences."
        ),
        [{"role": "user", "text": match.group(1)}],
        attempt=attempt_number,
    )
    try:
        repaired = _json_object(completion.text)
    except (ValueError, json.JSONDecodeError) as exc:
        error = LLMError(f"Utility model returned an invalid checkpoint JSON object: {exc}")
        error.telemetry = completion.attempts
        raise error from None
    block = "```checkpoint\n" + json.dumps(repaired, ensure_ascii=False) + "\n```"
    return proposal[: match.start()] + block + proposal[match.end() :], completion.attempts


def _checkpoint_block_invalid(proposal: str) -> bool:
    """True when the last fenced checkpoint block is not a JSON object."""
    matches = list(_CHECKPOINT_BLOCK.finditer(proposal or ""))
    if not matches:
        return False
    try:
        return not isinstance(json.loads(matches[-1].group(1)), dict)
    except json.JSONDecodeError:
        return True


def _attempt_family(attempt: StepAttempt) -> str | None:
    rows = [row for row in attempt.model_telemetry if row.get("family")]
    for row in reversed(rows):
        if row.get("selected_as_derivation"):
            return row["family"]
    for row in reversed(rows):
        if not row.get("error"):
            return row["family"]
    return None


def _prior_generation_families(state: dict, node: dict) -> set[str]:
    families: set[str] = set()
    for attempt in state.get("attempts", []):
        if attempt.step_id != node["step_id"] or attempt.substep_id != node["substep_id"]:
            continue
        family = _attempt_family(attempt)
        if family:
            families.add(family)
    return families


def _escalated_token_budget(router, role: str, prior_truncations: int) -> int | None:
    """Double the output cap per truncation so far, never reaching context_window."""
    if router is None or prior_truncations < 1:
        return None
    config = getattr(router, "config", None)
    if config is None:
        return None
    specs = config.roles.get(role, ())
    base = max((spec.max_tokens for spec in specs), default=config.max_tokens)
    cap = max(1, config.context_window - 1)
    return min(base * (2**prior_truncations), cap)


def _route_after_rejection(previous: dict | None, parsed: ParsedAudit) -> dict:
    """Map a rejected audit to the next attempt's routing directive."""
    previous = previous or {}
    category = parsed.error_category
    unfaithful = parsed.faithfulness_label == 2 and bool(
        (parsed.contradiction_quote or "").strip()
    )
    if category == "conceptual" or unfaithful:
        return {"action": "escalate", "category": category or "faithfulness"}
    if category == "instruction_following":
        if previous.get("action") == "repair_utility":
            return {"action": "escalate", "category": category}
        return {"action": "repair_utility", "category": category}
    if category == "strong_prior":
        if previous.get("category") == "strong_prior":
            return {"action": "escalate", "category": category}
        return {"action": "convention_lock", "category": category}
    if category == "calculation":
        if previous.get("category") == "calculation":
            return {"action": "escalate", "category": category}
        return {"action": "calculation_retry", "category": category}
    return {}


def _accepted_checkpoint_objects(accepted: dict) -> dict[str, dict]:
    checkpoints = {}
    for node_id, row in accepted.items():
        checkpoint = _checkpoint_object(row.get("content", ""))
        checkpoint.setdefault("content", row.get("content", ""))
        checkpoints[node_id] = checkpoint
    return checkpoints


def _deterministic_checker_report(verification: dict | None) -> str:
    if not verification:
        return ""
    passed = [
        check
        for check in verification.get("checks", [])
        if check.get("status") == "passed" and check.get("passed")
    ]
    if not passed:
        return ""
    return "\n".join(
        ["Deterministic Checker Report (Verified in Python):"]
        + [f"- {check['name']}: {check['message']}" for check in passed]
    )


def _snapshot_state(state: dict) -> dict:
    return {
        "schema_version": 2,
        "status": state["status"],
        "error": state.get("error", ""),
        "error_code": state.get("error_code"),
        "verification": state.get("verification", {}),
        "final_amplitude": state.get("final_amplitude", ""),
        "backtracking": [asdict(item) for item in state.get("backtracking", [])],
        "notation_contract": state.get("notation_contract", ""),
        "plan": [_step_dict(step) for step in state["steps"]],
        "queue": list(state["queue"]),
        "accepted": deepcopy(state["accepted"]),
        "attempts": [_attempt_dict(attempt) for attempt in state["attempts"]],
        "model_telemetry": deepcopy(state.get("model_telemetry", [])),
        "retry_counts": dict(state["retry_counts"]),
        "node_statuses": dict(state["node_statuses"]),
        "retired_ids": sorted(state["retired_ids"]),
        "insertion_count": state["insertion_count"],
        "replans_used": state["replans_used"],
        "issue_ledgers": {
            key: ledger.to_dict() for key, ledger in state.get("ledgers", {}).items()
        },
        "feedback": dict(state.get("feedback", {})),
        "last_proposals": dict(state.get("last_proposals", {})),
        "det_checks": dict(state.get("det_checks", {})),
        "hard_constraints": dict(state.get("hard_constraints", {})),
        "conventions": dict(state.get("conventions", {})),
        "routing": deepcopy(state.get("routing", {})),
        "interpretation": state.get("interpretation", ""),
        "lagrangian": state.get("lagrangian", ""),
        "strategy": state.get("strategy", ""),
        "assumptions": list(state.get("assumptions", [])),
        "planner_responses": list(state.get("planner_responses", [])),
        "profile": state.get("profile", {}),
        "eq_ledger": _ledger_from_accepted(state).to_dict(),
    }


def _attempt_dict(attempt: StepAttempt) -> dict:
    row = asdict(attempt)
    if attempt.substep_id is None:
        row.pop("substep_id", None)
    return row


def _aggregate_accepted(steps: list[DerivationStep], accepted: dict) -> list[dict]:
    result = []
    for step in steps:
        child_keys = [f"{step.id}.{child.id}" for child in step.substeps]
        if not child_keys or any(key not in accepted for key in child_keys):
            continue
        rows = [accepted[key] for key in child_keys]
        row = {
            "step_id": step.id,
            "goal": step.goal,
            "content": "\n\n".join(item["content"] for item in rows),
            "audit": "\n\n".join(item["audit"] for item in rows),
            "attempt": rows[-1]["attempt"],
        }
        if step.explicit_substeps:
            row["substeps"] = [
                {
                    "substep_id": child.id,
                    "goal": child.goal,
                    "content": accepted[f"{step.id}.{child.id}"]["content"],
                    "audit": accepted[f"{step.id}.{child.id}"]["audit"],
                    "attempt": accepted[f"{step.id}.{child.id}"]["attempt"],
                }
                for child in step.substeps
            ]
        result.append(row)
    return result


def _display_node_key(key: str, steps: list[DerivationStep]) -> str:
    node = next((item for item in _step_nodes(steps) if item["key"] == key), None)
    if node is not None and node["substep_id"] is None:
        return node["step_id"]
    return key


def _exhaust_node(
    candidate: dict,
    key: str,
    nodes: list[dict],
    dependencies: dict[str, list[str]],
    diagnostic: str,
) -> None:
    affected = {key}
    changed = True
    while changed:
        changed = False
        for node in nodes:
            if node["key"] not in affected and any(
                dependency in affected for dependency in dependencies.get(node["key"], [])
            ):
                affected.add(node["key"])
                changed = True
    candidate["status"] = "retry_exhausted"
    candidate["node_statuses"][key] = "retry_exhausted"
    for item in affected - {key}:
        candidate["node_statuses"][item] = "blocked"
    candidate["queue"] = [item for item in candidate["queue"] if item not in affected]
    parent, _, child = key.partition(".")
    candidate["error"] = (
        f"Checkpoint {parent!r}/{child!r} exhausted its retry budget; "
        f"last diagnostic: {diagnostic or 'not accepted'}"
    )


def _validate_insertion(
    insertion: dict,
    current: dict,
    state: dict,
    max_insertions: int,
    retry_budget: int,
) -> str:
    step = next(item for item in state["steps"] if item.id == current["step_id"])
    child_name = current["substep_id"] or "main"
    children = list(step.substeps)
    by_id = {child.id: child for child in children}
    requested_id = insertion.get("id")
    goal = insertion.get("goal")
    dependencies = insertion.get("depends_on", [])
    if (
        not isinstance(requested_id, str)
        or not _STEP_ID.fullmatch(requested_id)
        or not isinstance(goal, str)
        or not goal.strip()
        or len(goal.strip()) > 500
        or not isinstance(dependencies, list)
        or any(not isinstance(item, str) for item in dependencies)
        or len(dependencies) != len(set(dependencies))
    ):
        return "INSERT_SUBSTEP has an invalid id, goal, or dependency list."
    inserted_key = f"{step.id}.{requested_id}"
    if inserted_key in state["retired_ids"] or requested_id in by_id:
        return "INSERT_SUBSTEP id collides with a current or retired child."
    if state["insertion_count"] >= max_insertions:
        return "INSERT_SUBSTEP run limit is exhausted."
    if len(children) >= 20 or len(state["retired_ids"]) >= 120:
        return "INSERT_SUBSTEP exceeds the child or lifetime node cap."
    if state["retry_counts"].get(current["key"], 0) >= retry_budget:
        return "The rejected target has no retry budget available for insertion."
    target = by_id.get(child_name)
    if target is None:
        return "INSERT_SUBSTEP target no longer exists."
    if (
        step.id == state["steps"][0].id
        and child_name == step.substeps[0].id
        and not re.search(r"lagrangian|action|\bL\s*=", goal, re.IGNORECASE)
    ):
        return "The first substep must continue to establish the Lagrangian."
    local_ancestors = set()
    pending = list(target.depends_on)
    while pending:
        ancestor = pending.pop()
        if ancestor not in local_ancestors:
            local_ancestors.add(ancestor)
            pending.extend(by_id[ancestor].depends_on)
    if any(
        dependency not in local_ancestors or f"{step.id}.{dependency}" not in state["accepted"]
        for dependency in dependencies
    ):
        return "INSERT_SUBSTEP dependencies must be accepted local ancestors of the target."
    return ""


def run_autonomous_derivation(
    task,
    derivation_llm,
    audit_llm,
    runs_dir: str | Path = "runs",
    max_step_retries=5,
    on_event=None,
    self_consistency_samples=0,
    max_replans=1,
    max_substep_retries=None,
    max_substep_insertions=3,
    convention_overrides: dict | None = None,
    model_router=None,
) -> AutonomousResult:
    """Run a bounded parent/substep DAG, checkpointing each committed transition."""
    for name, value in (
        ("max_step_retries", max_step_retries),
        ("max_replans", max_replans),
        ("max_substep_insertions", max_substep_insertions),
    ):
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError(f"{name} must be a non-negative integer")
    if max_substep_retries is not None and (
        not isinstance(max_substep_retries, int)
        or isinstance(max_substep_retries, bool)
        or max_substep_retries < 0
    ):
        raise ValueError("max_substep_retries must be a non-negative integer")
    if max_substep_retries is None:
        max_substep_retries = max_step_retries
    if not task.derivation_prompt.strip():
        raise ValueError(f"task {task.name!r} has no derivation prompt")
    stamp = time.strftime("%Y%m%d-%H%M%S")
    run_label = getattr(task, "run_name", None) or task.name
    run_dir = Path(runs_dir) / f"{stamp}-{run_label}-agent"
    suffix = 1
    while run_dir.exists():
        suffix += 1
        run_dir = Path(runs_dir) / f"{stamp}-{run_label}-agent-{suffix}"
    run_dir.mkdir(parents=True)
    log = _RunLog(on_event)
    result = AutonomousResult(
        task=task.name,
        status="failed",
        run_dir=str(run_dir),
        derivation_model=getattr(
            derivation_llm, "name", "role-based-router" if model_router else "unknown"
        ),
        audit_model=getattr(audit_llm, "name", "role-based-router" if model_router else "unknown"),
        model_router_enabled=model_router is not None,
    )
    last_written_reports = None
    (run_dir / "prompt.md").write_text(task.derivation_prompt, encoding="utf-8")
    run_metadata = {
        "task": task.name,
        "workflow": "autonomous_stepwise_audit",
        "max_step_retries": max_step_retries,
        "max_substep_retries": max_substep_retries,
        "max_substep_insertions": max_substep_insertions,
        "max_replans": max_replans,
        "streaming": bool(model_router is not None or getattr(derivation_llm, "stream", False)),
    }
    if model_router is not None:
        run_metadata["model_router"] = {
            "base_url": model_router.config.base_url,
            "roles": {
                role: [
                    {"model_id": spec.model_id, "family": spec.family}
                    for spec in specs
                ]
                for role, specs in model_router.config.roles.items()
            },
        }
    else:
        run_metadata.update(
            {
                "derivation_model": result.derivation_model,
                "audit_model": result.audit_model,
                "derivation_client": (
                    derivation_llm.describe()
                    if hasattr(derivation_llm, "describe")
                    else {"name": result.derivation_model}
                ),
                "audit_client": (
                    audit_llm.describe()
                    if hasattr(audit_llm, "describe")
                    else {"name": result.audit_model}
                ),
            }
        )
    (run_dir / "meta.json").write_text(json.dumps(run_metadata, indent=2), encoding="utf-8")
    state = {
        "status": "running",
        "steps": [],
        "queue": [],
        "accepted": {},
        "attempts": [],
        "model_telemetry": [],
        "retry_counts": {},
        "node_statuses": {},
        "retired_ids": set(),
        "insertion_count": 0,
        "replans_used": 0,
        "ledgers": {},
        "feedback": {},
        "routing": {},
        "conventions": {},
        "error": "",
        "error_code": None,
        "verification": {},
        "final_amplitude": "",
        "backtracking": [],
        "notation_contract": "",
        "interpretation": "",
        "lagrangian": "",
        "strategy": "",
        "assumptions": [],
        "planner_responses": [],
    }
    initial_snapshot = run_dir / "checkpoints.json"

    def _apply_public_state(candidate: dict) -> None:
        result.status = candidate["status"]
        result.error = candidate.get("error", "")
        result.error_code = candidate.get("error_code")
        result.verification = candidate.get("verification", {})
        result.final_amplitude = candidate.get("final_amplitude", "")
        result.backtracking = candidate.get("backtracking", [])
        result.notation_contract = candidate.get("notation_contract", "")
        result.interpretation = candidate.get("interpretation", "")
        result.lagrangian = candidate.get("lagrangian", "")
        result.strategy = candidate.get("strategy", "")
        result.assumptions = candidate.get("assumptions", [])
        result.plan = [_step_dict(step) for step in candidate["steps"]]
        result.attempts = candidate["attempts"]
        result.model_telemetry = candidate.get("model_telemetry", [])
        result.accepted_steps = _aggregate_accepted(candidate["steps"], candidate["accepted"])
        if any(step.explicit_substeps for step in candidate["steps"]):
            result.child_statuses = {
                node["key"]: {
                    "parent_step_id": node["step_id"],
                    "substep_id": node["substep_id"] or "main",
                    "status": candidate["node_statuses"].get(node["key"], "pending"),
                    "attempts": sum(
                        item.step_id == node["step_id"] and item.substep_id == node["substep_id"]
                        for item in candidate["attempts"]
                    ),
                }
                for node in _step_nodes(candidate["steps"])
            }
        by_key = {node["key"]: node for node in _step_nodes(candidate["steps"])}
        result.issue_ledger = {
            (
                by_key[key]["step_id"]
                if key in by_key and by_key[key]["substep_id"] is None
                else key
            ): ledger.to_dict()
            for key, ledger in candidate["ledgers"].items()
        }
        result.open_issues = {
            (
                by_key[key]["step_id"]
                if key in by_key and by_key[key]["substep_id"] is None
                else key
            ): {issue.harness_id: issue.text for issue in ledger.open_issues()}
            for key, ledger in candidate["ledgers"].items()
            if ledger.open_issues()
        }
        result.minor_notes = [
            note for ledger in candidate["ledgers"].values() for note in ledger.minor
        ]

    def refresh_reports(force: bool = False) -> None:
        nonlocal last_written_reports
        accepted_children = deepcopy(state["accepted"])
        rendered, render_succeeded = _render_markdown_reports(result, accepted_children)
        projection = tuple(
            rendered.get(filename) for filename in ("result.md", "steps.md", "response.md")
        )
        if not force and projection == last_written_reports:
            return
        markdown_succeeded = _write_markdown_reports(result, accepted_children, rendered)
        shareable_succeeded = _write_shareable_reports(result, accepted_children)
        if markdown_succeeded and shareable_succeeded:
            last_written_reports = projection

    def publish(candidate: dict) -> None:
        nonlocal state
        _atomic_checkpoint(initial_snapshot, _snapshot_state(candidate))
        state = candidate
        _apply_public_state(candidate)
        refresh_reports()

    def graph(candidate: dict):
        nodes = _step_nodes(candidate["steps"])
        by_key = {node["key"]: node for node in nodes}
        dependencies = {
            key: _node_dependencies(node, by_key, candidate["steps"])
            for key, node in by_key.items()
        }
        return nodes, by_key, dependencies

    def ready_keys(candidate: dict, candidates=None) -> list[str]:
        nodes, _by_key, dependencies = graph(candidate)
        selected = set(candidates) if candidates is not None else set(candidate["node_statuses"])
        return [
            node["key"]
            for node in nodes
            if node["key"] in selected
            and candidate["node_statuses"].get(node["key"]) not in ("accepted", "blocked")
            and node["key"] not in candidate["queue"]
            and all(dependency in candidate["accepted"] for dependency in dependencies[node["key"]])
        ]

    def enqueue(candidate: dict, keys=None, front=False) -> None:
        newly_ready = ready_keys(candidate, keys)
        if front:
            candidate["queue"] = newly_ready + [
                key for key in candidate["queue"] if key not in newly_ready
            ]
        else:
            candidate["queue"].extend(key for key in newly_ready if key not in candidate["queue"])

    def retry_limit(node: dict) -> int:
        return max_substep_retries if node["substep_id"] is not None else max_step_retries

    def ancestors(node_key: str, dependency_map: dict[str, list[str]]) -> set[str]:
        found = set()
        pending = list(dependency_map.get(node_key, []))
        while pending:
            item = pending.pop()
            if item not in found:
                found.add(item)
                pending.extend(dependency_map.get(item, []))
        return found

    def parent_ancestors(parent_id: str, steps: list[DerivationStep]) -> set[str]:
        by_parent = {step.id: step for step in steps}
        found = set()
        pending = list(by_parent[parent_id].depends_on)
        while pending:
            parent = pending.pop()
            if parent not in found:
                found.add(parent)
                pending.extend(by_parent[parent].depends_on)
        return found

    def authorized_target(
        parsed: ParsedAudit, verdict: str, node: dict, candidate: dict
    ) -> tuple[str, str]:
        raw = parsed.invalidate.strip()
        current = node["key"]
        if raw.casefold() in ("", "none", "current"):
            return "current", ""
        if raw.casefold() == "plan":
            if verdict != "REJECT" or parsed.insert_substep:
                return "invalid", (
                    "PLAN invalidation is only valid with REJECT and without insertion."
                )
            return "plan", ""
        if raw == node["step_id"]:
            if node["substep_id"] is not None and verdict == "REJECT":
                if parsed.insert_substep:
                    return "invalid", "A parent target is valid only with REJECT."
                return f"parent:{raw}", ""
            return "current", ""
        nodes, by_key, dependency_map = graph(candidate)
        if raw in {step.id for step in candidate["steps"]}:
            allowed = parent_ancestors(node["step_id"], candidate["steps"])
            if raw in allowed and all(
                f"{raw}.{child.id}" in candidate["accepted"]
                for step in candidate["steps"]
                if step.id == raw
                for child in step.substeps
            ):
                if verdict != "REJECT" or parsed.insert_substep:
                    return "invalid", "An ancestor target is valid only with REJECT."
                return f"parent:{raw}", ""
            return "invalid", "Parent target is not an accepted strict ancestor."
        if raw in by_key:
            if raw in ancestors(current, dependency_map) and raw in candidate["accepted"]:
                if verdict != "REJECT" or parsed.insert_substep:
                    return "invalid", "A child ancestor target is valid only with REJECT."
                return f"node:{raw}", ""
        return "invalid", "Audit target is unknown, unaccepted, future, or unrelated."

    def accepted_context(node: dict, candidate: dict) -> list[dict]:
        nodes, by_key, dependencies = graph(candidate)
        required = set(dependencies[node["key"]])
        return [
            {
                "step_id": by_key[item["key"]]["step_id"],
                **(
                    {"substep_id": by_key[item["key"]]["substep_id"]}
                    if by_key[item["key"]]["substep_id"]
                    else {}
                ),
                "goal": by_key[item["key"]]["goal"],
                "content": candidate["accepted"][item["key"]]["content"],
            }
            for item in nodes
            if item["key"] in required and item["key"] in candidate["accepted"]
        ]

    def sync_failure(code: str, message: str) -> None:
        result.status = "failed"
        result.error_code = code
        result.error = message
        result.accepted_steps = _aggregate_accepted(state["steps"], state["accepted"])
        result.attempts = state["attempts"]
        result.model_telemetry = state.get("model_telemetry", [])

    try:
        log.emit(
            "plan.started",
            "planning",
            message="Derivation agent is interpreting the problem.",
        )
        profile = load_profile(task)
        if profile is None:
            try:
                profile = classify_profile(task.derivation_prompt)
            except PlanError:
                profile = TheoryProfile(
                    task_id="unclassified",
                    particles=(),
                    external_gauge_bosons=(),
                    loop_order=0,
                    gauge_group="unknown",
                    output_target="unknown",
                )
        if convention_overrides:
            profile = replace(
                profile,
                conventions={**profile.conventions, **convention_overrides},
            )
        state["profile"] = profile.to_dict()
        state["conventions"] = deepcopy(profile.conventions)
        plan_system = assemble("plan", profile)
        derive_system = assemble("derive", profile)
        audit_system = assemble("audit", profile)
        scalar_profile = "scalar_1loop" in profile.modules
        hard = conventions_from_prompt(task.derivation_prompt) if scalar_profile else None
        state["hard_constraints"] = hard.as_dict() if hard is not None else {}
        state["notation_contract"] = build_notation_contract(profile, state["hard_constraints"])
        result.notation_contract = state["notation_contract"]
        (run_dir / "profile.json").write_text(
            json.dumps(profile.to_dict(), indent=2), encoding="utf-8"
        )
        log.emit("profile.ready", "planning", profile=profile.to_dict())
        planner_constraints = hard.as_dict() if hard is not None else None
        plan_request = _planner_message(
            task.derivation_prompt, profile, planner_constraints, model_router is not None
        )
        for plan_round in range(2):
            try:
                plan_text, call_telemetry, _plan_truncated = _routed_complete(
                    derivation_llm,
                    model_router,
                    "deriver_primary",
                    plan_system,
                    [{"role": "user", "text": plan_request}],
                    _token_handler(log, "planning", "derivation"),
                    attempt=plan_round + 1,
                )
            except LLMError as exc:
                failed_telemetry = getattr(exc, "telemetry", [])
                if failed_telemetry:
                    failed_candidate = deepcopy(state)
                    failed_candidate["model_telemetry"].extend(failed_telemetry)
                    publish(failed_candidate)
                raise
            plan_candidate = deepcopy(state)
            plan_candidate["planner_responses"].append(plan_text)
            plan_candidate["model_telemetry"].extend(call_telemetry)
            publish(plan_candidate)
            (run_dir / "plan_raw.md").write_text(plan_text, encoding="utf-8")
            try:
                (
                    result.interpretation,
                    result.lagrangian,
                    result.strategy,
                    result.assumptions,
                ) = _plan_overview(plan_text)
                steps = (
                    _scalar_eft_plan(profile)
                    if profile.output_target == "scalar_eft_amplitudes"
                    else parse_plan(plan_text)
                )
            except PlanError as exc:
                if plan_round:
                    raise
                feedback = (
                    f"The previous plan failed validation: {exc}\n"
                    "Reissue the complete JSON plan with corrected dependencies. "
                    "Top-level depends_on entries must refer only to earlier top-level "
                    "step IDs; substep IDs are valid only in depends_on of later sibling "
                    "substeps under the same parent."
                )
                plan_request = _planner_message(
                    task.derivation_prompt + "\n\nPlan validation feedback: " + feedback,
                    profile,
                    planner_constraints,
                    model_router is not None,
                )
                log.emit(
                    "plan.validation_retry",
                    "planning",
                    message=feedback,
                )
                continue
            proposed = lagrangian_sign_from_text(result.lagrangian)
            if (
                not scalar_profile
                or hard is None
                or proposed is None
                or proposed == hard.lagrangian_sign
                or plan_round
            ):
                break
            conflict = (
                f"The proposed Lagrangian uses interaction sign {proposed:+d}, but the problem "
                f"states a binding convention with sign {hard.lagrangian_sign:+d}: "
                f"L_int = {hard.lagrangian_sign:+d}*c4*phi^4/4!, hence A_tree = {hard.tree}. "
                "Re-plan using the stated convention. Do not record it as an ambiguity and do "
                "not substitute a stability requirement the problem did not ask for."
            )
            log.emit("plan.convention_conflict", "planning", message=conflict)
            plan_request = _planner_message(
                task.derivation_prompt + "\n\nBinding correction: " + conflict,
                profile,
                planner_constraints,
                model_router is not None,
            )
        state["interpretation"] = result.interpretation
        state["lagrangian"] = result.lagrangian
        state["strategy"] = result.strategy
        state["assumptions"] = list(result.assumptions)
        first_step = steps[0]
        if not _step_establishes_lagrangian(first_step):
            first_goals = [first_step.goal]
            first_goals.extend(child.goal for child in first_step.substeps)
            raise PlanError(
                "first plan step must establish and justify the Lagrangian "
                f"(step/substep goals were: {' | '.join(first_goals)[:160]!r})"
            )
        state["steps"] = steps
        nodes = _step_nodes(steps)
        state["node_statuses"] = {node["key"]: "pending" for node in nodes}
        state["retired_ids"] = set(state["node_statuses"])
        enqueue(state)
        (run_dir / "plan.json").write_text(
            json.dumps([_step_dict(step) for step in steps], indent=2), encoding="utf-8"
        )
        publish(deepcopy(state))
        log.emit(
            "plan.ready",
            "generating",
            interpretation=result.interpretation,
            lagrangian=result.lagrangian,
            strategy=result.strategy,
            assumptions=result.assumptions,
            steps=result.plan,
            message="Derivation plan is ready.",
        )
        while state["status"] == "running":
            unfinished = [
                key
                for key, status in state["node_statuses"].items()
                if status not in ("accepted", "blocked")
            ]
            if not unfinished:
                last_content = result.accepted_steps[-1]["content"] if result.accepted_steps else ""
                log.emit("verification.started", "verifying")
                verification = run_checks(
                    profile,
                    last_content,
                    _ledger_from_accepted(state),
                    contract=state["notation_contract"],
                    prompt=task.derivation_prompt,
                    hard_constraints=state.get("hard_constraints", {}),
                    accepted_checkpoints=_accepted_checkpoint_objects(state["accepted"]),
                    conventions=state.get("conventions", {}),
                )
                candidate = deepcopy(state)
                candidate["verification"] = verification
                if not verification["available"]:
                    candidate["verification"]["message"] = (
                        "No task-specific deterministic reference verifier is configured; "
                        "only the independent AI audit completed."
                    )
                    candidate["final_amplitude"] = _final_answer_text(
                        last_content, profile.final_keys
                    )
                    publish(candidate)
                    break

                accepted_attempt = max(
                    (
                        index
                        for index, item in enumerate(candidate["attempts"])
                        if item.status == "accepted"
                    ),
                    default=None,
                )
                if verification["passed"]:
                    if accepted_attempt is not None:
                        candidate["attempts"][accepted_attempt].deterministic_checks = verification
                    candidate["final_amplitude"] = _final_answer_text(
                        last_content, profile.final_keys
                    )
                    publish(candidate)
                    log.emit(
                        "verification.finished",
                        "verifying",
                        passed=True,
                        checks=verification["checks"],
                    )
                    break

                nodes_now, by_key_now, deps_now = graph(candidate)
                final_owners = [
                    item["key"]
                    for item in nodes_now
                    if item["key"] in candidate["accepted"]
                    and (
                        _FINAL_BLOCK.search(candidate["accepted"][item["key"]]["content"])
                        or set(
                            extract_final_expr(candidate["accepted"][item["key"]]["content"])
                        ).intersection(profile.final_keys)
                    )
                ]
                failed_key = final_owners[-1] if final_owners else nodes_now[-1]["key"]
                failed_node = by_key_now[failed_key]
                attempt_index = next(
                    index
                    for index in range(len(candidate["attempts"]) - 1, -1, -1)
                    if candidate["attempts"][index].step_id == failed_node["step_id"]
                    and candidate["attempts"][index].substep_id == failed_node["substep_id"]
                )
                failed_attempt = candidate["attempts"][attempt_index]
                failed_attempt.status = "deterministic_rejection"
                failed_attempt.deterministic_checks = verification
                diagnostic = _check_failure_feedback(verification)
                affected = {failed_key}
                changed = True
                while changed:
                    changed = False
                    for item in nodes_now:
                        if item["key"] not in affected and any(
                            dependency in affected for dependency in deps_now[item["key"]]
                        ):
                            affected.add(item["key"])
                            changed = True
                ordered_affected = [item["key"] for item in nodes_now if item["key"] in affected]
                exhausted = [
                    item
                    for item in ordered_affected
                    if candidate["retry_counts"].get(item, 0) >= retry_limit(by_key_now[item])
                ]
                if exhausted:
                    for item in ordered_affected:
                        row = candidate["accepted"].get(item, {})
                        if row.get("proposal"):
                            candidate.setdefault("last_proposals", {})[item] = row["proposal"]
                        candidate.setdefault("det_checks", {})[item] = verification["checks"]
                        candidate["accepted"].pop(item, None)
                        candidate["node_statuses"][item] = "pending"
                    _exhaust_node(candidate, failed_key, nodes_now, deps_now, diagnostic)
                    publish(candidate)
                    log.emit(
                        "verification.finished",
                        "verifying",
                        passed=False,
                        checks=verification["checks"],
                    )
                    break
                for item in ordered_affected:
                    row = candidate["accepted"].get(item, {})
                    if row.get("proposal"):
                        candidate.setdefault("last_proposals", {})[item] = row["proposal"]
                    candidate.setdefault("det_checks", {})[item] = verification["checks"]
                    candidate["accepted"].pop(item, None)
                    candidate["node_statuses"][item] = "pending"
                    candidate["retry_counts"][item] = candidate["retry_counts"].get(item, 0) + 1
                    candidate["feedback"][item] = diagnostic
                candidate["queue"] = [failed_key] + [
                    item for item in candidate["queue"] if item not in affected
                ]
                invalidated = [
                    _display_node_key(item, candidate["steps"]) for item in ordered_affected
                ]
                candidate["backtracking"].append(
                    Backtrack(
                        _display_node_key(failed_key, candidate["steps"]),
                        invalidated,
                        diagnostic,
                    )
                )
                publish(candidate)
                log.emit(
                    "verification.finished",
                    "verifying",
                    passed=False,
                    checks=verification["checks"],
                )
                log.emit(
                    "backtracking.started",
                    "revising",
                    target_step_id=_display_node_key(failed_key, candidate["steps"]),
                    invalidated_steps=invalidated,
                    diagnostic=diagnostic,
                )
                continue
            if not state["queue"]:
                candidate = deepcopy(state)
                candidate["status"] = "failed"
                candidate["error_code"] = "scheduler_stalled"
                candidate["error"] = (
                    "Checkpoint scheduler stalled with unfinished nodes: " + ", ".join(unfinished)
                )
                publish(candidate)
                break

            key = state["queue"][0]
            nodes, by_key, dependency_map = graph(state)
            node = by_key.get(key)
            if node is None or any(
                dependency not in state["accepted"] for dependency in dependency_map[key]
            ):
                candidate = deepcopy(state)
                candidate["queue"] = [item for item in candidate["queue"] if item != key]
                publish(candidate)
                continue
            candidate = deepcopy(state)
            candidate["queue"].pop(0)
            candidate["node_statuses"][key] = "generating"
            publish(candidate)
            state_node = by_key[key]
            step = next(item for item in state["steps"] if item.id == state_node["step_id"])
            child = next(
                item for item in step.substeps if item.id == (state_node["substep_id"] or "main")
            )
            attempt_number = (
                sum(
                    attempt.step_id == node["step_id"] and attempt.substep_id == node["substep_id"]
                    for attempt in state["attempts"]
                )
                + 1
            )
            dependency_rows = accepted_context(node, state)
            first_node = nodes[0]["key"]
            prompt = {
                "problem_context": {
                    "interpretation": result.interpretation,
                    "assumptions": result.assumptions,
                    "strategy": result.strategy,
                },
                "planner_lagrangian": result.lagrangian,
                "current_step": {
                    "id": node["step_id"],
                    "goal": step.goal,
                    "substep_id": node["substep_id"] or "main",
                    "substep_goal": child.goal,
                },
                "accepted_dependencies": dependency_rows,
                "notation_contract": result.notation_contract,
                "hard_constraints": state.get("hard_constraints", {}),
            }
            if key == first_node:
                prompt["original_problem"] = task.derivation_prompt
            preferred_role = (
                node.get("preferred_deriver_role")
                or (
                    "deriver_escalation"
                    if re.search(r"\btrack\s*b\b|top[\s-]*down", step.goal, re.IGNORECASE)
                    else "deriver_primary"
                )
            )
            generation_role = preferred_role
            avoid_generation_families = None
            escalated = attempt_number >= 3
            if model_router is not None:
                (
                    generation_role,
                    avoid_generation_families,
                    escalated,
                ) = model_router.deriver_role_for_attempt(preferred_role, attempt_number)
            route = (state.get("routing") or {}).get(key) or {}
            route_action = route.get("action")
            if route_action == "escalate":
                generation_role = (
                    "deriver_escalation"
                    if preferred_role == "deriver_primary"
                    else "deriver_primary"
                )
                escalated = True
                prior_families = _prior_generation_families(state, node)
                if prior_families:
                    avoid_generation_families = {
                        *(avoid_generation_families or set()),
                        *prior_families,
                    }
            prior_truncations = sum(
                1
                for item in state.get("attempts", [])
                if item.step_id == node["step_id"]
                and item.substep_id == node["substep_id"]
                and item.truncated
            )
            generation_max_tokens = _escalated_token_budget(
                model_router, generation_role, prior_truncations
            )
            last_node = nodes[-1]["key"]
            markov = profile.output_target in {
                "spin_avg_M2",
                "renormalized_1loop",
                "vacuum_polarization",
                "form_factors",
            }
            feedback = state["feedback"].get(key, "")
            revision = None
            if feedback:
                ledger = state["ledgers"].get(key, IssueLedger())
                revision = {
                    "previous_proposal": state.get("last_proposals", {}).get(key, ""),
                    "blocking_issues": [issue.text for issue in ledger.open_issues()],
                    "open_issue_ids": sorted(issue.harness_id for issue in ledger.open_issues()),
                    "deterministic_checks": state.get("det_checks", {}).get(key, []),
                    "diagnostic": feedback,
                }
                if prior_truncations:
                    revision["truncated_retry"] = True
            route_directive = None
            if route_action == "convention_lock":
                route_directive = (
                    "Convention lock: follow the pinned conventions verbatim; never rescale "
                    "or substitute textbook signs."
                )
            elif route_action == "calculation_retry":
                route_directive = (
                    "Calculation retry: correct the flagged algebra using the attached "
                    "deterministic Python checker diff; keep the established derivation."
                )
            if route_directive:
                if revision is not None:
                    revision["routing_directive"] = route_directive
                prompt["routing_directive"] = route_directive
            if markov:
                ancestors_for_node = ancestors(key, dependency_map)
                dep_keys = [item["key"] for item in nodes if item["key"] in ancestors_for_node]
                ledger_rows = _ledger_from_accepted(state).for_deps(dep_keys)
                prompt = markovian_prompt(
                    profile,
                    result.notation_contract,
                    ledger_rows,
                    node,
                    step.goal,
                    child.goal,
                    revision=revision,
                    is_last=key == last_node,
                )
                dependency_rows = []
            elif feedback:
                prompt["revision_mode"] = revision
            if key == last_node and not markov:
                prompt["safe_syntax"] = safe_syntax_spec()
            event_ids = {"step_id": node["step_id"]}
            if node["substep_id"] is not None:
                event_ids["substep_id"] = node["substep_id"]
            log.emit(
                "step.generating",
                "generating",
                **event_ids,
                attempt=attempt_number,
                goal=child.goal,
            )
            proposal_parts = []
            generation_telemetry = []
            generation_truncated = False
            consensus_checks = None
            generation_family = None
            generation_model_id = None
            referee_used = False
            token_receiver = _token_handler(
                log,
                "generating",
                "derivation",
                node["step_id"],
                proposal_parts,
                node["substep_id"],
            )
            try:
                if model_router is not None and node.get("consensus"):
                    consensus_run = model_router.run_consensus(
                        derive_system,
                        [{"role": "user", "text": json.dumps(prompt, ensure_ascii=False)}],
                        attempt=attempt_number,
                        preferred_role=preferred_role,
                    )
                    generation_telemetry.extend(
                        row
                        for item in consensus_run.candidates
                        for row in item.attempts
                    )
                    generation_telemetry.extend(
                        row
                        for error in consensus_run.errors
                        for row in error.telemetry
                    )
                    evaluated = [
                        (
                            item,
                            _evaluate_step_candidate(
                                item.text, profile, state, result, task, node, key, last_node
                            ),
                        )
                        for item in consensus_run.candidates
                    ]
                    passed = [item for item in evaluated if not item[1][0]]
                    if len(passed) == 1:
                        selected_completion, consensus_checks = passed[0]
                    else:
                        selected_completion = evaluated[0][0]
                        selected_checks = evaluated[0][1]
                        if len(evaluated) > 1:
                            alternate_completion, alternate_checks = evaluated[1]
                            expressions_diff = _consensus_expression_diff(
                                selected_completion.text, alternate_completion.text
                            )
                            both_pass = not selected_checks[0] and not alternate_checks[0]
                            both_fail_differently = (
                                selected_checks[0]
                                and alternate_checks[0]
                                and selected_checks[0] != alternate_checks[0]
                            )
                            if expressions_diff and (both_pass or both_fail_differently):
                                referee_prompt = {
                                    "instruction": (
                                        "Compare two independent derivations. Use the "
                                        "deterministic-check results and expression diff to "
                                        "select or synthesize the correct candidate. Return a "
                                        "clean derivation step only, not a critique."
                                    ),
                                    "candidate_a": selected_completion.text,
                                    "candidate_a_checks": {
                                        "diagnostic": selected_checks[0],
                                        "passed": selected_checks[2]["passed"]
                                        if selected_checks[2]
                                        else not selected_checks[0],
                                    },
                                    "candidate_b": alternate_completion.text,
                                    "candidate_b_checks": {
                                        "diagnostic": alternate_checks[0],
                                        "passed": alternate_checks[2]["passed"]
                                        if alternate_checks[2]
                                        else not alternate_checks[0],
                                    },
                                    "expression_diff": expressions_diff,
                                }
                                referee = model_router.complete(
                                    "auditor_pool",
                                    (
                                        "You are a third-family derivation referee. You have no "
                                        "tools. Evaluate the provided deterministic Python "
                                        "checker results and return only the corrected step."
                                    ),
                                    [
                                        {
                                            "role": "user",
                                            "text": json.dumps(referee_prompt, ensure_ascii=False),
                                        }
                                    ],
                                    attempt=attempt_number,
                                    avoid_families={
                                        selected_completion.telemetry["family"],
                                        alternate_completion.telemetry["family"],
                                    },
                                    consensus_used=True,
                                    preferred_family="qwen",
                                )
                                generation_telemetry.extend(referee.attempts)
                                proposal = referee.text
                                generation_family = referee.telemetry["family"]
                                generation_model_id = referee.telemetry["model_id"]
                                consensus_checks = None
                                referee_used = True
                                generation_truncated = bool(referee.truncated)
                            else:
                                consensus_checks = selected_checks
                        else:
                            consensus_checks = selected_checks
                    if not referee_used:
                        proposal = selected_completion.text
                        generation_family = selected_completion.telemetry["family"]
                        generation_model_id = selected_completion.telemetry["model_id"]
                        generation_truncated = bool(selected_completion.truncated)
                else:
                    proposal, generation_telemetry, generation_truncated = _routed_complete(
                        derivation_llm,
                        model_router,
                        generation_role,
                        derive_system,
                        [{"role": "user", "text": json.dumps(prompt, ensure_ascii=False)}],
                        token_receiver if model_router is None else lambda _token: None,
                        attempt=attempt_number,
                        avoid_families=avoid_generation_families,
                        escalated=escalated,
                        max_tokens=generation_max_tokens,
                    )
                    generation_family = next(
                        (
                            item.get("family")
                            for item in reversed(generation_telemetry)
                            if not item.get("error")
                        ),
                        None,
                    )
                    generation_model_id = next(
                        (
                            item.get("model_id")
                            for item in reversed(generation_telemetry)
                            if not item.get("error")
                        ),
                        None,
                    )
                applicable_checkers = {
                    *profile.checker_ids,
                    *profile.substep_checkers.get(node["substep_id"] or "", ()),
                    *profile.substep_checkers.get(node["step_id"], ()),
                }
                force_repair = route_action == "repair_utility"
                if model_router is not None and (
                    force_repair
                    or "cas_sympy" in applicable_checkers
                    or _checkpoint_block_invalid(proposal)
                ):
                    proposal, repair_telemetry = _repair_checkpoint_with_utility(
                        model_router, proposal, attempt_number, force=force_repair
                    )
                    generation_telemetry.extend(repair_telemetry)
                    if repair_telemetry:
                        consensus_checks = None
                if generation_model_id:
                    for telemetry_row in reversed(generation_telemetry):
                        if (
                            telemetry_row.get("model_id") == generation_model_id
                            and not telemetry_row.get("error")
                        ):
                            telemetry_row["selected_as_derivation"] = True
                            break
                if model_router is not None:
                    token_receiver(proposal)
            except LLMError as exc:
                generation_telemetry.extend(getattr(exc, "telemetry", []))
                candidate = deepcopy(state)
                candidate["model_telemetry"].extend(generation_telemetry)
                candidate["attempts"].append(
                    StepAttempt(
                        node["step_id"],
                        attempt_number,
                        "".join(proposal_parts),
                        "UNAVAILABLE",
                        str(exc),
                        "generation_failed",
                        substep_id=node["substep_id"],
                        model_telemetry=generation_telemetry,
                    )
                )
                candidate["node_statuses"][key] = "generation_failed"
                publish(candidate)
                raise
            if not proposal.strip():
                candidate = deepcopy(state)
                candidate["model_telemetry"].extend(generation_telemetry)
                candidate["attempts"].append(
                    StepAttempt(
                        node["step_id"],
                        attempt_number,
                        proposal,
                        "UNCERTAIN",
                        "Derivation agent returned an empty step.",
                        "generation_failed",
                        substep_id=node["substep_id"],
                        model_telemetry=generation_telemetry,
                    )
                )
                candidate["node_statuses"][key] = "generation_failed"
                publish(candidate)
                raise LLMError(f"Derivation agent returned an empty step for {key!r}.")

            if generation_truncated:
                diagnostic = (
                    "Previous response hit the output limit. Re-emit a terse, compact "
                    "derivation: minimal prose, complete equations and checkpoint block."
                )
                attempt = StepAttempt(
                    node["step_id"],
                    attempt_number,
                    proposal,
                    "TRUNCATED",
                    diagnostic,
                    "truncated_rejected",
                    substep_id=node["substep_id"],
                    model_telemetry=generation_telemetry,
                    truncated=True,
                )
                candidate = deepcopy(state)
                candidate["model_telemetry"].extend(generation_telemetry)
                candidate["attempts"].append(attempt)
                candidate["node_statuses"][key] = "rejected"
                candidate["feedback"][key] = diagnostic
                candidate.get("routing", {}).pop(key, None)
                if candidate["retry_counts"].get(key, 0) >= retry_limit(node):
                    _exhaust_node(candidate, key, nodes, dependency_map, diagnostic)
                    publish(candidate)
                    log.emit(
                        "step.rejected",
                        "rejected",
                        **event_ids,
                        attempt=attempt_number,
                        diagnostic=diagnostic,
                        audit_verdict="TRUNCATED",
                    )
                    break
                candidate["retry_counts"][key] = candidate["retry_counts"].get(key, 0) + 1
                candidate["node_statuses"][key] = "pending"
                candidate["queue"] = [key] + [item for item in candidate["queue"] if item != key]
                publish(candidate)
                log.emit(
                    "step.rejected",
                    "rejected",
                    **event_ids,
                    attempt=attempt_number,
                    diagnostic=diagnostic,
                    audit_verdict="TRUNCATED",
                )
                continue

            attempt = StepAttempt(
                node["step_id"],
                attempt_number,
                proposal,
                "PENDING",
                "",
                "generated",
                substep_id=node["substep_id"],
                model_telemetry=generation_telemetry,
            )
            candidate = deepcopy(state)
            candidate["model_telemetry"].extend(generation_telemetry)
            candidate["attempts"].append(attempt)
            candidate.setdefault("last_proposals", {})[key] = proposal
            candidate["node_statuses"][key] = "awaiting_audit"
            publish(candidate)
            attempt_index = len(state["attempts"]) - 1
            hygiene, _step_checker_ids, step_verification = (
                consensus_checks
                if consensus_checks is not None
                else _evaluate_step_candidate(
                    proposal, profile, state, result, task, node, key, last_node
                )
            )
            if step_verification is not None:
                attempt = deepcopy(state["attempts"][attempt_index])
                attempt.deterministic_checks = step_verification
                candidate = deepcopy(state)
                candidate["attempts"][attempt_index] = attempt
                publish(candidate)
            if hygiene:
                attempt = deepcopy(state["attempts"][attempt_index])
                attempt.verdict = "HYGIENE"
                attempt.diagnostic = hygiene
                attempt.status = (
                    "deterministic_rejection"
                    if attempt.deterministic_checks is not None
                    else "hygiene_rejected"
                )
                candidate = deepcopy(state)
                candidate["attempts"][attempt_index] = attempt
                candidate["node_statuses"][key] = "rejected"
                candidate["feedback"][key] = hygiene
                if candidate["retry_counts"].get(key, 0) >= retry_limit(node):
                    _exhaust_node(candidate, key, nodes, dependency_map, hygiene)
                    publish(candidate)
                    log.emit(
                        "step.rejected",
                        "rejected",
                        **event_ids,
                        attempt=attempt_number,
                        diagnostic=hygiene,
                        audit_verdict=(
                            "DETERMINISTIC"
                            if attempt.deterministic_checks is not None
                            else "HYGIENE"
                        ),
                    )
                    break
                candidate["retry_counts"][key] = candidate["retry_counts"].get(key, 0) + 1
                candidate["node_statuses"][key] = "pending"
                enqueue(candidate, [key], front=True)
                publish(candidate)
                log.emit(
                    "step.rejected",
                    "rejected",
                    **event_ids,
                    attempt=attempt_number,
                    diagnostic=hygiene,
                    audit_verdict=(
                        "DETERMINISTIC" if attempt.deterministic_checks is not None else "HYGIENE"
                    ),
                )
                continue

            log.emit("step.awaiting_audit", "awaiting_audit", **event_ids)
            previous_blocking_issues = [
                {
                    "id": issue.harness_id,
                    "status": issue.status,
                    "open_rounds": issue.open_rounds,
                    "text": issue.text,
                }
                for issue in state["ledgers"].get(key, IssueLedger()).issues.values()
            ]
            instruction = (
                "Audit only; do not solve. Return exactly one strict JSON object with the "
                "five fields from the system prompt (verdict, faithfulness_label, "
                "error_category, contradiction_quote, feedback); no markdown or extra text."
            )
            if markov:
                audit_prompt = {
                    **prompt,
                    "proposal": proposal,
                    "previous_blocking_issues": previous_blocking_issues,
                    "instruction": instruction,
                }
            else:
                audit_prompt = {
                    "plan": result.plan,
                    "problem_context": prompt["problem_context"],
                    "planner_lagrangian": result.lagrangian,
                    "current_step": {
                        **prompt["current_step"],
                        "proposal": proposal,
                    },
                    "accepted_checkpoints": dependency_rows,
                    "notation_contract": result.notation_contract,
                    "previous_blocking_issues": previous_blocking_issues,
                    "instruction": instruction,
                }
                if key == first_node:
                    audit_prompt["original_problem"] = task.derivation_prompt
                audit_prompt["hard_constraints"] = state.get("hard_constraints", {})
            checker_report = _deterministic_checker_report(
                state["attempts"][attempt_index].deterministic_checks
            )
            if checker_report:
                audit_prompt["deterministic_checker_report"] = checker_report
            if key == last_node and not markov:
                audit_prompt["safe_syntax"] = safe_syntax_spec()
            raw_audits = []
            chosen = None
            chosen_target = "current"
            target_diagnostic = ""
            for audit_index in range(3):
                if audit_index:
                    audit_prompt["instruction"] = (
                        "Re-audit the exact same proposal. The previous response was contradictory "
                        "or unparseable. Return the required format without contradictory "
                        "metadata. "
                        f"Validation diagnostic: {target_diagnostic}"
                    )
                audit_parts = []
                try:
                    deriver_family = generation_family or next(
                        (
                            item.get("family")
                            for item in reversed(generation_telemetry)
                            if not item.get("error")
                        ),
                        None,
                    )
                    audit_response, audit_telemetry, audit_truncated = _routed_complete(
                        audit_llm,
                        model_router,
                        "auditor_pool",
                        audit_system,
                        [{"role": "user", "text": json.dumps(audit_prompt, ensure_ascii=False)}],
                        _token_handler(
                            log,
                            "awaiting_audit",
                            "audit",
                            node["step_id"],
                            audit_parts,
                            node["substep_id"],
                        ),
                        attempt=attempt_number,
                        avoid_families={deriver_family} if deriver_family else None,
                    )
                except LLMError as exc:
                    candidate = deepcopy(state)
                    failed_telemetry = getattr(exc, "telemetry", [])
                    candidate["model_telemetry"].extend(failed_telemetry)
                    failed_attempt = deepcopy(candidate["attempts"][attempt_index])
                    failed_attempt.verdict = "UNAVAILABLE"
                    failed_attempt.diagnostic = str(exc)
                    failed_attempt.status = "audit_failed"
                    failed_attempt.model_telemetry.extend(failed_telemetry)
                    candidate["attempts"][attempt_index] = failed_attempt
                    candidate["node_statuses"][key] = "audit_failed"
                    publish(candidate)
                    raise
                if audit_telemetry:
                    candidate = deepcopy(state)
                    candidate["model_telemetry"].extend(audit_telemetry)
                    audited_attempt = deepcopy(candidate["attempts"][attempt_index])
                    audited_attempt.model_telemetry.extend(audit_telemetry)
                    candidate["attempts"][attempt_index] = audited_attempt
                    publish(candidate)
                raw_audits.append(audit_response)
                parsed = _audit_payload(audit_response, key)
                if audit_truncated:
                    parsed.format_errors.append("audit response was truncated")
                decision = decide(parsed)
                audit_validation_error = ""
                if parsed.verdict == "ACCEPT" and parsed.previous_provided:
                    open_issues = state["ledgers"].get(key, IssueLedger())
                    unresolved = open_issues.unresolved_acceptance_ids(parsed.previous)
                    if unresolved:
                        decision = "CONTRADICTORY"
                        audit_validation_error = (
                            "ACCEPT did not mark every open blocking issue RESOLVED: "
                            + ", ".join(unresolved)
                        )
                target_kind, target_error = authorized_target(parsed, parsed.verdict, node, state)
                if decision != "CONTRADICTORY" and target_kind != "invalid":
                    if parsed.insert_substep and target_kind != "current":
                        target_error = "Insertion cannot be combined with invalidation."
                        target_kind = "invalid"
                    if parsed.verdict == "ACCEPT" and parsed.insert_substep:
                        target_error = "Insertion is only valid with REJECT."
                        target_kind = "invalid"
                    if parsed.insert_substep and not target_error:
                        target_error = _validate_insertion(
                            parsed.insert_substep,
                            node,
                            state,
                            max_substep_insertions,
                            retry_limit(node),
                        )
                        if target_error:
                            target_kind = "invalid"
                if decision != "CONTRADICTORY" and target_kind != "invalid":
                    chosen = parsed
                    chosen_target = target_kind
                    break
                target_diagnostic = (
                    audit_validation_error
                    or target_error
                    or "; ".join(parsed.format_errors)
                    or ("Audit response was contradictory or malformed.")
                )
                log.emit(
                    "step.audit_retried",
                    "awaiting_audit",
                    **event_ids,
                    audit_number=audit_index + 1,
                    response=audit_response,
                )
            if chosen is None:
                chosen = ParsedAudit(
                    verdict="REJECT",
                    blocking=[target_diagnostic or "Audit metadata remained contradictory."],
                )
                chosen_target = "current"
            audit_response = "\n\n--- RE-AUDIT ---\n\n".join(raw_audits)
            verdict = chosen.verdict
            diagnostic = "\n".join(chosen.blocking)
            audit_attempt = deepcopy(state["attempts"][attempt_index])
            audit_attempt.verdict = verdict
            audit_attempt.diagnostic = diagnostic
            audit_attempt.audit_response = audit_response
            audit_attempt.status = "accepted" if verdict == "ACCEPT" else "rejected"
            audit_attempt.faithfulness_label = chosen.faithfulness_label
            audit_attempt.error_category = chosen.error_category
            audit_attempt.contradiction_quote = chosen.contradiction_quote
            candidate = deepcopy(state)
            candidate["attempts"][attempt_index] = audit_attempt
            ledger = candidate["ledgers"].setdefault(key, IssueLedger())
            ledger.apply_previous(chosen.previous)
            ledger.add_minor(chosen.minor)
            opened = []
            if verdict != "ACCEPT":
                opened = ledger.add_blocking(chosen.blocking, attempt_number)
                diagnostic = "\n".join(issue.text for issue in opened) or diagnostic
                audit_attempt.diagnostic = diagnostic
                candidate["attempts"][attempt_index] = audit_attempt
                candidate["node_statuses"][key] = "rejected"
            candidate["ledgers"][key] = ledger
            publish(candidate)
            candidate = deepcopy(state)
            log.emit(
                "step.audit",
                "accepted" if verdict == "ACCEPT" else "rejected",
                **event_ids,
                verdict=verdict,
                target_step_id=(
                    node["step_id"]
                    if chosen_target == "current"
                    else chosen_target.split(":", 1)[-1].upper()
                    if chosen_target == "plan"
                    else chosen_target.split(":", 1)[-1]
                ),
                diagnostic=diagnostic,
                response=audit_response,
            )
            if verdict != "ACCEPT":
                if (
                    chosen_target == "plan"
                    and candidate["replans_used"] < max_replans
                    and candidate["retry_counts"].get(key, 0) < retry_limit(node)
                ):
                    replan_prompt = _planner_message(
                        task.derivation_prompt
                        + "\n\nAudit-established corrections: "
                        + (diagnostic or "The current plan needs revision."),
                        profile,
                        planner_constraints,
                        model_router is not None,
                    )
                    try:
                        new_plan_text, plan_telemetry, _replan_truncated = _routed_complete(
                            derivation_llm,
                            model_router,
                            "deriver_primary",
                            plan_system,
                            [{"role": "user", "text": replan_prompt}],
                            _token_handler(log, "planning", "derivation"),
                            attempt=candidate["replans_used"] + 1,
                        )
                    except LLMError as exc:
                        failed_telemetry = getattr(exc, "telemetry", [])
                        if failed_telemetry:
                            failed_candidate = deepcopy(state)
                            failed_candidate["model_telemetry"].extend(failed_telemetry)
                            publish(failed_candidate)
                        raise
                    plan_candidate = deepcopy(state)
                    plan_candidate["planner_responses"].append(new_plan_text)
                    plan_candidate["model_telemetry"].extend(plan_telemetry)
                    publish(plan_candidate)
                    candidate = deepcopy(state)
                    new_steps = parse_plan(new_plan_text)
                    if not _step_establishes_lagrangian(new_steps[0]):
                        raise PlanError("first plan step must establish and justify the Lagrangian")
                    old_steps = candidate["steps"]
                    old_nodes = _step_nodes(old_steps)
                    old_keys = {item["key"] for item in old_nodes}
                    new_nodes = _step_nodes(new_steps)
                    new_keys = {item["key"] for item in new_nodes}
                    fresh_ids = new_keys - old_keys
                    if fresh_ids & candidate["retired_ids"]:
                        raise PlanError("replan attempted to reuse a retired substep ID")
                    if len(candidate["retired_ids"] | new_keys) > 120:
                        raise PlanError("replan exceeds the 120-node lifetime limit")
                    old_signatures = _node_signatures(candidate["steps"])
                    new_signatures = _node_signatures(new_steps)
                    kept = {
                        item
                        for item in new_keys
                        if item in candidate["accepted"]
                        and old_signatures.get(item) == new_signatures.get(item)
                    }
                    new_by_key = {item["key"]: item for item in new_nodes}
                    new_dep_map = {
                        item["key"]: _node_dependencies(item, new_by_key, new_steps)
                        for item in new_nodes
                    }
                    changed = True
                    while changed:
                        changed = False
                        for item in tuple(kept):
                            if any(dependency not in kept for dependency in new_dep_map[item]):
                                kept.remove(item)
                                changed = True
                    invalidated = old_keys - kept
                    replacements = {
                        item
                        for item in (old_keys & new_keys) - kept
                        if item in candidate["accepted"] or item == key
                    }
                    exhausted_replacements = [
                        item
                        for item in replacements
                        if candidate["retry_counts"].get(item, 0)
                        >= retry_limit(next(node for node in old_nodes if node["key"] == item))
                    ]
                    if exhausted_replacements:
                        old_by_key = {item["key"]: item for item in old_nodes}
                        old_deps = {
                            item["key"]: _node_dependencies(item, old_by_key, old_steps)
                            for item in old_nodes
                        }
                        for item in invalidated:
                            candidate["accepted"].pop(item, None)
                        _exhaust_node(
                            candidate,
                            exhausted_replacements[0],
                            old_nodes,
                            old_deps,
                            diagnostic,
                        )
                        publish(candidate)
                        break
                    for item in replacements:
                        candidate["retry_counts"][item] = candidate["retry_counts"].get(item, 0) + 1
                    candidate["accepted"] = {
                        item: value for item, value in candidate["accepted"].items() if item in kept
                    }
                    candidate["retired_ids"].update(old_keys - new_keys)
                    candidate["retired_ids"].update(fresh_ids)
                    candidate["steps"] = new_steps
                    candidate["node_statuses"] = {
                        item: ("accepted" if item in kept else "pending") for item in new_keys
                    }
                    candidate["queue"] = []
                    candidate["replans_used"] += 1
                    candidate["feedback"][key] = diagnostic
                    enqueue(candidate)
                    candidate["backtracking"].append(
                        Backtrack(
                            "PLAN",
                            [_display_node_key(item, old_steps) for item in sorted(invalidated)],
                            diagnostic,
                        )
                    )
                    audit_attempt.status = "replan_triggered"
                    candidate["attempts"][attempt_index] = audit_attempt
                    publish(candidate)
                    log.emit(
                        "plan.updated",
                        "planning",
                        steps=result.plan,
                        invalidated_steps=sorted(invalidated),
                        reason="replan",
                    )
                    log.emit(
                        "backtracking.started",
                        "planning",
                        target_step_id="PLAN",
                        invalidated_steps=sorted(invalidated),
                        diagnostic=diagnostic,
                    )
                    continue

                if chosen_target.startswith(("parent:", "node:")):
                    kind, target = chosen_target.split(":", 1)
                    nodes_now, by_key_now, deps_now = graph(candidate)
                    if kind == "parent":
                        affected = {item["key"] for item in nodes_now if item["step_id"] == target}
                    else:
                        affected = {target}
                    changed = True
                    while changed:
                        changed = False
                        for candidate_node in nodes_now:
                            if candidate_node["key"] not in affected and any(
                                dependency in affected
                                for dependency in deps_now[candidate_node["key"]]
                            ):
                                affected.add(candidate_node["key"])
                                changed = True
                    ordered_affected = [
                        item["key"] for item in nodes_now if item["key"] in affected
                    ]
                    exhausted = [
                        affected_key
                        for affected_key in ordered_affected
                        if candidate["retry_counts"].get(affected_key, 0)
                        >= retry_limit(by_key_now[affected_key])
                        and (affected_key in candidate["accepted"] or affected_key == key)
                    ]
                    if exhausted:
                        candidate["backtracking"].append(
                            Backtrack(
                                target,
                                [
                                    _display_node_key(item, candidate["steps"])
                                    for item in ordered_affected
                                ],
                                diagnostic,
                            )
                        )
                        for affected_key in ordered_affected:
                            candidate["accepted"].pop(affected_key, None)
                            candidate["node_statuses"][affected_key] = "pending"
                        _exhaust_node(candidate, exhausted[0], nodes_now, deps_now, diagnostic)
                        publish(candidate)
                        break
                    for affected_key in ordered_affected:
                        if affected_key in candidate["accepted"] or affected_key == key:
                            candidate["retry_counts"][affected_key] = (
                                candidate["retry_counts"].get(affected_key, 0) + 1
                            )
                        candidate["accepted"].pop(affected_key, None)
                        candidate["node_statuses"][affected_key] = "pending"
                        candidate["feedback"][affected_key] = diagnostic
                    candidate["queue"] = [
                        item for item in candidate["queue"] if item not in affected
                    ]
                    enqueue(candidate, ordered_affected, front=True)
                    candidate["backtracking"].append(
                        Backtrack(
                            target,
                            [
                                _display_node_key(item, candidate["steps"])
                                for item in ordered_affected
                            ],
                            diagnostic,
                        )
                    )
                    audit_attempt.status = "backtrack_triggered"
                    candidate["attempts"][attempt_index] = audit_attempt
                    publish(candidate)
                    log.emit(
                        "backtracking.started",
                        "revising",
                        target_step_id=target,
                        invalidated_steps=ordered_affected,
                        diagnostic=diagnostic,
                    )
                    continue

                if chosen.insert_substep is not None:
                    insertion = chosen.insert_substep
                    parent = next(item for item in candidate["steps"] if item.id == node["step_id"])
                    children = list(parent.substeps)
                    child_index = next(
                        index
                        for index, item in enumerate(children)
                        if item.id == (node["substep_id"] or "main")
                    )
                    child_id = insertion["id"]
                    inserted = DerivationSubstep(
                        child_id,
                        insertion["goal"].strip(),
                        tuple(insertion.get("depends_on", [])),
                    )
                    current_child = children[child_index]
                    children.insert(child_index, inserted)
                    children[child_index + 1] = DerivationSubstep(
                        current_child.id,
                        current_child.goal,
                        tuple(dict.fromkeys((*current_child.depends_on, child_id))),
                    )
                    replacement_parent = DerivationStep(
                        parent.id,
                        parent.goal,
                        parent.depends_on,
                        tuple(children),
                        True,
                    )
                    candidate["steps"] = [
                        replacement_parent if item.id == parent.id else item
                        for item in candidate["steps"]
                    ]
                    inserted_key = f"{parent.id}.{child_id}"
                    candidate["node_statuses"][inserted_key] = "pending"
                    candidate["retired_ids"].add(inserted_key)
                    candidate["insertion_count"] += 1
                    candidate["retry_counts"][key] = candidate["retry_counts"].get(key, 0) + 1
                    candidate["feedback"][key] = diagnostic
                    candidate["accepted"].pop(key, None)
                    candidate["node_statuses"][key] = "pending"
                    candidate["queue"] = [item for item in candidate["queue"] if item != key]
                    enqueue(candidate, [inserted_key], front=True)
                    audit_attempt.status = "insertion_triggered"
                    candidate["attempts"][attempt_index] = audit_attempt
                    publish(candidate)
                    log.emit(
                        "plan.updated",
                        "revising",
                        steps=result.plan,
                        invalidated_steps=[key],
                        reason="substep_inserted",
                    )
                    continue

                candidate["feedback"][key] = diagnostic
                route = _route_after_rejection(
                    (candidate.get("routing") or {}).get(key), chosen
                )
                if route:
                    candidate.setdefault("routing", {})[key] = route
                else:
                    candidate.get("routing", {}).pop(key, None)
                if candidate["retry_counts"].get(key, 0) >= retry_limit(node):
                    _exhaust_node(candidate, key, nodes, dependency_map, diagnostic)
                    publish(candidate)
                    log.emit(
                        "step.rejected",
                        "rejected",
                        **event_ids,
                        attempt=attempt_number,
                        diagnostic=diagnostic,
                        audit_verdict=verdict,
                    )
                    break
                candidate["retry_counts"][key] = candidate["retry_counts"].get(key, 0) + 1
                candidate["node_statuses"][key] = "pending"
                candidate["queue"] = [key] + [item for item in candidate["queue"] if item != key]
                publish(candidate)
                log.emit(
                    "step.rejected",
                    "rejected",
                    **event_ids,
                    attempt=attempt_number,
                    diagnostic=diagnostic,
                    audit_verdict=verdict,
                )
                log.emit(
                    "step.revising",
                    "revising",
                    **event_ids,
                    retries_used=state["retry_counts"][key],
                    max_step_retries=retry_limit(node),
                )
                continue

            ledger.close_all()
            candidate["ledgers"][key] = ledger
            candidate["accepted"][key] = {
                "goal": child.goal,
                "content": proposal,
                "feedback": "",
                "attempt": attempt_number,
                "audit": audit_response,
                "proposal": proposal,
            }
            candidate["feedback"].pop(key, None)
            candidate.get("routing", {}).pop(key, None)
            candidate["node_statuses"][key] = "accepted"
            if node["key"] == nodes[0]["key"] and not candidate["notation_contract"]:
                blocks = _CHECKPOINT_BLOCK.findall(proposal)
                candidate["notation_contract"] = (
                    blocks[-1].strip() if blocks else proposal.strip()[:800]
                )
            accepted_parent = all(
                f"{step.id}.{item.id}" in candidate["accepted"] for item in step.substeps
            )
            publish(candidate)
            if accepted_parent:
                parent_content = "\n\n".join(
                    state["accepted"][f"{step.id}.{item.id}"]["content"] for item in step.substeps
                )
                parent_audit = "\n\n".join(
                    state["accepted"][f"{step.id}.{item.id}"]["audit"] for item in step.substeps
                )
                log.emit(
                    "step.accepted",
                    "accepted",
                    step_id=step.id,
                    attempt=attempt_number,
                    content=parent_content,
                    audit=parent_audit,
                )
            if node["substep_id"] is not None:
                log.emit(
                    "substep.accepted",
                    "accepted",
                    **event_ids,
                    attempt=attempt_number,
                    content=proposal,
                    audit=audit_response,
                )
            enqueue_candidate = deepcopy(state)
            enqueue(enqueue_candidate)
            if enqueue_candidate["queue"] != state["queue"]:
                publish(enqueue_candidate)
        if state["status"] == "running":
            candidate = deepcopy(state)
            candidate["status"] = (
                "completed_verified"
                if candidate.get("verification", {}).get("passed") is True
                else "completed_unverified"
            )
            publish(candidate)
            log.emit(
                "derivation.completed",
                result.status,
                run_dir=str(run_dir),
                final_amplitude=result.final_amplitude,
                verification=result.verification,
            )
        elif state["status"] == "retry_exhausted":
            log.emit(
                "derivation.completed",
                "retry_exhausted",
                run_dir=str(run_dir),
                error=result.error,
                accepted_steps=result.accepted_steps,
            )
        else:
            log.emit(
                "derivation.failed",
                "failed",
                run_dir=str(run_dir),
                error=result.error,
                error_code=result.error_code,
            )
    except _SnapshotError as exc:
        sync_failure(exc.code, str(exc))
        try:
            log.emit(
                "derivation.failed",
                "failed",
                run_dir=str(run_dir),
                error=result.error,
                error_code=result.error_code,
            )
        except Exception:
            pass
    except Exception as exc:
        code = "invalid_plan" if isinstance(exc, PlanError) else None
        message = str(exc) or f"{type(exc).__name__} during checkpoint workflow"
        candidate = deepcopy(state)
        candidate["status"] = "failed"
        candidate["error_code"] = code
        candidate["error"] = message
        try:
            publish(candidate)
        except _SnapshotError as snapshot_exc:
            sync_failure(snapshot_exc.code, str(snapshot_exc))
        if not result.error:
            result.status = "failed"
            result.error_code = code
            result.error = message
        try:
            log.emit(
                "derivation.failed",
                "failed",
                run_dir=str(run_dir),
                error=result.error,
                error_code=result.error_code,
            )
        except Exception:
            pass
    finally:
        result.accepted_steps = _aggregate_accepted(state["steps"], state["accepted"])
        result.attempts = state["attempts"]
        if result.status == "failed" and not result.error:
            result.error = state.get("error", "Workflow failed.")
            result.error_code = state.get("error_code")
        refresh_reports(force=True)
        try:
            (run_dir / "outcome.json").write_text(
                json.dumps(result.to_dict(), indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        except Exception:
            _LOGGER.warning(
                "Could not write autonomous outcome %s",
                run_dir / "outcome.json",
                exc_info=True,
            )
    return result
