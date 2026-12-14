"""Plan schema, JSON extraction, and plan validation for the derivation workflow."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

_STEP_ID = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,63}$")
_JSON_FENCE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)


class PlanError(ValueError):
    """The model did not return a usable, acyclic derivation plan."""


@dataclass(frozen=True)
class DerivationStep:
    id: str
    goal: str
    depends_on: tuple[str, ...]
    substeps: tuple["DerivationSubstep", ...] = ()
    explicit_substeps: bool = False
    preferred_deriver_role: str | None = None
    consensus: bool = False


@dataclass(frozen=True)
class DerivationSubstep:
    id: str
    goal: str
    depends_on: tuple[str, ...]
    consensus: bool = False


def _json_object(text: str) -> dict:
    match = _JSON_FENCE.match(text or "")
    candidate = match.group(1) if match else (text or "").strip()
    value = json.loads(candidate)
    if not isinstance(value, dict):
        raise ValueError("expected a JSON object")
    return value


def parse_plan(text: str) -> list[DerivationStep]:
    try:
        payload = _json_object(text)
    except (json.JSONDecodeError, ValueError) as exc:
        raise PlanError(f"derivation plan is not valid JSON: {exc}") from None
    raw_steps = payload.get("steps")
    if not isinstance(raw_steps, list) or not 1 <= len(raw_steps) <= 30:
        raise PlanError("plan must contain between 1 and 30 steps")
    steps = []
    seen = set()
    total_children = 0
    for row in raw_steps:
        if not isinstance(row, dict):
            raise PlanError("each plan entry must be an object")
        step_id, goal, dependencies = row.get("id"), row.get("goal"), row.get("depends_on", [])
        if not isinstance(step_id, str) or not _STEP_ID.fullmatch(step_id) or step_id in seen:
            raise PlanError(f"invalid or duplicate step ID {step_id!r}")
        if not isinstance(goal, str) or not goal.strip() or len(goal) > 500:
            raise PlanError(f"step {step_id!r} must have a non-empty goal of at most 500 chars")
        if (
            not isinstance(dependencies, list)
            or any(not isinstance(item, str) for item in dependencies)
            or len(dependencies) != len(set(dependencies))
            or any(item not in seen for item in dependencies)
        ):
            raise PlanError(f"step {step_id!r} dependencies must refer to unique earlier steps")
        preferred_role = row.get("preferred_deriver_role")
        if preferred_role not in (None, "deriver_primary", "deriver_escalation"):
            raise PlanError(
                f"step {step_id!r} preferred_deriver_role must be "
                "'deriver_primary' or 'deriver_escalation'"
            )
        consensus = row.get("consensus", False)
        if not isinstance(consensus, bool):
            raise PlanError(f"step {step_id!r} consensus must be a boolean")
        explicit_substeps = "substeps" in row
        if explicit_substeps:
            if set(row) - {
                "id",
                "goal",
                "depends_on",
                "substeps",
                "preferred_deriver_role",
                "consensus",
            }:
                raise PlanError(f"step {step_id!r} has unknown fields")
            raw_children = row["substeps"]
            if not isinstance(raw_children, list) or not 1 <= len(raw_children) <= 20:
                raise PlanError(f"step {step_id!r} must contain between 1 and 20 substeps")
            substeps = []
            child_ids = set()
            for child in raw_children:
                if not isinstance(child, dict) or set(child) - {
                    "id",
                    "goal",
                    "depends_on",
                    "consensus",
                }:
                    raise PlanError(f"substeps in {step_id!r} must use the exact child schema")
                child_id, child_goal = child.get("id"), child.get("goal")
                child_deps = child.get("depends_on", [])
                child_consensus = child.get("consensus", False)
                if not isinstance(child_consensus, bool):
                    raise PlanError(f"substep {child_id!r} consensus must be a boolean")
                if (
                    not isinstance(child_id, str)
                    or not _STEP_ID.fullmatch(child_id)
                    or child_id in child_ids
                ):
                    raise PlanError(f"invalid or duplicate substep ID {child_id!r} in {step_id!r}")
                if (
                    not isinstance(child_goal, str)
                    or not child_goal.strip()
                    or len(child_goal) > 500
                ):
                    raise PlanError(
                        f"substep {child_id!r} must have a non-empty goal of at most 500 chars"
                    )
                if (
                    not isinstance(child_deps, list)
                    or any(not isinstance(item, str) for item in child_deps)
                    or len(child_deps) != len(set(child_deps))
                    or any(item not in child_ids for item in child_deps)
                ):
                    raise PlanError(
                        f"substep {child_id!r} dependencies must refer to unique earlier substeps"
                    )
                substeps.append(
                    DerivationSubstep(
                        child_id,
                        child_goal.strip(),
                        tuple(child_deps),
                        child_consensus,
                    )
                )
                child_ids.add(child_id)
        else:
            # Legacy parent-only entries historically tolerated unrelated extra keys.
            substeps = [DerivationSubstep("main", goal.strip(), ())]
        total_children += len(substeps)
        if total_children > 120:
            raise PlanError("plan must contain at most 120 substeps")
        steps.append(
            DerivationStep(
                step_id,
                goal.strip(),
                tuple(dependencies),
                tuple(substeps),
                explicit_substeps,
                preferred_role,
                consensus,
            )
        )
        seen.add(step_id)
    return steps


def _plan_overview(text: str) -> tuple[str, str, str, list[str]]:
    try:
        payload = _json_object(text)
    except (json.JSONDecodeError, ValueError) as exc:
        raise PlanError(f"derivation plan is not valid JSON: {exc}") from None
    interpretation = payload.get("interpretation", "")
    lagrangian = payload.get("lagrangian", "")
    strategy = payload.get("strategy", "")
    assumptions = payload.get("assumptions", [])
    if not isinstance(interpretation, str) or len(interpretation) > 2000:
        raise PlanError("plan interpretation must be text of at most 2000 characters")
    if not isinstance(lagrangian, str) or not lagrangian.strip() or len(lagrangian) > 4000:
        raise PlanError("plan must provide an explicit Lagrangian of at most 4000 characters")
    if not isinstance(strategy, str) or len(strategy) > 2000:
        raise PlanError("plan strategy must be text of at most 2000 characters")
    if (
        not isinstance(assumptions, list)
        or len(assumptions) > 20
        or any(
            not isinstance(item, str) or not item.strip() or len(item) > 500 for item in assumptions
        )
    ):
        raise PlanError("plan assumptions must be up to 20 non-empty strings of at most 500 chars")
    return (
        interpretation.strip(),
        lagrangian.strip(),
        strategy.strip(),
        [item.strip() for item in assumptions],
    )
