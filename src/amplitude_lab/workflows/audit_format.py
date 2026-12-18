"""Strict JSON audit parsing and harness-owned issue ledger."""

from __future__ import annotations

import json
from dataclasses import dataclass, field


@dataclass
class ParsedAudit:
    verdict: str = "MISSING"  # ACCEPT, REJECT, or MISSING
    previous: list[tuple[str, str, str]] = field(default_factory=list)
    blocking: list[str] = field(default_factory=list)
    minor: list[str] = field(default_factory=list)
    invalidate: str = "none"
    insert_substep: dict | None = None
    format_errors: list[str] = field(default_factory=list)
    faithfulness_label: int | None = None
    error_category: str | None = None
    contradiction_quote: str | None = None
    feedback: str = ""
    previous_provided: bool = False


_CORE_FIELDS = {
    "verdict",
    "faithfulness_label",
    "error_category",
    "contradiction_quote",
    "feedback",
}
_OPTIONAL_FIELDS = {"previous", "minor", "invalidate", "insert_substep"}
_CATEGORIES = (
    "instruction_following",
    "strong_prior",
    "calculation",
    "conceptual",
)
_INSERTION_KEYS = {"id", "goal", "depends_on"}


def _parse_previous(raw, errors: list[str]) -> list[tuple[str, str, str]]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        errors.append("previous must be a list of [id, status, evidence] rows")
        return []
    rows: list[tuple[str, str, str]] = []
    for item in raw:
        if (
            not isinstance(item, (list, tuple))
            or len(item) != 3
            or not all(isinstance(part, str) for part in item)
        ):
            errors.append("each previous entry must be [id, status, evidence] strings")
            return []
        issue_id, status, evidence = item
        normalized = status.strip().upper()
        if normalized not in ("OPEN", "RESOLVED"):
            errors.append("previous status must be OPEN or RESOLVED")
            return []
        rows.append((issue_id.strip(), normalized, evidence))
    return rows


def _parse_insert_substep(raw, errors: list[str]) -> dict | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        errors.append("insert_substep must be a JSON object or null")
        return None
    if set(raw) != _INSERTION_KEYS:
        errors.append("insert_substep must contain exactly id, goal, depends_on")
        return None
    if (
        not isinstance(raw["id"], str)
        or not raw["id"].strip()
        or not isinstance(raw["goal"], str)
        or not raw["goal"].strip()
        or not isinstance(raw["depends_on"], list)
        or any(not isinstance(dep, str) for dep in raw["depends_on"])
    ):
        errors.append("insert_substep has invalid id, goal, or depends_on")
        return None
    return {"id": raw["id"], "goal": raw["goal"], "depends_on": list(raw["depends_on"])}


def parse_audit(text: str) -> ParsedAudit:
    """Parse exactly one strict JSON audit object with the five core fields.

    Optional ``previous``, ``minor``, ``invalidate``, and ``insert_substep`` keys
    are accepted when supplied; they are never required and add no prose.
    """
    parsed = ParsedAudit()

    def unique_object(pairs):
        value = {}
        for key, item in pairs:
            if key in value:
                raise ValueError(f"duplicate JSON key {key!r}")
            value[key] = item
        return value

    try:
        value = json.loads(text, object_pairs_hook=unique_object)
    except (json.JSONDecodeError, TypeError, ValueError) as exc:
        parsed.format_errors.append(f"invalid audit JSON: {exc}")
        return parsed
    if not isinstance(value, dict):
        parsed.format_errors.append("audit JSON must be an object")
        return parsed
    missing = sorted(_CORE_FIELDS - set(value))
    extra = sorted(set(value) - (_CORE_FIELDS | _OPTIONAL_FIELDS))
    if missing:
        parsed.format_errors.append("missing fields: " + ", ".join(missing))
    if extra:
        parsed.format_errors.append("unexpected fields: " + ", ".join(extra))
    if parsed.format_errors:
        return parsed

    if value["verdict"] not in ("ACCEPT", "REJECT"):
        parsed.format_errors.append("verdict must be ACCEPT or REJECT")
    if type(value["faithfulness_label"]) is not int or value["faithfulness_label"] not in (0, 1, 2):
        parsed.format_errors.append("faithfulness_label must be 0, 1, or 2")
    category = value["error_category"]
    if category is not None and (not isinstance(category, str) or category not in _CATEGORIES):
        parsed.format_errors.append("invalid error_category")
    if value["contradiction_quote"] is not None and not isinstance(
        value["contradiction_quote"], str
    ):
        parsed.format_errors.append("contradiction_quote must be a string or null")
    if not isinstance(value["feedback"], str):
        parsed.format_errors.append("feedback must be a string")

    parsed.previous_provided = "previous" in value
    parsed.previous = _parse_previous(value.get("previous"), parsed.format_errors)
    minor = value.get("minor", [])
    if not isinstance(minor, list) or any(not isinstance(item, str) for item in minor):
        parsed.format_errors.append("minor must be a list of strings")
    else:
        parsed.minor = list(minor)
    invalidate = value.get("invalidate", "none")
    if not isinstance(invalidate, str):
        parsed.format_errors.append("invalidate must be a string")
    else:
        parsed.invalidate = invalidate.strip() or "none"
    parsed.insert_substep = _parse_insert_substep(
        value.get("insert_substep"), parsed.format_errors
    )
    if parsed.format_errors:
        return parsed

    parsed.verdict = value["verdict"]
    parsed.faithfulness_label = value["faithfulness_label"]
    parsed.error_category = value["error_category"]
    parsed.contradiction_quote = value["contradiction_quote"]
    parsed.feedback = value["feedback"]
    if parsed.faithfulness_label == 2 and not (
        parsed.contradiction_quote and parsed.contradiction_quote.strip()
    ):
        parsed.format_errors.append(
            "faithfulness_label 2 requires a non-empty contradiction_quote"
        )
    if parsed.verdict == "REJECT" and parsed.feedback.strip():
        parsed.blocking.append(parsed.feedback.strip())
    return parsed


def decide(parsed: ParsedAudit) -> str:
    """Validate verdict semantics after the strict JSON shape has been parsed."""
    if parsed.format_errors:
        return "CONTRADICTORY"
    if parsed.faithfulness_label == 2 and parsed.contradiction_quote:
        if not parsed.blocking:
            parsed.blocking.append(parsed.contradiction_quote)
        return "REJECT"
    if (
        parsed.verdict == "ACCEPT"
        and parsed.faithfulness_label == 1
        and parsed.error_category is None
        and parsed.contradiction_quote is None
        and not parsed.blocking
    ):
        return "ACCEPT"
    if parsed.verdict == "REJECT" and (
        parsed.blocking
        or parsed.faithfulness_label == 0
        or parsed.error_category is not None
    ):
        if not parsed.blocking:
            parsed.blocking.append(parsed.feedback.strip() or "Audit could not verify the step.")
        return "REJECT"
    return "CONTRADICTORY"


@dataclass
class Issue:
    harness_id: str
    text: str
    first_seen_attempt: int
    status: str = "OPEN"  # OPEN or RESOLVED
    open_rounds: int = 0


class IssueLedger:
    """Per-step ledger with harness-assigned ids B1, B2, ..."""

    def __init__(self) -> None:
        self.issues: dict[str, Issue] = {}
        self.minor: list[str] = []
        self._counter = 0

    def open_issues(self) -> list[Issue]:
        return [issue for issue in self.issues.values() if issue.status == "OPEN"]

    def add_blocking(self, items: list[str], attempt: int) -> list[Issue]:
        """Open blocking items. Reuse a harness id only if that issue is still OPEN.

        The auditor's claimed id is never trusted for a new issue. Keep the original
        text for diagnostics; PREVIOUS matching uses the separate harness id.
        """
        opened = []
        for item in items:
            head = item.partition("|")[0]
            claimed_id = head.strip().upper()
            issue = self.issues.get(claimed_id)
            if issue is not None and issue.status == "OPEN":
                issue.text = item
            else:
                self._counter += 1
                issue = Issue(f"B{self._counter}", item, attempt)
                self.issues[issue.harness_id] = issue
            opened.append(issue)
        return opened

    def add_minor(self, items: list[str]) -> None:
        for item in items:
            if item not in self.minor:
                self.minor.append(item)

    def apply_previous(self, previous: list[tuple[str, str, str]]) -> list[str]:
        """Update from PREVIOUS rows. Returns ids the auditor did not mention."""
        mentioned = set()
        for auditor_id, status, _evidence in previous:
            issue = self.issues.get(auditor_id.strip().upper())
            if issue is None:
                continue
            mentioned.add(issue.harness_id)
            if status == "RESOLVED":
                issue.status = "RESOLVED"
            else:
                issue.status = "OPEN"
                issue.open_rounds += 1
        unmentioned = [
            issue.harness_id for issue in self.open_issues() if issue.harness_id not in mentioned
        ]
        for harness_id in unmentioned:
            self.issues[harness_id].open_rounds += 1
        return unmentioned

    def unresolved_acceptance_ids(
        self, previous: list[tuple[str, str, str]]
    ) -> list[str]:
        """Return open harness ids not explicitly marked RESOLVED in PREVIOUS."""
        statuses: dict[str, set[str]] = {}
        for issue_id, status, _evidence in previous:
            statuses.setdefault(issue_id.strip().upper(), set()).add(status.upper())
        return sorted(
            issue.harness_id
            for issue in self.open_issues()
            if statuses.get(issue.harness_id) != {"RESOLVED"}
        )

    def close_all(self) -> None:
        for issue in self.issues.values():
            issue.status = "RESOLVED"

    def to_dict(self) -> dict:
        return {
            "issues": [issue.__dict__.copy() for issue in self.issues.values()],
            "minor": list(self.minor),
        }
