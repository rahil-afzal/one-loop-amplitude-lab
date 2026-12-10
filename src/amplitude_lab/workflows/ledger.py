"""Markovian equation ledger: only FINAL_EXPR lines of accepted nodes are passed on."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

_FINAL_EXPR = re.compile(r"(?m)^[ \t]*FINAL_EXPR:\s*([A-Za-z]\w*)\s*=\s*(.+?)\s*$")


def extract_final_expr(proposal: str) -> dict[str, str]:
    """Return {name: rhs} from FINAL_EXPR lines; the last duplicate wins."""
    found: dict[str, str] = {}
    for name, rhs in _FINAL_EXPR.findall(proposal or ""):
        found[name] = rhs.strip().strip("`").strip()
    return found


@dataclass
class EqEntry:
    key: str
    rhs: str
    node: str


class EqLedger:
    """Accepted FINAL_EXPR entries keyed by node, in insertion order."""

    def __init__(self) -> None:
        self.entries: list[EqEntry] = []

    def add_from(self, node_key: str, proposal: str) -> list[EqEntry]:
        self.drop({node_key})
        added = [EqEntry(k, v, node_key) for k, v in extract_final_expr(proposal).items()]
        self.entries.extend(added)
        return added

    def drop(self, node_keys: set[str]) -> None:
        self.entries = [e for e in self.entries if e.node not in node_keys]

    def get(self, key: str) -> str | None:
        for entry in reversed(self.entries):
            if entry.key == key:
                return entry.rhs
        return None

    def for_deps(self, dep_keys: list[str]) -> list[dict]:
        wanted = set(dep_keys)
        return [asdict(e) for e in self.entries if e.node in wanted]

    def to_dict(self) -> dict:
        return {"entries": [asdict(e) for e in self.entries]}

    @classmethod
    def from_dict(cls, data: dict | None) -> "EqLedger":
        ledger = cls()
        for row in (data or {}).get("entries", []):
            ledger.entries.append(EqEntry(row["key"], row["rhs"], row["node"]))
        return ledger


def markovian_prompt(
    profile,
    contract: str,
    ledger_rows: list[dict],
    node: dict,
    step_goal: str,
    child_goal: str,
    revision: dict | None = None,
    is_last: bool = False,
) -> dict:
    """Contract + accepted ledger + current substep only; no prior prose."""
    payload = {
        "contract": contract,
        "ledger": ledger_rows,
        "task": {
            "id": node["step_id"],
            "goal": step_goal,
            "substep_id": node.get("substep_id") or "main",
            "substep_goal": child_goal,
        },
    }
    if is_last:
        payload["final_keys"] = list(profile.final_keys)
    if revision:
        payload["revision"] = revision
    return payload
