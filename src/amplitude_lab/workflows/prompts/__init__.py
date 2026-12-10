"""Prompt assembly: a short core prompt per role plus only the profile's modules."""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

_DIR = Path(__file__).resolve().parent
ROLES = ("plan", "derive", "audit")
_SECTION = re.compile(r"(?m)^\[(plan|derive|audit)\]\s*$")


@lru_cache(maxsize=None)
def _read(name: str) -> str:
    return (_DIR / f"{name}.txt").read_text(encoding="utf-8").strip()


@lru_cache(maxsize=None)
def _module_section(module: str, role: str) -> str:
    text = _read(module)
    parts = _SECTION.split(text)
    # parts = [preamble, role1, body1, role2, body2, ...]
    for index in range(1, len(parts) - 1, 2):
        if parts[index] == role:
            return parts[index + 1].strip()
    return ""


def assemble(role: str, profile) -> str:
    """Return core_<role>.txt plus the matching module sections for ``profile``."""
    if role not in ROLES:
        raise ValueError(f"unknown prompt role {role!r}")
    pieces = [_read(f"core_{role}")]
    for module in profile.modules:
        section = _module_section(module, role)
        if section:
            pieces.append(section)
    return "\n\n".join(pieces)
