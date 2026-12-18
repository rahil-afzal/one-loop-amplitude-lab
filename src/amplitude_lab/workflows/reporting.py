"""Markdown rendering and writing for autonomous derivation runs."""

from __future__ import annotations

import html
import json
import logging
import os
import re
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

from .plan_parse import _json_object

if TYPE_CHECKING:
    from .autonomous import AutonomousResult, StepAttempt

_LOGGER = logging.getLogger(__name__)
_INLINE_MATH = re.compile(r"(?<!\$)\$(?!\$)([^$\n]+)(?<!\$)\$(?!\$)")
_DOLLAR_MATH = re.compile(
    r"(?<!\$)\$\$(.+?)\$\$(?!\$)|(?<!\$)\$(?!\$)([^$\n]+?)\$(?!\$)",
    re.DOTALL,
)
_BRACKET_DISPLAY_MATH = re.compile(r"(?<!\\)\\{1,2}\[(.*?)(?<!\\)\\{1,2}\]", re.DOTALL)
_BRACKET_INLINE_MATH = re.compile(r"(?<!\\)\\{1,2}\((.*?)(?<!\\)\\{1,2}\)", re.DOTALL)
_CODE_SPAN = re.compile(r"(```[\s\S]*?```|`[^`\n]*`)")
_EMBEDDED_HEADING = re.compile(r"(?<=\S)[ \t]+(?=#{1,6}\s)")
_TABLE_ROW = re.compile(r"^\s*\|.*\|\s*$")
_STRUCTURED_CHECKPOINT = re.compile(
    r"```checkpoint\s*\n(.*?)```", re.DOTALL | re.IGNORECASE
)
_CHECKPOINT_BLOCK = re.compile(r"```checkpoint\b.*?```", re.DOTALL | re.IGNORECASE)


def _readable_step_content(text: str) -> str:
    source = _CHECKPOINT_BLOCK.sub("", text or "")
    source = re.sub(
        r"(?im)^[ \t]*(?:\*\*)?checkpoint(?:\*\*)?:?[ \t]*\r?\n"
        r"(?:[ \t]*[-*].*(?:\r?\n|$))+",
        "",
        source,
    )
    source = re.sub(r"(?im)^[ \t]*FINAL_EXPR:.*(?:\r?\n|$)", "", source)
    source = re.sub(r"\n{3,}", "\n\n", source)
    return _normalize_step_markdown(source)


def _content_and_checkpoint(text: str) -> tuple[str, dict | None]:
    source = text or ""
    matches = []
    checkpoint = None
    for match in _STRUCTURED_CHECKPOINT.finditer(source):
        try:
            value = json.loads(match.group(1))
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            matches.append(match.span())
            checkpoint = value
    for start, end in reversed(matches):
        source = source[:start] + source[end:]
    return source.strip(), checkpoint


def _normalize_math_escapes(text: str) -> str:
    def unescape_commands(expression: str) -> str:
        return re.sub(
            r"\\\\(?=[A-Za-z!,:;|{}])",
            lambda _match: "\\",
            expression,
        )

    def normalize_math(source: str) -> str:
        source = _BRACKET_DISPLAY_MATH.sub(
            lambda match: "$$" + unescape_commands(match.group(1)).strip() + "$$",
            source,
        )
        source = _BRACKET_INLINE_MATH.sub(
            lambda match: "$" + unescape_commands(match.group(1)) + "$",
            source,
        )
        return _DOLLAR_MATH.sub(
            lambda match: (
                "$$" + unescape_commands(match.group(1)) + "$$"
                if match.group(1) is not None
                else "$" + unescape_commands(match.group(2)) + "$"
            ),
            source,
        )

    parts = _CODE_SPAN.split(text)
    return "".join(part if index % 2 else normalize_math(part) for index, part in enumerate(parts))


def _normalize_step_markdown(text: str) -> str:
    """Normalize LLM markdown structure without parsing or rewriting math contents."""
    source = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    source = source.replace(r"\slashed", r"\not\!")
    source = _normalize_math_escapes(source)
    code_parts = _CODE_SPAN.split(source)
    source = "".join(
        part if index % 2 else _EMBEDDED_HEADING.sub("\n", part)
        for index, part in enumerate(code_parts)
    )
    lines = source.split("\n")
    normalized = []
    index = 0
    while index < len(lines):
        line = lines[index]
        stripped = line.lstrip()
        if stripped.startswith("$$"):
            indent = len(line) - len(stripped)
            if stripped.count("$$") >= 2 and stripped.rstrip().endswith("$$"):
                expression = stripped[2 : stripped.rfind("$$")].strip()
                normalized.extend(["", "$$", expression, "$$", ""])
                index += 1
                continue
            if stripped == "$$" and index + 1 < len(lines):
                normalized.extend(["", "$$"])
                index += 1
                while index < len(lines):
                    block_line = lines[index].lstrip()
                    if block_line.startswith("$$"):
                        normalized.extend(["$$", ""])
                        index += 1
                        break
                    normalized.append(block_line if indent else lines[index])
                    index += 1
                continue
        heading = re.match(r"^\s{0,3}(#{1,6})\s+(.+?)\s*#*\s*$", line)
        if heading:
            level = min(6, len(heading.group(1)) + 2)
            line = f"{'#' * level} {heading.group(2)}"
        if _TABLE_ROW.match(line):
            line = _INLINE_MATH.sub(
                lambda match: (
                    "$"
                    + re.sub(
                        r"(?<!\\)\|",
                        lambda _pipe: r"\mid ",
                        match.group(1),
                    )
                    + "$"
                ),
                line,
            )
        normalized.append(line)
        index += 1
    normalized_text = "\n".join(normalized).strip()
    return re.sub(r"\n{3,}", "\n\n", normalized_text)


def _stable_id(value: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", value).strip("-").lower()
    return slug or "step"


def _node_attempts(result: AutonomousResult) -> dict[str, list[StepAttempt]]:
    grouped: dict[str, list[StepAttempt]] = {}
    for attempt in result.attempts:
        key = attempt.step_id
        if attempt.substep_id:
            key += f".{attempt.substep_id}"
        grouped.setdefault(key, []).append(attempt)
    return grouped


def _accepted_nodes(result: AutonomousResult, accepted_children: dict) -> dict[str, dict]:
    accepted = dict(accepted_children or {})
    for row in result.accepted_steps:
        if row.get("substeps"):
            for child in row["substeps"]:
                accepted.setdefault(
                    f"{row['step_id']}.{child['substep_id']}",
                    child,
                )
        else:
            accepted.setdefault(row["step_id"], row)
    return accepted


def _paper_steps(result: AutonomousResult, accepted_children: dict | None = None) -> list[dict]:
    accepted = _accepted_nodes(result, accepted_children or {})
    attempts = _node_attempts(result)
    output = []
    for index, step in enumerate(result.plan, start=1):
        step_id = step["id"]
        children = step.get("substeps", [])
        if children:
            nodes = [
                (f"{step_id}.{child['id']}", child["id"], child["goal"])
                for child in children
                if f"{step_id}.{child['id']}" in accepted
            ]
        elif step_id in accepted:
            nodes = [(step_id, step_id, step["goal"])]
        else:
            nodes = []
        if not nodes and not children and step_id in accepted:
            nodes = [(step_id, step_id, step["goal"])]
        for node_key, _leaf_id, goal in nodes:
            row = accepted[node_key]
            content, structured_checkpoint = _content_and_checkpoint(
                row.get("content", "")
            )
            node_attempts = attempts.get(node_key, [])
            accepted_attempt = next(
                (item for item in reversed(node_attempts) if item.status == "accepted"),
                None,
            )
            retries = len(node_attempts) or int(row.get("attempt", 1))
            minors = sum(
                len(getattr(item, "deterministic_checks", {}).get("minor", ()))
                if item.deterministic_checks
                else 0
                for item in node_attempts
                if item.status == "accepted"
            )
            audit_text = (
                accepted_attempt.audit_response if accepted_attempt else row.get("audit", "")
            )
            model_id = next(
                (
                    item.get("model_id")
                    for item in reversed(accepted_attempt.model_telemetry)
                    if item.get("selected_as_derivation")
                ),
                None,
            ) if accepted_attempt else None
            output.append(
                {
                    "id": node_key,
                    "anchor": _stable_id(node_key),
                    "parent_id": step_id,
                    "parent_goal": step["goal"],
                    "goal": goal,
                    "content": content,
                    "structured_checkpoint": structured_checkpoint,
                    "attempts": retries,
                    "minor_count": minors,
                    "audit": audit_text,
                    "checkpoint": (
                        accepted_attempt.deterministic_checks if accepted_attempt else None
                    ),
                    "attempt_history": node_attempts,
                    "plan_index": index,
                    "model_id": model_id,
                }
            )
    return output


def _render_derivation_markdown(
    result: AutonomousResult, accepted_children: dict | None = None
) -> str:
    steps = _paper_steps(result, accepted_children)
    task_title = (
        result.task.replace("_", " ")
        .title()
        .replace("Qed", "QED")
        .replace("Eft", "EFT")
        .replace("Phi4", "phi^4")
    )
    lines = [
        f"# {task_title}",
        "",
        f"> Run status: **{result.status.replace('_', ' ')}**",
        "> This is the accepted derivation only; rejected attempts and checker "
        "logs are in `report.html`.",
        "",
        "## Contents",
        "",
    ]
    for index, step in enumerate(steps, start=1):
        goal = _normalize_step_markdown(step["goal"])
        lines.append(f"{index}. [Step {index}](#step-{index}) — {goal}")
    lines.append("")
    for index, step in enumerate(steps, start=1):
        goal = _normalize_step_markdown(step["goal"])
        lines.extend(
            [
                f'<a id="step-{index}"></a>',
                f"## Step {index}: {goal}",
                "",
                (
                    f"> Model: `{step['model_id']}`\n\n"
                    if step.get("model_id")
                    else ""
                ),
                _readable_step_content(step["content"]),
                "",
            ]
        )
    if result.final_amplitude:
        lines.extend(
            [
                '<a id="final-result"></a>',
                "## Final result",
                "",
                _readable_step_content(result.final_amplitude),
                "",
            ]
        )
    return "\n".join(lines).rstrip() + "\n"


def _compact_run_data(result: AutonomousResult, accepted_children: dict | None) -> dict:
    steps = _paper_steps(result, accepted_children)
    compact_attempts = []
    for attempt in result.attempts:
        node_id = attempt.step_id
        if attempt.substep_id:
            node_id += f".{attempt.substep_id}"
        row = {
            "node_id": node_id,
            "attempt": attempt.attempt,
            "status": attempt.status,
            "verdict": attempt.verdict,
            "diagnostic": attempt.diagnostic,
            "faithfulness_label": attempt.faithfulness_label,
            "error_category": attempt.error_category,
            "contradiction_quote": attempt.contradiction_quote,
            "truncated": attempt.truncated,
            "audit_response": attempt.audit_response,
            "deterministic_checks": attempt.deterministic_checks,
            "model_telemetry": attempt.model_telemetry,
        }
        if attempt.status in (
            "rejected",
            "hygiene_rejected",
            "deterministic_rejection",
            "truncated_rejected",
        ):
            row["proposal"] = attempt.proposal
        else:
            row["accepted_step"] = _stable_id(node_id)
        compact_attempts.append(row)
    model_summary = (
        {
            "router": "role-based",
            "used": list(
                dict.fromkeys(
                    item.get("model_id")
                    for item in result.model_telemetry
                    if item.get("model_id")
                )
            ),
        }
        if result.model_router_enabled
        else {"derivation": result.derivation_model, "audit": result.audit_model}
    )
    return {
        "task": result.task,
        "status": result.status,
        "models": model_summary,
        "model_telemetry": result.model_telemetry,
        "plan": result.plan,
        "accepted_steps": [
            {
                "id": step["id"],
                "parent_id": step["parent_id"],
                "goal": step["goal"],
                "content": step["content"],
                "structured_checkpoint": step["structured_checkpoint"],
                "attempts": step["attempts"],
                "minor_count": step["minor_count"],
            }
            for step in steps
        ],
        "attempts": compact_attempts,
        "verification": result.verification,
        "final_amplitude": result.final_amplitude,
        "error": result.error,
    }


def _html_report(result: AutonomousResult, accepted_children: dict | None) -> str:
    steps = _paper_steps(result, accepted_children)
    steps_json = (
        json.dumps(
            [
                {
                    "id": step["id"],
                    "anchor": step["anchor"],
                    "parent_id": step["parent_id"],
                    "parent_goal": step["parent_goal"],
                    "goal": step["goal"],
                    "content": _normalize_step_markdown(step["content"]),
                    "attempts": step["attempts"],
                    "minor_count": step["minor_count"],
                    "plan_index": step["plan_index"],
                    "model_id": step["model_id"],
                }
                for step in steps
            ],
            ensure_ascii=False,
        )
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )
    attempts = _node_attempts(result)
    audit_markup = []
    checkpoint_markup = []
    for step in steps:
        node_attempts = attempts.get(step["id"], [])
        audits = []
        checkpoints = []
        for attempt in node_attempts:
            tags = []
            if getattr(attempt, "faithfulness_label", None) is not None:
                tags.append(f"faithfulness={attempt.faithfulness_label}")
            if getattr(attempt, "error_category", None):
                tags.append(f"category={attempt.error_category}")
            if getattr(attempt, "truncated", False):
                tags.append("truncated=true")
            tag_markup = (
                "<p><strong>Tags:</strong> " + html.escape(", ".join(tags)) + "</p>"
                if tags
                else ""
            )
            if attempt.status in (
                "rejected",
                "hygiene_rejected",
                "deterministic_rejection",
                "truncated_rejected",
            ):
                audits.append(
                    '<article class="audit-card"><h4>'
                    + html.escape(f"Attempt {attempt.attempt}: {attempt.status}")
                    + "</h4><p><strong>Verdict:</strong> "
                    + html.escape(attempt.verdict or "not recorded")
                    + "</p>"
                    + tag_markup
                    + "<h5>Diagnostic</h5><pre>"
                    + html.escape(attempt.diagnostic or "None")
                    + "</pre><h5>Auditor response</h5><pre>"
                    + html.escape(attempt.audit_response or "No audit response recorded.")
                    + "</pre><h5>Rejected proposal</h5><pre>"
                    + html.escape(attempt.proposal or "No proposal was produced.")
                    + "</pre></article>"
                )
            else:
                audits.append(
                    '<article class="audit-card"><h4>Accepted attempt '
                    + str(attempt.attempt)
                    + "</h4>"
                    + tag_markup
                    + '<p><a href="#'
                    + html.escape(step["anchor"], quote=True)
                    + '">View accepted derivation</a></p><h5>Auditor response</h5><pre>'
                    + html.escape(attempt.audit_response or "No audit response recorded.")
                    + "</pre></article>"
                )
            if attempt.deterministic_checks is not None:
                checkpoints.append(
                    "<pre>"
                    + html.escape(
                        json.dumps(attempt.deterministic_checks, ensure_ascii=False, indent=2)
                    )
                    + "</pre>"
                )
        if step["structured_checkpoint"] is not None:
            checkpoints.append(
                "<h4>Structured checkpoint</h4><pre>"
                + html.escape(
                    json.dumps(step["structured_checkpoint"], ensure_ascii=False, indent=2)
                )
                + "</pre>"
            )
        audit_markup.append(
            f'<div class="audit-history" '
            f'data-node="{html.escape(step["anchor"], quote=True)}" hidden>'
            + "".join(audits or ["<p>No audit record.</p>"])
            + "</div>"
        )
        checkpoint_markup.append(
            f'<div class="checkpoint" data-node="{html.escape(step["anchor"], quote=True)}" hidden>'
            + (
                "<h4>Deterministic checkpoint</h4>" + "".join(checkpoints)
                if checkpoints
                else "<p>No deterministic checkpoint data.</p>"
            )
            + "</div>"
        )
    toc = []
    sections = []
    for step in steps:
        toc.append(
            '<li><a href="#'
            + html.escape(step["anchor"], quote=True)
            + '"><span class="markdown" data-toc-label="'
            + html.escape(step["anchor"], quote=True)
            + '"></span></a></li>'
        )
        badge = (
            f"ACCEPT · {step['attempts']} try · {step['minor_count']} minor"
            if step["attempts"] == 1
            else f"FIXED · {step['attempts']} tries"
        )
        if step.get("model_id"):
            badge += f" · {step['model_id']}"
        sections.append(
            f'<section class="step" id="{html.escape(step["anchor"], quote=True)}">'
            f'<h2><span class="markdown" '
            f'data-heading="{html.escape(step["anchor"], quote=True)}"></span> '
            f'<button class="badge" aria-expanded="false" '
            f'data-toggle="{html.escape(step["anchor"], quote=True)}">'
            f"{html.escape(badge)}</button></h2>"
            f'<div class="step-body markdown" '
            f'data-content="{html.escape(step["anchor"], quote=True)}"></div>'
            f'<div class="step-extra" '
            f'data-extra="{html.escape(step["anchor"], quote=True)}" hidden>'
            f"<h3>Checkpoint</h3>"
            + next(
                (
                    item
                    for item in checkpoint_markup
                    if f'data-node="{html.escape(step["anchor"], quote=True)}"' in item
                ),
                "",
            )
            + "<h3>Audit history</h3>"
            + next(
                (
                    item
                    for item in audit_markup
                    if f'data-node="{html.escape(step["anchor"], quote=True)}"' in item
                ),
                "",
            )
            + "</div></section>"
        )
    clean_final = html.escape(result.final_amplitude or "")
    data_script = f'<script type="application/json" id="step-data">{steps_json}</script>'
    title = html.escape(f"{result.task} — derivation report")
    status = html.escape(result.status)
    final_section = (
        f'<section class="step"><h2>Final result</h2><pre>{clean_final}</pre></section>'
        if clean_final
        else ""
    )
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.21/dist/katex.min.css">
<style>
:root {{
  color-scheme: light;
  --ink: #20242a;
  --muted: #626b75;
  --line: #d8dde3;
  --paper: #fff;
  --accent: #155eef;
}}
* {{ box-sizing: border-box; }}
body {{
  margin: 0;
  color: var(--ink);
  background: #f2f4f7;
  font: 16px/1.65 system-ui, -apple-system, "Segoe UI", sans-serif;
}}
.toolbar {{
  position: sticky;
  top: 0;
  z-index: 5;
  display: flex;
  gap: .55rem;
  align-items: center;
  padding: .7rem 1rem;
  background: #fff;
  border-bottom: 1px solid var(--line);
}}
button {{
  font: inherit;
  cursor: pointer;
  border: 1px solid var(--line);
  border-radius: .4rem;
  background: #fff;
  padding: .45rem .75rem;
}}
.layout {{
  display: grid;
  grid-template-columns: 260px minmax(0, 900px);
  gap: 2rem;
  max-width: 1260px;
  margin: 2rem auto;
  padding: 0 1rem;
}}
aside {{
  position: sticky;
  top: 5rem;
  align-self: start;
  max-height: calc(100vh - 6rem);
  overflow: auto;
  background: #fff;
  border: 1px solid var(--line);
  border-radius: .6rem;
  padding: 1rem;
}}
aside ul {{ padding-left: 1.15rem; }}
aside li {{ margin: .45rem 0; }}
a {{ color: var(--accent); text-decoration: none; }}
a:hover {{ text-decoration: underline; }}
main {{
  min-width: 0;
  background: var(--paper);
  border: 1px solid var(--line);
  border-radius: .6rem;
  padding: clamp(1rem, 4vw, 3rem);
}}
h1 {{ line-height: 1.2; }}
.meta {{ color: var(--muted); }}
.step {{ padding: 1.5rem 0; border-top: 1px solid var(--line); }}
.step h2 {{ display: flex; gap: .7rem; align-items: center; flex-wrap: wrap; }}
.badge {{ font-size: .75rem; color: #344054; background: #f2f4f7; border-radius: 999px; }}
.badge[aria-expanded="true"] {{ background: #dbeafe; }}
.step-extra {{
  border-left: 3px solid #d0d5dd;
  padding: .5rem 1rem;
  margin: 1rem 0;
  background: #fafbfc;
}}
.audit-card {{
  border: 1px solid var(--line);
  border-radius: .5rem;
  padding: 1rem;
  margin: .75rem 0;
}}
pre {{
  white-space: pre-wrap;
  overflow-wrap: anywhere;
  background: #f6f7f9;
  padding: .8rem;
  border-radius: .35rem;
}}
.markdown table {{ border-collapse: collapse; }}
.markdown th, .markdown td {{ border: 1px solid var(--line); padding: .35rem .6rem; }}
.markdown blockquote {{
  border-left: 3px solid var(--line);
  padding-left: 1rem;
  color: var(--muted);
}}
.math-inline {{
  display: inline-block;
  max-width: 100%;
  overflow-x: auto;
  vertical-align: middle;
  white-space: nowrap;
}}
.math-inline .katex {{ white-space: nowrap; }}
.math-display {{ display: block; max-width: 100%; overflow-x: auto; }}
.toolbar .status {{ margin-left: auto; color: var(--muted); }}
[hidden] {{ display: none !important; }}
@media (max-width: 850px) {{
  .layout {{ display: block; margin: 1rem auto; }}
  aside {{ position: static; max-height: none; margin-bottom: 1rem; }}
}}
@media print {{
  body {{ background: #fff; font-size: 11pt; }}
  .toolbar, aside, .badge, .audit-history, .checkpoint, .step-extra {{ display: none !important; }}
  .layout {{ display: block; margin: 0; padding: 0; max-width: none; }}
  main {{ border: 0; padding: 0; max-width: none; }}
  .step {{ break-inside: avoid-page; padding: .8rem 0; }}
  a {{ color: inherit; text-decoration: none; }}
}}
</style></head>
<body>
<div class="toolbar">
<button id="checkpoints-toggle" type="button">Show Checkpoints</button>
<button id="audit-toggle" type="button">Show Audit History</button>
<button id="expand-toggle" type="button">Expand All</button>
<button type="button" onclick="window.print()">Print / Save as PDF</button>
<span class="status">{status}</span>
</div>
<div class="layout">
<aside><strong>Contents</strong><nav><ul>{"".join(toc)}</ul></nav></aside>
<main>
<header>
<h1>{title}</h1>
<p class="meta">Paper View · accepted derivation only · {status}</p>
</header>
{"".join(sections)}
{final_section}
</main></div>
{data_script}
<script src="https://cdn.jsdelivr.net/npm/marked@15.0.7/marked.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/dompurify@3.2.6/dist/purify.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/katex@0.16.21/dist/katex.min.js"></script>
<script>
const steps = JSON.parse(document.getElementById("step-data").textContent);
const codePattern = /(```[\\s\\S]*?```|`[^`]*`)/;
const mathPattern = /(\\$\\$[\\s\\S]+?\\$\\$|\\$[^$\\n]+\\$)/;
const bracketMathPattern = /(\\\\\\[[\\s\\S]+?\\\\\\]|\\\\\\([\\s\\S]+?\\\\\\))/;
const protectedPattern = new RegExp(
  [codePattern.source, mathPattern.source, bracketMathPattern.source].join("|"),
  "g"
);
function renderMarkdown(source, target, inline = false) {{
  const math = [];
  const protectedText = source.replace(protectedPattern, whole => {{
    if (codePattern.test(whole)) return whole;
    const token = "MATHPROTECTEDTOKEN" + math.length + "END";
    math.push(whole);
    return token;
  }});
  const rendered = inline
    ? marked.parseInline(protectedText)
    : marked.parse(protectedText);
  target.innerHTML = DOMPurify.sanitize(rendered);
  const tokenPattern = /MATHPROTECTEDTOKEN(\\d+)END/g;
  const walker = document.createTreeWalker(target, NodeFilter.SHOW_TEXT);
  const nodes = [];
  while (walker.nextNode()) nodes.push(walker.currentNode);
  for (const node of nodes) {{
    if (!tokenPattern.test(node.nodeValue)) {{
      tokenPattern.lastIndex = 0;
      continue;
    }}
    tokenPattern.lastIndex = 0;
    const fragment = document.createDocumentFragment();
    let start = 0;
    let match;
    while ((match = tokenPattern.exec(node.nodeValue)) !== null) {{
      fragment.append(document.createTextNode(node.nodeValue.slice(start, match.index)));
      const formula = math[Number(match[1])];
      const span = document.createElement("span");
      const display = formula.startsWith("$$") || formula.startsWith("\\\\[");
      const body = formula.startsWith("$$")
        ? formula.slice(2, -2)
        : formula.startsWith("\\\\[")
          ? formula.slice(2, -2)
          : formula.startsWith("$")
            ? formula.slice(1, -1)
            : formula.slice(2, -2);
      span.className = display ? "math-display" : "math-inline";
      try {{
        katex.render(body, span, {{
          displayMode: display,
          throwOnError: false,
          macros: {{ "\\\\slashed": "\\\\not\\\\!" }}
        }});
      }} catch (_error) {{
        span.textContent = formula;
      }}
      fragment.append(span);
      start = match.index + match[0].length;
    }}
    fragment.append(document.createTextNode(node.nodeValue.slice(start)));
    node.replaceWith(fragment);
  }}
}}
for (const step of steps) {{
  const heading = document.querySelector(
    '[data-heading="' + CSS.escape(step.anchor) + '"]'
  );
  renderMarkdown(step.id + ": " + step.goal, heading, true);
  const tocLabel = document.querySelector(
    '[data-toc-label="' + CSS.escape(step.anchor) + '"]'
  );
  renderMarkdown(step.id + ": " + step.goal, tocLabel, true);
  const target = document.querySelector('[data-content="' + CSS.escape(step.anchor) + '"]');
  renderMarkdown(step.content, target);
}}
document.getElementById("checkpoints-toggle").onclick = event => {{
  const items = [...document.querySelectorAll(".checkpoint")];
  const show = items.some(item => item.hidden);
  items.forEach(item => item.hidden = !show);
  event.target.textContent = show ? "Hide Checkpoints" : "Show Checkpoints";
}};
document.getElementById("audit-toggle").onclick = event => {{
  const items = [...document.querySelectorAll(".audit-history")];
  const show = items.some(item => item.hidden);
  items.forEach(item => item.hidden = !show);
  event.target.textContent = show ? "Hide Audit History" : "Show Audit History";
}};
document.getElementById("expand-toggle").onclick = event => {{
  const extras = [...document.querySelectorAll(".step-extra")];
  const show = extras.some(item => item.hidden);
  extras.forEach(item => item.hidden = !show);
  document.querySelectorAll(".badge").forEach(item => {{
    item.setAttribute("aria-expanded", String(show));
  }});
  event.target.textContent = show ? "Collapse All" : "Expand All";
}};
document.querySelectorAll(".badge").forEach(button => button.onclick = () => {{
  const extra = document.querySelector('[data-extra="' + CSS.escape(button.dataset.toggle) + '"]');
  extra.hidden = !extra.hidden;
  extra.querySelectorAll(".checkpoint, .audit-history").forEach(item => item.hidden = false);
  button.setAttribute("aria-expanded", String(!extra.hidden));
}});
</script></body></html>"""


def _atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        descriptor, name = tempfile.mkstemp(
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=str(path.parent),
        )
        temporary = Path(name)
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def _write_shareable_reports(
    result: AutonomousResult, accepted_children: dict | None = None
) -> bool:
    """Write compact portable outputs using only stdlib and same-directory temp files."""
    output_dir = Path(result.run_dir)
    run_data = _compact_run_data(result, accepted_children)
    outputs = {
        "run.json": json.dumps(run_data, ensure_ascii=False, separators=(",", ":")) + "\n",
        "derivation.md": _render_derivation_markdown(result, accepted_children),
        "report.html": _html_report(result, accepted_children),
    }
    succeeded = True
    for filename, content in outputs.items():
        try:
            _atomic_write(output_dir / filename, content)
        except OSError:
            succeeded = False
            _LOGGER.warning(
                "Could not atomically write shareable report %s",
                output_dir / filename,
                exc_info=True,
            )
    return succeeded


def _format_audit_response(text: str) -> str:
    if not text.strip():
        return "<pre>No complete audit response was recorded.</pre>"
    try:
        payload = _json_object(text)
    except (json.JSONDecodeError, ValueError):
        return f"<pre>{html.escape(text)}</pre>"

    sections = []
    verdict = payload.get("verdict")
    target = payload.get("target_step_id")
    diagnostic = payload.get("diagnostic")
    if isinstance(verdict, str):
        sections.append(f"**Verdict:** {verdict}")
    if isinstance(target, str):
        sections.append(f"**Review target:** `{target}`")
    if isinstance(diagnostic, str):
        sections.extend(
            [
                "",
                "**Auditor's explanation:**",
                "",
                f"<pre>{html.escape(diagnostic or 'No explanation supplied.')}</pre>",
            ]
        )
    if not sections:
        return f"<pre>{html.escape(text)}</pre>"
    return "\n".join(sections)


def _safe_pre(text: str) -> str:
    return f"<pre>{html.escape(text or 'None')}</pre>"


def _render_report(result: AutonomousResult, accepted_children: dict | None = None) -> str:
    accepted_children = accepted_children or {}
    accepted_parents = {row["step_id"] for row in result.accepted_steps}
    if result.model_router_enabled:
        used_models = list(
            dict.fromkeys(
                item.get("model_id")
                for item in result.model_telemetry
                if item.get("model_id")
            )
        )
        model_lines = [
            "- Model routing: **role-based router**",
            "- Models used: `" + "`, `".join(used_models or ["none recorded"]) + "`",
        ]
    else:
        model_lines = [
            f"- Derivation model: `{result.derivation_model}`",
            f"- Audit model: `{result.audit_model}`",
        ]
    sections = [
        f"# Autonomous derivation: {result.task}",
        "",
        f"- Status: **{result.status}**",
        *model_lines,
        "",
        "## Problem interpretation",
        "",
        result.interpretation or "Not supplied by the planner.",
        "",
        "## Planner-proposed Lagrangian",
        "",
        result.lagrangian or "Not supplied by the planner.",
        "",
        "## Selected approach",
        "",
        result.strategy or "Not supplied by the planner.",
        "",
        "## Planning assumptions",
        "",
        *(
            [f"- {assumption}" for assumption in result.assumptions]
            if result.assumptions
            else ["No additional assumptions listed."]
        ),
        "",
        "## Derivation plan",
        "",
    ]
    for step in result.plan:
        dependencies = ", ".join(step["depends_on"]) or "none"
        sections.append(f"- `{step['id']}`: {step['goal']} (depends on: {dependencies})")
        for child in step.get("substeps", []):
            child_dependencies = ", ".join(child["depends_on"]) or "none"
            sections.append(
                f"  - `{step['id']}.{child['id']}`: {child['goal']} "
                f"(depends on: {child_dependencies})"
            )
    sections.extend(["", "## Accepted derivation", ""])
    for row in result.accepted_steps:
        for child in row.get("substeps", []):
            sections.extend(
                [
                    f"#### {row['step_id']}.{child['substep_id']}: {child['goal']}",
                    "",
                    child["content"],
                    "",
                ]
            )
        if not row.get("substeps"):
            sections.extend([f"### {row['step_id']}: {row['goal']}", "", row["content"], ""])
    for step in result.plan:
        if step["id"] in accepted_parents:
            continue
        partial_children = [
            (child, accepted_children[f"{step['id']}.{child['id']}"])
            for child in step.get("substeps", [])
            if f"{step['id']}.{child['id']}" in accepted_children
        ]
        if not partial_children:
            continue
        sections.extend([f"### {step['id']}: {step['goal']} (parent not accepted)", ""])
        for child, accepted_child in partial_children:
            sections.extend(
                [
                    f"#### {step['id']}.{child['id']}: {child['goal']}",
                    "",
                    accepted_child["content"],
                    "",
                    "Child audit:",
                    "",
                    _format_audit_response(accepted_child["audit"]),
                    "",
                ]
            )
    sections.extend(["## Attempts and audit history", ""])
    for attempt in result.attempts:
        title_id = attempt.step_id
        if attempt.substep_id:
            title_id += f".{attempt.substep_id}"
        sections.extend(
            [
                f"### {title_id}, attempt {attempt.attempt}: {attempt.status}",
                "",
                f"Audit verdict: {attempt.verdict}",
                "",
                f"Diagnostic: {_safe_pre(attempt.diagnostic)}",
                "",
                "Auditor response:",
                "",
                _format_audit_response(attempt.audit_response),
                "",
            ]
        )
        if attempt.status in (
            "rejected",
            "hygiene_rejected",
            "deterministic_rejection",
            "truncated_rejected",
        ):
            sections.extend(["Rejected proposal:", "", attempt.proposal, ""])
        else:
            sections.extend([f"Accepted proposal: see accepted derivation for `{title_id}`.", ""])
    sections.extend(["## Backtracking history", ""])
    if result.backtracking:
        for row in result.backtracking:
            sections.append(
                f"- Reopened `{row.target_step_id}`; invalidated "
                f"{', '.join(row.invalidated_steps)}: {_safe_pre(row.diagnostic)}"
            )
    else:
        sections.append("No backtracking was required.")
    if result.child_statuses:
        sections.extend(["", "## Substep progress", ""])
        for node_id, child in result.child_statuses.items():
            sections.append(
                f"- `{node_id}`: **{child['status']}** ({child['attempts']} attempt(s))"
            )
    sections.extend(["", "## Deterministic verification", ""])
    sections.append(json.dumps(result.verification, indent=2, ensure_ascii=False))
    sections.extend(["", "## Final amplitude", ""])
    sections.append(result.final_amplitude or "No final amplitude was accepted.")
    if result.error:
        sections.extend(["", "## Workflow error", "", result.error])
    sections.append("")
    return "\n".join(sections)


def _render_steps_report(result: AutonomousResult, accepted_children: dict | None = None) -> str:
    accepted_children = accepted_children or {}
    accepted = {row["step_id"]: row for row in result.accepted_steps}
    attempts_by_step: dict[str, list[StepAttempt]] = {}
    for attempt in result.attempts:
        attempts_by_step.setdefault(attempt.step_id, []).append(attempt)

    sections = [
        f"# Derivation steps: {result.task}",
        "",
        f"- Run status: **{result.status}**",
        "",
        "## Problem interpretation",
        "",
        result.interpretation or "Not supplied by the planner.",
        "",
        "## Planner-proposed Lagrangian",
        "",
        result.lagrangian or "Not supplied by the planner.",
        "",
        "## Selected approach",
        "",
        result.strategy or "Not supplied by the planner.",
        "",
    ]
    for index, step in enumerate(result.plan, start=1):
        step_id = step["id"]
        row = accepted.get(step_id)
        dependencies = ", ".join(step["depends_on"]) or "none"
        sections.extend(
            [
                f"## Step {index}: {step['goal']}",
                "",
                f"- ID: `{step_id}`",
                f"- Dependencies: {dependencies}",
                f"- Status: **{'accepted' if row else 'not accepted'}**",
                "",
            ]
        )
        if row:
            if not row.get("substeps"):
                sections.extend(["### Accepted result", "", row["content"], ""])
            sections.extend(["### AI audit", "", _format_audit_response(row["audit"]), ""])
        for child in step.get("substeps", []):
            qualified = f"{step_id}.{child['id']}"
            child_state = result.child_statuses.get(qualified, {})
            sections.extend(
                [
                    f"### Substep {child['id']}: {child['goal']}",
                    "",
                    f"- Status: **{child_state.get('status', 'pending')}**",
                    "",
                ]
            )
            accepted_child = accepted_children.get(qualified)
            if accepted_child is None:
                accepted_child = next(
                    (
                        value
                        for value in (row or {}).get("substeps", [])
                        if value["substep_id"] == child["id"]
                    ),
                    None,
                )
            if accepted_child:
                sections.extend(
                    [
                        f'<a id="accepted-{_stable_id(qualified)}"></a>',
                        accepted_child["content"],
                        "",
                        "#### Child audit",
                        "",
                        _format_audit_response(accepted_child["audit"]),
                        "",
                    ]
                )
        for attempt in attempts_by_step.get(step_id, []):
            attempt_heading = (
                f"### Child {attempt.substep_id} attempt {attempt.attempt}: {attempt.status}"
                if attempt.substep_id
                else f"### Attempt {attempt.attempt}: {attempt.status}"
            )
            sections.extend(
                [
                    attempt_heading,
                    "",
                    f"AI audit verdict: **{attempt.verdict}**",
                    "",
                    f"Diagnostic: {_safe_pre(attempt.diagnostic)}",
                    "",
                ]
            )
            if attempt.status in (
                "rejected",
                "hygiene_rejected",
                "deterministic_rejection",
                "truncated_rejected",
            ):
                sections.extend(
                    [
                        "#### Rejected proposal",
                        "",
                        attempt.proposal or "No proposal was produced.",
                        "",
                    ]
                )
            else:
                node_id = (
                    f"{attempt.step_id}.{attempt.substep_id}"
                    if attempt.substep_id
                    else attempt.step_id
                )
                sections.extend(
                    [
                        f"Accepted proposal: see [accepted result]"
                        f"(#accepted-{_stable_id(node_id)}).",
                        "",
                    ]
                )
            sections.extend(
                ["#### Audit response", "", _format_audit_response(attempt.audit_response), ""]
            )
            if attempt.deterministic_checks is not None:
                sections.extend(
                    [
                        "#### Deterministic checks",
                        "",
                        "```json",
                        json.dumps(attempt.deterministic_checks, indent=2, ensure_ascii=False),
                        "```",
                        "",
                    ]
                )
    sections.extend(["## Backtracking", ""])
    if result.backtracking:
        for item in result.backtracking:
            sections.append(
                f"- Returned to `{item.target_step_id}`; invalidated "
                f"{', '.join(item.invalidated_steps)}: {_safe_pre(item.diagnostic)}"
            )
    else:
        sections.append("No backtracking was recorded.")
    sections.extend(["", "## Deterministic verification", ""])
    sections.append(json.dumps(result.verification, indent=2, ensure_ascii=False))
    if result.error:
        sections.extend(["", "## Workflow error", "", result.error])
    sections.append("")
    return "\n".join(sections)


def _render_response(result: AutonomousResult, accepted_children: dict | None = None) -> str:
    accepted_children = accepted_children or {}
    accepted_parents = {row["step_id"] for row in result.accepted_steps}
    sections = [
        f"# Derivation response: {result.task}",
        "",
        f"- Status: **{result.status}**",
        "",
        "## Problem",
        "",
        result.interpretation or "No problem interpretation was produced.",
        "",
        "## Proposed Lagrangian and conventions",
        "",
        result.lagrangian or "No Lagrangian was produced.",
        "",
        "## Derivation",
        "",
    ]
    if result.accepted_steps:
        for row in result.accepted_steps:
            if not row.get("substeps"):
                sections.append(f"### {row['goal']}\n\n{row['content']}\n")
            for child in row.get("substeps", []):
                sections.append(
                    f"#### {child['substep_id']}: {child['goal']}\n\n{child['content']}\n"
                )
    else:
        if not accepted_children:
            sections.append("No derivation steps were accepted.")
    for step in result.plan:
        if step["id"] in accepted_parents:
            continue
        partial_children = [
            (child, accepted_children[f"{step['id']}.{child['id']}"])
            for child in step.get("substeps", [])
            if f"{step['id']}.{child['id']}" in accepted_children
        ]
        if partial_children:
            sections.append(f"### {step['goal']} (parent not accepted)\n")
            for child, accepted_child in partial_children:
                sections.append(f"#### {child['goal']}\n\n{accepted_child['content']}\n")
    sections.extend(["## Result", "", result.final_amplitude or "No final result was accepted."])
    if result.verification:
        passed = result.verification.get("passed")
        status = "passed" if passed is True else "failed" if passed is False else "unavailable"
        sections.extend(["", f"Verification: **{status}**."])
    if result.error:
        sections.extend(["", f"Workflow error: {result.error}"])
    sections.append("")
    return "\n".join(sections)


def _render_markdown_reports(
    result: AutonomousResult, accepted_children: dict | None = None
) -> tuple[dict[str, str], bool]:
    renderers = (
        ("result.md", _render_report),
        ("steps.md", _render_steps_report),
        ("response.md", _render_response),
    )
    contents = {}
    succeeded = True
    for filename, renderer in renderers:
        try:
            contents[filename] = renderer(result, accepted_children)
        except Exception:
            succeeded = False
            _LOGGER.warning(
                "Could not render autonomous report %s",
                Path(result.run_dir) / filename,
                exc_info=True,
            )
    return contents, succeeded


def _write_markdown_reports(
    result: AutonomousResult,
    accepted_children: dict | None = None,
    rendered: dict[str, str] | None = None,
) -> bool:
    run_dir = Path(result.run_dir)
    if rendered is None:
        rendered, render_succeeded = _render_markdown_reports(result, accepted_children)
    else:
        render_succeeded = len(rendered) == 3
    succeeded = render_succeeded
    for filename in ("result.md", "steps.md", "response.md"):
        if filename not in rendered:
            continue
        try:
            _atomic_write(run_dir / filename, rendered[filename])
        except Exception:
            succeeded = False
            _LOGGER.warning(
                "Could not refresh autonomous report %s",
                run_dir / filename,
                exc_info=True,
            )
    return succeeded
