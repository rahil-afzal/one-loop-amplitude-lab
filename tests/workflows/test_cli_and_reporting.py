import json

import pytest

from amplitude_lab import __version__
from amplitude_lab.cli import main
from amplitude_lab.workflows.llm import ScriptedLLM
from amplitude_lab.workflows.router import RoutedCompletion, RouterConfig


def _install_fake_router(monkeypatch, cli, instance=None):
    class FakeRouter:
        def __init__(self, config):
            self.config = config
            self.strict = None

        def discover_and_resolve_models(self, strict=False):
            self.strict = strict
            return self.config.roles

        def close(self):
            pass

    router = instance or FakeRouter(RouterConfig.default())
    monkeypatch.setattr(cli, "ModelRouter", lambda _config: router)
    return router


def test_help_lists_only_retained_commands(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0
    output = capsys.readouterr().out
    assert "derive" in output
    assert "task" in output
    assert "verify" in output
    assert "{task,derive,verify}" in output
    removed_commands = (
        "run ",
        "validate ",
        "amplitude ",
        "describe ",
        "list-checks ",
        "refine ",
        "serve ",
    )
    for removed in removed_commands:
        assert removed not in output


def test_version_flag(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_task_prints_packaged_prompt(capsys):
    assert main(["task", "--task", "phi4_dim4"]) == 0
    prompt = capsys.readouterr().out
    assert "analytical amplitude derivation" in prompt.lower()
    assert "A_loop" in prompt


def test_derive_help_is_offline(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["derive", "--task", "phi4_dim4", "--help"])
    assert exc.value.code == 0
    assert "--jsonl-events" in capsys.readouterr().out
    with pytest.raises(SystemExit) as exc:
        main(["derive", "--help"])
    assert exc.value.code == 0
    assert "--output-dir" in capsys.readouterr().out


def test_derive_defaults_to_repository_runs_folder(monkeypatch):
    from types import SimpleNamespace

    import amplitude_lab.cli as cli

    captured = {}
    router = _install_fake_router(monkeypatch, cli)

    def fake_run(_task, *_llms, **kwargs):
        captured.update(kwargs)
        return SimpleNamespace(status="completed_verified", run_dir="")

    monkeypatch.setattr(cli, "run_autonomous_derivation", fake_run)

    assert main(["derive", "--task", "phi4_dim4", "--jsonl-events"]) == 0
    assert captured["runs_dir"] == cli.DEFAULT_RUNS_DIR
    assert captured["model_router"] is router
    assert router.strict is False
    assert cli.DEFAULT_RUNS_DIR == cli.Path(cli.__file__).resolve().parents[2] / "runs"


def test_verify_valid_and_invalid_saved_responses(tmp_path):
    valid = tmp_path / "valid.md"
    valid.write_text(
        "```final\n"
        "A_tree = c4\n"
        "A_loop = c4**2/(32*pi**2) * "
        "(6 - log(-s/mu2) - log(-t/mu2) - log(-u/mu2))\n"
        "beta_c4 = -3*c4**2/(16*pi**2)\n"
        "```",
        encoding="utf-8",
    )
    assert main(["verify", str(valid)]) == 0

    invalid = tmp_path / "invalid.md"
    invalid.write_text(
        "```final\nA_tree = c4\nA_loop = 0\nbeta_c4 = 0\n```",
        encoding="utf-8",
    )
    assert main(["verify", str(invalid)]) == 1


def test_derive_cli_runs_scripted_offline_workflow(monkeypatch, tmp_path, capsys):
    import amplitude_lab.cli as cli

    plan = json.dumps(
        {
            "interpretation": "Derive the phi4 amplitude.",
            "lagrangian": "$\\mathcal{L}=\\frac12(\\partial\\phi)^2+\\frac{c_4}{4!}\\phi^4$",
            "strategy": "Derive the tree and loop amplitudes.",
            "assumptions": [],
            "steps": [
                {
                    "id": "final",
                    "goal": "Establish the Lagrangian and derive the final amplitude",
                    "depends_on": [],
                }
            ],
        }
    )
    good = (
        "Derivation.\n"
        "```checkpoint\n"
        '{"expressions":{"A_tree":"c4"}}\n'
        "```\n"
        "```final\n"
        "A_tree = c4\n"
        "A_loop = c4**2/(32*pi**2) * "
        "(6 - log(-s/mu2) - log(-t/mu2) - log(-u/mu2))\n"
        "beta_c4 = -3*c4**2/(16*pi**2)\n"
        "```\n"
    )
    audit = json.dumps(
        {
            "verdict": "ACCEPT",
            "faithfulness_label": 1,
            "error_category": None,
            "contradiction_quote": None,
            "feedback": "",
        }
    )
    derivation = ScriptedLLM([plan, good])
    auditor = ScriptedLLM([audit])
    class ScriptedRouter:
        config = RouterConfig.default()

        def discover_and_resolve_models(self, strict=False):
            assert strict is False
            return self.config.roles

        def deriver_role_for_attempt(self, role, _attempt):
            return role, None, False

        def complete(
            self,
            role,
            system,
            messages,
            on_token,
            *,
            attempt=1,
            **_kwargs,
        ):
            model = derivation if role.startswith("deriver") else auditor
            text = model.complete_stream(system, messages, on_token)
            family = "deepseek" if role.startswith("deriver") else "qwen"
            telemetry = {
         "role": role,
         "model_id": role,
         "family": family,
         "attempt": attempt,
         "escalated": False,
         "consensus_used": False,
         "failover_from": None,
         "input_tokens": 1,
         "output_tokens": 1,
         "latency_s": 0.01,
            }
            return RoutedCompletion(text, telemetry, [telemetry])

        def close(self):
            pass

    router = ScriptedRouter()
    monkeypatch.setattr(cli, "ModelRouter", lambda _config: router)

    code = main(
        [
            "derive",
            "--task",
            "phi4_dim4",
            "--output-dir",
            str(tmp_path),
            "--jsonl-events",
        ]
    )
    assert code == 0
    assert derivation.calls
    assert auditor.calls
    assert '"type":' in capsys.readouterr().out
    run_dirs = [path for path in tmp_path.iterdir() if path.is_dir()]
    assert len(run_dirs) == 1
    run_dir = run_dirs[0]
    html = (run_dir / "report.html").read_text(encoding="utf-8")
    markdown = (run_dir / "derivation.md").read_text(encoding="utf-8")
    run_data = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert "cdn.jsdelivr.net/npm/katex" in html
    assert "cdn.jsdelivr.net/npm/marked" in html
    assert "Print / Save as PDF" in html
    assert "Show Audit History" in html
    assert r'"\\slashed": "\\not\\!"' in html
    assert "A_loop =" in markdown
    assert "## Contents" in markdown
    assert "```checkpoint" not in markdown
    assert "```checkpoint" not in html
    accepted_attempts = [row for row in run_data["attempts"] if row["status"] == "accepted"]
    assert accepted_attempts and all("proposal" not in row for row in accepted_attempts)
    assert "content" in run_data["accepted_steps"][0]
    assert run_data["accepted_steps"][0]["structured_checkpoint"] == {
        "expressions": {"A_tree": "c4"}
    }
    assert "```checkpoint" not in run_data["accepted_steps"][0]["content"]


def test_report_markdown_sanitizes_math_tables_and_headings():
    from amplitude_lab.workflows.reporting import _normalize_step_markdown

    text = (
        "# Heading\n"
        "| variable | expression |\n"
        "|---|---|\n"
        "| $a|b$ | $x_1*y$ |\n"
        "$$x_1|y$$\n"
        "- item\n"
        "  $$\n"
        "  x_2\n"
        "  $$"
    )
    normalized = _normalize_step_markdown(text)
    assert "### Heading" in normalized
    assert "$a\\mid b$" in normalized
    assert "$x_1*y$" in normalized
    assert "$$\nx_1|y\n$$" in normalized
    assert "\n$$\nx_2\n$$" in normalized


def test_report_markdown_repairs_double_escaped_math():
    from amplitude_lab.workflows.reporting import _normalize_step_markdown

    text = (
        "Fields are Dirac rather than scalar fields. ##### On-shell conditions "
        "and external states\n"
        r"Inline $\\mu\\frac{dg}{d\\mu}=0$ and \\(\\epsilon\\to0\\)."
        "\n"
        r"\\["
        "\n"
        r"\\boxed{\\beta(g)=-2\\epsilon g+\\frac{3g^2}{16\\pi^2}+O(g^3)}"
        "\n"
        r"\\]"
        "\n"
        r"Code stays literal: `$\\beta$`."
    )
    normalized = _normalize_step_markdown(text)

    assert "\n###### On-shell conditions and external states" in normalized
    assert r"$\mu\frac{dg}{d\mu}=0$" in normalized
    assert r"$\epsilon\to0$" in normalized
    assert (
        r"$$" + "\n"
        r"\boxed{\beta(g)=-2\epsilon g+\frac{3g^2}{16\pi^2}+O(g^3)}"
        "\n$$"
    ) in normalized
    assert r"`$\\beta$`" in normalized


def test_readable_markdown_formats_slash_notation_and_removes_machine_blocks():
    from types import SimpleNamespace

    from amplitude_lab.workflows.reporting import (
        _normalize_step_markdown,
        _render_derivation_markdown,
    )

    normalized = _normalize_step_markdown(
        r"Inline $\slashed{p}$, bare $\slashed q$, and $\slashed\epsilon$."
    )
    assert r"$\not\!{p}$" in normalized
    assert r"$\not\! q$" in normalized
    assert r"$\not\!\epsilon$" in normalized

    result = SimpleNamespace(
        task="qed_compton",
        status="completed_verified",
        plan=[
            {
                "id": "rules",
                "goal": r"Derive the fermion propagator $\slashed{p}+m$",
                "depends_on": [],
                "substeps": [],
            }
        ],
        accepted_steps=[
            {
                "step_id": "rules",
                "goal": r"Derive the fermion propagator $\slashed{p}+m$",
                "content": (
                    "The numerator is $\\slashed{p}+m$.\n\n"
                    "```checkpoint\ninternal expression data\n```\n"
                    "**Checkpoint**\n"
                    "- duplicate machine-readable result\n"
                    "FINAL_EXPR: internal = 1"
                ),
                "attempt": 1,
            }
        ],
        attempts=[],
        final_amplitude="",
    )
    markdown = _render_derivation_markdown(result)
    assert "## Contents" in markdown
    assert "[Step 1](#step-1)" in markdown
    assert r"## Step 1: Derive the fermion propagator $\not\!{p}+m$" in markdown
    assert r"$\not\!{p}+m$" in markdown
    assert r"\slashed" not in markdown
    assert "internal expression data" not in markdown
    assert "duplicate machine-readable result" not in markdown
    assert "FINAL_EXPR:" not in markdown


def test_html_audit_content_is_escaped_in_pre_not_rendered_as_markdown():
    from types import SimpleNamespace

    from amplitude_lab.workflows.autonomous import StepAttempt
    from amplitude_lab.workflows.reporting import _html_report

    result = SimpleNamespace(
        task="safe",
        status="completed_verified",
        derivation_model="d",
        audit_model="a",
        plan=[
            {
                "id": "final",
                "goal": r"derive the kinetic term $\tfrac12(\partial\phi)^2$",
                "depends_on": [],
                "substeps": [],
            }
        ],
        accepted_steps=[
            {"step_id": "final", "goal": "derive", "content": "Accepted $x_1$", "attempt": 2}
        ],
        attempts=[
            StepAttempt(
                "final",
                1,
                "<script>alert(1)</script>",
                "REJECT",
                "<img src=x onerror=alert(1)>",
                "rejected",
                "VERDICT: REJECT\n<script>alert(2)</script>",
            ),
            StepAttempt("final", 2, "accepted text", "ACCEPT", "", "accepted", "OK"),
        ],
        verification={},
        final_amplitude="",
    )
    rendered = _html_report(result, {"final": {"content": "Accepted $x_1$"}})
    assert "<pre>&lt;script&gt;alert(1)&lt;/script&gt;</pre>" in rendered
    assert "&lt;img src=x onerror=alert(1)&gt;" in rendered
    assert "<script>alert(1)</script>" not in rendered
    assert rendered.count("Accepted $x_1$") == 1
    assert 'data-heading="final"' in rendered
    assert 'data-toc-label="final"' in rendered
    assert 'renderMarkdown(step.id + ": " + step.goal, heading, true)' in rendered
    assert ".math-inline {\n  display: inline-block;" in rendered
    assert ".math-display { display: block;" in rendered
