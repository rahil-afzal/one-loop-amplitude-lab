import json
from types import SimpleNamespace

from amplitude_lab.workflows.checks.base import CheckContext
from amplitude_lab.workflows.checks.cas_sympy import cas_sympy


def _context(payload):
    proposal = "```checkpoint\n" + json.dumps(payload) + "\n```"
    return CheckContext(SimpleNamespace(), proposal, None, "")


def test_cas_sympy_checks_equivalence_crossing_dimensions_and_rg():
    payload = {
        "equivalences": [{"lhs": "(s+t)**2", "rhs": "s**2+2*s*t+t**2"}],
        "permutation_checks": [
            {
                "label": "crossing",
                "expression": "s**2+t**2+u**2",
                "variables": ["s", "t", "u"],
                "relation": {"eliminate": "u", "with": "-s-t"},
            }
        ],
        "dimension_checks": [
            {
                "expression": "c1_8*(s**2+t**2)",
                "symbols": {"s": 2, "t": 2, "c1_8": -4},
                "expected": 0,
            }
        ],
        "scale_independence": [
            {
                "tree_expression": "2*c1_8",
                "loop_expression": "beta1_8*log(s0/mu2)",
                "scale": "mu",
                "beta_functions": {"c1_8": "beta1_8"},
            }
        ],
    }

    results = cas_sympy({}, _context(payload))

    assert results and all(result.passed for result in results)


def test_cas_sympy_fails_perturbed_algebra_and_scale_sign_with_diagnostics():
    payload = {
        "equivalences": [{"lhs": "s+t", "rhs": "s-t"}],
        "scale_independence": [
            {
                "tree_expression": "2*c1_8",
                "loop_expression": "-beta1_8*log(s0/mu2)",
                "scale": "mu",
                "beta_functions": {"c1_8": "beta1_8"},
            }
        ],
    }

    results = cas_sympy({}, _context(payload))

    assert len(results) == 2
    assert all(not result.passed for result in results)
    assert "numeric fallback" in results[0].message
    assert "scale derivative is" in results[1].message


def test_check_context_exposes_conventions_as_read_only_mapping():
    context = CheckContext(
        SimpleNamespace(),
        "",
        None,
        "",
        conventions={"metric": "(+,-,-,-)"},
    )

    assert context.conventions["metric"] == "(+,-,-,-)"
    try:
        context.conventions["metric"] = "wrong"
    except TypeError:
        pass
    else:
        raise AssertionError("checker conventions must be read-only")
