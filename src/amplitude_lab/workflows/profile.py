"""Step-0 theory profile: classification, module selection, locked notation contract."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .plan_parse import PlanError, _json_object


@dataclass(frozen=True)
class TheoryProfile:
    task_id: str
    particles: tuple[str, ...]
    external_gauge_bosons: tuple[str, ...]
    loop_order: int
    gauge_group: str
    output_target: str
    masses: dict = field(default_factory=dict)
    final_keys: tuple[str, ...] = ()
    checker_ids: tuple[str, ...] = ()
    mandelstam_sum: str = "0"
    crossing: str = "none"
    canonical_substeps: tuple[str, ...] = ()
    regularization: str = "CDR"
    renormalization_scheme: str = "MSbar"
    mass_dimension: int = 0
    allowed_symbols: tuple[str, ...] = ()
    substep_checkers: dict[str, tuple[str, ...]] = field(default_factory=dict)
    cut_threshold: str = ""
    identical_final_factor: int = 1
    conventions: dict = field(default_factory=dict)

    @property
    def modules(self) -> tuple[str, ...]:
        return select_modules(self)

    @property
    def has_external_gauge_boson(self) -> bool:
        return bool(self.external_gauge_bosons)

    def to_dict(self) -> dict:
        row = asdict(self)
        for key in (
            "particles",
            "external_gauge_bosons",
            "final_keys",
            "checker_ids",
            "canonical_substeps",
            "allowed_symbols",
        ):
            row[key] = list(row[key])
        row["substep_checkers"] = {
            key: list(value) for key, value in row["substep_checkers"].items()
        }
        row["modules"] = list(self.modules)
        return row

    @classmethod
    def from_dict(cls, data: dict) -> "TheoryProfile":
        try:
            return cls(
                task_id=str(data["task_id"]),
                particles=tuple(data.get("particles", ())),
                external_gauge_bosons=tuple(data.get("external_gauge_bosons", ())),
                loop_order=int(data["loop_order"]),
                gauge_group=str(data["gauge_group"]),
                output_target=str(data["output_target"]),
                masses=dict(data.get("masses", {})),
                final_keys=tuple(data.get("final_keys", ())),
                checker_ids=tuple(data.get("checker_ids", ())),
                mandelstam_sum=str(data.get("mandelstam_sum", "0")),
                crossing=str(data.get("crossing", "none")),
                canonical_substeps=tuple(data.get("canonical_substeps", ())),
                regularization=str(data.get("regularization", "CDR")),
                renormalization_scheme=str(data.get("renormalization_scheme", "MSbar")),
                mass_dimension=int(data.get("mass_dimension", 0)),
                allowed_symbols=tuple(data.get("allowed_symbols", ())),
                substep_checkers={
                    str(key): tuple(value)
                    for key, value in data.get("substep_checkers", {}).items()
                },
                cut_threshold=str(data.get("cut_threshold", "")),
                identical_final_factor=int(data.get("identical_final_factor", 1)),
                conventions=dict(data.get("conventions", {})),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise PlanError(f"invalid theory profile: {exc}") from None


def select_modules(p: TheoryProfile) -> tuple[str, ...]:
    if p.output_target == "scalar_eft_amplitudes":
        return ("scalar_eft_amplitude",)
    if p.loop_order >= 1 and p.gauge_group == "none":
        return ("scalar_1loop",)
    if p.loop_order == 0 and p.gauge_group == "U(1)":
        return ("qed_tree", "gauge_ward") if p.external_gauge_bosons else ("qed_tree",)
    if p.loop_order >= 1 and p.gauge_group in ("U(1)", "SU(N)"):
        modules = ("dimreg_1loop", "dirac_d_dim", "pv_reduction", "renormalization")
        has_ward_identity = (
            p.has_external_gauge_boson
            or p.output_target in ("vacuum_polarization", "form_factors")
            or "ward_check" in p.canonical_substeps
            or any("ward" in ids for ids in p.substep_checkers.values())
        )
        return modules + (("gauge_ward",) if has_ward_identity else ())
    return ()


def load_profile(task) -> TheoryProfile | None:
    """Load the profile JSON at task.profile_path, or None if absent."""
    path = getattr(task, "profile_path", None)
    if path is None or not Path(path).is_file():
        return None
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise PlanError(f"profile.json is not valid JSON: {exc}") from None
    channel = getattr(task, "channel", None)
    if data.get("output_target") == "scalar_eft_amplitudes":
        channel = channel or "both"
        data["conventions"] = {
            **data.get("conventions", {}),
            "selected_channel": channel,
        }
        phases = ["eft_basis_and_lagrangian"]
        if channel in ("both", "A1"):
            phases.append("one_loop_amplitude_A1")
        if channel in ("both", "A12"):
            phases.append("one_loop_amplitude_A12")
        data["canonical_substeps"] = phases
        if channel == "A1":
            data["checker_ids"] = [
                checker
                for checker in data.get("checker_ids", [])
                if checker != "check_crossing_A12"
            ]
            data["substep_checkers"].pop("A12_dim8", None)
        elif channel == "A12":
            data["checker_ids"] = [
                checker
                for checker in data.get("checker_ids", [])
                if checker != "check_crossing_A1"
            ]
            data["substep_checkers"].pop("A1_dim8", None)
    return TheoryProfile.from_dict(data)


_COMPTON = re.compile(r"compton|photon.*electron|electron.*photon", re.I)
_EEMUMU = re.compile(r"muon|mu\^?-|\\mu\^-", re.I)
_QED = re.compile(r"\bQED\b|electron|positron|photon|muon", re.I)
_PHI4 = re.compile(r"phi\^?4|\\phi\^4|real\s+(massless\s+)?scalar", re.I)
_ALLOWED_GROUPS = {"none", "U(1)", "SU(N)"}
_ALLOWED_TARGETS = {
    "amplitude_A",
    "spin_avg_M2",
    "renormalized_1loop",
    "vacuum_polarization",
    "form_factors",
}

_COMPTON_PROFILE = dict(
    task_id="qed_compton",
    particles=("e-", "gamma", "e-", "gamma"),
    external_gauge_bosons=("gamma",),
    loop_order=0,
    gauge_group="U(1)",
    output_target="spin_avg_M2",
    masses={"e": "m"},
    final_keys=("M2_avg",),
    checker_ids=("structural", "qed_tree"),
    mandelstam_sum="2*m**2",
    crossing="s<->u",
    canonical_substeps=(
        "lagrangian",
        "feyn_rules",
        "amp_s",
        "amp_u_crossing",
        "ward_check",
        "onshell_numerator",
        "gamma_contract_4d",
        "trace_ss",
        "trace_uu",
        "trace_su_interference",
        "to_mandelstam",
        "final",
    ),
)
_EEMUMU_PROFILE = dict(
    task_id="qed_ee_mumu",
    particles=("e-", "e+", "mu-", "mu+"),
    external_gauge_bosons=(),
    loop_order=0,
    gauge_group="U(1)",
    output_target="spin_avg_M2",
    masses={"e": "m", "mu": "M"},
    final_keys=("M2_avg",),
    checker_ids=("structural", "qed_tree"),
    mandelstam_sum="2*m**2+2*M**2",
    crossing="t<->u",
    canonical_substeps=(
        "lagrangian",
        "feyn_rules",
        "amp_s",
        "conj_amp",
        "spin_sum_traces",
        "trace_e",
        "trace_mu",
        "contract",
        "to_mandelstam",
        "final",
    ),
)
_PHI4_PROFILE = dict(
    task_id="phi4_dim4",
    particles=("phi", "phi", "phi", "phi"),
    external_gauge_bosons=(),
    loop_order=1,
    gauge_group="none",
    output_target="amplitude_A",
    masses={"external_mass_squared": [0, 0, 0, 0]},
    final_keys=("A_tree", "A_loop", "beta_c4"),
    checker_ids=("structural", "one_loop_invariants", "phi4_reference"),
    allowed_symbols=("c4", "s", "t", "u", "mu2", "pi"),
    mass_dimension=0,
    mandelstam_sum="0",
    crossing="all_stu",
    cut_threshold="0",
    identical_final_factor=2,
)
_MASSIVE_SCALAR_2TO2_PROFILE = dict(
    task_id="massive_scalar_2to2",
    particles=("phi", "phi", "phi", "phi"),
    external_gauge_bosons=(),
    loop_order=1,
    gauge_group="none",
    output_target="amplitude_A",
    masses={"external_mass_squared": [1, 1, 1, 1], "phi": "m"},
    final_keys=("A_tree", "A_loop", "beta_g"),
    checker_ids=("structural", "one_loop_invariants"),
    allowed_symbols=("g", "m", "s", "t", "u", "mu2", "pi", "I"),
    mass_dimension=0,
    mandelstam_sum="4*m**2",
    crossing="all_stu",
    cut_threshold="2*m",
    identical_final_factor=2,
)
_CLASSIFY_SYSTEM = (
    "Classify the physics problem. Output only JSON with exactly the keys "
    '{"particles":["..."],"loop_order":0|1,"gauge_group":"none|U(1)|SU(N)",'
    '"output_target":"amplitude_A|spin_avg_M2|renormalized_1loop|'
    'vacuum_polarization|form_factors","masses":{},"cut_threshold":"",'
    '"identical_final_factor":1,"coupling":"..."}. The masses, cut_threshold, '
    "identical_final_factor, and coupling "
    "fields are optional; include them when specified by the problem."
)


def classify_profile(prompt: str, llm=None, on_token=None) -> TheoryProfile:
    """Step 0. Regex first; the LLM is consulted only when the regex is ambiguous."""
    text = prompt or ""
    if re.search(r"massive\s+scalar", text, re.I) and re.search(
        r"scattering|2\s*(?:->|to)\s*2", text, re.I
    ):
        return TheoryProfile(**_MASSIVE_SCALAR_2TO2_PROFILE)
    qed, phi4 = bool(_QED.search(text)), bool(_PHI4.search(text))
    if qed and not phi4:
        if _COMPTON.search(text):
            return TheoryProfile(**_COMPTON_PROFILE)
        if _EEMUMU.search(text):
            return TheoryProfile(**_EEMUMU_PROFILE)
    elif phi4 and not qed:
        return TheoryProfile(**_PHI4_PROFILE)
    if llm is None:
        raise PlanError("could not classify the theory and no LLM was supplied")
    return _classify_with_llm(text, llm, on_token)


def _classify_with_llm(text: str, llm, on_token) -> TheoryProfile:
    handler = on_token or (lambda _token: None)
    stream = getattr(llm, "complete_stream", None)
    messages = [{"role": "user", "text": text[:3000]}]
    if callable(stream):
        raw = stream(_CLASSIFY_SYSTEM, messages, handler)
    else:
        raw = llm.complete(_CLASSIFY_SYSTEM, messages)
    try:
        data = _json_object(raw)
    except (ValueError, json.JSONDecodeError) as exc:
        raise PlanError(f"profile classification is not valid JSON: {exc}") from None
    particles, loops = data.get("particles"), data.get("loop_order")
    group, target = data.get("gauge_group"), data.get("output_target")
    masses = data.get("masses", {})
    cut_threshold = data.get("cut_threshold", "")
    identical_final_factor = data.get("identical_final_factor", 1)
    coupling = data.get("coupling", "")
    allowed_keys = {
        "particles",
        "loop_order",
        "gauge_group",
        "output_target",
        "masses",
        "cut_threshold",
        "identical_final_factor",
        "coupling",
    }
    if (
        not {"particles", "loop_order", "gauge_group", "output_target"} <= set(data)
        or not set(data) <= allowed_keys
        or not isinstance(particles, list)
        or not all(isinstance(item, str) for item in particles)
        or isinstance(loops, bool)
        or loops not in (0, 1)
        or group not in _ALLOWED_GROUPS
        or target not in _ALLOWED_TARGETS
        or not isinstance(masses, dict)
        or not isinstance(cut_threshold, str)
        or isinstance(identical_final_factor, bool)
        or not isinstance(identical_final_factor, int)
        or identical_final_factor < 1
        or not isinstance(coupling, str)
        or (coupling and not coupling.isidentifier())
    ):
        raise PlanError("profile classification has invalid fields")
    coupling = coupling or ("e" if group == "U(1)" else "g" if group == "SU(N)" else "c4")
    final_keys_by_target = {
        "spin_avg_M2": ("M2_avg",),
        "amplitude_A": ("A_tree", "A_loop", f"beta_{coupling}"),
        "renormalized_1loop": ("M_tree", "M1_ren_fin", f"beta_{coupling}"),
        "vacuum_polarization": (
            "Pi_ren_fin",
            "Pi_bare_pole1",
            "Pi_ct_pole1",
            f"beta_{coupling}",
        ),
        "form_factors": ("F1_ren_fin", "F2_ren_fin", f"beta_{coupling}"),
    }
    final_keys = final_keys_by_target[target]
    if loops >= 1:
        checker_ids = ("structural", "one_loop_invariants")
    elif group == "U(1)" and target == "spin_avg_M2":
        checker_ids = ("structural", "qed_tree")
    else:
        checker_ids = ("structural",)
    allowed_symbols = {
        "s",
        "t",
        "u",
        "q2",
        "mu2",
        "m",
        "M",
        "m2",
        "M2",
        "pi",
        "I",
        "gamma_E",
        "zeta2",
        coupling,
    }
    if group in ("U(1)", "SU(N)"):
        allowed_symbols.add("xi")
    allowed_symbols.update(str(key) for key in masses if str(key).isidentifier())
    for mass in masses.values():
        if isinstance(mass, str):
            try:
                from .checks.numeric_eval import free_names

                allowed_symbols.update(free_names(mass))
            except ValueError:
                pass
    gauge_bosons = {
        "U(1)": {"gamma", "photon", "a"},
        "SU(N)": {"g", "gluon", "gauge_boson"},
    }.get(group, set())
    return TheoryProfile(
        task_id="classified",
        particles=tuple(particles),
        external_gauge_bosons=tuple(
            particle for particle in particles if particle.lower().strip("+-") in gauge_bosons
        ),
        loop_order=loops,
        gauge_group=group,
        output_target=target,
        masses=masses,
        final_keys=final_keys,
        checker_ids=checker_ids,
        allowed_symbols=tuple(sorted(allowed_symbols)),
        cut_threshold=cut_threshold,
        identical_final_factor=identical_final_factor,
    )


_MOMENTA = {
    "qed_ee_mumu": "e-(p1)+e+(p2)->mu-(p3)+mu+(p4)",
    "qed_compton": "e-(p1)+gamma(k1)->e-(p2)+gamma(k2); k1<->-k2 crosses s<->u",
}
_QED_LINES = {
    "METRIC": "(+,-,-,-); p^2 = m^2 on shell",
    "GAMMA": "{g^mu,g^nu}=2g^{mu nu}; Tr[1]=4; Tr[odd # of gammas]=0",
    "SPIN_SUM": "sum u ubar = pslash+m; sum v vbar = pslash-m",
    "COUPLING": "e>0, vertex -i e Q gamma^mu, Q_e=-1, alpha=e^2/(4 pi)",
    "OUTPUT": "M2_avg in s,t,u,m,(M),e; no p_i.p_j left",
}
_HARD_KEYS = ("lagrangian_interaction", "vertex_factor", "A_tree", "scheme")


def build_notation_contract(p: TheoryProfile, hard: dict | None = None) -> str:
    """Harness-locked contract: sorted KEY: value lines, at most 900 characters."""
    lines: dict[str, str] = {}
    if "qed_tree" in p.modules:
        lines.update(_QED_LINES)
        lines["MANDELSTAM"] = f"s=(p1+p2)^2, t=(p1-p3)^2, u=(p1-p4)^2; s+t+u = {p.mandelstam_sum}"
        if p.has_external_gauge_boson:
            lines["POL_SUM"] = "sum eps_mu eps*_nu -> -g_mu_nu (valid only after the Ward check)"
            lines["AVERAGE"] = "1/4 (2 electron spins x 2 photon polarizations)"
        else:
            lines["AVERAGE"] = "1/4 (2x2 initial spins)"
        if p.task_id in _MOMENTA:
            lines["MOMENTA"] = _MOMENTA[p.task_id]
    else:
        lines["METRIC"] = "(+,-,-,-)"
        for key in _HARD_KEYS:
            if hard and key in hard:
                lines[key.upper()] = str(hard[key])
    if p.conventions:
        lines.update({str(key).upper(): str(value) for key, value in p.conventions.items()})
    if p.loop_order >= 1 and p.gauge_group in ("U(1)", "SU(N)"):
        msbar = p.renormalization_scheme == "MSbar"
        if msbar:
            scheme = f"{p.renormalization_scheme} (MSbar factor (4*pi)^eps * exp(-eps*gamma_E))"
        elif p.renormalization_scheme == "on_shell":
            scheme = "on_shell (on-shell subtraction)"
        else:
            scheme = "none (no counterterm subtraction)"
        fixed_xi = bool(
            hard
            and (
                str(hard.get("gauge", "")).lower() in ("feynman", "feynman gauge")
                or str(hard.get("xi", "")) == "1"
            )
        )
        lines.update(
            {
                "DIMREG": ("d = 4 - 2*eps; loop measure mu^(2*eps) integral d^d l / (2*pi)^d"),
                "SCHEME": scheme,
                "GAUGE": "Feynman gauge xi=1 (fixed)"
                if fixed_xi
                else "R_xi gauge with parameter xi",
                "LAURENT_KEYS": (
                    "separate poles and finite parts into explicit FINAL_EXPR keys "
                    "(*_pole2, *_pole1, *_fin); never leave symbolic 1/eps "
                    "inside numeric FINAL_EXPR"
                ),
            }
        )
    contract = "\n".join(f"{key}: {lines[key]}" for key in sorted(lines))
    return (
        contract
        if p.conventions or (p.loop_order >= 1 and p.gauge_group in ("U(1)", "SU(N)"))
        else contract[:900]
    )
