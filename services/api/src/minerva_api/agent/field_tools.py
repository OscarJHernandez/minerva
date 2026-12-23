"""Chat adapters for scoped stochastic and Gaussian field calculations."""

from __future__ import annotations

import re
import uuid
from typing import Any

from minerva_engine.field_quantization import FieldQuantizationInput
from minerva_engine.field_report import FieldToolReport, FieldToolRow
from minerva_engine.formula_check import FormulaCheckInput
from minerva_engine.four_vectors import FourVectorsInput
from minerva_engine.free_field_kernel import FreeFieldKernelInput
from minerva_engine.gaussian_functional import GaussianFunctionalInput
from minerva_engine.hamiltonian import HamiltonianInput
from minerva_engine.models import Status
from minerva_engine.notation.names import clean_name
from minerva_engine.notation.time_symbol import time_clash, time_clash_message
from minerva_engine.qft.diagrams import FeynmanDiagramsInput
from minerva_engine.qft.dirac_algebra import DiracAlgebraInput
from minerva_engine.qft.nuclear import NuclearForcesInput
from minerva_engine.quantum.claims import verdict_of
from minerva_engine.quantum.operators import QuantumOperatorsInput
from minerva_engine.quantum.perturbation import QuantumPerturbationInput
from minerva_engine.quantum.wkb import WkbInput
from minerva_engine.spacetime import SpacetimeInput
from minerva_engine.stats.markov import MarkovInput, matrix_as_read_tex
from minerva_engine.stochastic_process import StochasticProcessInput
from minerva_engine.unit_conversion import ConvertUnitsInput

from .events import Card
from .tools import Tool, ToolContext, ToolOutput
from .verification_claims import GAMMA_VERDICT_TOOL_NOTE, states_gamma_equation


def _output(tool: str, title: str, result: FieldToolReport) -> ToolOutput:
    lines = [f"status={result.status.value}", result.message]
    lines += [f"Condition: {condition}" for condition in result.conditions]
    for row in result.rows:
        if tool == "quantum_perturbation" and (
            row.label.startswith("c^{(") or r"\leftarrow" in row.label
        ):
            continue  # Dense coefficient arrays and paths stay on the visible card.
        condition = f" ({row.condition})" if row.condition else ""
        lines.append(f"{row.label}: ${row.latex}$" + condition)
    for check in result.checks:
        if isinstance(check, str):
            lines.append(f"Check: {check}")
        else:
            state = "passed" if check.passed else "did not pass"
            lines.append(f"Check {state}: {check.name}")
    card = Card(
        id=uuid.uuid4().hex[:8],
        tool=tool,
        type="field_tool",
        title=title,
        data=result.model_dump(mode="json"),
    )
    return ToolOutput(card, "\n".join(lines), status=result.status.value)


def run_stochastic_process(args: StochasticProcessInput, ctx: ToolContext) -> ToolOutput:
    return _output("stochastic_process", "Stochastic process", ctx.engine.stochastic_process(args))


def run_field_quantization(args: FieldQuantizationInput, ctx: ToolContext) -> ToolOutput:
    out = _output(
        "field_quantization", "Quadratic field modes", ctx.engine.field_quantization(args)
    )
    if out.status == "ok" and args.system == "oscillator" and args.action in {"canonical", "all"}:
        out.for_model += (
            "\nFor canonical momentum and Hamiltonian alone, stop at those rows in the original "
            "variables. Only discuss normal modes if requested. Mass normalization does not "
            "imply unit frequency. Never apply the original mass matrix to normalized velocities."
        )
    return out


def run_gaussian_functional(args: GaussianFunctionalInput, ctx: ToolContext) -> ToolOutput:
    return _output(
        "gaussian_functional", "Gaussian functional", ctx.engine.gaussian_functional(args)
    )


def run_feynman_diagrams(args: FeynmanDiagramsInput, ctx: ToolContext) -> ToolOutput:
    return _output("feynman_diagrams", "Feynman diagrams", ctx.engine.feynman_diagrams(args))


def run_nuclear_forces(args: NuclearForcesInput, ctx: ToolContext) -> ToolOutput:
    output = _output("nuclear_forces", "Nuclear forces", ctx.engine.nuclear_forces(args))
    if output.status == "ok":
        # Every result is a closed form or exact algebra confirmed by a second route (loop integrals of the derived
        # diagrams, Hankel transforms, explicit states); only the spin-isospin identities are exact proofs.
        output.card.data["verification"] = {"symbolic_zero": args.action == "spin_isospin"}
        output.known_latex = _nuclear_known_latex(output.card.data)
    return output


def _nuclear_known_latex(data: dict[str, Any]) -> list[str]:
    """The equations of an accepted result (every check passed), so the reply can restate them as checked. A false
    spin-isospin identity is an answer, never a formula to restate; a row that is not one equation is skipped."""
    checks = data.get("checks")
    if (
        not isinstance(checks, list)
        or not checks
        or not all(isinstance(c, dict) and c.get("passed") is True for c in checks)
    ):
        return []
    out: list[str] = []
    for row in data.get("rows", []):
        if not isinstance(row, dict):
            continue
        latex = str(row.get("latex", ""))
        if (
            str(row.get("label", "")).startswith("does NOT hold")
            or latex.count("=") != 1
            or r"\quad" in latex
        ):
            continue
        out.append(latex)
        left, right = latex.split("=")
        if left.strip() and right.strip():
            out.append(right.strip())
    return out


def run_free_field_kernel(args: FreeFieldKernelInput, ctx: ToolContext) -> ToolOutput:
    return _output(
        "free_field_kernel", "Free-field vacuum kernel", ctx.engine.free_field_kernel(args)
    )


def run_spacetime_kinematics(args: SpacetimeInput, ctx: ToolContext) -> ToolOutput:
    return _output(
        "spacetime_kinematics", "Special relativity", ctx.engine.spacetime_kinematics(args)
    )


def run_markov_chain(args: MarkovInput, ctx: ToolContext) -> ToolOutput:
    report = ctx.engine.markov_chain(args)
    if report.status == Status.OK:
        # The matrix as READ comes first, on the card and in the model's text, so a row the model mistyped (a jump the
        # problem does not have) is visible next to every answer computed from it. Engine rows are unchanged.
        kind = "Generator Q" if args.time == "continuous" else "Transition matrix P"
        report = report.model_copy(
            update={
                "rows": [
                    FieldToolRow(
                        label=f"{kind} as read (rows and columns in the order {', '.join(args.states)})",
                        latex=matrix_as_read_tex(args),
                    ),
                    *report.rows,
                ]
            }
        )
    return _output("markov_chain", "Markov chain", report)


# Actions whose every check is an exact (symbolic or rational) zero test, not a numerical comparison.
_EXACT_QUANTUM = {
    ("commutator", "canonical"),
    ("commutator", "angular_momentum"),
    ("commutator", "pauli"),
    ("angular_momentum", None),
    ("clebsch_gordan", None),
}


def run_quantum_operators(args: QuantumOperatorsInput, ctx: ToolContext) -> ToolOutput:
    output = _output("quantum_operators", "Quantum operators", ctx.engine.quantum_operators(args))
    exact = (
        args.action,
        args.relation if args.action == "commutator" else None,
    ) in _EXACT_QUANTUM or (args.action == "spin" and args.quantity in ("pauli", "singlet_triplet"))
    if output.status == "ok":
        output.card.data["verification"] = {"symbolic_zero": bool(exact)}
    return output


def _time_clash_output(args: HamiltonianInput) -> ToolOutput | None:
    """The typed, recoverable refusal when the time symbol is also a coordinate or a momentum."""
    diagnostic = time_clash(
        [clean_name(c) for c in args.coordinates],
        clean_name(args.time),
        also_used=[clean_name(p) for p in args.momenta],
    )
    if diagnostic is None:
        return None
    message = time_clash_message(diagnostic)
    card = Card(
        id=uuid.uuid4().hex[:8],
        tool="hamiltonian_mechanics",
        type="field_tool",
        title="Hamiltonian mechanics",
        data={
            "status": "parse_error",
            "message": message,
            "diagnostic": diagnostic.model_dump(mode="json"),
        },
    )
    out = ToolOutput(card, f"status=parse_error\n{message}", status="parse_error")
    out.reason_code = diagnostic.code.value
    return out


def run_hamiltonian_mechanics(args: HamiltonianInput, ctx: ToolContext) -> ToolOutput:
    refused = _time_clash_output(args)
    if refused is not None:
        return refused
    output = _output(
        "hamiltonian_mechanics", "Hamiltonian mechanics", ctx.engine.hamiltonian_mechanics(args)
    )
    if output.status == "ok":
        exact = any(
            (c if isinstance(c, str) else c["name"]).find("[symbolic zero]") >= 0
            for c in output.card.data.get("checks", [])
        )
        output.card.data["verification"] = {"symbolic_zero": exact}
        if args.action == "canonical_check":
            output.for_model += (
                "\nFor the verdict quote the card's canonical status and fundamental brackets. "
                "The bracket calculation is symbolic when its check says symbolic zero. "
                "The Jacobian M^T J M check uses finite differences at sample points only. "
                "Do not describe the numerical Jacobian check as a symbolic proof or claim "
                "that a restated matrix equation was separately proved."
            )
    return output


def run_convert_units(args: ConvertUnitsInput, ctx: ToolContext) -> ToolOutput:
    output = _output("convert_units", "Unit conversion", ctx.engine.convert_units(args))
    if output.status == "ok":
        output.card.data["verification"] = {"symbolic_zero": False}
    return output


def run_four_vectors(args: FourVectorsInput, ctx: ToolContext) -> ToolOutput:
    output = _output("four_vectors", "Four-vectors", ctx.engine.four_vectors(args))
    if output.status == "ok":
        output.card.data["verification"] = {"symbolic_zero": True}
    return output


def run_check_formula(args: FormulaCheckInput, ctx: ToolContext) -> ToolOutput:
    """The units the model supplied are labelled as assumed unless the user stated them (as `check_units` does)."""
    output = _output("check_formula", "Formula check", ctx.engine.check_formula(args))
    if ctx.user_messages is not None:
        from minerva_engine.dimensions import dim_text
        from minerva_engine.pi_groups import _read_unit_extended

        from .unit_statements import assumed_quantities

        pairs = []
        for q in args.quantities:
            if q.unit:
                try:
                    pairs.append((q.name, dim_text(_read_unit_extended(q.unit))))
                except Exception:  # noqa: S112 - an unreadable unit was already refused by the engine
                    continue
        assumed = assumed_quantities(pairs, list(ctx.user_messages))
        if assumed:
            output.card.data["assumed_units"] = assumed
            output = ToolOutput(
                output.card,
                output.for_model
                + "\nunits not stated by the user (assumed by the assistant): "
                + ", ".join(assumed)
                + ". Tell the user these were assumed, that the result holds given them, and ask them to confirm.",
                output.known_latex,
                output.status,
            )
    return output


def run_quantum_perturbation(args: QuantumPerturbationInput, ctx: ToolContext) -> ToolOutput:
    output = _output(
        "quantum_perturbation", "Perturbation theory", ctx.engine.quantum_perturbation(args)
    )
    if (
        output.status == "parse_error"
        and args.action == "nondegenerate"
        and args.basis == "square_well"
    ):
        output.for_model += (
            "\nCheck the expansion parameter before asking for numbers. For H = H0 + lambda V, "
            "pass only V. If lambda is the expansion parameter, retry lambda*x as potential=x "
            "or lambda times a unit delta as delta_strength=1. Keep all physical coefficients. "
            "Ask only for missing physical inputs."
        )
    data = output.card.data
    if output.status != "ok":
        return output
    if args.claims:
        data["claim_verdict"] = verdict_of(FieldToolReport.model_validate(data))
        output.for_model += (
            "\nThe right values are withheld. Tell the user which of their coefficients agree, and for one that differs "
            "offer to look at its sum term by term; do not state the right value unless the user asks for it."
        )
        return output
    checks = data.get("checks") or []
    if checks and all(isinstance(c, dict) and c.get("passed") is True for c in checks):
        output.known_latex = [
            text
            for row in data["rows"]
            if _COEFFICIENT_ROW.match(row["label"])
            for text in (f"{row['label']} = {row['latex']}", row["latex"])
            if len(row["latex"]) > 3 or "=" in text
        ]
    return output


# An energy, a state coefficient or a ket of one order: the rows of `quantum_perturbation` that are one equation.
_COEFFICIENT_ROW = re.compile(r"^(?:E(?:_\{\d+\})?\^\{\(\d\)\}|c_\{\w+\}\^\{\(\d\)\}$|\\left\|)")


def run_wkb(args: WkbInput, ctx: ToolContext) -> ToolOutput:
    output = _output("wkb", "WKB", ctx.engine.wkb(args))
    if output.status == "ok":
        # Quadrature and spectrum comparisons are numerical; only the wavefunction residual has a symbolic zero.
        output.card.data["verification"] = {"symbolic_zero": args.action == "wavefunction"}
    return output


def run_dirac_algebra(args: DiracAlgebraInput, ctx: ToolContext) -> ToolOutput:
    output = _output("dirac_algebra", "Dirac algebra and loops", ctx.engine.dirac_algebra(args))
    if output.status == "ok":
        # Every result is confirmed by explicit matrices, spinors, amplitudes or quadrature; none is a symbolic proof.
        output.card.data["verification"] = {"symbolic_zero": False}
        output.known_latex = _dirac_known_latex(args, output.card.data)
        if args.action == "counterterm":
            output.formula_roles = {eq: "counterterm" for eq in output.known_latex}
        if (
            args.action in ("contract", "trace")
            and ctx.user_messages
            and states_gamma_equation(ctx.user_messages[-1])
        ):
            output.for_model += "\n" + GAMMA_VERDICT_TOOL_NOTE
    return output


def _dirac_known_latex(args: DiracAlgebraInput, data: dict[str, Any]) -> list[str]:
    """The formulas a passed `two_loop`, `bilinear`, `equivalent` or `counterterm` result established, so that the reply can
    restate them as checked (QA 2026-12-16: verified two-loop forms and Gordon identities were marked unchecked).
    Only when every check passed; an input as read, a witness or a failed identity is never listed."""
    checks = data.get("checks")
    if (
        not isinstance(checks, list)
        or not checks
        or not all(isinstance(c, dict) and c.get("passed") is True for c in checks)
    ):
        return []
    message = str(data.get("message", ""))
    rows = [r for r in data.get("rows", []) if isinstance(r, dict)]
    if args.action == "two_loop":
        out: list[str] = []
        for row in rows:
            label, latex = str(row.get("label", "")), str(row.get("latex", ""))
            if label.startswith(("Exact in d", "Expansion")):
                out.append(latex)
                if latex.startswith("I = "):
                    out.append(latex[4:])
        return out
    verdict = message.startswith("holds") or (
        message.startswith("equal") and args.action == "equivalent"
    )
    if args.action in ("bilinear", "equivalent") and args.expression and args.other and verdict:
        return [f"{args.expression} = {args.other}"]
    if args.action == "passarino_veltman":
        return [
            str(r["latex"])
            for r in rows
            if r.get("label") in ("B_1", "B_00", "B_11") and r.get("latex")
        ]
    if args.action == "counterterm":
        # Each counterterm row is the coefficient the epsilon extrapolation confirmed (delta Z = 0 by structure).
        return [str(r["latex"]) for r in rows if "counterterm (" in str(r.get("label", ""))]
    if args.action == "bilinear_decompose" and message.startswith("decomposed"):
        return [str(r["latex"]) for r in rows if r.get("label") == "Decomposition"]
    return []


FIELD_TOOLS: tuple[Tool, ...] = (
    Tool(
        "convert_units",
        "Convert a number between units with exact factors from a closed table: SI prefixes, g, cm, eV (keV MeV "
        "GeV), erg, dyne, gauss, statcoulomb (Gaussian CGS), angstrom, fermi, barn, atm, bar, torr, calorie "
        "(thermochemical, 4.184 J), minute, hour, day, Julian year, light-year, parsec, au, degree. The value, "
        "from_unit and to_unit are the user's; never invent a unit or a value. Units of like dimension convert "
        "directly. Natural units (hbar = c = 1, optionally k_B = 1; Gaussian or Heaviside-Lorentz for "
        "electromagnetism) are the USER's convention: pass `natural_constants` only if the user named them, "
        "otherwise ask; there is no default. degC and degF need `temperature_kind` (absolute or difference), "
        "ask if not stated. An unknown unit is refused with close names, never guessed. Each result is shown "
        "only if a second route (the units' definitions) gives the same number at 60 digits. A conversion "
        "that uses epsilon_0 is a measured constant and is labelled so.",
        ConvertUnitsInput,
        run_convert_units,
    ),
    Tool(
        "check_formula",
        "Check a physics formula (an equation `lhs = rhs`, or an expression) against the units the user gave and "
        "limiting cases the user (or a textbook) states. `quantities` give each symbol's unit or kind (units "
        "from the convert_units table are accepted); a unit the user did not state is labelled as assumed. "
        "`limit_cases` each say: as `symbol` tends to `point` the formula should reduce to `expected` "
        "(a number, or an expression such as `m c^2 + p^2/(2 m)`). The tool runs the dimensional check and each "
        "limit through verified numerics and reports pass or fail per case, naming the failing one. It never "
        "says a formula is correct, only that it is consistent with the stated units and limits. Call it "
        "before stating a final physics formula derived in prose. Never invent a limiting case to make a "
        "formula pass: use the ones the physics demands (small angle, p -> 0, large distance) and say so.",
        FormulaCheckInput,
        run_check_formula,
    ),
    Tool(
        "four_vectors",
        "Special relativity in three space dimensions, c = 1. action=boost: the general boost matrix for a "
        "3-velocity (fractions of c) applied to an optional four-vector; compose: two non-collinear boosts, "
        "resulting velocity and the Wigner-Thomas rotation angle; product: Minkowski product; invariant_mass "
        "of several four-momenta; mandelstam: s, t, u of a 2 -> 2 process (p1, p2, p3, p4 with exact "
        "conservation); decay: two-body decay momenta and energies in the parent rest frame; threshold: "
        "fixed-target threshold energy. The metric signature (+--- or -+++) is the USER's choice with no "
        "default for boost, compose, product, invariant_mass and mandelstam: ask. Velocities, momenta and "
        "masses are the user's; masses may be positive symbols declared in `scalars` (decay, threshold only). "
        "Each result is shown only after Lambda^T eta Lambda = eta, frame-independence of the invariants and "
        "an independent route (a root solve for decays) agree. Collinear velocity addition is NOT used for "
        "non-collinear boosts; use compose. For collinear 1+1 events with named worldlines use "
        "spacetime_kinematics.",
        FourVectorsInput,
        run_four_vectors,
    ),
    Tool(
        "wkb",
        "WKB (semiclassical) analysis of a one-dimensional potential V(x), each result checked by an "
        "independent route. The USER supplies the potential (text or LaTeX), the mass `mass`, `hbar` (symbolic "
        "or a number), the energy for tunneling and wavefunction, the levels for quantization and any numbers "
        "in `values`; never invent them. action=quantization: Bohr-Sommerfeld integral p dx = (n + mu) pi hbar; "
        "`hard_walls` (0, 1 or 2 finite ends of `domain` that are infinite walls) is required and sets mu = "
        "1/2, 3/4, 1; gives a closed form E_n when the action inverts (oscillator, |x|, power laws), otherwise "
        "numbers at the user's values; checked by quadrature of the action at E_n and by a finite-difference "
        "spectrum (a measurement of the error, shrinking with n, never a bound). action=tunneling: exponent "
        "2/hbar int sqrt(2m(V-E)) dx and T ~ exp(-exponent) (Gamow factor) of a single barrier; checked by two "
        "quadratures and an exact transfer-matrix transmission; leading exponential order, prefactor not "
        "included. action=wavefunction with `region` allowed or forbidden: the WKB form, the connection "
        "formulas as conditions and the residual proportional to hbar^2 (symbolic zero plus numerical "
        "differentiation). Refused: several wells or barriers, degenerate turning points, energies above the "
        "barrier or below the well, thin barriers where the exponent is not large.",
        WkbInput,
        run_wkb,
    ),
    Tool(
        "dirac_algebra",
        "Quantum field theory algebra, each result checked by a second, independent route. The USER chooses the "
        "conventions and none has a default: `signature` (+--- or -+++), `clifford` (the sign in "
        "{gamma^mu, gamma^nu} = +2 g or -2 g), `epsilon_convention` (epsilon^{0123} = +1 or -1, needed with "
        "gamma5), `dimension` (4 or d), `fierz_statistics` (commuting or anticommuting) and `spin_average` "
        "(initial_states or none); ask when one is missing. Momenta are names listed in `momenta`, scalars in "
        "`scalars`. Actions: trace and contract take `expression`, a Dirac string such as "
        "\\gamma^\\mu \\slashed{p} \\gamma^\\nu \\slashed{q} (also pslash; \\gamma^5 or gamma5; free indices "
        "upper, a summed index once upper and once lower), in 4 or d dimensions; gamma5 only in 4 (in d the "
        "tool refuses and names the scheme problem: never choose one). spin_sum: the sums over u and v, "
        "normalisation and completeness. fierz: the rearrangement of the S, V, T, A, P basis. "
        "amplitude_squared: spin-summed or averaged |M|^2 in s, t, u for process ee_to_mumu or compton (and, "
        "by crossing, emu_to_emu or ee_to_gammagamma) with `electron_mass` and `muon_mass` (a declared name or "
        "0); crossing and ward_identity likewise. feynman_parameters (`shifts`, `masses`), loop_integral "
        "(`loop_kind` master, tadpole or bubble, `numerator_power`, `denominator_power`, `delta`, `masses`, "
        "`momentum_squared`, `loop_dimension`) and passarino_veltman (B1, B00, B11 from A0 and B0). "
        "three_point (C0: 3 `masses`, 3 `invariants` p1^2, (p2-p1)^2, p2^2) and four_point (D0: 4 masses, 6 "
        "invariants in Denner's order) at loop_dimension 4-2eps, a value only where Delta > 0 (no threshold); "
        "triangle_reduction (`tensor_rank` 1 or 2: C1, C2, C00, Cij from C0, B0, B1); qed_vertex (one mass m, "
        "one invariant q^2; +--- with clifford + only: F2(q^2) of the one-loop vertex, F2(0) = alpha/2pi computed "
        "from the parameter integral). A massless propagator or a point above threshold is refused: the "
        "regulator is the user's. Four "
        "dimensions and explicit matrices only for the numerical route (d is covered at 2, 4, 6, 8 or at "
        "non-integer d for loops). The Wick rotation is a premise and is said so; a numerical agreement is "
        "evidence, never a proof; an unreadable notation or a missing convention is refused and you must ask. "
        "equivalent: `expression` and `other` equal as 4x4 matrices (dimension 4; equal / not equal with a "
        "witness; \\gamma^0..\\gamma^3 allowed). bilinear: the user's identity `expression` = `other` between "
        "\\bar{u}(p_f) [..] u(p_i) (or v) with \\sigma^{\\mu\\nu}, q^\\mu, q_\\nu, `definitions` such as "
        "'q = p_f - p_i', `electron_mass` (and `muon_mass` for the final spinor): holds or fails, checked on explicit "
        "on-shell spinors; sigma^{mu nu} may be written \\frac{i}{2}[\\gamma^\\mu,\\gamma^\\nu] and a primed "
        "momentum p' (declared as p_prime); the mass in `electron_mass` need not be repeated in `scalars`. "
        "bilinear_decompose: write the user's bilinear `expression` as constants times the allowed `structures` "
        "(full bilinears; factors such as 1/(2m) written in them), or no_fit; the result states q's sign "
        "convention. two_loop (`two_loop_kind` sunset or bubble_product with spacelike `momentum_squared`, "
        "vacuum with masses (m,0,0), tadpole_product with two masses; `loop_dimension`): Euclidean Gamma-function "
        "form and its expansion; massive sunsets are refused. counterterm: one-loop delta m^2, delta lambda "
        "and delta Z of a real scalar phi^4 theory from the user's `interaction` term (normalisation theirs), "
        "`scheme` MS or MSbar, loop_dimension 4-2eps, the mass in `masses` and the coupling and mass in "
        "`scalars`; the 1/(16 pi^2) is part of the result.",
        DiracAlgebraInput,
        run_dirac_algebra,
    ),
    Tool(
        "markov_chain",
        "Finite Markov chain with at most 12 states. The USER supplies the state names, whether time is "
        "discrete (transition matrix P, rows sum to 1) or continuous (generator Q, rows sum to 0), and every "
        "entry (integers, decimals, fractions, or formulas in parameters they declared with open intervals "
        "in `parameters`); never invent entries, targets, step counts, times or initial laws. "
        "Actions: classify (communicating, closed and transient classes, absorbing states, periods), "
        "stationary (all stationary distributions, exact), absorption (absorption probabilities into each "
        "closed class and expected steps or time to absorption), hitting_time (expected hitting time of "
        "`targets`; infinite values are reported as infinite), n_step (P^n for `steps` up to 10^6 and the "
        "law after n steps from an optional `initial`; for continuous time exp(Qt) numerically at "
        "`elapsed_time`). Each result is shown only after exact substitution and a second numerical or "
        "graph route agree; symbolic results are checked at sampled parameter values, not proved for all.",
        MarkovInput,
        run_markov_chain,
    ),
    Tool(
        "spacetime_kinematics",
        "Check symbolic or exact numeric Lorentz boosts along x, event ordering, elapsed inertial clock time, "
        "and simultaneous distance between two piecewise inertial worldlines. Supply named source-frame events "
        "{t, x} in plain text syntax (time, not ct), a named origin event, and signed velocity of target relative "
        "to source. For each object, give its own worldline with the join event and distinct before and after "
        "velocities if its motion changes. A moving object held at a fixed source position then has after_velocity 0. "
        "Comparisons are second event minus first. Simultaneous slices pick source, target or a declared frame label and two worldline "
        "names. Use after_all_joins for immediately after both joins; the tool selects the later event. Otherwise "
        "specify at_event. Set clock_readings for ideal clocks on those segments, zero at their joins. Evaluate both "
        "frames if asked. Use symbolic c unless the user chose different units.",
        SpacetimeInput,
        run_spacetime_kinematics,
    ),
    Tool(
        "hamiltonian_mechanics",
        "Hamiltonian mechanics, each result checked by a second route. action=equations: Hamilton's equations "
        "of H(q, p, t). action=legendre: Lagrangian to Hamiltonian or back (direction), refused when "
        "d2L/dqdot2 is singular or the velocities are not unique. action=poisson_bracket: {f, g} (convention "
        "{q, p} = 1), and with check_conserved and a hamiltonian whether f is conserved. action=canonical_check: "
        "is the map (Q_i, P_i)(q, p, t) canonical (fundamental brackets and a finite-difference symplectic "
        "check), or, with generating_type F1..F4, generating_function and the new names, derive the "
        "transformation and the new Hamiltonian K = H + dF/dt. action=action_angle: one degree of freedom, "
        "J = (1/2 pi) closed integral p dq and omega = dE/dJ at the energy; needs numbers for every parameter "
        "and the energy in values; a rotation only if the user says the coordinate is an angle with period "
        "2 pi (coordinate_is_angle). Coordinates and momenta are the user's names (equal-length lists, at "
        "most 4 pairs). Declare positive symbols in assumptions for closed forms. Never invent the "
        "Hamiltonian, the map, the energy, the parameter values or the convention: they are the user's.",
        HamiltonianInput,
        run_hamiltonian_mechanics,
    ),
    Tool(
        "quantum_operators",
        "Quantum-mechanical operator algebra, each result checked by a second route. action=commutator: "
        "[A, B] or {A, B} of operator polynomials in the closed notation x, p (x_1, p_2 for several dimensions), "
        "a, a^\\dagger (a_1, a_2 modes), J_x J_y J_z J_+ J_- (also S_ or L_, and J^2), sigma_x sigma_y sigma_z, "
        "hbar, with relation = canonical ([x,p] = i hbar), boson ([a,a^dagger] = 1), angular_momentum or pauli; "
        "the relation is the user's choice, never guessed; the result is normal ordered. action=ladder: "
        "quantity state_action (f|n>, n an integer or symbol n), matrix_element (<m|f|n>) of a polynomial in a, "
        "a^dagger (and x, p when mass and omega are given), or position_momentum (x and p through a, a^dagger). "
        "action=angular_momentum: matrices of J_x J_y J_z J_+ J_- J^2 and eigenvalues for spin j (j at most 4), "
        "optionally one matrix element (operator, bra_m, ket_m). action=spin: quantity pauli, rotation "
        "(unit axis and angle theta: exp(-i theta n.S/hbar)), expectation (spinor, optional axis) or "
        "singlet_triplet (optional two-spin state). action=clebsch_gordan: coefficients for j1, j2 at most 4, "
        "optionally one total_j, total_m, or a single coefficient with m1, m2. Declare positive scalar names "
        "(mass m, omega) in scalars. Never invent the relation, the spin, the axis, the angle, the mass or the "
        "frequency: they are the user's. Operators outside this list and non-polynomial functions of operators "
        "are refused.",
        QuantumOperatorsInput,
        run_quantum_operators,
    ),
    Tool(
        "quantum_perturbation",
        "Perturbation theory for H = H0 + lambda V, each result checked against the exact spectrum or the full "
        "Schroedinger equation by numerical diagonalisation or integration. The USER gives the unperturbed system "
        "and V and the level: never invent them. basis=matrix: `h0` (diagonal) and `v` (Hermitian), at most 12x12, "
        "entries in plain text with I the imaginary unit and scalars declared in `scalars`; `level` is the 1-based row. "
        "basis=oscillator: `mass`, `omega` and `potential` (a polynomial in x, p, a, a^\\dagger), level n = 0, 1, ...; V in x and y is the 2D isotropic oscillator, level n_x + n_y; "
        "basis=square_well: `mass`, `width` and `potential` V(x) a polynomial in x, level n = 1, 2, ... (second order is "
        "an infinite sum given as a number, so `values` for every scalar is required). action=nondegenerate: "
        "energy and normalized state through second order or order=3 or 4 (a degenerate one is refused: use "
        "degenerate). action=degenerate (matrix or 2D oscillator): first-order splitting and the good states, or order=2 to 4. "
        "action=terms: one `order` laid out as its sum over intermediate states (`component` for a state coefficient). "
        "`claims` checks the USER's own coefficients without showing the right ones. "
        "action=time_dependent: first-order transition amplitude and probability for V(t) (matrix entries in t; for "
        "the oscillator `envelope` f(t)), levels `initial` and `final`, `duration`, and `values` for every scalar "
        "including hbar. Fermi's golden rule is not offered. The series is formal; nothing says it converges.",
        QuantumPerturbationInput,
        run_quantum_perturbation,
    ),
    Tool(
        "stochastic_process",
        "For free-space Brownian diffusion with no drift in one, two or three dimensions, use "
        "action isotropic_diffusion and nested isotropic with dimension and diffusivity D "
        "from the heat equation. For symbolic D, set diffusivity to D and parameters to "
        '{"D":"positive"}. Returns the checked point-source kernel, current, moments and radial '
        "density about the initial point, plus the 3D radial law about a displaced origin. "
        "For a scalar linear Itô SDE, supply a(t) as drift_linear, "
        "b(t) as drift_offset and sigma(t) as diffusion in text syntax for dX=(a(t)X+b(t))dt+sigma(t)dW. "
        "Declare any parameters and their signs. Derives transition mean and variance, two-time covariance "
        "and Fokker-Planck density/current where available. Characteristic action takes sample_times and "
        "source_weights for a finite joint characteristic function. For a state-dependent diffusion or general scalar drift, "
        "use generator with explicit Itô/Stratonovich calculus and state domain; this does not establish a path law. "
        "For a bounded multivariate linear system use multivariate with an explicit drift matrix and instantaneous noise covariance. "
        "Brownian W itself: ito_lemma (drift, diffusion, function, calculus), ito_integral and stratonovich_integral "
        "(function g(t,x) with x = W_t, horizon T), convert (Itô <-> Stratonovich drift). Nothing has a default.",
        StochasticProcessInput,
        run_stochastic_process,
    ),
    Tool(
        "field_quantization",
        "Analyze finite coupled quadratic oscillator modes or one specified free scalar Fourier mode. Supply "
        "symmetric positive-definite mass and stiffness matrices of exact rational entries, or a supported "
        "quadratic Lagrangian in text syntax. Derives canonical momentum and Hamiltonian, "
        "Euclidean kernels or Wick contractions for supported inputs. This is a finite regulator, not full "
        "continuum quantization, a gauge constraint solver or a renormalization calculation.",
        FieldQuantizationInput,
        run_field_quantization,
    ),
    Tool(
        "gaussian_functional",
        "Calculate a finite centered bosonic or fermionic Gaussian generating functional, ordered correlator, "
        "connected correlator or supported formal perturbation coefficient. Enter the finite kernel as a grid of "
        "exact rationals in text syntax; indices are zero-based. For fermion correlators supply interleaved psi "
        "and bar-psi indices. Bosonic perturbation takes monomial indices and order 1 or 2. State the finite-regulator scope. "
        "action=oscillatory: int exp(i x^T A x/2 + i J^T x) for real symmetric nondegenerate A (kernel) and rational source J, "
        "with regularisation=gaussian_damping required (the user's convergence factor).",
        GaussianFunctionalInput,
        run_gaussian_functional,
    ),
    Tool(
        "feynman_diagrams",
        "Guide perturbation theory of a real-scalar or Yukawa Lagrangian: Feynman rules (vertices), diagrams "
        "with symmetry factors, loops and propagator counts, or Wick-contraction counts. Pass the user's own "
        "interaction terms in LaTeX with their normalisation, the declared fields and couplings; for diagrams "
        "and count also the external operators, the order in each coupling, select (connected, normalized, "
        "all, one_particle_irreducible) and amputated: none has a default, ask. No loop integral is evaluated.",
        FeynmanDiagramsInput,
        run_feynman_diagrams,
    ),
    Tool(
        "nuclear_forces",
        "Nuclear forces in heavy-baryon chiral perturbation theory, every result checked by a second route: "
        "`spin_isospin` decides an operator identity of two nucleons (identity, vectors, scalars); `channel` gives "
        "sigma1.sigma2, tau1.tau2, L.S and S_12 in a partial wave (wave, e.g. 3S1-3D1); `vertices` derives the "
        "pi N N, Weinberg-Tomozawa (order LO) and c_1, c_3, c_4 (order NLO) Feynman rules from the Lagrangian; "
        "`one_pion_exchange` and `two_pion_exchange` (order NLO or NNLO) derive the potentials, checked against the "
        "loop integrals of the diagrams; coordinate_space: true adds V(r). F is about 92 MeV; static limit.",
        NuclearForcesInput,
        run_nuclear_forces,
    ),
    Tool(
        "free_field_kernel",
        "Compute supported real scalar or Feynman-gauge photon vacuum kernels in mixed time and spatial "
        "momentum representation. Choose Wightman, time-ordered, retarded, commutator or anticommutator "
        "and supply the mass and momentum in exact text syntax where applicable. Choose advanced for the "
        "past-supported inverse, or photon covariant_inverse for longitudinal off-shell gauge comparison. "
        "To derive a position-space integral, select position_integral and omit fixed momentum. For only the "
        "upper-index massless photon commutator relative to a supplied massless scalar commutator, select "
        "relative_to_scalar with field=photon, observable=commutator, gauge_parameter=1, mass=0, no momentum, "
        "and no extra parameters; the relation uses (+---) and matched scalar normalization.",
        FreeFieldKernelInput,
        run_free_field_kernel,
    ),
)
