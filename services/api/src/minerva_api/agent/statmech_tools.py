"""Agent tool for statistical mechanics of explicit systems.

One tool with an `action`, not one tool per quantity. The model describes the system the USER gave and
chooses an action; the engine builds the partition function, derives thermodynamic quantities with an
explicit held-fixed set, and shows a formula only if an independent numerical evaluation agreed.

Four things are the user's and are NOT arguments of this tool, so the model cannot supply them: the
phase-space cell of a classical system, whether copies are indistinguishable, the numbers for a
numerical evaluation, and a sweep. They reach the engine only through `ToolContext.statmech_answers`,
which the direct-post route fills from a card's buttons and form. The first two may also be stated by the
user in words (`statmech_conventions.read_conventions`, the user's own messages and closed phrases only);
a card answer wins, and a convention read from words is named in the result's notes and the tool text.
"""

from __future__ import annotations

import uuid
from typing import Annotated, Any, Literal

from minerva_engine import StatMechInput, StatMechResult
from minerva_engine.statmech.models import (
    BaseQuantity,
    ChainSystem,
    Coupling,
    DosSystem,
    FamilySystem,
    LevelsSystem,
    Method,
    OccupationSystem,
    PhaseVariable,
    QuantumSystem,
    Statistic,
)
from pydantic import BaseModel, Field

from .events import Card
from .statmech_conventions import read_conventions
from .tools import ToolContext, ToolOutput

STATMECH_QUANTITY_ROLE = "statmech_quantity"


class AgentClassical(BaseModel):
    """A classical Hamiltonian of one copy. The phase-space cell is the user's choice (not here)."""

    kind: Literal["classical"] = "classical"
    hamiltonian: str = Field(
        max_length=400,
        description="H as a sum of one-variable terms, e.g. p**2/(2*m) + m*omega**2*x**2/2. "
        "A term that couples two variables is refused (not separable).",
    )
    variables: list[PhaseVariable] = Field(
        min_length=1,
        max_length=8,
        description="Every phase-space variable with its domain, e.g. a box 0..L for a position and "
        "-oo..oo for a momentum. A position without a finite domain makes the integral diverge.",
    )


AgentSystem = Annotated[
    LevelsSystem
    | FamilySystem
    | DosSystem
    | AgentClassical
    | QuantumSystem
    | OccupationSystem
    | ChainSystem,
    Field(discriminator="kind"),
]


class Partial(BaseModel):
    of: BaseQuantity = Field(description="Z, lnZ, F, U, S or Var_E")
    variable: str = Field(max_length=32, description="beta, T, or a declared parameter")
    held_fixed: list[str] = Field(
        default_factory=list,
        max_length=8,
        description="EXACTLY the other state variables: the temperature variable and the declared "
        "parameters except the one differentiated. Anything else is refused.",
    )
    order: int = Field(default=1, ge=1, le=2)
    scale: str = Field(default="1", max_length=64, description="a factor, e.g. -1 for p = -dF/dV")
    label: str = Field(
        default="", max_length=64, description="the name of the result, e.g. C_V or p"
    )


class StatMechArgs(BaseModel):
    action: Literal[
        "scale_entropy", "analyze", "partition", "derive", "expectation", "evaluate", "approximate"
    ] = Field(
        default="partition",
        description="scale_entropy: use for reversible adiabatic temperature changes or a comparison "
        "with fixed-temperature paths when the canonical energy gaps share a positive scale. It returns "
        "the entropy and populations as well as independently checked temperature scaling and zero-scale "
        "limits. Set energy_scale; do not use derive for this path comparison. "
        "analyze: which methods apply and which Minerva implements. partition: the "
        "partition function (and level probabilities). derive: Z, lnZ, F, U, S, Var_E and partial "
        "derivatives with a held-fixed set (heat capacity, pressure, susceptibility ...). expectation: "
        "moments, variance, cumulants of the energy or of an observable given per level. evaluate: "
        "numbers; it needs values only the USER can give, so it works through the card. approximate: one "
        "of the methods in `method`, each reporting its assumptions, expansion parameter, order, "
        "validity and a measured error; an approximation is never an identity.",
    )
    energy_scale: str | None = Field(
        default=None,
        max_length=32,
        description="scale_entropy only: the named parameter (for example B) that scales every level gap. "
        "This field declares that parameter; state its positive domain in assumptions. Give a one-system spectrum; "
        "the entropy adds over a fixed number of independent systems.",
    )
    system: AgentSystem = Field(
        description="Use plain text syntax for energies and other expressions: write explicit multiplication "
        "with *, and Greek symbol names without a backslash. levels: explicit energies and degeneracies "
        "(with optional observables per level). level_family: E(n), g(n) over an integer index, finite "
        "or infinite (oo). "
        "density_of_states: rho(En) over [lower, upper]; call the energy En, because E means Euler's "
        "number in text syntax. classical: a separable Hamiltonian over phase space. quantum: an "
        "explicit Hermitian matrix H (at most 4x4) and optional operator matrices; they are never "
        "assumed to commute, and Z = Tr exp(-beta H). occupation: independent particles in "
        "single-particle levels with a statistic (bose, fermi or boltzmann) for the grand canonical "
        "ensemble; Bose needs mu declared below every energy (for example mu negative, energies "
        "nonnegative). chain: a periodic one-dimensional chain by the transfer matrix: states (2 or 3 "
        "site values), bond(s, t) symmetric, site(s), length N (a symbol or at most 14)."
    )
    ensemble: Literal["canonical", "grand_canonical", "microcanonical"] = Field(
        default="canonical",
        description="canonical (fixed temperature, the default), grand_canonical (fixed temperature "
        "and chemical potential: needs an occupation system, and only that) or microcanonical (fixed "
        "total energy: needs levels, copies_count and total_energy). A system does not change its "
        "ensemble silently: a mismatch is refused.",
    )
    total_energy: str | None = Field(
        default=None,
        max_length=32,
        description="Microcanonical only: the fixed total energy of the N copies, a rational number "
        "the user gave.",
    )
    copies_count: str | None = Field(
        default=None,
        max_length=32,
        description="N independent, non-interacting copies of the system (an integer or an integer "
        "positive symbol). Whether they are indistinguishable is the USER's choice: do not guess; "
        "the tool asks.",
    )
    temperature: Literal["beta", "T"] = Field(
        default="beta",
        description="The variable in which results are written. beta and T are positive by "
        "definition; k_B is positive too.",
    )
    parameters: list[str] = Field(
        default_factory=list,
        max_length=6,
        description="Other state variables that can be differentiated and held fixed (V, h, ...).",
    )
    assumptions: dict[str, list[str]] = Field(
        default_factory=dict,
        description='Per symbol, e.g. {"epsilon": ["positive"], "N": ["integer", "positive"]}. '
        "Energies must be provably real; degeneracies provably positive integers.",
    )
    quantities: list[BaseQuantity] = Field(
        default_factory=list,
        max_length=6,
        description="Base quantities to derive: Z, lnZ, F, U, S, Var_E (and for the grand canonical "
        "ensemble Xi, lnXi, Omega, N, Var_N). Heat capacity, pressure and every other derivative are NOT "
        "quantities: ask for them in `partials`.",
    )
    partials: list[Partial] = Field(
        default_factory=list,
        max_length=6,
        description="Derivatives of a base quantity with the other state variables held fixed. Heat "
        'capacity: [{"of": "U", "variable": "T", "held_fixed": [], "label": "C"}]. Pressure of a gas '
        '(parameters ["V"]): [{"of": "F", "variable": "V", "held_fixed": ["T"], "scale": "-1", '
        '"label": "p"}].',
    )
    method: Method | None = Field(
        default=None,
        description="For action approximate: high_temperature (Taylor series of ln Z in beta, "
        "needs ln Z analytic at beta = 0), low_temperature (levels with a decided order), stirling "
        "(needs N indistinguishable copies, whose ln N! it replaces) or thermodynamic_limit (a chain "
        "with a symbolic length N). Quantum gases: sommerfeld (Fermi), fugacity (Bose or Fermi), bec "
        "(Bose); give system density_of_states `A*En**a`, `degeneracy`, `gas_statistics`, and "
        "`number_density` (sommerfeld, bec). `order` is the order of the expansion.",
    )
    degeneracy: str | None = Field(
        default=None,
        max_length=32,
        description="Gas methods: internal states per level, the user's.",
    )
    number_density: str | None = Field(
        default=None, max_length=64, description="Gas methods: n, the user's."
    )
    gas_statistics: Literal["bose", "fermi"] | None = Field(default=None)
    observable: str = Field(default="E", max_length=32)
    statistic: Statistic = "mean"
    order: int = Field(default=1, ge=1, le=4)
    other_observable: str | None = Field(default=None, max_length=32)
    coupling: Coupling | None = Field(
        default=None,
        description="Declares that E_i = E_i(0) - h A_i for a parameter h and an observable A, which "
        "makes the cumulants of A derivatives of ln Z with respect to h.",
    )


def build_request(args: StatMechArgs, answers: dict[str, Any]) -> StatMechInput:
    """The engine request: the model's arguments plus what the USER answered (never the model)."""
    system = args.system.model_dump()
    if system["kind"] == "classical":
        system["phase_space_cell"] = answers.get("phase_space_cell")
    copies = None
    if args.copies_count:
        copies = {"count": args.copies_count, "identical": answers.get("identical")}
    return StatMechInput(
        ensemble=args.ensemble,
        total_energy=args.total_energy,
        method=args.method,
        system=system,
        copies=copies,
        temperature=args.temperature,
        parameters=args.parameters,
        assumptions=args.assumptions,
        action=args.action,
        energy_scale=args.energy_scale,
        quantities=list(args.quantities),
        partials=[p.model_dump() for p in args.partials],
        observable=args.observable,
        statistic=args.statistic,
        order=args.order,
        degeneracy=args.degeneracy,
        number_density=args.number_density,
        gas_statistics=args.gas_statistics,
        other_observable=args.other_observable,
        coupling=args.coupling.model_dump() if args.coupling else None,
        values=dict(answers.get("values") or {}),
        sweep=answers.get("sweep"),
    )


def _head(result: StatMechResult) -> str:
    parts = [f"status={result.status.value}", f"action={result.action}"]
    if result.reason:
        parts.append(f"reason={result.reason}")
    return "; ".join(parts) + ". "


def _quantity_equations(result: StatMechResult) -> list[str]:
    """`SYMBOL = formula` for each exact base quantity of an accepted result whose every check passed, so a reply
    that restates `Z = ...`, `\\ln \\Xi = ...` or the user's own label of a partial (`C = ...`) is marked checked
    (QA 2026-12-16). Never from a refused result, an undecided or failed check, or a non-exact kind."""
    from .card_equations import statmech_symbol

    if result.status.value != "ok":
        return []
    out: list[str] = []
    for q in result.quantities:
        if not q.latex or q.result_kind != "exact" or not q.checks:
            continue
        if not all(c.passed is True for c in q.checks):
            continue
        data = q.model_dump(mode="json")
        symbol = statmech_symbol(data)
        if symbol is None and q.variable is not None and q.name:
            symbol = q.name  # the user's own label of a partial derivative
        if symbol:
            out.append(f"{symbol} = {q.latex}")
    return out


def run_statistical_mechanics(args: StatMechArgs, ctx: ToolContext) -> ToolOutput:
    answers = dict(ctx.statmech_answers)
    typed = read_conventions(ctx.user_messages)
    sources: dict[str, str] = typed.get("sources", {})
    used_typed: dict[str, str] = {}
    wanted = {
        "phase_space_cell": args.system.kind == "classical",
        "identical": bool(args.copies_count),
    }
    for key, quote in sources.items():
        if wanted.get(key) and answers.get(key) is None:
            answers[key] = typed[key]
            used_typed[key] = quote
    request = build_request(args, answers)
    result = ctx.engine.statmech(request)
    for key, quote in used_typed.items():
        what = (
            f"phase-space cell {typed[key]}"
            if key == "phase_space_cell"
            else ("indistinguishable copies" if typed[key] else "distinguishable copies")
        )
        result.notes.append(f"convention read from your message ({what}): \u201c{quote}\u201d")
    lines = [_head(result) + result.message]
    if result.action == "scale_entropy" and result.verification.passed:
        lines.append(
            "Checked results for the ideal equilibrium spectrum on the two separate paths:"
        )
    for q in result.quantities:
        checks = ", ".join(
            f"{c.name}:{'ok' if c.passed else 'undecided' if c.passed is None else 'FAILED'}"
            for c in q.checks
        )
        fixed = f"; held fixed: {', '.join(q.held_fixed)}" if q.held_fixed else ""
        lines.append(f"{q.name} [{q.result_kind}] = {q.text}{fixed} (checks: {checks})")
    for row in result.level_probabilities:
        line = (
            f"Level {row.level}, energy ${row.energy_latex}$, degeneracy ${row.degeneracy_latex}$: "
            f"checked probability ${row.probability_latex}$"
        )
        if row.fixed_temperature_zero_scale_latex is not None:
            line += (
                "; unchanged on the fixed-entropy path, and tends to "
                f"${row.fixed_temperature_zero_scale_latex}$ at fixed positive temperature as scale tends to zero"
            )
        lines.append(line)
    for c in result.conditions:
        lines.append(
            f"condition [{'established' if c.established else 'NOT established'}]: {c.how}"
        )
    for m in result.methods:
        status = "implemented" if m.implemented else "NOT implemented"
        lines.append(
            f"method {m.id}: {'applies' if m.applies else 'does not apply'}, {status}: {m.why}"
        )
    if result.not_supported:
        lines.append("not supported: " + "; ".join(result.not_supported))
    for note in result.notes:
        lines.append(f"note: {note}")
    if result.table is not None:
        lines.append(f"table: {len(result.table.rows)} rows over {result.table.variable}")
    if result.questions:
        lines.append(
            "ASK THE USER (do not answer these yourself; the card has the buttons and fields): "
            + " ".join(result.questions)
        )
    if result.verification.passed:
        lines.append(
            f"verification: {result.verification.points_agreed}/{result.verification.points_checked} "
            "points agreed; numerical agreement is evidence, not a proof. Say 'checked numerically', "
            "'proved' only where symbolic_zero is true."
        )
    inputs = [{"input_latex": s.latex} for s in result.steps if s.name == "levels" and s.latex]
    known: list[str] = [q.latex for q in result.quantities if q.latex]
    equations = _quantity_equations(result)
    known += equations
    known += [row.probability_latex for row in result.level_probabilities]
    known += [
        row.fixed_temperature_zero_scale_latex
        for row in result.level_probabilities
        if row.fixed_temperature_zero_scale_latex is not None
    ]
    # the levels step is the user's own input: the classifier turns it into a quoted, not verified, formula
    known += [s.latex for s in result.steps if s.latex]
    card = Card(
        id=uuid.uuid4().hex[:8],
        tool="statistical_mechanics",
        type="statmech",
        title="Statistical mechanics",
        data={
            "result": result.model_dump(mode="json"),
            "args": args.model_dump(mode="json"),
            "answers": answers,
            "typed_conventions": used_typed,
            "inputs": inputs,
        },
    )
    output = ToolOutput(card, "\n".join(lines), known, result.status.value)
    # `Xi = ...` is the tool's own name for a quantity: a reply that reuses it with an expression that provably
    # differs is told so (claim_evidence's "mismatch"), never called false
    output.formula_roles = {eq: STATMECH_QUANTITY_ROLE for eq in equations}
    if result.status.value == "ok":
        for q in result.quantities:
            if not q.latex or not q.checks or not all(c.passed is True for c in q.checks):
                continue
            if (
                q.name
                in {"mu_series", "U_series", "CV_series", "nu_series", "p_series", "z_series"}
                and q.result_kind == "asymptotic"
                and r"\simeq" in q.latex
            ):
                output.formula_roles[q.latex] = "statmech_expansion"
            elif q.name in {"T_c", "E_F"} and q.result_kind == "exact" and q.latex.count("=") == 1:
                output.formula_roles[q.latex] = (
                    "statmech_critical"
                    if q.name == "T_c" and r"\zeta" in q.latex
                    else STATMECH_QUANTITY_ROLE
                )
    return output
