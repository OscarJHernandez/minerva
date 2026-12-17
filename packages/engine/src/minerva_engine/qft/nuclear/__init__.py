"""The ``nuclear_forces`` tool: spin-isospin algebra of two nucleons, chiral pion-nucleon vertices, one- and
two-pion exchange potentials (heavy-baryon chiral perturbation theory, static limit), each checked by a second route.

Actions:

- ``spin_isospin``: decide an operator identity in sigma_1, sigma_2, tau_1, tau_2 and momentum vectors (exact 16 x 16
  matrix algebra; a floating-point check in random Pauli frames).
- ``channel``: sigma.sigma, tau.tau, L.S and S_12 in a partial wave (closed formulas vs explicit states and an angular
  quadrature).
- ``vertices``: the pi N N and pi pi N N Feynman rules derived from the Lagrangian (two parametrisations of U agree).
- ``one_pion_exchange``: V(q) from the derived vertex (exact) and V(r) (exact derivatives of the Yukawa function vs
  numerical Hankel transforms).
- ``two_pion_exchange``: NLO and NNLO (c_1, c_3, c_4) potentials: closed forms vs the loop integrals of the diagrams built
  from the derived vertices; spectral functions; V(r) for r > 0 in Bessel functions vs numerical spectral integrals.

Normalisation: F is the pion decay constant normalised to about 92 MeV (f_pi = sqrt(2) F is about 130 MeV); the results
are stated with F and the conversion is stated with them. See ``docs/nuclear-forces.md``.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ...errors import LimitError, MinervaMathError
from ...field_report import FieldToolCheck, FieldToolReport, FieldToolRow
from ...models import Status
from ...notation.models import InputCode
from ...quantum.common import Outcome
from ..conventions import QftRefusal, refuse_q

Name = Annotated[str, Field(pattern=r"^[A-Za-z][A-Za-z0-9_]{0,15}'?$")]
Action = Literal[
    "spin_isospin",
    "channel",
    "vertices",
    "one_pion_exchange",
    "two_pion_exchange",
    "ope_fixed_radius_shifts",
]

F_NOTE = "F is the pion decay constant normalised to about 92 MeV; with f_pi = sqrt(2) F (about 130 MeV) replace F by f_pi/sqrt(2)"
STATIC_NOTE = "static (heavy-baryon) limit: nucleon recoil and 1/M corrections are not included"


class NuclearForcesInput(BaseModel):
    """Arguments of ``nuclear_forces``."""

    model_config = ConfigDict(extra="forbid")

    action: Action
    identity: str | None = Field(
        default=None,
        max_length=400,
        description=(
            "spin_isospin: one operator equation in LaTeX, e.g. "
            r"'(\sigma_1\times q)\cdot(\sigma_2\times q) = q^2\sigma_1\cdot\sigma_2 - (\sigma_1\cdot q)(\sigma_2\cdot q)'. "
            r"Reads \sigma_1, \sigma_2, \tau_1, \tau_2, declared vectors, \cdot, \times, parentheses, ^2, numbers, "
            r"\frac{}{}, \mathrm{i}, declared scalars and S_{12}(\hat q)."
        ),
    )
    vectors: list[Name] = Field(
        default_factory=list,
        max_length=4,
        description="spin_isospin: names of the momentum vectors used, e.g. ['q', 'k'].",
    )
    scalars: list[Name] = Field(
        default_factory=list,
        max_length=6,
        description="spin_isospin: names of c-number scalars used.",
    )
    wave: str | None = Field(
        default=None,
        max_length=20,
        description="ope_fixed_radius_shifts: fixed positive gap with S below D, wave 3S1-3D1 only. channel: a partial wave ^{2S+1}L_J such as '1S0', '3P0' or a coupled pair '3S1-3D1'.",
    )
    order: Literal["LO", "NLO", "NNLO"] | None = Field(
        default=None,
        description=(
            "vertices: 'LO' (pi N N and Weinberg-Tomozawa) or 'NLO' (adds the c_1, c_3, c_4 vertex). "
            "two_pion_exchange: 'NLO' (leading two-pion exchange) or 'NNLO' (subleading, with c_1, c_3, c_4)."
        ),
    )
    coordinate_space: bool = Field(
        default=False, description="one/two_pion_exchange: also give V(r) for r > 0."
    )


def _need(value: object, field: str, why: str, suggestions: list[str]) -> None:
    if value is None:
        raise refuse_q(
            "missing_argument",
            why,
            Status.PARSE_ERROR,
            code=InputCode.MISSING_ARGUMENT,
            field=field,
            symbols=[field],
            suggestions=suggestions,
            recoverable=True,
        )


def _spin_isospin(req: NuclearForcesInput) -> Outcome:
    from . import pauli

    _need(req.identity, "identity", "spin_isospin needs `identity`: one operator equation", [])
    return pauli.identity_check(str(req.identity), list(req.vectors), list(req.scalars))


def _channel(req: NuclearForcesInput) -> Outcome:
    from . import pauli

    _need(req.wave, "wave", "channel needs `wave`, e.g. 1S0 or 3S1-3D1", ["1S0", "3S1-3D1"])
    return pauli.channel_table(str(req.wave))


def _vertices(req: NuclearForcesInput) -> Outcome:
    from . import chiral

    _need(req.order, "order", "vertices needs `order`: LO or NLO", ["LO", "NLO"])
    if req.order == "NNLO":
        raise refuse_q(
            "order_not_available",
            "vertices are available at LO and NLO (the c_i vertex)",
            Status.UNSUPPORTED,
            code=InputCode.INPUT_NOT_ACCEPTED,
            field="order",
            suggestions=["LO", "NLO"],
            recoverable=True,
        )
    out = chiral.vertices(str(req.order))
    out.conditions.append(F_NOTE)
    return out


def _ope(req: NuclearForcesInput) -> Outcome:
    from . import chiral, ope

    if req.order not in (None, "LO"):
        raise refuse_q(
            "order_not_available",
            "Only the leading static one-pion term is available.",
            Status.UNSUPPORTED,
            code=InputCode.INPUT_NOT_ACCEPTED,
            field="order",
            suggestions=["LO"],
            recoverable=True,
        )
    vertices, checks = chiral.render_vertices("LO")
    potential, tests = ope.momentum_space()
    rows = [
        FieldToolRow(
            label="Linear pion interaction in the heavy-baryon Lagrangian",
            latex=r"\mathcal L_{\pi NN}^{(1)}=-\frac{g_A}{2F}N^\dagger \tau^a \boldsymbol\sigma\cdot\nabla\pi^a N",
            condition="expand g_A S.u to first order in the pion, with S = sigma/2",
        ),
        vertices[0],
        FieldToolRow(
            label="Static exchange from the two incoming-momentum vertices",
            latex=r"V_{1\pi}(\mathbf q)=\frac{\sum_a V_1^a(\mathbf q)V_2^a(-\mathbf q)}{\mathbf q^2+m_\pi^2}",
            condition="q = p' - p for particle 1, V = -M",
        ),
        *potential,
    ]
    checks.extend(tests)
    if req.coordinate_space:
        r2, c2 = ope.coordinate_space()
        rows += r2
        checks += c2
    return Outcome(
        rows=rows,
        checks=checks,
        conditions=[F_NOTE, STATIC_NOTE, "pi N N vertex derived from L = N^dagger (g_A S.u) N"],
        exact=False,
        message="One-pion exchange derived from the pi N N vertex of the chiral Lagrangian.",
    )


def _shifts(req: NuclearForcesInput) -> Outcome:
    from . import shifts

    _need(req.wave, "wave", "Specify the fixed-radius 3S1-3D1 model explicitly.", [shifts.WAVE])
    if req.wave != shifts.WAVE:
        raise refuse_q(
            "wave_not_available",
            "Only the fixed-radius 3S1-3D1 model is supported.",
            Status.UNSUPPORTED,
            code=InputCode.INPUT_NOT_ACCEPTED,
            field="wave",
            suggestions=[shifts.WAVE],
            recoverable=True,
        )
    out = _ope(req.model_copy(update={"coordinate_space": True}))
    example = shifts.fixed_radius()
    out.rows.extend(example.rows)
    out.checks.extend(example.checks)
    out.conditions.extend(example.conditions)
    out.message = example.message
    return out


def _tpe(req: NuclearForcesInput) -> Outcome:
    from . import tpe

    _need(req.order, "order", "two_pion_exchange needs `order`: NLO or NNLO", ["NLO", "NNLO"])
    if req.order == "LO":
        raise refuse_q(
            "order_not_available",
            "two-pion exchange starts at NLO; LO is one-pion exchange",
            Status.UNSUPPORTED,
            code=InputCode.INPUT_NOT_ACCEPTED,
            field="order",
            suggestions=["NLO", "NNLO"],
            recoverable=True,
        )
    order = str(req.order)
    rows: list[FieldToolRow] = []
    for structure in tpe.STRUCTURES:
        if structure in tpe.CLOSED[order]:
            sym = {
                "V_C": "V_C",
                "W_C": "W_C",
                "V_S": "V_S",
                "W_S": "W_S",
                "V_T": "V_T",
                "W_T": "W_T",
            }[structure]
            rows.append(
                FieldToolRow(
                    label=f"{order} two-pion exchange, {structure}",
                    latex=f"{sym[0]}_{{{sym[2]}}}(q) = {tpe.closed_latex(order, structure)}",
                    condition="dimensional regularisation; polynomial terms in q^2 (contact terms) dropped",
                )
            )
    absent = [s for s in tpe.STRUCTURES if s not in tpe.CLOSED[order]]
    rows.append(
        FieldToolRow(
            label="structures that vanish at this order",
            latex=", ".join(f"{s[0]}_{{{s[2]}}} = 0" for s in absent),
        )
    )
    rows.append(
        FieldToolRow(
            label="loop functions",
            latex=r"L(q) = \frac{\sqrt{4m_\pi^2+q^2}}{q}\ln\frac{\sqrt{4m_\pi^2+q^2}+q}{2m_\pi},"
            r"\quad A(q) = \frac{1}{2q}\arctan\frac{q}{2m_\pi}",
        )
    )
    for structure in tpe.STRUCTURES:
        if structure in tpe.CLOSED[order]:
            rho = tpe.spectral(order, structure)
            rows.append(
                FieldToolRow(
                    label=f"spectral function of {structure} (mu > 2 m_pi)",
                    latex=rf"\operatorname{{Im}} {structure[0]}_{{{structure[2]}}}(0^+-i\mu) = {tpe.spectral_latex(rho)}",
                    condition="Im V(q = 0+ - i mu)",
                )
            )
    rows += tpe.kernel_rows(order)
    checks: list[FieldToolCheck] = tpe.compare(order) + tpe.check_spectral(order)
    if req.coordinate_space:
        r2, c2, _ = tpe.coordinate_space(order)
        rows += r2
        checks += c2
    conds = [
        "V = V_C + tau1.tau2 W_C + (V_S + tau1.tau2 W_S) sigma1.sigma2 + (V_T + tau1.tau2 W_T)(sigma1.q)(sigma2.q), q = p' - p",
        F_NOTE,
        STATIC_NOTE,
        "the irreducible part: the iterated one-pion exchange (the nucleon pole of the planar box) is not part of V",
    ]
    if order == "NNLO":
        conds.append(
            "c_i of L^(2) = N^dagger [c_1 <chi_+> + c_3 u.u + c_4 [S^mu, S^nu] u_mu u_nu] N; NNLO counts the c_i "
            "triangles only (1/M corrections not included)"
        )
    return Outcome(
        rows=rows,
        checks=checks,
        conditions=conds,
        exact=False,
        message="Closed forms checked against the loop integrals of the diagrams built from the vertices "
        "derived from the Lagrangian (three q^2-derivatives, every coupling monomial separately).",
    )


def nuclear_forces(request: NuclearForcesInput) -> FieldToolReport:
    acts = {
        "spin_isospin": _spin_isospin,
        "channel": _channel,
        "vertices": _vertices,
        "one_pion_exchange": _ope,
        "two_pion_exchange": _tpe,
        "ope_fixed_radius_shifts": _shifts,
    }
    try:
        outcome = acts[request.action](request)
    except QftRefusal as exc:
        return FieldToolReport(status=exc.status, message=exc.message, diagnostic=exc.diagnostic)
    except LimitError as exc:
        return FieldToolReport(status=Status.RESOURCE_LIMIT, message=str(exc))
    except MinervaMathError as exc:
        return FieldToolReport(status=Status.PARSE_ERROR, message=str(exc))
    failed = [c for c in outcome.checks if not c.passed]
    if request.action == "spin_isospin" and outcome.checks and outcome.checks[-1].passed:
        # a false identity is an answer (the exact leg found the difference and the numerical leg confirmed it)
        failed = []
    if failed:
        return FieldToolReport(
            status=Status.NOT_VERIFIED,
            message="A result was produced but an independent check did not pass, so nothing is shown.",
            checks=outcome.checks,
        )
    return FieldToolReport(
        status=Status.OK,
        message=outcome.message,
        rows=outcome.rows,
        checks=outcome.checks,
        conditions=outcome.conditions,
    )


def op_nuclear_forces(payload: dict[str, Any]) -> dict[str, Any]:
    try:
        request = NuclearForcesInput.model_validate(payload.get("input", payload))
    except ValidationError:
        return FieldToolReport(
            status=Status.PARSE_ERROR,
            message="The request does not match the nuclear_forces arguments (check the action and the field names).",
        ).model_dump(mode="json")
    return nuclear_forces(request).model_dump(mode="json")


__all__ = ["NuclearForcesInput", "nuclear_forces", "op_nuclear_forces"]
