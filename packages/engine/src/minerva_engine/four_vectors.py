"""`four_vectors`: special relativity in three space dimensions (units c = 1).

Actions: `boost` (general boost matrix for an arbitrary 3-velocity, applied to a four-vector), `compose` (two
successive non-collinear boosts: the resulting velocity and the Wigner-Thomas rotation), `product` (Minkowski
product), `invariant_mass`, `mandelstam` (s, t, u of a 2 -> 2 process), `decay` (two-body decay momenta in the
parent rest frame) and `threshold` (fixed-target threshold energy).

Conventions are stated on every card: components are ordered (t or E, x, y, z) and contravariant, c = 1, a boost
velocity is the velocity of the new frame relative to the old, `x' = Lambda x`. The metric signature is the user's
(`+---` or `-+++`): it decides the sign of every Minkowski product and has no default where a product is formed.

Every result is shown only after a second route agrees (exact algebra where the inputs are exact numbers):

* boost: `Lambda^T eta Lambda = eta` entrywise, the inverse boost returns the identity, and the product of a
  vector with itself is the same before and after;
* compose: the velocity and rotation read from the matrix product equal the closed formulas (velocity addition and
  the Thomas-Wigner angle); the rotation block is orthogonal with determinant 1 and leaves time alone;
* invariants (mass, Mandelstam, products): recomputed after a fixed generic boost of every vector, which must give
  the same value, and, for the mass, from `E^2 - |p|^2` written without the metric;
* decay: `E_i^2 - p^2 = m_i^2` and `E_1 + E_2 = M` exactly, and mpmath's `findroot` on the energy-conservation
  equation (a bracketing solver that shares nothing with the closed formula) agrees at sampled positive masses;
* threshold: the invariant `s` of the lab four-vectors at the threshold energy equals `(sum of final masses)^2`.

Numerical inputs must be exact (integers, fractions, algebraic numbers); only the masses of `decay` and
`threshold` may be positive symbols (declared in `scalars`), and then the condition `M >= m1 + m2` is a premise.
"""

from __future__ import annotations

import itertools
from typing import Annotated, Any, Literal

import mpmath
import sympy as sp
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .errors import MinervaMathError, ParseError
from .field_report import FieldToolCheck, FieldToolReport, FieldToolRow
from .latexprint import to_latex
from .models import Limits, Status
from .notation.models import InputDiagnostic
from .notation.refusals import exception_diagnostic, refusal_diagnostic, without_format_hint
from .textparse import parse_text

Scalar = Annotated[str, Field(min_length=1, max_length=100)]
Name = Annotated[str, Field(pattern=r"^[A-Za-z][A-Za-z0-9_]{0,15}$")]
Vec3 = Annotated[list[Scalar], Field(min_length=3, max_length=3)]
Vec4 = Annotated[list[Scalar], Field(min_length=4, max_length=4)]
Signature = Literal["+---", "-+++"]


class FourVectorsInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal[
        "boost", "compose", "product", "invariant_mass", "mandelstam", "decay", "threshold"
    ]
    signature: Signature | None = Field(
        default=None,
        description=(
            "Metric signature, the user's choice, no default: +--- (eta = diag(1,-1,-1,-1)) or -+++. "
            "Required for boost, compose, product, invariant_mass and mandelstam."
        ),
    )
    scalars: list[Name] = Field(
        default_factory=list,
        max_length=8,
        description="Positive mass symbols (decay, threshold only)",
    )
    # boost / compose
    velocity: Vec3 | None = Field(
        default=None,
        description="(vx, vy, vz) in units of c: velocity of the new frame relative to the old",
    )
    second_velocity: Vec3 | None = Field(
        default=None,
        description="compose: velocity of the third frame relative to the second, measured in the second",
    )
    vector: Vec4 | None = Field(
        default=None, description="boost: contravariant components (t or E, x, y, z)"
    )
    # product
    first: Vec4 | None = None
    second: Vec4 | None = None
    # invariant_mass (2 to 8), mandelstam (exactly 4: p1, p2 in, p3, p4 out)
    momenta: list[Vec4] | None = Field(default=None, max_length=8)
    # decay
    parent_mass: Scalar | None = None
    daughter_masses: Annotated[list[Scalar], Field(min_length=2, max_length=2)] | None = None
    # threshold
    beam_mass: Scalar | None = None
    target_mass: Scalar | None = None
    final_masses: Annotated[list[Scalar], Field(min_length=2, max_length=8)] | None = None


class Refusal(Exception):
    def __init__(
        self, status: Status, message: str, diagnostic: InputDiagnostic | None = None
    ) -> None:
        super().__init__(message)
        self.status = status
        self.message = message
        self.diagnostic = diagnostic


def _refuse(
    message: str,
    status: Status = Status.UNSUPPORTED,
    *,
    reason: str = "invalid_input",
    field: str = "",
    symbols: list[str] | None = None,
) -> Refusal:
    """A refusal; a refused input carries a typed diagnostic (code, field, the names in the message)."""
    diagnostic = (
        refusal_diagnostic(reason, message, field=field, symbols=symbols)
        if status is Status.PARSE_ERROR
        else None
    )
    return Refusal(status, message, diagnostic)


# ------------------------------------------------------------------------------------------ exact helpers
def _read(text: str, limits: Limits, positive: list[str] | None = None) -> sp.Expr:
    assumptions = {n: ["positive"] for n in (positive or [])}
    try:
        expr = parse_text(text, assumptions, limits)
    except ParseError as exc:
        raise without_format_hint(
            exc
        ) from exc  # these fields are text syntax: there is no `format` to set
    if positive is None and expr.free_symbols:
        raise _refuse(
            f"{text!r} has symbols; this action needs explicit exact numbers", Status.UNSUPPORTED
        )
    return sp.sympify(expr)


def _zero(expr: sp.Expr) -> bool:
    """Exact zero test for algebraic numbers and rational functions: simplify, then a 60-digit backstop is NOT trusted."""
    e = sp.simplify(sp.expand(expr))
    if e == 0:
        return True
    return bool(e.is_zero)


def _eta(sig: Signature) -> sp.Matrix:
    return sp.diag(1, -1, -1, -1) if sig == "+---" else sp.diag(-1, 1, 1, 1)


def _vec3(values: list[str], limits: Limits) -> sp.Matrix:
    return sp.Matrix([_read(v, limits) for v in values])


def _vec4(values: list[str], limits: Limits) -> sp.Matrix:
    return sp.Matrix([_read(v, limits) for v in values])


def _check_real(v: sp.Matrix) -> None:
    if any(not x.is_real for x in v):
        raise _refuse("all components must be real numbers")


def boost_matrix(beta: sp.Matrix) -> sp.Matrix:
    """The general boost to the frame moving with velocity `beta` (|beta| < 1, c = 1), contravariant components."""
    b2 = sp.simplify((beta.T * beta)[0, 0])
    if b2 == 0:
        return sp.eye(4)
    if not (sp.simplify(1 - b2)).is_positive:
        raise _refuse(
            "the speed must be strictly below c (|v| < 1 in units of c)",
            Status.CONDITIONS_NOT_SATISFIED,
        )
    gamma = sp.simplify(1 / sp.sqrt(1 - b2))
    m = sp.zeros(4, 4)
    m[0, 0] = gamma
    for i in range(3):
        m[0, i + 1] = m[i + 1, 0] = -gamma * beta[i]
        for j in range(3):
            m[i + 1, j + 1] = (1 if i == j else 0) + (gamma - 1) * beta[i] * beta[j] / b2
    return m.applyfunc(sp.simplify)


def lorentz_residual(matrix: sp.Matrix, eta: sp.Matrix) -> sp.Matrix:
    """`Lambda^T eta Lambda - eta` (all zero exactly for a Lorentz transformation)."""
    return (matrix.T * eta * matrix - eta).applyfunc(sp.simplify)


def minkowski(a: sp.Matrix, b: sp.Matrix, eta: sp.Matrix) -> sp.Expr:
    return sp.simplify((a.T * eta * b)[0, 0])


GENERIC_BOOST = sp.Matrix([sp.Rational(1, 3), sp.Rational(1, 5), sp.Rational(-1, 7)])


def _matrix_latex(m: sp.Matrix) -> str:
    rows = [" & ".join(to_latex(sp.simplify(x)) for x in m.row(i)) for i in range(m.rows)]
    return r"\begin{pmatrix}" + r" \\ ".join(rows) + r"\end{pmatrix}"


def _column_latex(v: sp.Matrix) -> str:
    return r"\begin{pmatrix}" + r" \\ ".join(to_latex(sp.simplify(x)) for x in v) + r"\end{pmatrix}"


class _Out:
    def __init__(self) -> None:
        self.rows: list[FieldToolRow] = []
        self.checks: list[FieldToolCheck] = []
        self.conditions: list[str] = []

    def row(self, label: str, latex: str, condition: str | None = None) -> None:
        self.rows.append(FieldToolRow(label=label, latex=latex, condition=condition))

    def check(self, name: str, passed: bool) -> None:
        self.checks.append(FieldToolCheck(name=name, passed=bool(passed)))


CONVENTIONS = (
    "Units c = 1; components are contravariant, ordered (t or E, x, y, z). A boost velocity is the velocity of "
    "the new frame relative to the old, and x' = Lambda x."
)


def _need(request: FourVectorsInput, *names: str) -> None:
    missing = [n for n in names if getattr(request, n) in (None, [])]
    if missing:
        raise _refuse(
            f"{request.action} needs {', '.join(missing)}",
            Status.PARSE_ERROR,
            reason="missing_argument",
            field=missing[0],
            symbols=missing,
        )


def _signature(request: FourVectorsInput) -> sp.Matrix:
    if request.signature is None:
        raise _refuse(
            "The metric signature is your convention and has no default: choose +--- or -+++ "
            "(it decides the sign of every Minkowski product).",
            Status.PARSE_ERROR,
            reason="missing_argument",
            field="signature",
            symbols=["signature"],
        )
    return _eta(request.signature)


def _sign(request: FourVectorsInput) -> int:
    return 1 if request.signature == "+---" else -1


# ------------------------------------------------------------------------------------------------ actions
def _boost(request: FourVectorsInput, limits: Limits) -> _Out:
    _need(request, "velocity")
    eta = _signature(request)
    beta = _vec3(request.velocity or [], limits)
    _check_real(beta)
    lam = boost_matrix(beta)
    out = _Out()
    out.row("Boost matrix", r"\Lambda = " + _matrix_latex(lam))
    out.check(
        "Lambda^T eta Lambda = eta, exactly", all(_zero(x) for x in lorentz_residual(lam, eta))
    )
    inverse = boost_matrix(-beta)
    out.check(
        "the boost with the opposite velocity is the inverse, exactly",
        all(_zero(x) for x in (inverse * lam - sp.eye(4))),
    )
    out.check(
        "a boost has determinant 1 and a positive time-time entry",
        _zero(lam.det() - 1) and bool(lam[0, 0].is_positive),
    )
    if request.vector is not None:
        v = _vec4(request.vector, limits)
        _check_real(v)
        w = (lam * v).applyfunc(sp.simplify)
        out.row("Transformed vector", r"x' = " + _column_latex(w))
        out.check(
            "the Minkowski product of the vector with itself is the same before and after, exactly",
            _zero(minkowski(w, w, eta) - minkowski(v, v, eta)),
        )
        out.row(
            "Invariant",
            rf"x \cdot x = {to_latex(minkowski(v, v, eta))}",
            f"signature {request.signature}",
        )
    out.conditions.append(CONVENTIONS)
    return out


def _angle_axis(rot: sp.Matrix) -> tuple[sp.Expr, sp.Matrix]:
    cos_t = sp.simplify((rot.trace() - 1) / 2)
    axis = sp.Matrix(
        [rot[2, 1] - rot[1, 2], rot[0, 2] - rot[2, 0], rot[1, 0] - rot[0, 1]]
    ).applyfunc(sp.simplify)
    return cos_t, axis


def _compose(request: FourVectorsInput, limits: Limits) -> _Out:
    _need(request, "velocity", "second_velocity")
    eta = _signature(request)
    v1 = _vec3(request.velocity or [], limits)
    v2 = _vec3(request.second_velocity or [], limits)
    _check_real(v1)
    _check_real(v2)
    l1, l2 = boost_matrix(v1), boost_matrix(v2)
    m = (l2 * l1).applyfunc(sp.simplify)
    inv = m.inv().applyfunc(sp.simplify)
    gamma_w = inv[0, 0]
    w = sp.Matrix([inv[i, 0] / inv[0, 0] for i in (1, 2, 3)]).applyfunc(sp.simplify)
    boost_w = boost_matrix(w)
    rot = (m * boost_w.inv()).applyfunc(sp.simplify)
    out = _Out()
    # closed formulas (route B): velocity addition and the Thomas-Wigner angle
    g1 = (
        sp.simplify(1 / sp.sqrt(1 - (v1.T * v1)[0, 0])) if (v1.T * v1)[0, 0] != 0 else sp.Integer(1)
    )
    g2 = (
        sp.simplify(1 / sp.sqrt(1 - (v2.T * v2)[0, 0])) if (v2.T * v2)[0, 0] != 0 else sp.Integer(1)
    )
    dot = sp.simplify((v1.T * v2)[0, 0])
    w_formula = ((v1 + v2 / g1 + (g1 / (1 + g1)) * dot * v1) / (1 + dot)).applyfunc(sp.simplify)
    g = sp.simplify(g1 * g2 * (1 + dot))
    cos_formula = sp.simplify((1 + g + g1 + g2) ** 2 / ((1 + g) * (1 + g1) * (1 + g2)) - 1)
    cos_t, axis = _angle_axis(rot[1:, 1:])
    cross = v1.cross(v2)
    collinear = all(_zero(x) for x in cross)

    out.row("Composite boost", r"\Lambda_2 \Lambda_1 = " + _matrix_latex(m))
    out.row(
        "Velocity of the third frame relative to the first", r"\mathbf{w} = " + _column_latex(w)
    )
    out.row("Lorentz factor", rf"\gamma_w = {to_latex(gamma_w)}")
    if collinear:
        out.row("Wigner rotation", r"\theta = 0", "the velocities are collinear: no rotation")
    else:
        out.row(
            "Wigner-Thomas rotation",
            rf"\cos\theta = {to_latex(cos_t)}",
            "rotation of the third frame's axes relative to the boost-only frame; axis along "
            + (
                "v1 x v2"
                if all(
                    _zero(a - c * k)
                    for a, c, k in [
                        (axis[i], sp.simplify(axis.dot(cross) / cross.dot(cross)), cross[i])
                        for i in range(3)
                    ]
                )
                and sp.simplify(axis.dot(cross)) > 0
                else "-(v1 x v2)"
            )
            + " (right-handed, active on spatial coordinates after the second boost)",
        )
    out.check(
        "Lambda_2 Lambda_1 preserves the metric: Lambda^T eta Lambda = eta, exactly",
        all(_zero(x) for x in lorentz_residual(m, eta)),
    )
    out.check(
        "the velocity read from the matrix product equals the velocity-addition formula, exactly",
        all(_zero(a - b) for a, b in zip(w, w_formula, strict=True)),
    )
    out.check(
        "the leftover is a pure rotation: time untouched, R^T R = 1, det R = 1, exactly",
        _zero(rot[0, 0] - 1)
        and all(_zero(rot[0, j]) and _zero(rot[j, 0]) for j in (1, 2, 3))
        and all(_zero(x) for x in (rot[1:, 1:].T * rot[1:, 1:] - sp.eye(3)))
        and _zero(rot[1:, 1:].det() - 1),
    )
    out.check(
        "the rotation angle from the matrix equals the closed Thomas-Wigner formula, exactly",
        _zero(cos_t - cos_formula),
    )
    if not collinear:
        out.check(
            "the rotation axis is parallel to v1 x v2",
            all(_zero(axis.cross(cross)[i]) for i in range(3)),
        )
    out.conditions.append(CONVENTIONS)
    out.conditions.append(
        "Composing boosts that are not collinear is NOT one boost: collinear velocity addition does not apply, and the leftover rotation is the Wigner-Thomas rotation."
    )
    return out


def _product(request: FourVectorsInput, limits: Limits) -> _Out:
    _need(request, "first", "second")
    eta = _signature(request)
    a, b = _vec4(request.first or [], limits), _vec4(request.second or [], limits)
    _check_real(a)
    _check_real(b)
    value = minkowski(a, b, eta)
    out = _Out()
    out.row(
        "Minkowski product", rf"a \cdot b = {to_latex(value)}", f"signature {request.signature}"
    )
    boosted = (boost_matrix(GENERIC_BOOST) * a, boost_matrix(GENERIC_BOOST) * b)
    out.check(
        "the product is unchanged by a fixed generic boost of both vectors, exactly",
        _zero(minkowski(boosted[0], boosted[1], eta) - value),
    )
    t = _sign(request)
    direct = t * (a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3])
    out.check(
        "the product equals the signature sign times t t' - x x' - y y' - z z'",
        _zero(direct - value),
    )
    out.conditions.append(CONVENTIONS)
    return out


def _momenta(request: FourVectorsInput, limits: Limits, count: tuple[int, ...]) -> list[sp.Matrix]:
    _need(request, "momenta")
    ps = [_vec4(p, limits) for p in request.momenta or []]
    if len(ps) not in count:
        raise _refuse(
            f"{request.action} needs {' or '.join(map(str, count))} four-momenta, got {len(ps)}",
            Status.PARSE_ERROR,
            reason="wrong_count",
            field="momenta",
        )
    for p in ps:
        _check_real(p)
    return ps


def _mass_squared(p: sp.Matrix, request: FourVectorsInput) -> sp.Expr:
    """p^2 normalised so a timelike vector is positive whichever signature was chosen."""
    eta = _eta(request.signature or "+---")
    return sp.simplify(_sign(request) * minkowski(p, p, eta))


def _invariant_mass(request: FourVectorsInput, limits: Limits) -> _Out:
    eta = _signature(request)
    ps = _momenta(request, limits, tuple(range(2, 9)))
    total = sum(ps, sp.zeros(4, 1))
    m2 = _mass_squared(total, request)
    out = _Out()
    out.row("Total four-momentum", r"P = " + _column_latex(total))
    out.row(
        "Invariant mass squared",
        rf"M^2 = {to_latex(m2)}",
        f"signature {request.signature}; M^2 = (sum E)^2 - |sum p|^2 in units c = 1",
    )
    if m2.is_nonnegative:
        out.row("Invariant mass", rf"M = {to_latex(sp.sqrt(m2))}")
    else:
        out.conditions.append(
            "M^2 is negative: the total four-momentum is spacelike and has no invariant mass."
        )
    direct = total[0] ** 2 - total[1] ** 2 - total[2] ** 2 - total[3] ** 2
    out.check(
        "M^2 equals (sum E)^2 - |sum p|^2 written without the metric, exactly", _zero(direct - m2)
    )
    lam = boost_matrix(GENERIC_BOOST)
    boosted = sum((lam * p for p in ps), sp.zeros(4, 1))
    out.check(
        "M^2 recomputed after a fixed generic boost of every momentum is the same, exactly",
        _zero(_mass_squared(boosted, request) - m2),
    )
    out.check(
        "the rest-frame energy: boosting by P's own velocity leaves (M, 0, 0, 0)",
        _rest_frame_ok(total, m2),
    )
    out.conditions.append(CONVENTIONS)
    del eta
    return out


def _rest_frame_ok(total: sp.Matrix, m2: sp.Expr) -> bool:
    if not (m2.is_positive and total[0].is_positive):
        return True  # no rest frame to test (massless or spacelike): nothing is claimed
    beta = sp.Matrix([total[i] / total[0] for i in (1, 2, 3)]).applyfunc(sp.simplify)
    rest = (boost_matrix(beta) * total).applyfunc(sp.simplify)
    return _zero(rest[0] ** 2 - m2) and all(_zero(rest[i]) for i in (1, 2, 3))


def _mandelstam(request: FourVectorsInput, limits: Limits) -> _Out:
    eta = _signature(request)
    p1, p2, p3, p4 = _momenta(request, limits, (4,))
    gap = (p1 + p2 - p3 - p4).applyfunc(sp.simplify)
    if not all(_zero(x) for x in gap):
        raise _refuse(
            "four-momentum is not conserved (p1 + p2 != p3 + p4), so s, t and u are not a 2 -> 2 process; "
            f"the difference is ({', '.join(str(x) for x in gap)})",
            Status.CONDITIONS_NOT_SATISFIED,
        )
    s = _mass_squared(p1 + p2, request)
    t = _mass_squared(p1 - p3, request)
    u = _mass_squared(p1 - p4, request)
    masses = [_mass_squared(p, request) for p in (p1, p2, p3, p4)]
    out = _Out()
    out.row("s", rf"s = (p_1 + p_2)^2 = {to_latex(s)}")
    out.row("t", rf"t = (p_1 - p_3)^2 = {to_latex(t)}")
    out.row("u", rf"u = (p_1 - p_4)^2 = {to_latex(u)}")
    out.row("Masses squared", r"m_i^2 = " + ", ".join(to_latex(m) for m in masses))
    out.check("s + t + u = m_1^2 + m_2^2 + m_3^2 + m_4^2, exactly", _zero(s + t + u - sum(masses)))
    out.check(
        "t from the other pair, (p_2 - p_4)^2, equals t", _zero(_mass_squared(p2 - p4, request) - t)
    )
    lam = boost_matrix(GENERIC_BOOST)
    ps = [lam * p for p in (p1, p2, p3, p4)]
    out.check(
        "s, t, u recomputed after a fixed generic boost are the same, exactly",
        all(
            _zero(a - b)
            for a, b in zip(
                (
                    _mass_squared(ps[0] + ps[1], request),
                    _mass_squared(ps[0] - ps[2], request),
                    _mass_squared(ps[0] - ps[3], request),
                ),
                (s, t, u),
                strict=True,
            )
        ),
    )
    out.conditions.append(
        CONVENTIONS
        + " Each invariant is normalised so that a timelike momentum has positive square, whatever signature was chosen."
    )
    del eta
    return out


def _positive_mass(text: str, limits: Limits, scalars: list[str]) -> sp.Expr:
    m = _read(text, limits, scalars)
    if m.is_positive is not True:
        raise _refuse(
            f"mass {text!r} must be positive: declare a symbol in `scalars` or give a positive number",
            Status.CONDITIONS_NOT_SATISFIED,
        )
    return m


def _decay(request: FourVectorsInput, limits: Limits) -> _Out:
    _need(request, "parent_mass", "daughter_masses")
    big = _positive_mass(request.parent_mass or "", limits, request.scalars)
    m1, m2 = (_positive_mass(t, limits, request.scalars) for t in request.daughter_masses or [])
    out = _Out()
    premise = sp.simplify(big - m1 - m2)
    if premise.is_negative:
        raise _refuse(
            "the parent mass is below the sum of the daughter masses: the decay is kinematically forbidden",
            Status.CONDITIONS_NOT_SATISFIED,
        )
    p = sp.simplify(sp.sqrt((big**2 - (m1 + m2) ** 2) * (big**2 - (m1 - m2) ** 2)) / (2 * big))
    e1 = sp.simplify((big**2 + m1**2 - m2**2) / (2 * big))
    e2 = sp.simplify((big**2 - m1**2 + m2**2) / (2 * big))
    out.row("Momentum of each daughter", rf"p^* = {to_latex(p)}")
    out.row("Energies", rf"E_1 = {to_latex(e1)}, \quad E_2 = {to_latex(e2)}")
    out.row(
        "Four-momenta in the parent rest frame",
        r"p_1 = "
        + _column_latex(sp.Matrix([e1, 0, 0, p]))
        + r",\ p_2 = "
        + _column_latex(sp.Matrix([e2, 0, 0, -p])),
        "daughters along +z and -z; any direction by rotation",
    )
    out.check("E_1 + E_2 = M, exactly", _zero(e1 + e2 - big))
    out.check(
        "E_1^2 - p^2 = m_1^2 and E_2^2 - p^2 = m_2^2, exactly",
        _zero(e1**2 - p**2 - m1**2) and _zero(e2**2 - p**2 - m2**2),
    )
    out.check(
        "energy conservation solved by mpmath.findroot (bracketing, 40 digits) gives the same p",
        _decay_numeric(big, m1, m2, p),
    )
    if premise.is_positive is not True:
        out.conditions.append(
            "Holds given M >= m1 + m2 (undecided for symbolic masses); the sampled checks used values that satisfy it."
        )
    out.conditions.append("Natural units c = 1. Equal and opposite momenta: the parent is at rest.")
    return out


_SAMPLES = (
    {"M": sp.Rational(17, 5), "m1": sp.Rational(13, 10), "m2": sp.Rational(7, 10)},
    {"M": sp.Rational(100), "m1": sp.Rational(3), "m2": sp.Rational(1, 2)},
)


def _decay_numeric(big: sp.Expr, m1: sp.Expr, m2: sp.Expr, p: sp.Expr) -> bool:
    mpmath.mp.dps = 40
    free = sorted(big.free_symbols | m1.free_symbols | m2.free_symbols, key=str)
    points: list[dict[sp.Symbol, sp.Expr]] = []
    if not free:
        points = [{}]
    else:
        for sample in _SAMPLES:
            # assign sampled values in a fixed order; keep only assignments with M > m1 + m2
            for k, assignment in enumerate(itertools.permutations(sample.values(), len(free))):
                point = dict(zip(free, assignment, strict=True))
                if (big - m1 - m2).subs(point) > 0 and k < 6:
                    points.append(point)
                    break
    if not points:
        return False
    for point in points:
        a, b, c = (mpmath.mpf(str(sp.N(x.subs(point), 45))) for x in (big, m1, m2))

        def balance(q: Any, a: Any = a, b: Any = b, c: Any = c) -> Any:
            return mpmath.sqrt(b**2 + q**2) + mpmath.sqrt(c**2 + q**2) - a

        root = mpmath.findroot(balance, (0, a), solver="illinois")
        expected = mpmath.mpf(str(sp.N(p.subs(point), 45)))
        if abs(root - expected) > mpmath.mpf(10) ** -30 * max(1, abs(expected)):
            return False
    return True


def _threshold(request: FourVectorsInput, limits: Limits) -> _Out:
    _need(request, "beam_mass", "target_mass", "final_masses")
    ma = _positive_mass(request.beam_mass or "", limits, request.scalars)
    mt = _positive_mass(request.target_mass or "", limits, request.scalars)
    finals = [_positive_mass(t, limits, request.scalars) for t in request.final_masses or []]
    total = sp.simplify(sum(finals))
    if sp.simplify(total - ma - mt).is_negative:
        raise _refuse(
            "the final masses add up to less than the initial masses: the reaction is open at any energy (no threshold)",
            Status.CONDITIONS_NOT_SATISFIED,
        )
    e_th = sp.simplify((total**2 - ma**2 - mt**2) / (2 * mt))
    t_th = sp.simplify(e_th - ma)
    p_th = sp.sqrt(sp.simplify(e_th**2 - ma**2))
    s_th = sp.simplify((e_th + mt) ** 2 - (e_th**2 - ma**2))
    out = _Out()
    out.row("Threshold total energy of the beam", rf"E_{{\mathrm{{th}}}} = {to_latex(e_th)}")
    out.row("Threshold kinetic energy", rf"T_{{\mathrm{{th}}}} = {to_latex(t_th)}")
    out.row("Invariant mass squared at threshold", rf"s = {to_latex(s_th)}")
    out.check(
        "s from the lab four-vectors (E_th, 0, 0, p) + (m_t, 0, 0, 0) equals (sum of final masses)^2, exactly",
        _zero(s_th - total**2),
    )
    out.check(
        "in the centre-of-mass frame the total energy is the sum of the final masses (products at rest)",
        _zero(sp.sqrt(s_th) - total) if total.is_positive else False,
    )
    out.check(
        "T_th = ((sum m_f)^2 - (m_a + m_t)^2) / (2 m_t), a second form of the same formula",
        _zero(t_th - (total**2 - (ma + mt) ** 2) / (2 * mt)),
    )
    out.conditions.append(
        "Natural units c = 1; the target is at rest in the lab and the beam moves along z. "
        + f"Beam momentum at threshold: {to_latex(p_th)}."
    )
    return out


ACTIONS = {
    "boost": _boost,
    "compose": _compose,
    "product": _product,
    "invariant_mass": _invariant_mass,
    "mandelstam": _mandelstam,
    "decay": _decay,
    "threshold": _threshold,
}


def four_vectors(request: FourVectorsInput, limits: Limits | None = None) -> FieldToolReport:
    limits = limits or Limits()
    try:
        out = ACTIONS[request.action](request, limits)
    except Refusal as exc:
        return FieldToolReport(status=exc.status, message=exc.message, diagnostic=exc.diagnostic)
    except MinervaMathError as exc:
        return FieldToolReport(
            status=Status.PARSE_ERROR, message=str(exc), diagnostic=exception_diagnostic(exc)
        )
    if not all(c.passed for c in out.checks):
        return FieldToolReport(
            status=Status.NOT_VERIFIED,
            message="A candidate was produced but an independent check did not pass, so nothing is shown.",
            checks=out.checks,
        )
    return FieldToolReport(
        status=Status.OK,
        message="Computed and checked by an independent route.",
        rows=out.rows,
        checks=out.checks,
        conditions=out.conditions,
    )


def op_four_vectors(payload: dict[str, Any]) -> dict[str, Any]:
    try:
        request = FourVectorsInput.model_validate(payload["input"])
    except ValidationError:
        return FieldToolReport(
            status=Status.PARSE_ERROR,
            message="The request does not match the four_vectors arguments.",
        ).model_dump(mode="json")
    return four_vectors(request, Limits.model_validate(payload["limits"])).model_dump(mode="json")
