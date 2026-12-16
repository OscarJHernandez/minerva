"""The ``quantum_operators`` tool: commutators, ladder operators, angular momentum, spin and Clebsch-Gordan.

Every result is shown only if an independent second route agrees (see ``docs/quantum.md``). The conventions
(commutation relations, normal order, basis order, phases) are stated on the card; the user chooses the
relations and every number, and nothing is defaulted silently.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

import numpy as np
import sympy as sp
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ..errors import LimitError, MinervaMathError
from ..field_report import FieldToolCheck, FieldToolReport, FieldToolRow
from ..latexprint import to_latex
from ..models import Limits, Status
from ..notation.refusals import exception_diagnostic
from . import angular, cg, commutators, ladder, spin
from .common import (
    ANGULAR_LETTERS,
    HBAR,
    I,
    Outcome,
    Refusal,
    normal_order,
    read_operator,
    read_scalar,
    refuse,
    relation_notes,
    render,
    scalar_symbols,
)

Text = Annotated[str, Field(min_length=1, max_length=300)]
Name = Annotated[str, Field(pattern=r"^[A-Za-z][A-Za-z0-9]{0,15}$")]


class QuantumOperatorsInput(BaseModel):
    """Arguments of ``quantum_operators``. Every convention and every number is the user's; none has a default."""

    model_config = ConfigDict(extra="forbid")

    action: Literal["commutator", "ladder", "angular_momentum", "spin", "clebsch_gordan"]
    scalars: list[Name] = Field(
        default_factory=list,
        max_length=8,
        description="Names of positive real scalar symbols the expressions may use (for example m, omega). hbar is always allowed.",
    )
    # commutator
    relation: Literal["canonical", "boson", "angular_momentum", "pauli"] | None = Field(
        default=None,
        description="Commutation relations the operators obey: canonical ([x_j,p_k]=i hbar delta), boson ([a,a^dagger]=1), angular_momentum ([J_x,J_y]=i hbar J_z) or pauli.",
    )
    bracket: Literal["commutator", "anticommutator"] = "commutator"
    first: Text | None = Field(
        default=None,
        description="Operator polynomial A of [A, B], for example x^2 or a^dagger a or J_x J_y",
    )
    second: Text | None = Field(default=None, description="Operator polynomial B of [A, B]")
    # ladder
    quantity: (
        Literal[
            "state_action",
            "matrix_element",
            "position_momentum",
            "matrices",
            "eigenvalues",
            "element",
            "pauli",
            "rotation",
            "expectation",
            "singlet_triplet",
        ]
        | None
    ) = None
    expression: Text | None = Field(
        default=None,
        description="f(a, a^dagger, x, p) for the oscillator, a polynomial in the tool's operator syntax (plain text such as a^dagger a + x^2, the same notation as `first`)",
    )
    n: Text | None = Field(
        default=None, description="Ket label: a non-negative integer or the symbol n"
    )
    m: Text | None = Field(
        default=None, description="Bra label of <m|f|n>: an integer or the symbol m"
    )
    mass: Text | None = Field(
        default=None,
        description="Oscillator mass (number or declared scalar), needed when x or p appears or for position_momentum",
    )
    omega: Text | None = Field(
        default=None, description="Oscillator angular frequency (number or declared scalar)"
    )
    # angular momentum / spin
    j: Text | None = Field(default=None, description="Spin j (integer or half-integer, at most 4)")
    operator: Literal["Jx", "Jy", "Jz", "J+", "J-", "J2"] | None = None
    bra_m: Text | None = None
    ket_m: Text | None = None
    axis: list[Text] | None = Field(
        default=None,
        min_length=3,
        max_length=3,
        description="Unit axis (n_x, n_y, n_z) in plain text syntax",
    )
    angle: Text | None = Field(
        default=None, description="Rotation angle theta, plain text syntax (pi/3)"
    )
    spinor: list[Text] | None = Field(
        default=None, min_length=2, max_length=2, description="Spin-1/2 amplitudes (up, down)"
    )
    state: list[Text] | None = Field(
        default=None,
        min_length=4,
        max_length=4,
        description="Two-spin amplitudes in the order uu, ud, du, dd",
    )
    # Clebsch-Gordan
    j1: Text | None = None
    j2: Text | None = None
    total_j: Text | None = Field(default=None, description="Restrict to this total J")
    total_m: Text | None = Field(
        default=None, description="Restrict to this total M (needs total_j)"
    )
    m1: Text | None = None
    m2: Text | None = None


def _row(label: str, latex: str, condition: str | None = None) -> FieldToolRow:
    return FieldToolRow(label=label, latex=latex, condition=condition)


def _need(args: QuantumOperatorsInput, *fields: str) -> None:
    missing = [f for f in fields if getattr(args, f) is None]
    if missing:
        raise refuse(
            "missing_argument",
            "supply "
            + ", ".join(f"`{f}`" for f in missing)
            + " (these are the user's choices and are never invented)",
            Status.PARSE_ERROR,
        )


# ---------------------------------------------------------------------------------------------- commutator


def _commutator(args: QuantumOperatorsInput) -> Outcome:
    _need(args, "relation", "first", "second")
    if not (args.relation and args.first and args.second):
        raise refuse("missing_argument", "a required argument is missing", Status.PARSE_ERROR)
    scalars = scalar_symbols(args.scalars)
    a = read_operator(args.first, args.relation, scalars)
    b = read_operator(args.second, args.relation, scalars)
    show_index = a.explicit_index or b.explicit_index
    if len((a.families | b.families) & set(ANGULAR_LETTERS)) > 1:
        raise refuse(
            "mixed_angular_momenta",
            "one angular momentum letter per request (J, S or L)",
            Status.UNSUPPORTED,
        )
    result, checks = commutators.commutator(a.poly, b.poly, args.relation, args.bracket)
    out = Outcome(checks=checks, exact=commutators.EXACT[args.relation])
    out.rows.append(
        _row(
            "Commutator [A, B]" if args.bracket == "commutator" else "Anticommutator {A, B}",
            render(result, show_index),
        )
    )
    out.conditions += relation_notes(args.relation)
    if args.relation == "angular_momentum":
        extra = _ladder_form(result)
        if extra is not None:
            out.rows.append(_row("In ladder form", extra))
    return out


def _ladder_form(result: dict[tuple[str, ...], sp.Expr]) -> str | None:
    """A linear combination of J_x, J_y written with J_+ and J_- (informational; same operator)."""
    if any(len(w) != 1 for w in result) or not result:
        return None
    letters = {w[0].partition(":")[0] for w in result}
    if len(letters) != 1 or not any(w[0].endswith((":x", ":y")) for w in result):
        return None
    (letter,) = letters
    cx = result.get((f"{letter}:x",), sp.S.Zero)
    cy = result.get((f"{letter}:y",), sp.S.Zero)
    cz = result.get((f"{letter}:z",), sp.S.Zero)
    plus = sp.simplify((cx - I * cy) / 2)
    minus = sp.simplify((cx + I * cy) / 2)
    parts = []
    for coef, name in (
        (plus, f"{letter}_{{+}}"),
        (minus, f"{letter}_{{-}}"),
        (cz, f"{letter}_{{z}}"),
    ):
        if coef != 0:
            c = to_latex(coef)
            parts.append((f"\\left({c}\\right)" if isinstance(coef, sp.Add) else c) + "\\, " + name)
    return " + ".join(parts).replace("+ -", "-")


# ---------------------------------------------------------------------------------------------- ladder


def _ket_latex(label: sp.Expr) -> str:
    return r"\left|" + to_latex(label) + r"\right\rangle"


def _ladder(args: QuantumOperatorsInput) -> Outcome:
    _need(args, "quantity")
    scalars = scalar_symbols(args.scalars)
    out = Outcome(exact=False)
    out.conditions += [
        "a|n> = sqrt(n)|n-1>, a^dagger|n> = sqrt(n+1)|n+1>, number states |n>, n = 0, 1, 2, ... (positive real phases).",
        "x = sqrt(hbar/(2 m omega)) (a + a^dagger), p = i sqrt(m hbar omega/2)(a^dagger - a).",
    ]
    if args.quantity == "position_momentum":
        _need(args, "mass", "omega")
        if not (args.mass and args.omega):
            raise refuse("missing_argument", "a required argument is missing", Status.PARSE_ERROR)
        mass, omega = read_scalar(args.mass, scalars), read_scalar(args.omega, scalars)
        x, p = ladder.x_p_in_ladder(mass, omega)
        out.rows.append(_row("Position", "x = " + render(x, False)))
        out.rows.append(_row("Momentum", "p = " + render(p, False)))
        values = ladder._values(x, (mass, omega))
        out.checks += ladder.verify_x_p(mass, omega, values)
        comm = commutators.commutator(x, p, "boson", "commutator")
        target: Poly = {(): I * HBAR}
        from .common import Poly, poly_equal

        out.checks.append(
            FieldToolCheck(
                name="[x, p] built from the bosonic algebra equals i hbar",
                passed=poly_equal(comm[0], target),
            )
        )
        out.checks += comm[1]
        return out

    if args.quantity not in ("state_action", "matrix_element"):
        raise refuse(
            "quantity_mismatch",
            "the ladder action takes state_action, matrix_element or position_momentum",
            Status.PARSE_ERROR,
        )
    _need(args, "expression", "n")
    if not (args.expression and args.n):
        raise refuse("missing_argument", "a required argument is missing", Status.PARSE_ERROR)
    mass = omega = None
    if args.mass is not None:
        mass = read_scalar(args.mass, scalars)
    if args.omega is not None:
        omega = read_scalar(args.omega, scalars)
    poly = read_ladder_expression(args.expression, scalars, mass, omega)
    n_value = ladder.require_ints(args.n)
    ordered = normal_order(poly, "boson")
    ket = ladder.apply_ladder(poly, n_value)
    values = ladder._values(poly, tuple(e for e in (mass, omega) if e is not None))
    out.rows.append(_row("f in normal order", render(ordered, False)))
    if args.quantity == "state_action" or args.m is None:
        terms = []
        for k in sorted(ket, reverse=True):
            c = to_latex(ket[k])
            c = f"\\left({c}\\right)" if isinstance(ket[k], sp.Add) else c
            terms.append(f"{c}\\,{_ket_latex(n_value + k)}")
        out.rows.append(
            _row("f acting on the state", " + ".join(terms).replace("+ -", "-") if terms else "0")
        )
        m_value: sp.Expr | None = None
    else:
        m_text = args.m.strip()
        m_offset = ladder.read_label_offset(m_text)
        if m_offset is not None:
            # a label n + k of the ket's own symbol: only the term that moves n to n + k contributes
            m_value = n_value + m_offset
            if m_value.is_Integer:
                if m_value < 0:
                    raise refuse(
                        "state_label",
                        "the bra label n + k must not be negative",
                        Status.PARSE_ERROR,
                        field="m",
                    )
            shown = to_latex(m_value)
            value = ket.get(m_offset, sp.S.Zero)
            out.rows.append(
                _row(f"<{shown}| f |{to_latex(n_value)}>", to_latex(value))
            )
        else:
            m_value = ladder.read_bra_label(m_text)
            if n_value.is_Integer and m_value.is_Integer:
                value = ket.get(int(m_value - n_value), sp.S.Zero)
                out.rows.append(_row(f"<{m_value}| f |{n_value}>", to_latex(value)))
            else:
                terms = []
                for k in sorted(ket, reverse=True):
                    c = to_latex(ket[k])
                    c = f"\\left({c}\\right)" if isinstance(ket[k], sp.Add) else c
                    terms.append(
                        f"{c}\\,\\delta_{{{to_latex(m_value)},\\,{to_latex(n_value + k)}}}"
                    )
                out.rows.append(
                    _row("<m| f |n>", " + ".join(terms).replace("+ -", "-") if terms else "0")
                )
    out.checks.append(ladder.verify_fock(poly, n_value, ket, values))
    if args.mass is not None and args.omega is not None:
        mass_arg, omega_arg = mass, omega
    else:
        mass_arg, omega_arg = sp.Rational(3, 2), sp.Rational(2, 3)
    out.checks.append(
        ladder.verify_hermite(poly, n_value, m_value, ket, mass_arg, omega_arg, values)
    )
    out.conditions.append(
        "For symbolic n the coefficients are valid for every n >= 0: a term whose label would be negative has a vanishing coefficient."
    )
    return out


def read_ladder_expression(
    text: str, scalars: dict[str, sp.Symbol], mass: sp.Expr | None, omega: sp.Expr | None
) -> dict[tuple[str, ...], sp.Expr]:
    """A polynomial in a, a^dagger and, given a mass and frequency, in x and p (read through their ladder form)."""
    xp = ladder.x_p_in_ladder(mass, omega) if mass is not None and omega is not None else None
    try:
        return read_operator(text, "boson", scalars, xp).poly
    except Refusal as exc:
        if xp is None and exc.reason == "operator_not_in_relation":
            raise refuse(
                "missing_argument",
                "supply `mass` and `omega` when the expression contains x or p",
                Status.PARSE_ERROR,
            ) from None
        raise


# ---------------------------------------------------------------------------------------------- angular momentum


def _angular(args: QuantumOperatorsInput) -> Outcome:
    _need(args, "j")
    if not (args.j):
        raise refuse("missing_argument", "a required argument is missing", Status.PARSE_ERROR)
    j = angular.parse_j(args.j)
    mats = angular.spin_matrices(j)
    out = Outcome(exact=True)
    out.rows.append(
        _row(
            "Basis order",
            r"m = " + ",\\ ".join(to_latex(m) for m in angular.basis(j)),
            "descending m: the first row and column is m = j",
        )
    )
    for name, label in (
        ("Jz", "J_z"),
        ("J+", "J_+"),
        ("J-", "J_-"),
        ("Jx", "J_x"),
        ("Jy", "J_y"),
        ("J2", "J^2"),
    ):
        m = mats[name]
        out.rows.append(
            _row(
                label,
                angular.matrix_latex(
                    (m / (HBAR**2 if name == "J2" else HBAR)).applyfunc(sp.simplify),
                    HBAR**2 if name == "J2" else HBAR,
                ),
            )
        )
    ok_comm = (
        angular.is_zero(mats["Jx"] * mats["Jy"] - mats["Jy"] * mats["Jx"] - I * HBAR * mats["Jz"])
        and angular.is_zero(
            mats["Jy"] * mats["Jz"] - mats["Jz"] * mats["Jy"] - I * HBAR * mats["Jx"]
        )
        and angular.is_zero(
            mats["Jz"] * mats["Jx"] - mats["Jx"] * mats["Jz"] - I * HBAR * mats["Jy"]
        )
        and angular.is_zero(mats["Jz"] * mats["J+"] - mats["J+"] * mats["Jz"] - HBAR * mats["J+"])
        and angular.is_zero(
            mats["J+"] * mats["J-"] - mats["J-"] * mats["J+"] - 2 * HBAR * mats["Jz"]
        )
    )
    n = len(angular.basis(j))
    ok_j2 = angular.is_zero(mats["J2"] - j * (j + 1) * HBAR**2 * sp.eye(n))
    ok_h = all(angular.is_zero(mats[k] - mats[k].H) for k in ("Jx", "Jy", "Jz"))
    out.checks += [
        FieldToolCheck(
            name="[J_x, J_y] = i hbar J_z and cyclic, [J_z, J_+] = hbar J_+ and [J_+, J_-] = 2 hbar J_z hold exactly",
            passed=ok_comm,
        ),
        FieldToolCheck(
            name=f"J^2 = J_x^2 + J_y^2 + J_z^2 equals j(j+1) hbar^2 times the identity exactly, j(j+1) = {to_latex(j * (j + 1))}",
            passed=ok_j2,
        ),
        FieldToolCheck(name="J_x, J_y, J_z are Hermitian (exact)", passed=ok_h),
    ]
    ref = angular.reference_matrices(j)
    out.checks.append(
        FieldToolCheck(
            name="J_x, J_y, J_z agree with SymPy's own representation (sympy.physics.quantum.spin) entry by entry",
            passed=all(angular.is_zero(mats[k] - ref[k]) for k in ("Jx", "Jy", "Jz")),
        )
    )
    expected = sorted(float(m) for m in angular.basis(j))
    eig_ok = True
    eig_rows = []
    for k in ("Jx", "Jy", "Jz"):
        vals = np.linalg.eigvalsh(np.array((mats[k] / HBAR).evalf(), dtype=complex))
        eig_ok = eig_ok and bool(np.allclose(sorted(vals), expected, atol=1e-10))
    for _k, label in (("Jx", "J_x"), ("Jy", "J_y"), ("Jz", "J_z")):
        eig_rows.append(label)
    out.rows.append(
        _row(
            "Eigenvalues of J_x, J_y and J_z",
            r"\hbar m,\quad m = " + ",\\ ".join(to_latex(m) for m in sorted(angular.basis(j))),
        )
    )
    out.rows.append(_row("Eigenvalue of J^2", to_latex(j * (j + 1)) + r"\,\hbar^{2}"))
    out.checks.append(
        FieldToolCheck(
            name="numerical eigenvalues of J_x, J_y and J_z are -j hbar, ..., j hbar", passed=eig_ok
        )
    )
    top_ok = angular.is_zero(mats["J+"] * sp.Matrix([1] + [0] * (n - 1))) and angular.is_zero(
        mats["J-"] * sp.Matrix([0] * (n - 1) + [1])
    )
    out.checks.append(
        FieldToolCheck(name="J_+|j, j> = 0 and J_-|j, -j> = 0 (exact)", passed=bool(top_ok))
    )
    if args.quantity == "element" or args.operator is not None:
        _need(args, "operator", "bra_m", "ket_m")
        if not (args.operator and args.bra_m and args.ket_m):
            raise refuse("missing_argument", "a required argument is missing", Status.PARSE_ERROR)
        mb = angular.parse_m(args.bra_m, j, "bra_m")
        mk = angular.parse_m(args.ket_m, j, "ket_m")
        r = int(j - mb)
        c = int(j - mk)
        entry = sp.simplify(mats[args.operator][r, c])
        label = {"Jx": "J_x", "Jy": "J_y", "Jz": "J_z", "J+": "J_+", "J-": "J_-", "J2": "J^2"}[
            args.operator
        ]
        out.rows.insert(
            0, _row(f"<j m'={to_latex(mb)}| {label} |j m={to_latex(mk)}>", to_latex(entry))
        )
        ref_entry = _independent_element(args.operator, j, mb, mk)
        out.checks.append(
            FieldToolCheck(
                name="the matrix element equals the one from the closed formulas (hbar sqrt(j(j+1) - m(m+-1)) for J_+-, hbar m for J_z, j(j+1) hbar^2 for J^2)",
                passed=sp.simplify(entry - ref_entry) == 0,
            )
        )
    out.rows.append(
        _row(
            "Ladder elements", r"\langle j, m\pm1|J_\pm|j, m\rangle = \hbar\sqrt{j(j+1) - m(m\pm1)}"
        )
    )
    out.conditions += [
        "Basis |j m> with m descending from j; Condon-Shortley phase: the matrix elements of J_+ and J_- are real and non-negative.",
        "J_x = (J_+ + J_-)/2 and J_y = (J_+ - J_-)/(2i); matrices are shown as hbar (or hbar^2) times a matrix of numbers.",
    ]
    return out


def _independent_element(op: str, j: sp.Rational, mb: sp.Rational, mk: sp.Rational) -> sp.Expr:
    if op == "Jz":
        return HBAR * mk if mb == mk else sp.S.Zero
    if op == "J2":
        return j * (j + 1) * HBAR**2 if mb == mk else sp.S.Zero
    if op == "J+":
        return HBAR * sp.sqrt(j * (j + 1) - mk * (mk + 1)) if mb == mk + 1 else sp.S.Zero
    if op == "J-":
        return HBAR * sp.sqrt(j * (j + 1) - mk * (mk - 1)) if mb == mk - 1 else sp.S.Zero
    plus = HBAR * sp.sqrt(j * (j + 1) - mk * (mk + 1)) if mb == mk + 1 else sp.S.Zero
    minus = HBAR * sp.sqrt(j * (j + 1) - mk * (mk - 1)) if mb == mk - 1 else sp.S.Zero
    return (plus + minus) / 2 if op == "Jx" else (plus - minus) / (2 * I)


# ---------------------------------------------------------------------------------------------- spin


def _spin(args: QuantumOperatorsInput) -> Outcome:
    _need(args, "quantity")
    scalars = scalar_symbols(args.scalars)
    q = args.quantity
    if q == "pauli":
        return spin.pauli()
    if q == "rotation":
        _need(args, "axis", "angle")
        if not (args.axis and args.angle):
            raise refuse("missing_argument", "a required argument is missing", Status.PARSE_ERROR)
        return spin.rotation(args.axis, args.angle, args.spinor, scalars)
    if q == "expectation":
        _need(args, "spinor")
        if not (args.spinor):
            raise refuse("missing_argument", "a required argument is missing", Status.PARSE_ERROR)
        return spin.expectation(args.spinor, args.axis, scalars)
    if q == "singlet_triplet":
        return spin.singlet_triplet(args.state, scalars)
    raise refuse(
        "quantity_mismatch",
        "the spin action takes pauli, rotation, expectation or singlet_triplet",
        Status.PARSE_ERROR,
    )


# ---------------------------------------------------------------------------------------------- Clebsch-Gordan


def _frac(x: sp.Expr) -> str:
    return to_latex(x)


def _cg(args: QuantumOperatorsInput) -> Outcome:
    _need(args, "j1", "j2")
    if not (args.j1 and args.j2):
        raise refuse("missing_argument", "a required argument is missing", Status.PARSE_ERROR)
    j1, j2 = angular.parse_j(args.j1, "j1"), angular.parse_j(args.j2, "j2")
    cg.check_spins(j1, j2)
    built = cg.construct(j1, j2)
    candidate = cg.full_table(j1, j2)
    out = Outcome(exact=True)
    out.checks += cg.verify(candidate, built, j1, j2)
    js = cg._js(j1, j2)
    sel_j = angular.parse_j(args.total_j, "total_j") if args.total_j else None
    if sel_j is not None and sel_j not in js:
        raise refuse(
            "triangle_rule",
            f"J = {sel_j} is outside |j1 - j2| ... j1 + j2 (the triangle rule)",
            Status.CONDITIONS_NOT_SATISFIED,
        )
    sel_m = None
    if args.total_m is not None:
        if sel_j is None:
            raise refuse("missing_argument", "`total_m` needs `total_j`", Status.PARSE_ERROR)
        sel_m = angular.parse_m(args.total_m, sel_j, "total_m")
    if args.m1 is not None or args.m2 is not None:
        _need(args, "m1", "m2", "total_j", "total_m")
        if not (args.m1 and args.m2 and sel_j is not None and sel_m is not None):
            raise refuse("missing_argument", "a required argument is missing", Status.PARSE_ERROR)
        m1 = angular.parse_m(args.m1, j1, "m1")
        m2 = angular.parse_m(args.m2, j2, "m2")
        value = candidate[(sel_j, sel_m)].get((m1, m2), sp.S.Zero)
        label = rf"\langle {_frac(j1)}\,{_frac(m1)};\,{_frac(j2)}\,{_frac(m2)}\,|\,{_frac(sel_j)}\,{_frac(sel_m)}\rangle"
        why = None if m1 + m2 == sel_m else "M must equal m1 + m2"
        out.rows.append(_row("Coefficient", label + " = " + to_latex(value), why))
    for (J, M), block in sorted(candidate.items(), key=lambda kv: (-kv[0][0], -kv[0][1])):
        if sel_j is not None and sel_j != J:
            continue
        if sel_m is not None and sel_m != M:
            continue
        terms = []
        for (m1, m2), val in sorted(block.items(), key=lambda kv: -kv[0][0]):
            c = to_latex(val)
            c = f"\\left({c}\\right)" if isinstance(val, sp.Add) else c
            terms.append(f"{c}\\left|{_frac(m1)},\\,{_frac(m2)}\\right\\rangle")
        out.rows.append(
            _row(f"|J={_frac(J)}, M={_frac(M)}>", (" + ".join(terms)).replace("+ -", "-"))
        )
    out.conditions += [
        "Condon-Shortley convention: all coefficients are real, and <j1 j1; j2 (J-j1) | J J> > 0.",
        "|J M> = sum over m1 + m2 = M of <j1 m1; j2 m2 | J M> |m1, m2>, with the coupling order j1 then j2; swapping them multiplies by (-1)^(j1 + j2 - J).",
    ]
    return out


# ---------------------------------------------------------------------------------------------- entry point

ACTIONS = {
    "commutator": _commutator,
    "ladder": _ladder,
    "angular_momentum": _angular,
    "spin": _spin,
    "clebsch_gordan": _cg,
}


def quantum_operators(
    request: QuantumOperatorsInput, limits: Limits | None = None
) -> FieldToolReport:
    del limits
    try:
        outcome = ACTIONS[request.action](request)
    except Refusal as exc:
        return FieldToolReport(status=exc.status, message=exc.message, diagnostic=exc.diagnostic)
    except LimitError as exc:
        return FieldToolReport(status=Status.RESOURCE_LIMIT, message=str(exc))
    except MinervaMathError as exc:
        return FieldToolReport(
            status=Status.PARSE_ERROR, message=str(exc), diagnostic=exception_diagnostic(exc)
        )
    failed = [c for c in outcome.checks if not c.passed]
    if failed:
        return FieldToolReport(
            status=Status.NOT_VERIFIED,
            message="A candidate was produced but an independent check did not pass, so nothing is shown.",
            checks=outcome.checks,
        )
    return FieldToolReport(
        status=Status.OK,
        message="Computed and checked by an independent route.",
        rows=outcome.rows,
        checks=outcome.checks,
        conditions=outcome.conditions,
    )


def op_quantum_operators(payload: dict[str, Any]) -> dict[str, Any]:
    try:
        request = QuantumOperatorsInput.model_validate(payload.get("input", payload))
    except ValidationError:
        return FieldToolReport(
            status=Status.PARSE_ERROR,
            message="The request does not match the quantum_operators arguments (check the action and the field names).",
        ).model_dump(mode="json")
    return quantum_operators(request).model_dump(mode="json")
