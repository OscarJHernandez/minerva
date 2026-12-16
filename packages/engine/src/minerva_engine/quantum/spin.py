"""Spin-1/2: Pauli matrices, rotations exp(-i theta n.S/hbar), expectation values and two-spin coupling."""

from __future__ import annotations

import mpmath as mp
import numpy as np
import sympy as sp

from ..field_report import FieldToolCheck, FieldToolRow
from ..latexprint import to_latex
from ..models import Status
from ..report_numbers import small_error
from .angular import is_zero, matrix_latex, pauli_matrices
from .common import HBAR, I, Outcome, read_scalar, refuse

SIGMA = pauli_matrices()
EPS = {("x", "y"): "z", ("y", "z"): "x", ("z", "x"): "y"}


def _row(label: str, latex: str, condition: str | None = None) -> FieldToolRow:
    return FieldToolRow(label=label, latex=latex, condition=condition)


def _pauli_dot(n: list[sp.Expr]) -> sp.Matrix:
    return n[0] * SIGMA["x"] + n[1] * SIGMA["y"] + n[2] * SIGMA["z"]


def _num(expr: sp.Expr, values: dict[sp.Symbol, float]) -> complex:
    return complex(sp.N(sp.sympify(expr).subs(values), 25))


def _sample_values(*exprs: sp.Expr) -> dict[sp.Symbol, float]:
    syms: set[sp.Symbol] = set()
    for e in exprs:
        syms |= {s for s in sp.sympify(e).free_symbols if isinstance(s, sp.Symbol)}
    pool = [0.7, 1.9, 2.8]
    return {s: pool[i % 3] for i, s in enumerate(sorted(syms, key=str))}


# ---------------------------------------------------------------------------------------------- pauli


def pauli() -> Outcome:
    out = Outcome(exact=True)
    for k in "xyz":
        out.rows.append(_row(f"sigma_{k}", matrix_latex(SIGMA[k])))
    products_ok = True
    for a in "xyz":
        for b in "xyz":
            lhs = SIGMA[a] * SIGMA[b]
            if a == b:
                rhs = sp.eye(2)
            elif (a, b) in EPS:
                rhs = I * SIGMA[EPS[(a, b)]]
            else:
                rhs = -I * SIGMA[EPS[(b, a)]]
            products_ok = products_ok and is_zero(lhs - rhs)
    out.rows.append(
        _row(
            "Product identity",
            r"\sigma_j \sigma_k = \delta_{jk}\, \mathbb{1} + i\,\epsilon_{jkl}\,\sigma_l",
        )
    )
    out.rows.append(_row("Eigenvalues", r"\sigma_x,\ \sigma_y,\ \sigma_z:\quad +1,\ -1"))
    out.checks.append(
        FieldToolCheck(
            name="all nine products sigma_j sigma_k equal delta_jk + i eps_jkl sigma_l (exact matrix multiplication)",
            passed=products_ok,
        )
    )
    herm = all(
        is_zero(SIGMA[k] - SIGMA[k].H) and SIGMA[k].trace() == 0 and SIGMA[k].det() == -1
        for k in "xyz"
    )
    out.checks.append(
        FieldToolCheck(
            name="each matrix is Hermitian, traceless and has determinant -1 (exact)", passed=herm
        )
    )
    eig_ok = all(
        np.allclose(sorted(np.linalg.eigvalsh(np.array(SIGMA[k].evalf(), dtype=complex))), [-1, 1])
        for k in "xyz"
    )
    out.checks.append(
        FieldToolCheck(
            name="numerical eigenvalues of each matrix are -1 and +1", passed=bool(eig_ok)
        )
    )
    out.conditions.append(
        "Basis order (up, down) along z: sigma_z = diag(1, -1); S = hbar sigma / 2."
    )
    return out


# ---------------------------------------------------------------------------------------------- rotation


def _axis(axis: list[str], scalars: dict[str, sp.Symbol]) -> list[sp.Expr]:
    n = [sp.simplify(read_scalar(t, scalars)) for t in axis]
    if sp.simplify(sum(c**2 for c in n) - 1) != 0:
        raise refuse(
            "axis_not_unit",
            "the axis must be a unit vector (n_x^2 + n_y^2 + n_z^2 = 1); Minerva does not normalise it for you",
            Status.CONDITIONS_NOT_SATISFIED,
        )
    return n


def rotation(
    axis: list[str], angle: str, spinor: list[str] | None, scalars: dict[str, sp.Symbol]
) -> Outcome:
    n = _axis(axis, scalars)
    theta = read_scalar(angle, scalars)
    ndot = _pauli_dot(n)
    half = theta / 2
    closed = (sp.cos(half) * sp.eye(2) - I * sp.sin(half) * ndot).applyfunc(sp.simplify)
    out = Outcome(exact=False)
    out.rows.append(
        _row(
            "Rotation operator",
            r"U = \exp\!\left(-\frac{i\theta\, \hat n\cdot \mathbf{S}}{\hbar}\right)="
            + matrix_latex(closed),
        )
    )
    out.rows.append(
        _row(
            "Closed form",
            r"U = \cos\frac{\theta}{2}\,\mathbb{1} - i \sin\frac{\theta}{2}\; \hat n\cdot\boldsymbol\sigma",
        )
    )
    values = _sample_values(theta, *n)
    samples: list[dict[sp.Symbol, float]] = (
        [{}] if not values else [values, {s: v + 0.9 for s, v in values.items()}]
    )
    thetas = samples
    worst = 0.0
    for d in samples:
        t_num = sp.N(theta.subs(d), 25)
        mat = mp.matrix(
            [[complex(sp.N(sp.sympify(e).subs(d), 25)) for e in ndot.row(r)] for r in range(2)]
        )
        direct = mp.expm(-1j * (mp.mpf(t_num) / 2) * mat)
        formula = closed.subs(d)
        worst = max(
            worst,
            max(
                abs(complex(direct[r, c]) - complex(sp.N(formula[r, c], 25)))
                for r in range(2)
                for c in range(2)
            ),
        )
    out.checks.append(
        FieldToolCheck(
            name=f"mpmath's matrix exponential of -i (theta/2) n.sigma agrees with the closed form at {len(thetas)} angle(s) (numerical, largest error {small_error(worst)}); the spin operator is S = hbar sigma / 2, so the angle in the exponent is theta/2",
            passed=worst < 1e-12,
        )
    )
    if not theta.free_symbols:
        unitary = is_zero(closed * closed.H - sp.eye(2)) and sp.simplify(closed.det() - 1) == 0
        out.checks.append(
            FieldToolCheck(name="U is unitary with determinant 1 (exact)", passed=bool(unitary))
        )
        out.exact = False
    if spinor is not None:
        chi = sp.Matrix([read_scalar(t, scalars) for t in spinor])
        rotated = (closed * chi).applyfunc(sp.simplify)
        out.rows.append(
            _row(
                "Rotated spinor",
                matrix_latex(rotated),
                "U applied to the supplied spinor (not normalised by the tool)",
            )
        )
    out.conditions += [
        "Active rotation of the spin state by the angle theta about the supplied unit axis, right-handed.",
        "Basis order (up, down) along z. Rotating by 2 pi gives -1 on a spin-1/2 state.",
    ]
    return out


# ---------------------------------------------------------------------------------------------- expectation


def expectation(
    spinor: list[str], axis: list[str] | None, scalars: dict[str, sp.Symbol]
) -> Outcome:
    chi = sp.Matrix([read_scalar(t, scalars) for t in spinor])
    norm = sp.simplify((chi.H * chi)[0])
    if norm == 0:
        raise refuse("zero_spinor", "the spinor is zero", Status.PARSE_ERROR)
    out = Outcome(exact=False)
    for k in "xyz":
        val = sp.simplify((chi.H * SIGMA[k] * chi)[0] / norm)
        out.rows.append(_row(f"<S_{k}>", to_latex(HBAR / 2 * val)))
    n_axis = _axis(axis, scalars) if axis is not None else None
    values = _sample_values(chi, *(n_axis or []))
    worst = 0.0
    if n_axis is not None:
        ndot = _pauli_dot(n_axis)
        val = sp.simplify((chi.H * ndot * chi)[0] / norm)
        out.rows.insert(0, _row("<S_n> along the axis", to_latex(HBAR / 2 * val)))
        pu = sp.simplify((1 + val) / 2)
        out.rows.append(_row("Probability of +hbar/2 along the axis", to_latex(pu)))
        out.rows.append(
            _row("Probability of -hbar/2 along the axis", to_latex(sp.simplify((1 - val) / 2)))
        )
        mat = np.array(
            [[complex(sp.N(sp.sympify(e).subs(values), 20)) for e in ndot.row(r)] for r in range(2)]
        )
        vec = np.array([complex(sp.N(sp.sympify(e).subs(values), 20)) for e in chi])
        _w, v = np.linalg.eigh(mat)
        probs = np.abs(v.conj().T @ vec) ** 2 / np.vdot(vec, vec).real
        direct = float(probs[1] - probs[0])  # eigenvalues sorted -1, +1
        worst = abs(direct - float(sp.N(val.subs(values), 20).as_real_imag()[0]))
        out.checks.append(
            FieldToolCheck(
                name=f"projecting the spinor on the numerically computed eigenvectors of n.sigma gives P(+) - P(-) equal to the formula (numerical, error {small_error(worst)})",
                passed=worst < 1e-10 and abs(float(probs.sum()) - 1) < 1e-10,
            )
        )
    else:
        vec = np.array([complex(sp.N(sp.sympify(e).subs(values), 20)) for e in chi])
        for k in "xyz":
            mat = np.array(SIGMA[k].evalf(), dtype=complex)
            direct = (np.vdot(vec, mat @ vec) / np.vdot(vec, vec)).real
            want = float(
                sp.N(
                    sp.simplify((chi.H * SIGMA[k] * chi)[0] / norm).subs(values), 20
                ).as_real_imag()[0]
            )
            worst = max(worst, abs(direct - want))
        out.checks.append(
            FieldToolCheck(
                name=f"numerical expectation values of the three Pauli matrices agree (error {small_error(worst)})",
                passed=worst < 1e-10,
            )
        )
    out.conditions += [
        "The spinor is normalised by the tool: <S> = (hbar/2) chi^dagger sigma chi / chi^dagger chi. Basis (up, down) along z.",
    ]
    return out


# ---------------------------------------------------------------------------------------------- two spins


def _kron(a: sp.Matrix, b: sp.Matrix) -> sp.Matrix:
    return sp.kronecker_product(a, b)


def singlet_triplet(state: list[str] | None, scalars: dict[str, sp.Symbol]) -> Outcome:
    r2 = sp.sqrt(2)
    up, dn = sp.Matrix([1, 0]), sp.Matrix([0, 1])
    uu, ud, du, dd = _kron(up, up), _kron(up, dn), _kron(dn, up), _kron(dn, dn)
    states = {
        "|1,1>": uu,
        "|1,0>": (ud + du) / r2,
        "|1,-1>": dd,
        "|0,0>": (ud - du) / r2,
    }
    names = {
        "|1,1>": r"|1,1\rangle = |\uparrow\uparrow\rangle",
        "|1,0>": r"|1,0\rangle = \frac{1}{\sqrt2}\left(|\uparrow\downarrow\rangle + |\downarrow\uparrow\rangle\right)",
        "|1,-1>": r"|1,-1\rangle = |\downarrow\downarrow\rangle",
        "|0,0>": r"|0,0\rangle = \frac{1}{\sqrt2}\left(|\uparrow\downarrow\rangle - |\downarrow\uparrow\rangle\right)",
    }
    out = Outcome(exact=True)
    for key, text in names.items():
        out.rows.append(_row("Coupled state " + key.strip("|>").replace(",", ", "), text))
    s_ops = [(_kron(SIGMA[k], sp.eye(2)) + _kron(sp.eye(2), SIGMA[k])) / 2 for k in "xyz"]  # S/hbar
    s2 = sum((m * m for m in s_ops), sp.zeros(4, 4))
    sz = s_ops[2]
    ok = True
    for key, vec in states.items():
        s = int(key[1])
        mz = sp.Rational(key.strip("|>").split(",")[1])
        ok = ok and is_zero(s2 * vec - s * (s + 1) * vec) and is_zero(sz * vec - mz * vec)
    gram = sp.Matrix.hstack(*states.values())
    out.checks.append(
        FieldToolCheck(
            name="each state is an eigenvector of the total S^2 = (S_1 + S_2)^2 with S(S+1) hbar^2 and of S_z with M hbar (exact, built from Kronecker products of the Pauli matrices)",
            passed=bool(ok),
        )
    )
    out.checks.append(
        FieldToolCheck(
            name="the four states are orthonormal (exact)",
            passed=is_zero(gram.H * gram - sp.eye(4)),
        )
    )
    if state is not None:
        psi = sp.Matrix([read_scalar(t, scalars) for t in state])
        norm = sp.simplify((psi.H * psi)[0])
        if norm == 0:
            raise refuse("zero_state", "the state is zero", Status.PARSE_ERROR)
        probs = {key: sp.simplify(abs((vec.H * psi)[0]) ** 2 / norm) for key, vec in states.items()}
        triplet = sp.simplify(probs["|1,1>"] + probs["|1,0>"] + probs["|1,-1>"])
        for key, pr in probs.items():
            out.rows.append(_row(f"Probability of {key.strip('|>')}", to_latex(pr)))
        out.rows.append(_row("Probability of the triplet", to_latex(triplet)))
        s2_exp = sp.simplify((psi.H * s2 * psi)[0] / norm)
        out.checks.append(
            FieldToolCheck(
                name="the probabilities add to 1 and <S^2>/hbar^2 = 2 P(triplet), computed from the matrix S^2 (exact)",
                passed=sp.simplify(sum(probs.values()) - 1) == 0
                and sp.simplify(s2_exp - 2 * triplet) == 0,
            )
        )
    out.conditions.append(
        "Product basis order |up up>, |up down>, |down up>, |down down>; labels |S, M>. The state is normalised by the tool."
    )
    return out
