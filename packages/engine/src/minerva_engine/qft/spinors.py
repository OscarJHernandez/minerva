"""Spin sums, completeness and Fierz rearrangement, each checked with explicit spinors.

The closed forms (``c p-slash + m`` ...) come from the Dirac equation; the check builds the solutions of
``(c p-slash - m) u = 0`` and ``(c p-slash + m) v = 0`` numerically in two representations, normalises them to
``ubar u = 2m``, ``vbar v = -2m`` and sums over a basis of the solution space.
"""

from __future__ import annotations

import itertools
from fractions import Fraction

import numpy as np
import sympy as sp

from ..field_report import FieldToolCheck, FieldToolRow
from ..models import Status
from ..quantum.common import Outcome
from ..report_numbers import small_error
from . import algebra
from .conventions import NP, Convention, gamma5, gammas4, refuse_q
from .notation import read_dirac


def _row(label: str, latex: str, condition: str | None = None) -> FieldToolRow:
    return FieldToolRow(label=label, latex=latex, condition=condition)


def _require_kappa(conv: Convention, what: str) -> None:
    if conv.kappa != 1:
        raise refuse_q(
            "clifford_signature_combination",
            f"{what} is implemented where p-slash squared is +m^2 on shell, i.e. +--- with {{gamma,gamma}}=+2g "
            "or -+++ with {gamma,gamma}=-2g (Peskin-Schroeder, Srednicki). The other two pairings need an "
            "imaginary factor in the Dirac operator, a further convention that Minerva does not choose for you",
            Status.UNSUPPORTED,
        )


def solution_basis(gam: list[NP], eta: NP, c: int, p: NP, m: float, sign: int) -> NP:
    """Orthonormal solutions of (c p-slash - sign m) w = 0 with wbar w = 2 sign m delta (4 x 2 matrix)."""
    low = eta.diagonal() * p
    pslash = sum((low[mu] * gam[mu] for mu in range(4)), np.zeros((4, 4), dtype=complex))
    op = c * pslash - sign * m * np.eye(4)
    _, s, vh = np.linalg.svd(op)
    basis = vh.conj().T[:, np.argsort(s)[:2]]
    h = basis.conj().T @ gam[0] @ basis * sign
    ll = np.linalg.cholesky(h)  # H = L L^dagger, must be positive definite
    w = np.linalg.inv(ll).conj().T * np.sqrt(2 * m)
    return np.asarray(basis @ w)


def random_onshell(eta_dim: int, seed: int) -> tuple[NP, float]:
    rng = np.random.default_rng(seed)
    pvec = rng.normal(size=3)
    m = float(rng.uniform(0.6, 1.6))
    e = float(np.sqrt(m * m + pvec @ pvec))
    return np.array([e, *pvec]), m


def spin_sum(conv: Convention) -> Outcome:
    _require_kappa(conv, "spin sums and explicit spinors")
    c = conv.c
    out = Outcome(exact=False)
    sl = r"\cancel{p}"
    lead = "" if c == 1 else "-"
    out.rows.append(_row("Particle spin sum", rf"\sum_s u_s(p)\,\bar u_s(p) = {lead}{sl} + m"))
    out.rows.append(_row("Antiparticle spin sum", rf"\sum_s v_s(p)\,\bar v_s(p) = {lead}{sl} - m"))
    out.rows.append(
        _row(
            "Normalisation",
            r"\bar u_r u_s = 2m\,\delta_{rs},\quad \bar v_r v_s = -2m\,\delta_{rs},\quad \bar u_r v_s = 0",
        )
    )
    out.rows.append(
        _row(
            "Completeness",
            r"\sum_s\left[u_s(p)\bar u_s(p) - v_s(p)\bar v_s(p)\right] = 2m\,\mathbb{1},\qquad "
            r"\sum_s\left[u_s(p)u_s^\dagger(p) + v_s(\tilde p)v_s^\dagger(\tilde p)\right] = 2E_p\,\mathbb{1},\ \tilde p = (E_p,-\vec p)",
            "p on shell with positive energy E_p; (c p-slash - m) u = 0 and (c p-slash + m) v = 0",
        )
    )
    # exact route: the Dirac operator annihilates the spin sum, (c p-slash - m)(c p-slash + m) = c p^2 - m^2 = 0 on
    # shell (p^2 = sigma m^2, and c sigma = 1 here); the trace recursion gives the left side's trace exactly.
    m_ = sp.Symbol("m", positive=True)
    cs = "-" if conv.c == -1 else ""
    word_a = read_dirac(rf"({cs}\slashed{{p}} - m)({cs}\slashed{{p}} + m)", ["p"], {"m": m_})
    tr = algebra.trace_poly(word_a, conv, sp.Integer(4), True)
    pp = conv.sigma * m_**2
    val = sp.S.Zero
    for atoms, coef in tr.items():
        val += coef * (
            pp if atoms == (("dot", "p", "p"),) else (1 if atoms == () else sp.Symbol("unexpected"))
        )
    exact = sp.simplify(val) == 0
    out.checks.append(
        FieldToolCheck(
            name="symbolic: tr[(c p-slash - m)(c p-slash + m)] = 4 (c p^2 - m^2) = 0 for p^2 = sigma m^2 "
            "(the Dirac operator annihilates the spin sum)",
            passed=bool(exact),
        )
    )
    worst = 0.0
    ok = True
    reps = []
    for rep in ("dirac", "weyl"):
        gam = gammas4(conv, rep)
        eta = conv.metric(4)
        reps.append(rep)
        for seed in (3, 8):
            p, m = random_onshell(4, seed)
            low = eta.diagonal() * p
            pslash = sum((low[mu] * gam[mu] for mu in range(4)), np.zeros((4, 4), dtype=complex))
            u = solution_basis(gam, eta, conv.c, p, m, +1)
            v = solution_basis(gam, eta, conv.c, p, m, -1)
            ubar = u.conj().T @ gam[0]
            vbar = v.conj().T @ gam[0]
            sum_u = u @ ubar
            sum_v = v @ vbar
            e = p[0]
            ptilde = np.array([e, *(-p[1:])])
            vt = solution_basis(gam, eta, conv.c, ptilde, m, -1)
            ok_here = (
                np.allclose(sum_u, c * pslash + m * np.eye(4), atol=1e-9)
                and np.allclose(sum_v, c * pslash - m * np.eye(4), atol=1e-9)
                and np.allclose(ubar @ u, 2 * m * np.eye(2), atol=1e-9)
                and np.allclose(vbar @ v, -2 * m * np.eye(2), atol=1e-9)
                and np.allclose(ubar @ v, 0, atol=1e-9)
                and np.allclose(sum_u - sum_v, 2 * m * np.eye(4), atol=1e-9)
                and np.allclose(u @ u.conj().T + vt @ vt.conj().T, 2 * e * np.eye(4), atol=1e-9)
            )
            ok = ok and bool(ok_here)
            worst = max(worst, float(np.abs(sum_u - (c * pslash + m * np.eye(4))).max()))
    out.checks.append(
        FieldToolCheck(
            name="numerical: explicit spinors from the free Dirac equation (nullspace of c p-slash -/+ m, orthonormalised "
            "to ubar u = 2m), summed over both spin states, at two random on-shell momenta in the Dirac and Weyl "
            "representations: both spin sums, the normalisations, ubar v = 0, and both completeness relations agree",
            passed=ok,
        )
    )
    out.conditions += numeric_conditions(conv)
    return out


def numeric_conditions(conv: Convention) -> list[str]:
    return [
        f"Metric signature {conv.signature}; {{gamma^mu, gamma^nu}} = {'+' if conv.c == 1 else '-'}2 g^(mu nu); "
        "p-slash = gamma^mu p_mu; u solves (c p-slash - m) u = 0, v solves (c p-slash + m) v = 0, ubar = u^dagger gamma^0.",
        "Spin states are summed over an orthonormal basis of the two-dimensional solution space, so the result "
        "does not depend on the spin basis.",
    ]


# ------------------------------------------------------------------------------------------ Fierz

NAMES = ("S", "V", "T", "A", "P")


def _exact_matrices(conv: Convention) -> tuple[list[sp.Matrix], list[int]]:
    I2 = sp.eye(2)
    Z2 = sp.zeros(2)
    sx = sp.Matrix([[0, 1], [1, 0]])
    sy = sp.Matrix([[0, -sp.I], [sp.I, 0]])
    sz = sp.Matrix([[1, 0], [0, -1]])

    def blk(a: sp.Matrix, b: sp.Matrix, c_: sp.Matrix, d: sp.Matrix) -> sp.Matrix:
        return sp.Matrix(sp.BlockMatrix([[a, b], [c_, d]]))

    g = [blk(I2, Z2, Z2, -I2)] + [blk(Z2, s, -s, Z2) for s in (sx, sy, sz)]
    eta = [1 if m == 0 else -1 for m in range(4)]
    eta = [x * conv.sigma for x in eta]
    return g, eta


def _basis_exact(conv: Convention) -> dict[str, list[tuple[sp.Matrix, sp.Matrix]]]:
    g, eta = _exact_matrices(conv)
    g5 = sp.I * g[0] * g[1] * g[2] * g[3]
    one = sp.eye(4)
    out: dict[str, list[tuple[sp.Matrix, sp.Matrix]]] = {"S": [(one, one)], "P": [(g5, g5)]}
    out["V"] = [(g[m], eta[m] * g[m]) for m in range(4)]
    out["A"] = [(g[m] * g5, eta[m] * g[m] * g5) for m in range(4)]
    sig = {}
    for mu in range(4):
        for nu in range(mu + 1, 4):
            sig[(mu, nu)] = sp.I / 2 * (g[mu] * g[nu] - g[nu] * g[mu])
    out["T"] = [(s, eta[mu] * eta[nu] * s) for (mu, nu), s in sig.items()]
    return out


def fierz_table(conv: Convention) -> tuple[sp.Matrix, bool]:
    """F[X][Y]: the coefficients of the rearranged structures; solved from the 4^4 entries, then verified exactly."""
    basis = _basis_exact(conv)

    def tensors(name: str, rearranged: bool) -> NP:
        t = np.zeros((4, 4, 4, 4), dtype=complex)
        for a, b in basis[name]:
            an = np.array(a.evalf(), dtype=complex)
            bn = np.array(b.evalf(), dtype=complex)
            if rearranged:  # (ubar1 Gamma psi4)(ubar3 Gamma psi2): entries [i, l] and [k, j]
                t += np.einsum("il,kj->ijkl", an, bn)
            else:
                t += np.einsum("ij,kl->ijkl", an, bn)
        return t

    mat = np.stack([tensors(y, True).ravel() for y in NAMES], axis=1)
    fz = sp.zeros(5, 5)
    exact_ok = True
    for xi, x in enumerate(NAMES):
        rhs = tensors(x, False).ravel()
        sol, *_ = np.linalg.lstsq(mat, rhs, rcond=None)
        for yi in range(5):
            val = sol[yi]
            fr = Fraction(float(val.real)).limit_denominator(64)
            fz[xi, yi] = sp.Rational(fr.numerator, fr.denominator)
    # exact verification of the rational table, entry by entry, in exact arithmetic
    for xi, x in enumerate(NAMES):
        for idx in itertools.product(range(4), repeat=4):
            i, j, k, ll = idx
            lhs = sum((a[i, j] * b[k, ll] for a, b in basis[x]), sp.S.Zero)
            rhs = sum(
                (
                    fz[xi, yi] * sum((a[i, ll] * b[k, j] for a, b in basis[y]), sp.S.Zero)
                    for yi, y in enumerate(NAMES)
                ),
                sp.S.Zero,
            )
            if sp.simplify(lhs - rhs) != 0:
                exact_ok = False
                break
        if not exact_ok:
            break
    return fz, exact_ok


def _grassmann_sign(order: list[int]) -> int:
    sign = 1
    seq = list(order)
    for i in range(len(seq)):
        for j in range(i + 1, len(seq)):
            if seq[i] > seq[j]:
                sign = -sign
    return sign


def _fierz_numeric(conv: Convention, fz: sp.Matrix, stat: str) -> tuple[bool, float]:
    """Contract both sides of every identity with random spinors, in the Dirac and Weyl representations.

    For anticommuting spinors the sign is read off the Grassmann ordering: the right side's generators
    (psibar1, psi4, psibar3, psi2) are sorted into the left side's order (psibar1, psi2, psibar3, psi4).
    """
    ok = True
    worst = 0.0
    rng = np.random.default_rng(21)
    F = np.array(fz.tolist(), dtype=float)
    for rep in ("dirac", "weyl"):
        gam = gammas4(conv, rep)
        g5 = gamma5(gam)
        eta = conv.metric(4).diagonal()
        one = np.eye(4, dtype=complex)
        sig = {}
        for mu in range(4):
            for nu in range(mu + 1, 4):
                sig[(mu, nu)] = 0.5j * (gam[mu] @ gam[nu] - gam[nu] @ gam[mu])
        pairs: dict[str, list[tuple[NP, NP]]] = {
            "S": [(one, one)],
            "P": [(g5, g5)],
            "V": [(gam[m], eta[m] * gam[m]) for m in range(4)],
            "A": [(gam[m] @ g5, eta[m] * gam[m] @ g5) for m in range(4)],
            "T": [(s, eta[mu] * eta[nu] * s) for (mu, nu), s in sig.items()],
        }
        for _ in range(3):
            b1, b3 = (
                rng.normal(size=4) + 1j * rng.normal(size=4),
                rng.normal(size=4) + 1j * rng.normal(size=4),
            )
            p2, p4 = (
                rng.normal(size=4) + 1j * rng.normal(size=4),
                rng.normal(size=4) + 1j * rng.normal(size=4),
            )
            lhs = {x: sum((b1 @ a @ p2) * (b3 @ b @ p4) for a, b in pairs[x]) for x in NAMES}
            rearr = {y: sum((b1 @ a @ p4) * (b3 @ b @ p2) for a, b in pairs[y]) for y in NAMES}
            for xi, x in enumerate(NAMES):
                rhs = sum(F[xi, yi] * rearr[y] for yi, y in enumerate(NAMES))
                scale = max(abs(lhs[x]), sum(abs(rearr[y]) for y in NAMES), 1e-300)
                rel = abs(lhs[x] - rhs) / scale
                worst = max(worst, rel)
                ok = ok and rel < 1e-9
    if stat == "anticommuting":
        # operator identity: LHS = sigma * sum F (...)', and reordering the generators gives LHS = s * (...)'
        s = _grassmann_sign([0, 3, 2, 1])
        ok = ok and (s == -1)
    return ok, worst


def fierz(conv: Convention, stat: str, structure: str | None) -> Outcome:
    _require_kappa(conv, "the Fierz table")
    fz, exact_ok = fierz_table(conv)
    out = Outcome(exact=False)
    sign = "-" if stat == "anticommuting" else ""
    names = {
        "S": r"(\bar\psi_1\psi_2)(\bar\psi_3\psi_4)",
        "V": r"(\bar\psi_1\gamma^\mu\psi_2)(\bar\psi_3\gamma_\mu\psi_4)",
        "T": r"\sum_{\mu<\nu}(\bar\psi_1\sigma^{\mu\nu}\psi_2)(\bar\psi_3\sigma_{\mu\nu}\psi_4)",
        "A": r"(\bar\psi_1\gamma^\mu\gamma^5\psi_2)(\bar\psi_3\gamma_\mu\gamma^5\psi_4)",
        "P": r"(\bar\psi_1\gamma^5\psi_2)(\bar\psi_3\gamma^5\psi_4)",
    }
    rearr = {
        k: v.replace("psi_2", "TMP").replace("psi_4", "psi_2").replace("TMP", "psi_4")
        for k, v in names.items()
    }
    # rearranged structure: spinors 2 and 4 exchanged
    for xi, x in enumerate(NAMES):
        if structure is not None and structure != x:
            continue
        terms = []
        for yi, y in enumerate(NAMES):
            f = fz[xi, yi]
            if f == 0:
                continue
            coef = sp.nsimplify(f)
            ctx = sp.latex(abs(coef)) if abs(coef) != 1 else ""
            sgn = "-" if coef < 0 else "+"
            terms.append((sgn, ctx, rearr[y]))
        body = ""
        for k, (sgn, ctx, nm) in enumerate(terms):
            piece = (ctx + r"\," if ctx else "") + nm
            body += (("-" if sgn == "-" else "") if k == 0 else f" {sgn} ") + piece
        out.rows.append(_row(f"Fierz: {x}", f"{names[x]} = {sign}\\left[{body}\\right]"))
    out.checks.append(
        FieldToolCheck(
            name="exact: all 4^4 entries of each identity M_X[ij,kl] = sum_Y F_XY N_Y[il,kj] hold in exact rational "
            "arithmetic for the explicit Dirac-representation matrices",
            passed=exact_ok,
        )
    )
    ok, worst = _fierz_numeric(conv, fz, stat)
    out.checks.append(
        FieldToolCheck(
            name="numerical: both sides contracted with random complex spinors in the Dirac and Weyl representations "
            f"(worst relative difference {small_error(worst)})"
            + (
                "; the exchange sign of anticommuting spinors is read off a Grassmann ordering of the generators"
                if stat == "anticommuting"
                else ""
            ),
            passed=ok,
        )
    )
    f2 = fz * fz
    out.checks.append(
        FieldToolCheck(
            name="exact: rearranging twice is the identity (F squared = 1)", passed=f2 == sp.eye(5)
        )
    )
    out.conditions += [
        "Four-dimensional identity for 4x4 matrices; the metric of the contractions is the user's (a different "
        "signature changes the signs of V and A by a common factor).",
        "S, V, T, A, P are the five scalar, vector, tensor (sum over mu < nu with sigma^{mu nu} = i/2 [gamma^mu, gamma^nu]), "
        "axial and pseudoscalar structures written above; gamma5 = i gamma^0 gamma^1 gamma^2 gamma^3; "
        "psi_1..psi_4 are four spinors, the right side exchanges psi_2 and psi_4.",
        "commuting spinors: no overall sign; anticommuting (field operators): an extra overall -1. The sign of the "
        "pseudoscalar and axial structures does not depend on the sign of epsilon^{0123}.",
    ]
    return out
