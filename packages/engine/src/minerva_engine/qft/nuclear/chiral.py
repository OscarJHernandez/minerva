"""Pion-nucleon vertices of heavy-baryon chiral perturbation theory, derived from the Lagrangian.

The Lagrangian (nucleon rest frame v = (1, 0, 0, 0), spin S = (0, sigma/2), metric +---, F the pion decay constant
normalised to about 92 MeV, U = u^2):

    L = N^dagger [ i D_0 + g_A S.u + c_1 <chi_+> + c_3 u.u + c_4 [S^mu, S^nu] u_mu u_nu ] N,
    u_mu = i (u^dagger d_mu u - u d_mu u^dagger),  Gamma_mu = (u^dagger d_mu u + u d_mu u^dagger)/2,
    D_mu = d_mu + Gamma_mu,  chi_+ = u^dagger chi u^dagger + u chi^dagger u,  chi = m_pi^2.

u is expanded in the pion field to the order needed, in two parametrisations that share no code: the exponential
U = exp(i tau.pi/F) (a matrix power series) and the sigma-model U = sqrt(1 - pi^2/F^2) + i tau.pi/F (a binomial series of
a square root). The vertices with one and two pions do not depend on the parametrisation; that equality is the check.
A Feynman rule is i times the coefficient of the product of the external fields, with every pion incoming
(pi ~ exp(-i k.x): d_0 -> -i k^0, grad -> +i k); an outgoing pion of momentum k is an incoming one of momentum -k.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache

import sympy as sp

from ...field_report import FieldToolCheck, FieldToolRow
from ...latexprint import to_latex
from ...quantum.common import Outcome

F, GA, MPI = sp.symbols("F g_A m_pi", positive=True)
C1, C3, C4 = sp.symbols("c_1 c_3 c_4", real=True)
LAM = sp.Symbol("lambda_")
PI = sp.symbols("pi_1:4", real=True)
DPI = [[sp.Symbol(f"d{mu}pi_{a + 1}", real=True) for a in range(3)] for mu in range(4)]

_P2 = (
    sp.Matrix([[0, 1], [1, 0]]),
    sp.Matrix([[0, -sp.I], [sp.I, 0]]),
    sp.Matrix([[1, 0], [0, -1]]),
)
E2 = sp.eye(2)


def spin_iso(spin: sp.Matrix, iso: sp.Matrix) -> sp.Matrix:
    """Operator on one nucleon, spin (x) isospin (4 x 4); the order of `pauli.single`."""
    return sp.kronecker_product(spin, iso)


def _trunc(expr: sp.Expr, order: int) -> sp.Expr:
    poly = sp.Poly(sp.expand(expr), LAM)
    return sum((c * LAM**k for (k,), c in poly.terms() if k <= order), sp.Integer(0))


def _mtrunc(m: sp.Matrix, order: int) -> sp.Matrix:
    return m.applyfunc(lambda e: _trunc(e, order))


def _tau_pi() -> sp.Matrix:
    return sum((LAM * PI[a] * _P2[a] for a in range(3)), sp.zeros(2))


def u_exponential(order: int) -> sp.Matrix:
    """u = exp(i tau.pi / (2F)) as a truncated matrix power series in lambda (pi -> lambda pi)."""
    x = sp.I * _tau_pi() / (2 * F)
    term = E2
    total = E2
    for k in range(1, order + 1):
        term = _mtrunc(term * x / k, order)
        total = total + term
    return _mtrunc(total, order)


def u_sigma_model(order: int) -> sp.Matrix:
    """u = sqrt(U), U = sqrt(1 - pi^2/F^2) + i tau.pi/F, as the binomial series sqrt(1 + X), X = U - 1."""
    pi2 = sum(LAM**2 * PI[a] ** 2 for a in range(3))
    sigma = _trunc(
        sp.series(sp.sqrt(1 - sp.Symbol("t")), sp.Symbol("t"), 0, order // 2 + 2)
        .removeO()
        .subs(sp.Symbol("t"), pi2 / F**2),
        order,
    )
    x = (sigma - 1) * E2 + sp.I * _tau_pi() / F
    total = E2
    power = E2
    for k in range(1, order + 1):
        power = _mtrunc(power * x, order)
        total = total + sp.binomial(sp.Rational(1, 2), k) * power
    return _mtrunc(total, order)


def _d(m: sp.Matrix, mu: int) -> sp.Matrix:
    """d_mu of a matrix function of the pion field (chain rule over the field components). The field enters as
    lambda pi, so d/d pi_a already carries the lambda of the differentiated field and d_mu pi_a carries none."""
    return sum((m.diff(PI[a]) * DPI[mu][a] for a in range(3)), sp.zeros(2))


@dataclass(frozen=True)
class Densities:
    """The nucleon bilinear N^dagger X N, X a 4 x 4 operator polynomial in the pion field and its derivatives."""

    lo: sp.Matrix
    nlo: sp.Matrix


@cache
def densities(parametrisation: str, order: int = 2) -> Densities:
    u = u_exponential(order) if parametrisation == "exponential" else u_sigma_model(order)
    ud = u.H.applyfunc(
        lambda e: e.subs(
            {sp.conjugate(LAM): LAM, **{sp.conjugate(p): p for p in PI}, sp.conjugate(F): F}
        )
    )
    du = [
        _mtrunc(_d(u, mu).applyfunc(lambda e: e.subs({sp.conjugate(x): x for x in PI})), order)
        for mu in range(4)
    ]
    dud = [_mtrunc(_d(ud, mu), order) for mu in range(4)]
    umu = [_mtrunc(sp.I * (ud * du[mu] - u * dud[mu]), order) for mu in range(4)]
    gam = [_mtrunc((ud * du[mu] + u * dud[mu]) / 2, order) for mu in range(4)]
    s_up = [sp.zeros(2)] + [p / 2 for p in _P2]  # S^mu in the rest frame
    lo = spin_iso(E2, sp.I * gam[0])
    for i in (1, 2, 3):
        lo += GA * spin_iso(s_up[i], umu[i])  # S^i u_i (u_i has the lower index)
    chi_plus = (ud * ud + u * u) * MPI**2
    nlo = spin_iso(E2, C1 * chi_plus.trace() * E2)
    uu = umu[0] * umu[0] - sum((umu[i] * umu[i] for i in (1, 2, 3)), sp.zeros(2))
    nlo += C3 * spin_iso(E2, _mtrunc(uu, order))
    for i, j in itertools.product((1, 2, 3), repeat=2):
        comm = s_up[i] * s_up[j] - s_up[j] * s_up[i]
        if comm != sp.zeros(2):
            nlo += C4 * spin_iso(comm, _mtrunc(umu[i] * umu[j], order))
    return Densities(lo.applyfunc(sp.expand), nlo.applyfunc(sp.expand))


Momentum = tuple[sp.Expr, sp.Matrix]  # (k^0, k vector), incoming


def feynman_rule(density: sp.Matrix, legs: Sequence[tuple[int, Momentum]]) -> sp.Matrix:
    """i x the coefficient of the product of the external pion fields (all incoming), all contractions summed."""
    n = len(legs)
    e = sp.symbols(f"e_1:{n + 1}")
    sub: dict[sp.Symbol, sp.Expr] = {}
    for a in range(3):
        sub[PI[a]] = sum((e[j] for j, (aj, _) in enumerate(legs) if aj == a), sp.Integer(0))
        sub[DPI[0][a]] = sum(
            (e[j] * (-sp.I) * legs[j][1][0] for j, (aj, _) in enumerate(legs) if aj == a),
            sp.Integer(0),
        )
        for i in (1, 2, 3):
            sub[DPI[i][a]] = sum(
                (e[j] * sp.I * legs[j][1][1][i - 1] for j, (aj, _) in enumerate(legs) if aj == a),
                sp.Integer(0),
            )
    order_n = density.applyfunc(lambda x: sp.expand(x).coeff(LAM, n))
    out = order_n.applyfunc(lambda x: sp.expand(x.subs(sub, simultaneous=True)))
    for ej in e:
        out = out.applyfunc(lambda x, ej=ej: sp.expand(x).coeff(ej, 1))
    return (sp.I * out).applyfunc(sp.expand)


# ------------------------------------------------------------------------------------------------------ vertices
K1 = (sp.Symbol("k_1^0", real=True), sp.Matrix(sp.symbols("k_1x k_1y k_1z", real=True)))
K2 = (sp.Symbol("k_2^0", real=True), sp.Matrix(sp.symbols("k_2x k_2y k_2z", real=True)))


@cache
def vertex_one(order: str, parametrisation: str = "exponential") -> tuple[sp.Matrix, ...]:
    d = densities(parametrisation)
    dens = d.lo if order == "LO" else d.nlo
    return tuple(feynman_rule(dens, [(a, K1)]) for a in range(3))


@cache
def vertex_two(
    order: str, parametrisation: str = "exponential"
) -> dict[tuple[int, int], sp.Matrix]:
    d = densities(parametrisation)
    dens = d.lo if order == "LO" else d.nlo
    return {
        (a, b): feynman_rule(dens, [(a, K1), (b, K2)])
        for a, b in itertools.product(range(3), repeat=2)
    }


def _subs_mom(m: sp.Matrix, legs: Sequence[Momentum]) -> sp.Matrix:
    sub: dict[sp.Symbol, sp.Expr] = {}
    for (k0, kv), (s0, sv) in zip((K1, K2), legs, strict=False):
        sub[k0] = s0
        for i in range(3):
            sub[kv[i]] = sv[i]
    return m.subs(sub, simultaneous=True)


def pinn(a: int, k: Momentum) -> sp.Matrix:
    """The pi N N vertex, pion (a, k) incoming."""
    return _subs_mom(vertex_one("LO")[a], [k])


def pipinn(order: str, a: int, k1: Momentum, b: int, k2: Momentum) -> sp.Matrix:
    """The pi pi N N vertex (LO: Weinberg-Tomozawa; NLO: c_1, c_3, c_4), both pions incoming."""
    return _subs_mom(vertex_two(order)[(a, b)], [k1, k2])


# ------------------------------------------------------------------------------------------------------ rendering
def _spin_parts(m2: sp.Matrix) -> tuple[sp.Expr, list[sp.Expr]]:
    s0 = sp.simplify(m2.trace() / 2)
    vec = [sp.simplify((p * m2).trace() / 2) for p in _P2]
    return s0, vec


def _iso_block(m4: sp.Matrix, iso: sp.Matrix) -> sp.Matrix:
    """Tr over isospin of (1 (x) iso) m4 / 2: the spin 2 x 2 coefficient of `iso`."""
    full = spin_iso(E2, iso) * m4
    out = sp.zeros(2)
    for i, j in itertools.product(range(2), repeat=2):
        out[i, j] = sum(full[2 * i + t, 2 * j + t] for t in range(2)) / 2
    return out.applyfunc(sp.simplify)


def _vec_latex(vec: list[sp.Expr], basis: list[tuple[str, list[sp.Expr]]]) -> tuple[str, bool]:
    """Write a vector as a combination of named basis vectors, solved exactly and checked by reconstruction."""
    if all(sp.simplify(v) == 0 for v in vec):
        return "0", True
    coeffs = sp.symbols(f"x_0:{len(basis)}")
    eqs = [
        sp.expand(vec[i] - sum(c * b[i] for c, (_, b) in zip(coeffs, basis, strict=True)))
        for i in range(3)
    ]
    sol = sp.solve(eqs, coeffs, dict=True)
    if not sol:
        return "", False
    s = sol[0]
    parts = []
    for c, (name, _) in zip(coeffs, basis, strict=True):
        val = sp.simplify(s.get(c, c))
        if val.free_symbols & set(coeffs):
            val = val.subs({x: 0 for x in coeffs})
        if val != 0:
            parts.append(f"\\left({to_latex(val)}\\right) {name}")
    return " + ".join(parts) if parts else "0", True


KDOT = sp.Symbol(r"\mathbf{k}_1\cdot\mathbf{k}_2")


def _invariants(e: sp.Expr) -> sp.Expr:
    """Rewrite k1x k2x + k1y k2y + k1z k2z as the symbol k1.k2 (exact; refused silently if components remain)."""
    k1, k2 = K1[1], K2[1]
    trial = sp.factor(sp.expand(e).subs(k1[0], (KDOT - k1[1] * k2[1] - k1[2] * k2[2]) / k2[0]))
    if trial.free_symbols & (set(k1) | set(k2)):
        return sp.factor(e)
    return trial


def _kvec(k: Momentum) -> list[sp.Expr]:
    return list(k[1])


def render_vertices(order: str) -> tuple[list[FieldToolRow], list[FieldToolCheck]]:
    rows: list[FieldToolRow] = []
    checks: list[FieldToolCheck] = []
    k1v, k2v = _kvec(K1), _kvec(K2)
    cross = list(sp.Matrix(k1v).cross(sp.Matrix(k2v)))
    if order == "LO":
        v = vertex_one("LO")
        same = all(
            sp.simplify(x - y) == sp.zeros(4)
            for x, y in zip(v, vertex_one("LO", "sigma"), strict=True)
        )
        checks.append(
            FieldToolCheck(
                name="pi N N vertex: exponential and sigma-model parametrisations agree exactly",
                passed=same,
            )
        )
        blk = _iso_block(v[0], _P2[0])
        s0, sv = _spin_parts(blk)
        vec, ok = _vec_latex(sv, [(r"\boldsymbol{\sigma}\cdot\mathbf{k}", k1v)])
        checks.append(
            FieldToolCheck(
                name="pi N N vertex is tau^a times a spin structure (isospin reconstruction)",
                passed=ok
                and s0 == 0
                and all(sp.simplify(v[a] - spin_iso(blk, _P2[a])) == sp.zeros(4) for a in range(3)),
            )
        )
        rows.append(
            FieldToolRow(
                label="pi N N vertex (pion a, momentum k incoming)",
                latex=rf"V_{{\pi NN}} = \tau^{{a}}\, {vec}",
                condition="every pion incoming; an outgoing pion of momentum k: replace k -> -k",
            )
        )
    vt = vertex_two(order)
    vs = vertex_two(order, "sigma")
    same2 = all(sp.simplify(vt[key] - vs[key]) == sp.zeros(4) for key in vt)
    checks.append(
        FieldToolCheck(
            name=f"pi pi N N vertex ({order}): exponential and sigma-model parametrisations agree exactly",
            passed=same2,
        )
    )
    # Bose symmetry: (a, k1) <-> (b, k2)
    swap = {
        K1[0]: K2[0],
        K2[0]: K1[0],
        **{K1[1][i]: K2[1][i] for i in range(3)},
        **{K2[1][i]: K1[1][i] for i in range(3)},
    }
    bose = all(
        sp.simplify(vt[(a, b)] - vt[(b, a)].subs(swap, simultaneous=True)) == sp.zeros(4)
        for a, b in itertools.product(range(3), repeat=2)
    )
    checks.append(
        FieldToolCheck(
            name="pi pi N N vertex is symmetric under exchange of the two pions", passed=bose
        )
    )
    sym_block = _iso_block(vt[(0, 0)], E2)
    anti_block = _iso_block(vt[(0, 1)], _P2[2])
    rebuilt = all(
        sp.simplify(
            vt[(a, b)]
            - (spin_iso(sym_block, E2) if a == b else sp.zeros(4))
            - sum(
                (sp.LeviCivita(a, b, c) * spin_iso(anti_block, _P2[c]) for c in range(3)),
                sp.zeros(4),
            )
        )
        == sp.zeros(4)
        for a, b in itertools.product(range(3), repeat=2)
    )
    checks.append(
        FieldToolCheck(
            name="pi pi N N vertex = delta^{ab} A + epsilon^{abc} tau^c B (isospin reconstruction)",
            passed=rebuilt,
        )
    )
    pieces = []
    for blk, iso_tex in ((sym_block, r"\delta^{ab}"), (anti_block, r"\epsilon^{abc}\tau^{c}")):
        s0, sv = _spin_parts(blk)
        if s0 != 0:
            pieces.append(rf"{iso_tex}\left({to_latex(_invariants(s0))}\right)")
        if any(x != 0 for x in sv):
            vec, ok = _vec_latex(
                sv,
                [
                    (r"\boldsymbol{\sigma}\cdot\mathbf{k}_1", k1v),
                    (r"\boldsymbol{\sigma}\cdot\mathbf{k}_2", k2v),
                    (r"\boldsymbol{\sigma}\cdot(\mathbf{k}_1\times\mathbf{k}_2)", cross),
                ],
            )
            checks.append(
                FieldToolCheck(
                    name="spin structure written in sigma.k1, sigma.k2, sigma.(k1 x k2)", passed=ok
                )
            )
            pieces.append(rf"{iso_tex}\,{vec}")
    text = " + ".join(pieces) if pieces else "0"
    text = text.replace("k^{0}_{1}", "k_1^0").replace("k^{0}_{2}", "k_2^0")
    label = (
        "Weinberg-Tomozawa pi pi N N vertex"
        if order == "LO"
        else "pi pi N N vertex from c_1, c_3, c_4"
    )
    rows.append(
        FieldToolRow(
            label=f"{label} (pions (a, k_1), (b, k_2) incoming)",
            latex=rf"V_{{\pi\pi NN}} = {text}",
            condition="k_i^0 energies, bold k_i three-momenta; k_1 . k_2 below is the three-vector product",
        )
    )
    return rows, checks


def vertices(order: str) -> Outcome:
    orders = ["LO"] if order == "LO" else ["LO", "NLO"]
    rows: list[FieldToolRow] = []
    checks: list[FieldToolCheck] = []
    for o in orders:
        r, c = render_vertices(o)
        rows += r
        checks += c
    conds = [
        "heavy-baryon rest frame v = (1,0,0,0), S = (0, sigma/2), metric +---",
        "F normalised to about 92 MeV, U = u^2 = exp(i tau.pi/F)",
        "L^(1) = N^dagger (i D_0 + g_A S.u) N; L^(2) keeps c_1 <chi_+> + c_3 u.u + c_4 [S^mu,S^nu] u_mu u_nu "
        "(c_2 and the 1/M terms are not included)",
    ]
    return Outcome(
        rows=rows,
        checks=checks,
        conditions=conds,
        exact=True,
        message="Vertices derived from the chiral Lagrangian; the one- and two-pion vertices agree in two "
        "parametrisations of U, which is the check.",
    )
