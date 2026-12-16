"""The one-loop QED vertex correction and the anomalous magnetic moment F_2.

Conventions are Peskin and Schroeder's (metric +---, {gamma^mu, gamma^nu} = +2 g^{mu nu}, Feynman gauge, alpha =
e^2 / (4 pi) in Heaviside-Lorentz units, electron charge -|e| with vertex -i e gamma^mu); other pairings are refused,
because the Dirac traces below are written for them. The diagram is

    ubar(p') dGamma^mu u(p) = int d^4k/(2pi)^4 (-i g_{nu rho})/((k-p)^2 - mu^2) ubar(p') (-ie gamma^nu)
                              i(k'-slash + m)/(k'^2 - m^2) gamma^mu i(k-slash + m)/(k^2 - m^2) (-ie gamma^rho) u(p),

with k' = k + q and p' = p + q. Routes, which share no code beyond the input:

* the exact route combines the denominators with Feynman parameters (x for k^2 - m^2, y for k'^2 - m^2, z for the
  photon), shifts the loop momentum, reads the coefficient of (p + p')^mu off Dirac traces projected with the on-shell
  spinor sums, and turns it into F_2 by the Gordon identity; the parameter integral is done exactly where it can be;
* the Dirac algebra is checked with explicit gamma matrices and explicit on-shell spinors (a least-squares fit of the
  sandwiched numerator to gamma^mu, (p + p')^mu and q^mu at random kinematics);
* the prefactor (Feynman rules, Feynman-parameter factor and master formula) is checked against the Wick-rotated
  loop-momentum integral of the scalar triangle, which uses neither Feynman parameters nor the master formula;
* the value is checked by adaptive quadrature over the Feynman-parameter simplex in plain coordinates.

F_2 is ultraviolet- and infrared-finite: it is given with a massless photon and needs no regulator. F_1 is infrared
divergent with a massless photon and is not computed here.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import sympy as sp

from ..field_report import FieldToolCheck, FieldToolRow
from ..latexprint import to_latex
from ..models import Status
from ..quantum.common import Outcome
from ..report_numbers import small_error
from . import algebra
from .conventions import Convention, gammas4, refuse_q, refuse_undeclared
from .loops import _convention, master_closed, require
from .notation import WPoly
from .spinors import solution_basis
from .triangle import _need_four, momentum_space, param_value, read_invariant, read_mass

X, Y, Z = sp.symbols("x y z", nonnegative=True)
T = sp.Symbol("t", nonnegative=True)
M = sp.Symbol("m", positive=True)
Q2 = sp.Symbol("q2", real=True)
Q2_SHOWN = sp.Symbol("q^{2}", real=True)
DELTA = -X * Y * Q2 + (1 - Z) ** 2 * M**2  # photon mass zero


def _row(label: str, latex: str, condition: str | None = None) -> FieldToolRow:
    return FieldToolRow(label=label, latex=latex, condition=condition)


# ------------------------------------------------------------------------------------------ prefactor


def feynman_rule_factor() -> sp.Expr:
    """Product of the factors of the Feynman rules per e^2: photon propagator -i, two vertices (-ie)^2, two electron
    propagators i * i."""
    return sp.expand((-sp.I) * (-sp.I) ** 2 * sp.I * sp.I)


def prefactor() -> sp.Expr:
    """dGamma^mu = prefactor * e^2 * int dF  Lambda^mu / Delta + (terms with l^2): the rules, the factor 2 of the
    three-propagator Feynman parametrisation, and the master integral int d^4l/(2pi)^4 1/(l^2 - Delta)^3 times Delta."""
    dl = sp.Symbol("Dl", positive=True)
    return sp.simplify(feynman_rule_factor() * 2 * master_closed(0, 3, dl, 1, sp.Integer(4)) * dl)


def check_prefactor() -> tuple[bool, float]:
    """With Lambda replaced by 1 the same steps must give the rules times the scalar triangle int d^4k/(2pi)^4
    1/(D_1 D_2 D_3) = (i / 16 pi^2) C_0, and C_0 is computed here as the Wick-rotated loop-momentum integral at a
    Euclidean point (no Feynman parameters, no master formula)."""
    rng = np.random.default_rng(29)
    m2 = [float(v) for v in rng.uniform(0.5, 1.5, size=3)]
    ts = [0.0, *[float(v) for v in rng.uniform(-1, 1, size=2)]]
    s = {(i, j): -((ts[i] - ts[j]) ** 2) for i, j in ((0, 1), (1, 2), (0, 2))}
    # the proposed form: prefactor * int dF 1/Delta, the integral by Gauss-Legendre (param_value returns -int dF/Delta)
    proposed = complex(prefactor()) * (-param_value(3, m2, s, 48))
    reference = complex(feynman_rule_factor()) * 1j / (16 * math.pi**2) * momentum_space(3, m2, ts)
    r = abs(proposed - reference) / abs(reference)
    return bool(r < 1e-8), float(r)


# ------------------------------------------------------------------------------------------ Dirac algebra


def _letter(name: str) -> WPoly:
    return {(("p", name),): sp.S.One}


def _index(name: str) -> WPoly:
    return {(("i", name),): sp.S.One}


def _const(c: sp.Expr) -> WPoly:
    return {(): c}


def _add(*ps: WPoly) -> WPoly:
    out: WPoly = {}
    for p in ps:
        for w, c in p.items():
            out[w] = out.get(w, sp.S.Zero) + c
    return {w: sp.expand(c) for w, c in out.items() if sp.expand(c) != 0}


def _scale(p: WPoly, s: sp.Expr) -> WPoly:
    return {w: c * s for w, c in p.items()}


def _mul(*ps: WPoly) -> WPoly:
    out: WPoly = {(): sp.S.One}
    for p in ps:
        nxt: WPoly = {}
        for w1, c1 in out.items():
            for w2, c2 in p.items():
                nxt[w1 + w2] = nxt.get(w1 + w2, sp.S.Zero) + c1 * c2
        out = {w: sp.expand(c) for w, c in nxt.items() if sp.expand(c) != 0}
    return out


def _slash(a: sp.Expr, b: sp.Expr) -> WPoly:
    """a p-slash + b p'-slash (p' is the letter r)."""
    return _add(_scale(_letter("p"), a), _scale(_letter("r"), b))


def numerator() -> WPoly:
    """Lambda^mu = gamma^nu (K'-slash + m) gamma^mu (K-slash + m) gamma_nu, K = (1-x) p - y p', K' = -x p + (1-y) p'
    (the loop momentum after the shift, at l = 0; the l^2 terms are proportional to gamma^mu and feed F_1 only)."""
    kp = _add(_slash(-X, 1 - Y), _const(M))
    k = _add(_slash(1 - X, -Y), _const(M))
    return _mul(_index("nu"), kp, _index("mu"), k, _index("nu"))


def _contract_mu(word_poly: WPoly, with_: str) -> WPoly:
    """Replace the free gamma^mu by a contraction: 'gamma' keeps it and appends gamma_mu at the end of the trace,
    'P' puts (p + p')-slash in its place, 'q' puts (p' - p)-slash."""
    if with_ == "gamma":
        return word_poly
    sub = _slash(1, 1) if with_ == "P" else _slash(-1, 1)
    out: WPoly = {}
    for w, c in word_poly.items():
        pos = [i for i, it in enumerate(w) if it == ("i", "mu")]
        if len(pos) != 1:
            raise TypeError("internal: one free index mu expected")
        i = pos[0]
        for w2, c2 in sub.items():
            nw = w[:i] + w2 + w[i + 1 :]
            out[nw] = out.get(nw, sp.S.Zero) + c * c2
    return out


def _trace(core: WPoly, with_: str, conv: Convention) -> sp.Expr:
    """tr[(p'-slash + m) core^mu (p-slash + m) X_mu] with dots p.p = p'.p' = m^2, p.p' = m^2 - q^2/2."""
    left = _add(_letter("r"), _const(M))
    right = _add(_letter("p"), _const(M))
    tail = _index("mu") if with_ == "gamma" else _const(sp.S.One)
    poly = _mul(left, _contract_mu(core, with_), right, tail)
    t = algebra.trace_poly(poly, conv, sp.Integer(4), four_dim=True)
    table = {("p", "p"): M**2, ("r", "r"): M**2, ("p", "r"): M**2 - Q2 / 2}
    total = sp.S.Zero
    for atoms, coef in t.items():
        term = coef
        for a in atoms:
            key = (a[1], a[2])
            if a[0] != "dot" or key not in table:
                raise refuse_q(
                    "internal", "an index remained in a contracted trace", Status.NOT_VERIFIED
                )
            term = term * table[key]
        total += term
    return sp.expand(total)


def project(conv: Convention) -> dict[str, sp.Expr]:
    """ubar' Lambda^mu u = ubar' [G_1 gamma^mu + G_2 (p+p')^mu + G_3 q^mu] u, by solving the three traces against the
    same traces of the three structures."""
    xs = ("gamma", "P", "q")
    # gamma^mu is a letter; a vector V^mu times 1 contracts with X_mu to V-slash or to V.X
    mat = sp.zeros(3, 3)
    for j, w in enumerate(xs):
        mat[0, j] = _trace(_index("mu"), w, conv)
    for row, vec in ((1, (1, 1)), (2, (-1, 1))):
        for j, w in enumerate(xs):
            if w == "gamma":
                mat[row, j] = _vector_gamma(vec, conv)
            else:
                mat[row, j] = _vector_vector(vec, (1, 1) if w == "P" else (-1, 1), conv)
    lam = numerator()
    rhs = sp.Matrix([[_trace(lam, w, conv) for w in xs]])
    sol = rhs * mat.inv()
    return {k: sp.factor(sp.simplify(sol[0, i])) for i, k in enumerate(("G_1", "G_2", "G_3"))}


def _dot_vec(a: tuple[int, int], b: tuple[int, int]) -> sp.Expr:
    pp, rr, pr = M**2, M**2, M**2 - Q2 / 2
    return a[0] * b[0] * pp + a[1] * b[1] * rr + (a[0] * b[1] + a[1] * b[0]) * pr


def _vector_gamma(vec: tuple[int, int], conv: Convention) -> sp.Expr:
    """tr[(p'-slash + m)(p-slash + m) V-slash] for V = a p + b p'."""
    left = _add(_letter("r"), _const(M))
    right = _add(_letter("p"), _const(M))
    poly = _mul(left, right, _slash(*vec))
    t = algebra.trace_poly(poly, conv, sp.Integer(4), four_dim=True)
    table = {("p", "p"): M**2, ("r", "r"): M**2, ("p", "r"): M**2 - Q2 / 2}
    total = sp.S.Zero
    for atoms, coef in t.items():
        term = coef
        for a in atoms:
            term = term * table[(a[1], a[2])]
        total += term
    return sp.expand(total)


def _vector_vector(v: tuple[int, int], w: tuple[int, int], conv: Convention) -> sp.Expr:
    """tr[(p'-slash + m)(p-slash + m)] (V.W)."""
    left = _add(_letter("r"), _const(M))
    right = _add(_letter("p"), _const(M))
    t = algebra.trace_poly(_mul(left, right), conv, sp.Integer(4), four_dim=True)
    table = {("p", "p"): M**2, ("r", "r"): M**2, ("p", "r"): M**2 - Q2 / 2}
    total = sp.S.Zero
    for atoms, coef in t.items():
        term = coef
        for a in atoms:
            term = term * table[(a[1], a[2])]
        total += term
    return sp.expand(total * _dot_vec(v, w))


# ------------------------------------------------------------------------------------------ numerical algebra


def _onshell(rng: np.random.Generator, m: float, q2: float) -> tuple[np.ndarray, np.ndarray]:
    """Random p, p' on shell (+---) with (p' - p)^2 = q2 < 0, in a random frame."""
    qq = math.sqrt(-q2)
    # Breit frame: p = (E, -q/2 n), p' = (E, q/2 n)
    e = math.sqrt(m * m + q2 * -0.25)
    n = rng.normal(size=3)
    n /= np.linalg.norm(n)
    p = np.array([e, *(-qq / 2 * n)])
    pp = np.array([e, *(qq / 2 * n)])
    # a random boost
    v = rng.normal(size=3) * 0.3
    beta = float(np.linalg.norm(v))
    if beta > 0.8:
        v *= 0.8 / beta
        beta = 0.8
    g = 1 / math.sqrt(1 - beta * beta)
    nb = v / beta
    lam = np.eye(4)
    lam[0, 0] = g
    lam[0, 1:] = lam[1:, 0] = g * v
    lam[1:, 1:] += (g - 1) * np.outer(nb, nb)
    return lam @ p, lam @ pp


def numeric_g(conv: Convention, m: float, q2: float, x: float, y: float, seed: int) -> np.ndarray:
    """Fit ubar(p') Lambda^mu u(p), with explicit matrices and spinors, to the three structures; returns G_1..G_3."""
    rng = np.random.default_rng(seed)
    gam = gammas4(conv, "dirac")
    eta = conv.metric()
    p, pp = _onshell(rng, m, q2)
    low = eta.diagonal()

    def sl(v: np.ndarray) -> np.ndarray:
        return sum((low[mu] * v[mu] * gam[mu] for mu in range(4)), np.zeros((4, 4), dtype=complex))

    eye = np.eye(4)
    kk = (1 - x) * p - y * pp
    kkp = -x * p + (1 - y) * pp
    us = solution_basis(gam, eta, conv.c, p, m, 1)
    ups = solution_basis(gam, eta, conv.c, pp, m, 1)
    g0 = gam[0]
    rows: list[list[complex]] = []
    vals: list[complex] = []
    for mu in range(4):
        lam = sum(
            (
                low[nu] * gam[nu] @ (sl(kkp) + m * eye) @ gam[mu] @ (sl(kk) + m * eye) @ gam[nu]
                for nu in range(4)
            ),
            np.zeros((4, 4), dtype=complex),
        )
        for a in range(2):
            for b in range(2):
                ubar = ups[:, b].conj() @ g0
                u = us[:, a]
                rows.append(
                    [ubar @ gam[mu] @ u, (p + pp)[mu] * (ubar @ u), (pp - p)[mu] * (ubar @ u)]
                )
                vals.append(ubar @ lam @ u)
    sol, *_ = np.linalg.lstsq(np.array(rows), np.array(vals), rcond=None)
    resid = np.linalg.norm(np.array(rows) @ sol - np.array(vals)) / np.linalg.norm(vals)
    if resid > 1e-10:
        return np.array([np.nan, np.nan, np.nan])
    return np.asarray(sol)


def check_algebra(
    conv: Convention, g: dict[str, sp.Expr], m_val: float | None
) -> tuple[bool, float]:
    rng = np.random.default_rng(41)
    worst, ok = 0.0, True
    fns = {k: sp.lambdify((X, Y, Z, M, Q2), v, "math") for k, v in g.items()}
    for k in range(4):
        m = m_val if m_val is not None else float(rng.uniform(0.6, 1.6))
        q2 = -float(rng.uniform(0.2, 3.0)) * m * m
        x, y = (float(v) for v in rng.dirichlet([1, 1, 1])[:2])
        z = 1 - x - y
        num = numeric_g(conv, m, q2, x, y, 100 + k)
        for i, key in enumerate(("G_1", "G_2", "G_3")):
            want = complex(fns[key](x, y, z, m, q2))
            r = abs(num[i] - want) / max(abs(want), 1.0)
            if not np.isfinite(r):
                return False, float("inf")
            worst, ok = max(worst, r), ok and r < 1e-9
    return ok, worst


# ------------------------------------------------------------------------------------------ F_2


def f2_integrand(g2: sp.Expr) -> sp.Expr:
    """F_2 / alpha = 4 pi * prefactor * int dF (-2 m G_2) / Delta (Gordon: (p+p')^mu = 2 m gamma^mu - i sigma^{mu nu}
    q_nu between on-shell spinors, and F_2 multiplies i sigma^{mu nu} q_nu / (2m))."""
    return sp.simplify(4 * sp.pi * prefactor() * (-2 * M * g2))


def f2_reduced(g2: sp.Expr) -> tuple[sp.Expr, sp.Expr]:
    """The integrand on the simplex with x = (1-z)(1-t), y = (1-z) t (Jacobian 1 - z), integrated exactly over z:
    returns (the t-integrand, F_2(0)/alpha)."""
    coeff = f2_integrand(g2)
    sub = {X: (1 - Z) * (1 - T), Y: (1 - Z) * T}
    integrand = sp.cancel(sp.together((coeff / DELTA).subs(sub) * (1 - Z)))
    in_t = sp.simplify(sp.integrate(integrand, (Z, 0, 1)))
    at_zero = sp.simplify(sp.integrate(in_t.subs(Q2, 0), (T, 0, 1)))
    return in_t, at_zero


def f2_quadrature(g2: sp.Expr, m: float, q2: float) -> float:
    """F_2 / alpha by adaptive quadrature over the simplex in plain coordinates (x = 1 - y - z)."""
    from scipy import integrate

    f = sp.lambdify((X, Y, Z, M, Q2), f2_integrand(g2) / DELTA, "math")

    def h(y: float, z: float) -> float:
        return float(np.real(f(1 - y - z, y, z, m, q2)))

    val, _ = integrate.dblquad(h, 0, 1, 0, lambda z: 1 - z, epsabs=1e-13, epsrel=1e-11)
    return float(val)


def qed_vertex(args: Any) -> Outcome:
    require(
        args,
        "qed_vertex",
        [
            ("signature", args.signature is not None),
            ("loop_dimension", args.loop_dimension is not None),
            ("masses", len(args.masses) == 1),
            ("invariants", len(args.invariants) == 1),
        ],
        detail="one mass (the electron mass m, a number or a declared name) and one invariant (q^2 = (p' - p)^2, "
        "the photon momentum squared, in your signature; 0 for the magnetic moment)",
        hint=(
            "this action takes the photon momentum as `invariants` (not `momentum_squared`)"
            if args.momentum_squared is not None and not args.invariants
            else ""
        ),
    )
    refuse_undeclared(
        [("masses", t) for t in args.masses] + [("invariants", t) for t in args.invariants],
        set(args.scalars),
    )
    conv = _convention(args)
    if conv.signature != "+---" or conv.c != 1:
        raise refuse_q(
            "vertex_convention",
            "the QED vertex is offered in Peskin and Schroeder's conventions only (signature +---, clifford +): the "
            "Feynman rules and Dirac traces are written for them. F_2 itself does not depend on the convention",
            Status.UNSUPPORTED,
        )
    _need_four(args, "F_2")
    declared = set(args.scalars)
    m_in = read_mass(args.masses[0], declared)
    q2_in = read_invariant(args.invariants[0], declared)
    numeric_q2 = q2_in.is_Rational
    if numeric_q2 and m_in.is_Rational and q2_in >= 4 * m_in**2:
        raise refuse_q(
            "delta_not_positive",
            "q^2 >= 4 m^2 is at or above the pair-production threshold: F_2 then has an imaginary part, which is not "
            "checked here. Give q^2 < 4 m^2",
            Status.UNSUPPORTED,
        )
    if numeric_q2 and not m_in.is_Rational and q2_in > 0:
        raise refuse_q(
            "threshold_undecided",
            "a positive numeric q^2 with a symbolic mass: whether q^2 < 4 m^2 is not decided; give the mass as a number "
            "or q^2 in units of m^2 (for example m^2 or -2 m^2)",
            Status.UNSUPPORTED,
        )
    out = Outcome(exact=False)
    g = project(conv)
    in_t, at_zero = f2_reduced(g["G_2"])
    out.rows.append(
        _row(
            "Vertex",
            r"\bar u(p')\,\delta\Gamma^\mu u(p) = -i e^2\!\int\!\frac{d^4k}{(2\pi)^4}\,"
            r"\frac{\bar u(p')\gamma^\nu(\cancel{k}'+m)\gamma^\mu(\cancel{k}+m)\gamma_\nu u(p)}"
            r"{((k-p)^2+i\varepsilon)(k'^2-m^2+i\varepsilon)(k^2-m^2+i\varepsilon)},\quad k' = k+q",
            "Feynman gauge, massless photon; Peskin and Schroeder's conventions (+---, {gamma, gamma} = +2g, vertex "
            "-i e gamma^mu, alpha = e^2/4 pi); Gamma^mu = gamma^mu F_1(q^2) + i sigma^{mu nu} q_nu F_2(q^2)/(2m)",
        )
    )
    out.rows.append(
        _row(
            "Feynman parameters",
            r"\Delta = -xy\,q^2 + (1-z)^2 m^2,\quad \ell = k + yq - zp",
            "x for k^2 - m^2, y for k'^2 - m^2, z for the photon, x + y + z = 1; Delta with p^2 = p'^2 = m^2",
        )
    )
    out.rows.append(
        _row(
            "Numerator",
            rf"\bar u'\Lambda^\mu u = \bar u'\left[G_1\gamma^\mu + G_2 (p+p')^\mu + G_3 q^\mu\right]u,\quad "
            rf"G_2 = {to_latex(sp.factor(g['G_2'].subs(X, 1 - Y - Z)))}",
            "Lambda^mu = gamma^nu (K'-slash + m) gamma^mu (K-slash + m) gamma_nu at l = 0, K = (1-x)p - y p', "
            "K' = -x p + (1-y) p'; read off with on-shell traces (the l^2 terms are proportional to gamma^mu and "
            "feed F_1 only)",
        )
    )
    pref = 4 * sp.pi * prefactor()
    out.rows.append(
        _row(
            "Prefactor",
            rf"\delta\Gamma^\mu \supset {to_latex(pref)}\,\alpha\int dF\,\frac{{\Lambda^\mu}}{{\Delta}}",
            "the Feynman-rule factors, the 2 of the three-propagator parametrisation and the master integral "
            "int d^4l/(2 pi)^4 (l^2 - Delta)^-3 = -i/(32 pi^2 Delta)",
        )
    )
    out.rows.append(
        _row(
            "F_2",
            rf"F_2(q^2) = \frac{{\alpha}}{{2\pi}}\int_0^1 dt\,{to_latex(sp.simplify(in_t * 2 * sp.pi).subs(Q2, Q2_SHOWN))},"
            r"\qquad x = (1-z)(1-t),\ y = (1-z)t",
            "the z integral done exactly; (p + p')^mu = 2m gamma^mu - i sigma^{mu nu} q_nu (Gordon) gives "
            "F_2 = (alpha/4 pi) int dF 2m G_2 / Delta; ultraviolet- and infrared-finite",
        )
    )
    out.rows.append(
        _row(
            "Anomalous magnetic moment",
            rf"F_2(0) = {to_latex(at_zero)}\,\alpha",
            "the Feynman-parameter integral done exactly by the computer algebra at q^2 = 0; g - 2 = 2 F_2(0)",
        )
    )
    ok_p, rp = check_prefactor()
    out.checks.append(
        FieldToolCheck(
            name="numerical: the prefactor with Lambda replaced by 1 against the Feynman-rule factors times the scalar "
            "triangle computed as a Wick-rotated loop-momentum integral (no Feynman parameters, no master formula); "
            f"relative difference {small_error(rp)}",
            passed=ok_p,
        )
    )
    m_val = float(m_in) if m_in.is_Rational else None
    ok_a, ra = check_algebra(conv, g, m_val)
    out.checks.append(
        FieldToolCheck(
            name="numerical: G_1, G_2, G_3 against a least-squares fit of ubar(p') Lambda^mu u(p) with explicit Dirac "
            "matrices and on-shell spinors, four random Feynman-parameter points and spacelike kinematics; worst "
            f"relative difference {small_error(ra)}",
            passed=ok_a,
        )
    )
    # value checks: q^2 = 0 always, and the user's q^2 when it is a number
    mm = m_val if m_val is not None else 1.0
    t_fn = sp.lambdify((T, M, Q2), in_t, "math")
    points = [0.0]
    if numeric_q2 and q2_in != 0:
        if m_in.is_Rational:
            points.append(float(q2_in))
    elif not numeric_q2:
        ratio = sp.simplify(q2_in / m_in**2)
        if ratio.is_Rational:
            if ratio >= 4:
                raise refuse_q(
                    "delta_not_positive",
                    "q^2 >= 4 m^2 is at or above the pair-production threshold: F_2 then has an imaginary part, "
                    "which is not checked here",
                    Status.UNSUPPORTED,
                )
            points.append(float(ratio) * mm * mm)
    from scipy import integrate

    worst, ok_v = 0.0, True
    values: list[tuple[float, float]] = []
    for q2 in points:
        if q2 == 0:
            exact = float(sp.N(at_zero))
        else:
            exact = float(integrate.quad(t_fn, 0, 1, args=(mm, q2), epsabs=1e-14, epsrel=1e-12)[0])
        quad = f2_quadrature(g["G_2"], mm, q2)
        r = abs(exact - quad) / abs(quad)
        worst, ok_v = max(worst, r), ok_v and r < 1e-8
        values.append((q2, exact))
    out.checks.append(
        FieldToolCheck(
            name="numerical: F_2/alpha (the exact z integral, then the t integral) against adaptive quadrature of "
            "-2m G_2 / Delta times the prefactor over the simplex in the plain parameters, at q^2 = 0"
            + (" and at your q^2" if len(points) > 1 else "")
            + f"; worst relative difference {small_error(worst)}",
            passed=ok_v,
        )
    )
    if len(values) > 1:
        q2v, val = values[1]
        out.rows.append(
            _row(
                "Value at your q^2",
                rf"F_2 = {val * 2 * math.pi:.12g}\,\frac{{\alpha}}{{2\pi}}",
                f"at q^2/m^2 = {q2v / (mm * mm):.12g}; checked numerically",
            )
        )
    out.conditions += [
        "Feynman gauge and a massless photon; F_2 is gauge invariant and needs no infrared regulator. F_1 is infrared "
        "divergent with a massless photon and is not computed: a photon mass or another regulator would be your choice.",
        "One loop, order alpha; the Wick rotation is a premise of the master formula and of the momentum-space check.",
    ]
    out.message = (
        "Computed by an exact route (Feynman parameters, Dirac traces, exact parameter integral) and checked "
        "numerically by independent routes; F_2(0) = alpha/(2 pi) comes out of the integral, it is not typed in."
    )
    return out
