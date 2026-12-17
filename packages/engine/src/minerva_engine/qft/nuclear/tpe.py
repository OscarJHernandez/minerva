"""Two-pion exchange between two nucleons, static (heavy-baryon) limit, at NLO and NNLO.

Route 1 (closed forms) gives the non-polynomial parts of the potentials in dimensional regularisation in terms of
L(q) = (w/q) ln((w+q)/(2m)) and A(q) = arctan(q/(2m))/(2q), w = sqrt(4m^2 + q^2) (Kaiser, Brockmann and Weise,
Nucl. Phys. A 625 (1997) 758; Epelbaum, Prog. Part. Nucl. Phys. 57 (2006) 654, section 3), written in the operator
basis V = V_C + tau1.tau2 W_C + [V_S + tau1.tau2 W_S] sigma1.sigma2 + [V_T + tau1.tau2 W_T] (sigma1.q)(sigma2.q).

Route 2 derives the same functions from the vertices that `chiral` derived from the Lagrangian: each diagram (planar and
crossed box, the two triangles, the football; at NNLO the two triangles with one c_i vertex) is built as a product of
explicit 4 x 4 spin-isospin matrices of each nucleon, projected on the operator basis exactly, the energy integral is
done exactly by residues at the pion poles (the planar box keeps only the pion poles: the nucleon pole is the iterated
one-pion exchange, which is not part of the potential), and the remaining three-dimensional loop integral is evaluated
numerically after taking three derivatives with respect to q^2 (forward-mode Taylor arithmetic, no finite
differences). Three derivatives remove every polynomial in q^2 of degree <= 2, i.e. exactly the contact-term
ambiguity, so the comparison checks the whole non-polynomial part, separately for every coupling monomial.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from functools import cache

import numpy as np
import sympy as sp
from scipy.special import roots_legendre

from ...field_report import FieldToolCheck, FieldToolRow
from ...latexprint import to_latex
from . import chiral, jets
from .chiral import C1, C3, C4, GA, MPI, F
from .report import gap_label

Q = sp.Symbol("q", positive=True)
L0 = sp.Symbol("l_0", real=True)
LV = sp.Matrix(sp.symbols("l_x l_y l_z", real=True))
W1, W2 = sp.symbols("omega_1 omega_2", positive=True)
LL, CC, RHO = sp.symbols("l c rho", positive=True)
MU = sp.Symbol("mu", positive=True)
R = sp.Symbol("r", positive=True)

QV = sp.Matrix([0, 0, Q])
L1 = QV / 2 + LV  # pion 1 three-momentum, from nucleon 2 to nucleon 1, energy +l_0
L2 = QV / 2 - LV  # pion 2, energy -l_0
P1: chiral.Momentum = (L0, L1)
P2: chiral.Momentum = (-L0, L2)
M1: chiral.Momentum = (-L0, -L1)
M2: chiral.Momentum = (L0, -L2)

W = sp.sqrt(4 * MPI**2 + Q**2)
LFUN = sp.Function("L")
AFUN = sp.Function("A")


def l_of(q: sp.Expr) -> sp.Expr:
    w = sp.sqrt(4 * MPI**2 + q**2)
    return w / q * sp.log((w + q) / (2 * MPI))


def a_of(q: sp.Expr) -> sp.Expr:
    return sp.atan(q / (2 * MPI)) / (2 * q)


STRUCTURES = ("V_C", "W_C", "V_S", "W_S", "V_T", "W_T")

# Closed forms: structure -> list of (coefficient, bracket, 'L' or 'A'); the prefactor is coefficient * bracket.
# Dimensional regularisation, polynomial terms dropped.
CLOSED: dict[str, dict[str, list[tuple[sp.Expr, sp.Expr, str]]]] = {
    "NLO": {
        "W_C": [
            (
                -1 / (384 * sp.pi**2 * F**4),
                4 * MPI**2 * (5 * GA**4 - 4 * GA**2 - 1)
                + Q**2 * (23 * GA**4 - 10 * GA**2 - 1)
                + 48 * GA**4 * MPI**4 / W**2,
                "L",
            )
        ],
        "V_T": [(-3 * GA**4 / (64 * sp.pi**2 * F**4), sp.Integer(1), "L")],
        "V_S": [(3 * GA**4 / (64 * sp.pi**2 * F**4), Q**2, "L")],
    },
    "NNLO": {
        "V_C": [
            (
                -3 * GA**2 / (16 * sp.pi * F**4),
                (2 * MPI**2 * (2 * C1 - C3) - C3 * Q**2) * (2 * MPI**2 + Q**2),
                "A",
            )
        ],
        "W_T": [(-(GA**2) * C4 / (32 * sp.pi * F**4), 4 * MPI**2 + Q**2, "A")],
        "W_S": [(GA**2 * C4 / (32 * sp.pi * F**4), Q**2 * (4 * MPI**2 + Q**2), "A")],
    },
}


def closed_expr(order: str, structure: str) -> sp.Expr:
    total = sp.Integer(0)
    for coef, bracket, fn in CLOSED[order].get(structure, []):
        total += coef * bracket * (l_of(Q) if fn == "L" else a_of(Q))
    return total


def closed_latex(order: str, structure: str) -> str:
    parts = []
    for coef, bracket, fn in CLOSED[order].get(structure, []):
        func = "L(q)" if fn == "L" else "A(q)"
        brack = "" if bracket == 1 else rf"\left[{to_latex(bracket)}\right]"
        parts.append(rf"{to_latex(coef)}\,{brack}\,{func}")
    return " + ".join(parts) if parts else "0"


def spectral_latex(rho: sp.Expr) -> str:
    """Write rho as (rational part) * sqrt(mu^2 - 4 m^2)^(+-1) when it has a square root, else factored."""
    if not any(p.exp in (sp.S.Half, -sp.S.Half) for p in rho.atoms(sp.Pow)):
        return to_latex(sp.factor(rho))
    sq = sp.sqrt(MU**2 - 4 * MPI**2)
    for power, text in ((1, r"\sqrt{\mu^2-4m_\pi^2}"), (-1, r"\frac{1}{\sqrt{\mu^2-4m_\pi^2}}")):
        core = sp.factor(sp.simplify(rho / sq**power))
        if not any(p.exp in (sp.S.Half, -sp.S.Half) for p in core.atoms(sp.Pow)):
            return rf"{to_latex(core)}\,{text}"
    return to_latex(sp.factor(rho))


# --------------------------------------------------------------------------------------------- route 2: diagrams
@dataclass(frozen=True)
class Diagram:
    name: str
    order: str
    props: tuple[int, ...]  # signs s of the static propagators i/(s l_0 + i eps)
    symmetry: sp.Expr


def _pauli_coeffs(x: sp.Matrix) -> list[list[sp.Expr]]:
    """x = (1/4) sum_{A,B} c[A][B] sigma_B (x) tau_A on one nucleon (spin (x) isospin)."""
    pa = chiral._P2
    basis = [chiral.E2, *pa]
    out = []
    for a in range(4):
        row = []
        for b in range(4):
            row.append(sp.expand((chiral.spin_iso(basis[b], basis[a]) * x).trace()))
        out.append(row)
    return out


def _diagram_terms(order: str) -> list[tuple[Diagram, sp.Matrix, sp.Matrix]]:
    """(diagram, X1, X2) summed over the pion isospin labels; X_i acts on nucleon i, later vertex on the left."""
    out = []
    lo, nlo = "LO", "NLO"
    for a, b in itertools.product(range(3), repeat=2):
        n1_abs = chiral.pinn(b, P2) * chiral.pinn(
            a, P1
        )  # nucleon 1 absorbs pion a (l1), then b (l2)
        if order == "NLO":
            out.append(
                (
                    Diagram("planar box", "NLO", (1, -1), sp.Integer(1)),
                    n1_abs,
                    chiral.pinn(b, M2) * chiral.pinn(a, M1),
                )
            )
            out.append(
                (
                    Diagram("crossed box", "NLO", (1, 1), sp.Integer(1)),
                    n1_abs,
                    chiral.pinn(a, M1) * chiral.pinn(b, M2),
                )
            )
            wt1 = chiral.pipinn(lo, a, P1, b, P2)
            wt2 = chiral.pipinn(lo, a, M1, b, M2)
            out.append(
                (
                    Diagram("triangle", "NLO", (-1,), sp.Integer(1)),
                    wt1,
                    chiral.pinn(b, M2) * chiral.pinn(a, M1),
                )
            )
            out.append((Diagram("triangle", "NLO", (1,), sp.Integer(1)), n1_abs, wt2))
            out.append((Diagram("football", "NLO", (), sp.Rational(1, 2)), wt1, wt2))
        else:
            ci1 = chiral.pipinn(nlo, a, P1, b, P2)
            ci2 = chiral.pipinn(nlo, a, M1, b, M2)
            out.append(
                (
                    Diagram("triangle with c_i", "NNLO", (-1,), sp.Integer(1)),
                    ci1,
                    chiral.pinn(b, M2) * chiral.pinn(a, M1),
                )
            )
            out.append((Diagram("triangle with c_i", "NNLO", (1,), sp.Integer(1)), n1_abs, ci2))
    return out


def l0_integral(num: sp.Expr, props: tuple[int, ...]) -> sp.Expr:
    """int dl0/(2 pi) num(l0) prod_s 1/(s l0 + i eps) / ((l0^2 - w1^2 + i eps)(l0^2 - w2^2 + i eps)), by residues at
    the pion poles in the half-plane free of static poles (both half-planes hold one: the upper one, pion poles only)."""
    poly = sp.Poly(sp.expand(num), L0)
    if poly.is_zero:
        return sp.Integer(0)
    has_up = any(s == -1 for s in props)
    has_down = any(s == 1 for s in props)
    upper = not (has_up and not has_down)
    poles = [-W1, -W2] if upper else [W1, W2]
    total = sp.Integer(0)
    for p in poles:
        other = W2 if p in (W1, -W1) else W1
        f = poly.as_expr().subs(L0, p)
        for s in props:
            f = f / (s * p)
        total += f / (2 * p) / (p**2 - other**2)
    total = sp.cancel(sp.together(total))
    return sp.I * total if upper else -sp.I * total


def _phi_average(e: sp.Expr) -> sp.Expr:
    lx, ly = LV[0], LV[1]
    out = sp.Integer(0)
    poly = sp.Poly(sp.expand(e), lx, ly)
    for (i, j), coeff in poly.terms():
        if i % 2 or j % 2:
            continue
        out += (
            coeff
            * sp.factorial2(i - 1)
            * sp.factorial2(j - 1)
            / sp.factorial2(i + j)
            * RHO ** (i + j)
        )
    return out


@dataclass
class Route2:
    """Per structure: the integrand of d^3l/(2pi)^3 after the energy integral and the azimuthal average, and the
    exact checks that no other operator structure survives."""

    integrands: dict[str, sp.Expr]
    extra_zero: bool
    isotropic: bool
    kernels: dict[str, sp.Expr]


@cache
def route2(order: str) -> Route2:
    acc: dict[tuple[int, int, int, int], sp.Expr] = {}
    kernels: dict[str, sp.Expr] = {}
    for diag, x1, x2 in _diagram_terms(order):
        c1 = _pauli_coeffs(x1)
        c2 = _pauli_coeffs(x2)
        factor = diag.symmetry * sp.I ** (len(diag.props) + 2) / 16
        for a1, b1, a2, b2 in itertools.product(range(4), repeat=4):
            v1, v2 = c1[a1][b1], c2[a2][b2]
            if v1 == 0 or v2 == 0:
                continue
            num = sp.expand(v1 * v2)
            key = (a1, b1, a2, b2)
            acc[key] = acc.get(key, sp.Integer(0)) + factor * l0_integral(num, diag.props)
        if diag.name not in kernels:
            numerator = {"football": L0**2, "triangle": L0}.get(diag.name, sp.Integer(1))
            kernels[diag.name] = l0_integral(numerator, diag.props)
    # V = -M, i M = (the products above); so V = i * (i M)... M = (iM)/i, V = -(iM)/i = i (iM)
    avg = {k: _phi_average(sp.I * v) for k, v in acc.items()}

    def get(k: tuple[int, int, int, int]) -> sp.Expr:
        return sp.expand(avg.get(k, sp.Integer(0)))

    integrands: dict[str, sp.Expr] = {}
    integrands["V_C"] = get((0, 0, 0, 0))
    integrands["W_C"] = get((1, 0, 1, 0))
    integrands["V_S"] = get((0, 1, 0, 1))
    integrands["W_S"] = get((1, 1, 1, 1))
    integrands["V_T"] = sp.expand((get((0, 3, 0, 3)) - get((0, 1, 0, 1))) / Q**2)
    integrands["W_T"] = sp.expand((get((1, 3, 1, 3)) - get((1, 1, 1, 1))) / Q**2)
    # exact structure checks: isospin and spin isotropy, nothing else
    iso_ok = all(
        sp.simplify(get((c, b, c, d)) - get((1, b, 1, d))) == 0
        for c in (2, 3)
        for b in range(4)
        for d in range(4)
    )
    spin_ok = all(sp.simplify(get((a, 2, a, 2)) - get((a, 1, a, 1))) == 0 for a in (0, 1))
    allowed = {
        (0, 0, 0, 0),
        *((c, 0, c, 0) for c in (1, 2, 3)),
        *((0, s, 0, s) for s in (1, 2, 3)),
        *((c, s, c, s) for c in (1, 2, 3) for s in (1, 2, 3)),
    }
    others = [k for k in avg if k not in allowed and sp.simplify(avg[k]) != 0]
    return Route2(integrands, extra_zero=not others, isotropic=iso_ok and spin_ok, kernels=kernels)


def _monomials(expr: sp.Expr) -> dict[sp.Expr, sp.Expr]:
    """Split by coupling monomial (g_A, c_i): every monomial is compared separately."""
    poly = sp.Poly(sp.expand(expr), GA, C1, C3, C4)
    return {GA**i * C1**j * C3**k * C4**n: c for (i, j, k, n), c in poly.terms() if c != 0}


_X, _WX = roots_legendre(24)
_EDGES = np.linspace(0.0, 1.0, 41)
_C_BREAKS = np.array([-1, -0.3, -0.1, -0.03, -0.01, -0.003, -0.001, 0.0])
_C_BREAKS = np.concatenate([_C_BREAKS, -_C_BREAKS[::-1][1:]])
_CN = np.concatenate([(b - a) / 2 * _X + (a + b) / 2 for a, b in itertools.pairwise(_C_BREAKS)])
_CW = np.concatenate([(b - a) / 2 * _WX for a, b in itertools.pairwise(_C_BREAKS)])


def _numeric_third_derivative(integrand: sp.Expr, q0: float) -> float:
    """d^3/d(q^2)^3 of int d^3l/(2pi)^3 integrand, m = F = 1, by Gauss-Legendre in |l| (mapped) and cos(theta)."""
    w1 = sp.sqrt(LL**2 + Q**2 / 4 + LL * Q * CC + 1)
    w2 = sp.sqrt(LL**2 + Q**2 / 4 - LL * Q * CC + 1)
    e = integrand.subs({RHO: LL * sp.sqrt(1 - CC**2), LV[2]: LL * CC}).subs(
        {W1: w1, W2: w2, MPI: 1, F: 1}
    )
    e = e * LL**2 / (4 * sp.pi**2)  # d^3l/(2pi)^3 = l^2 dl dc dphi/(2pi)^3, azimuth done
    fn = sp.lambdify((LL, CC, Q), e, modules=[jets.MODULE, "numpy"], cse=True)
    qjet = jets.jsqrt(jets.Jet([q0 * q0, 1.0, 0.0, 0.0]))
    total = 0.0
    for a, b in itertools.pairwise(_EDGES):
        t = (b - a) / 2 * _X + (a + b) / 2
        wt = (b - a) / 2 * _WX
        lval = t / (1 - t)
        jac = 1 / (1 - t) ** 2
        val = fn(lval[None, :], _CN[:, None], qjet)
        d3 = val.derivative(3) if isinstance(val, jets.Jet) else 0.0
        total += float(np.sum(_CW[:, None] * (wt * jac)[None, :] * d3))
    return total


def _closed_third_derivative(expr: sp.Expr, q0: float) -> float:
    s = sp.Symbol("s", positive=True)
    e = expr.subs({MPI: 1, F: 1}).subs(Q, sp.sqrt(s))
    return float(sp.diff(e, s, 3).subs(s, q0 * q0).evalf(30))


MOMENTA = (1.3, 2.1, 3.7)  # in units of m_pi
TOLERANCE = 1e-7  # worst observed gap 3.6e-8 (NNLO V_C, c_3); a 1e-6 coefficient error must fail


def compare(order: str) -> list[FieldToolCheck]:
    r2 = route2(order)
    checks = [
        FieldToolCheck(
            name="isospin and spin structures of every diagram sum are isotropic (exact)",
            passed=r2.isotropic,
        ),
        FieldToolCheck(
            name="no operator structure outside 1, tau1.tau2, sigma1.sigma2, (sigma1.q)(sigma2.q) (exact)",
            passed=r2.extra_zero,
        ),
    ]
    for structure in STRUCTURES:
        closed = _monomials(closed_expr(order, structure))
        derived = _monomials(r2.integrands[structure])
        keys = set(closed) | set(derived)
        if not keys:
            continue
        for mono in sorted(keys, key=str):
            worst = 0.0
            for q0 in MOMENTA:
                num = _numeric_third_derivative(derived.get(mono, sp.Integer(0)), q0)
                ref = _closed_third_derivative(closed.get(mono, sp.Integer(0)), q0)
                scale = max(abs(ref), abs(num), 1e-300)
                worst = max(worst, abs(num - ref) / scale)
            checks.append(
                FieldToolCheck(
                    name=f"{structure}, coefficient of {mono}: d^3/d(q^2)^3 of the closed form vs the loop integral from "
                    f"the derived vertices at q/m_pi = {', '.join(map(str, MOMENTA))} ({gap_label(worst)})",
                    passed=worst < TOLERANCE,
                )
            )
    return checks


# ------------------------------------------------------------------------------------ spectral functions, r-space
def spectral(order: str, structure: str) -> sp.Expr:
    """Im V(q = 0+ - i mu) for mu > 2m: the prefactors are polynomials (or 1/w^2) in q^2, real at q^2 = -mu^2, and
    Im L = -(pi/2) sqrt(mu^2 - 4m^2)/mu, Im A = +pi/(4 mu)."""
    total = sp.Integer(0)
    for coef, bracket, fn in CLOSED[order].get(structure, []):
        p = (coef * bracket).subs(Q, sp.I * MU)
        p = sp.simplify(p.subs(sp.sqrt(4 * MPI**2 - MU**2) ** 2, 4 * MPI**2 - MU**2))
        im = -sp.pi / 2 * sp.sqrt(MU**2 - 4 * MPI**2) / MU if fn == "L" else sp.pi / (4 * MU)
        total += p * im
    return sp.simplify(total)


def check_spectral(order: str) -> list[FieldToolCheck]:
    import mpmath as mp

    checks = []
    mp.mp.dps = 40
    vals = {
        GA: sp.Rational(13, 10),
        C1: sp.Rational(-11, 100),
        C3: sp.Rational(-65, 100),
        C4: sp.Rational(47, 100),
        MPI: 1,
        F: 1,
    }
    for structure in STRUCTURES:
        if structure not in CLOSED[order]:
            continue
        rho = sp.lambdify(MU, spectral(order, structure).subs(vals), "mpmath")
        v = sp.lambdify(Q, closed_expr(order, structure).subs(vals), "mpmath")
        worst = mp.mpf(0)
        for mu in (mp.mpf("2.3"), mp.mpf("3.1"), mp.mpf("5.7")):
            direct = mp.im(v(mp.mpf("1e-25") - 1j * mu))
            worst = max(worst, abs(direct - rho(mu)) / abs(rho(mu)))
        checks.append(
            FieldToolCheck(
                name=f"spectral function of {structure}: the stated Im V(0+ - i mu) vs the closed form continued to q = 0+ - i mu "
                f"at 40 digits ({gap_label(worst)})",
                passed=worst < 1e-15,
            )
        )
    return checks


@dataclass(frozen=True)
class Kernel:
    label: str
    latex: str


def kernel_rows(order: str) -> list[FieldToolRow]:
    rows = []
    r2 = route2(order)
    for name, k in r2.kernels.items():
        what = {
            "planar box": r"\frac{1}{(l_0+i\epsilon)(-l_0+i\epsilon)}",
            "crossed box": r"\frac{1}{(l_0+i\epsilon)^2}",
            "triangle": r"\frac{l_0}{-l_0+i\epsilon}",
            "football": "l_0^2",
            "triangle with c_i": r"\frac{1}{-l_0+i\epsilon}",
        }[name]
        rows.append(
            FieldToolRow(
                label=f"energy integral of the {name} (exact, by residues)",
                latex=rf"\int\frac{{dl_0}}{{2\pi}}\,\frac{{{what}}}{{(l_0^2-\omega_1^2)(l_0^2-\omega_2^2)}} = {to_latex(sp.factor(k))}",
                condition="omega_i = sqrt(l_i^2 + m_pi^2); planar box: pion poles only (the nucleon pole is the iterated "
                "one-pion exchange)"
                if name == "planar box"
                else "omega_i = sqrt(l_i^2 + m_pi^2)",
            )
        )
    return rows


# ------------------------------------------------------------------------------------------------- coordinate space
T_SQRT = sp.Symbol("T_s", positive=True)


def _laplace_closed(weight: sp.Expr) -> sp.Expr | None:
    """int_{2m}^oo dmu exp(-mu r) weight(mu), in closed form when weight = P(mu) S(mu) with P a polynomial and S one of
    sqrt(mu^2 - 4m^2), 1/sqrt(mu^2 - 4m^2), 1: then mu^k is (-d/dr)^k of (2m/r) K_1(2mr), K_0(2mr) or exp(-2mr)/r."""
    sq = sp.sqrt(MU**2 - 4 * MPI**2)
    e = sp.expand(sp.simplify(weight).subs(sq, T_SQRT))
    for kind, factor in (("isqrt", T_SQRT), ("sqrt", 1 / T_SQRT), ("plain", sp.Integer(1))):
        cand = sp.expand(sp.cancel(sp.expand(e * factor).subs(T_SQRT**2, MU**2 - 4 * MPI**2)))
        cand = sp.expand(cand.subs(T_SQRT**2, MU**2 - 4 * MPI**2))
        if cand.has(T_SQRT) or not cand.is_polynomial(MU):
            continue
        base = {
            "isqrt": sp.besselk(0, 2 * MPI * R),
            "sqrt": 2 * MPI / R * sp.besselk(1, 2 * MPI * R),
            "plain": sp.exp(-2 * MPI * R) / R,
        }[kind]
        out = sp.Integer(0)
        for (k,), coeff in sp.Poly(cand, MU).terms():
            out += coeff * (-1) ** k * sp.diff(base, R, k)
        return sp.simplify(out)
    return None


RSPACE_LABELS = {
    "V_C": ("central", r"\tilde{V}_{C}"),
    "W_C": ("central, times tau1.tau2", r"\tilde{W}_{C}"),
    "V_sigma": ("sigma1.sigma2", r"\tilde{V}_{\sigma}"),
    "W_sigma": ("sigma1.sigma2 tau1.tau2", r"\tilde{W}_{\sigma}"),
    "V_S12": ("tensor S_12(r)", r"\tilde{V}_{T}"),
    "W_S12": ("tensor S_12(r) tau1.tau2", r"\tilde{W}_{T}"),
}


def rspace_weights(order: str) -> dict[str, sp.Expr]:
    """mu-weights w(mu, r) with V(r) = int_{2m}^oo dmu exp(-mu r) w for each coordinate-space structure, from the
    spectral functions: central (1/(2 pi^2 r)) mu rho_C; sigma1.sigma2 (1/(2 pi^2 r)) mu (rho_S - mu^2 rho_T/3);
    S_12(r): -(1/(6 pi^2 r)) mu^3 rho_T (1 + 3/(mu r) + 3/(mu r)^2)."""
    rho = {s: spectral(order, s) for s in STRUCTURES if s in CLOSED[order]}
    zero = sp.Integer(0)
    out: dict[str, sp.Expr] = {}
    for iso in ("V", "W"):
        c, s_, t_ = rho.get(f"{iso}_C", zero), rho.get(f"{iso}_S", zero), rho.get(f"{iso}_T", zero)
        if c != 0:
            out[f"{iso}_C"] = MU * c / (2 * sp.pi**2 * R)
        if s_ != 0 or t_ != 0:
            out[f"{iso}_sigma"] = MU * (s_ - MU**2 * t_ / 3) / (2 * sp.pi**2 * R)
        if t_ != 0:
            out[f"{iso}_S12"] = -(MU**3 * t_ * (1 + 3 / (MU * R) + 3 / (MU * R) ** 2)) / (
                6 * sp.pi**2 * R
            )
    return out


SAMPLE = {
    GA: sp.Rational(13, 10),
    C1: sp.Rational(-11, 100),
    C3: sp.Rational(-65, 100),
    C4: sp.Rational(47, 100),
    MPI: 1,
    F: 1,
}


def coordinate_space(
    order: str,
) -> tuple[list[FieldToolRow], list[FieldToolCheck], dict[str, sp.Expr]]:
    """V(r) for r > 0 in Bessel functions, each checked against the numerical spectral integral."""
    import mpmath as mp

    rows: list[FieldToolRow] = []
    checks: list[FieldToolCheck] = []
    closed_forms: dict[str, sp.Expr] = {}
    mp.mp.dps = 30
    for key, weight in rspace_weights(order).items():
        label, symbol = RSPACE_LABELS[key]
        closed = _laplace_closed(weight)
        if closed is None:
            checks.append(
                FieldToolCheck(
                    name=f"{label}: no closed form in Bessel functions was found", passed=False
                )
            )
            continue
        w_num = sp.lambdify((MU, R), weight.subs(SAMPLE), "mpmath")
        f_cl = sp.lambdify(R, closed.subs(SAMPLE), "mpmath")
        worst = mp.mpf(0)
        for rv in (mp.mpf("0.7"), mp.mpf("1.4"), mp.mpf("2.9")):
            num = mp.quad(
                lambda mu, rv=rv, w_num=w_num: mp.exp(-mu * rv) * w_num(mu, rv), [2, 3, 8, mp.inf]
            )
            ref = f_cl(rv)
            worst = max(worst, abs(num - ref) / max(abs(ref), mp.mpf("1e-40")))
        checks.append(
            FieldToolCheck(
                name=f"{label}: Bessel-function closed form vs numerical spectral integral at m_pi r = 0.7, 1.4, 2.9 "
                f"({gap_label(worst)})",
                passed=worst < 1e-12,
            )
        )
        closed_forms[key] = closed
        rows.append(
            FieldToolRow(
                label=f"Spectral transform of {label}",
                latex=rf"{symbol}(r)=\int_{{2m_\pi}}^\infty d\mu\, e^{{-\mu r}}\left[{to_latex(sp.factor(weight))}\right]",
                condition="r > 0. Spectral densities are for the potential at q = 0+ - i mu. Polynomial contact terms are omitted.",
            )
        )
        rows.append(
            FieldToolRow(
                label=f"coordinate space, {label} (r > 0)",
                latex=rf"{symbol}(r) = {to_latex(sp.simplify(closed))}",
                condition="r > 0 only: terms at r = 0 (contact terms) are not determined",
            )
        )
    return rows, checks, closed_forms
