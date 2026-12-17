"""One-pion exchange between two nucleons, static limit, from the derived pi N N vertex.

Momentum space: the vertices of `chiral` give V(q) = (sum_a X1^a (x) X2^a)/(q^2 + m^2) exactly; its projection on the
operator basis is compared, entry by entry and exactly, with the closed form -(g_A/2F)^2 tau1.tau2 (sigma1.q)(sigma2.q)/
(q^2 + m^2). Coordinate space (r > 0): the Fourier transform is -C sigma_i sigma_j d_i d_j Y(r), Y = exp(-m r)/(4 pi r),
derived exactly by differentiating Y; the trace part of d_i d_j Y gives the contact term through del^2 Y = m^2 Y - delta.
It is checked by numerical Hankel transforms of the momentum-space parts (j_0 and j_2, oscillatory quadrature).
"""

from __future__ import annotations

import itertools

import mpmath as mp
import sympy as sp

from ...field_report import FieldToolCheck, FieldToolRow
from ...latexprint import to_latex
from . import chiral, pauli, tpe
from .chiral import GA, MPI, F
from .report import gap_label

QX, QY, QZ = sp.symbols("q_x q_y q_z", real=True)
QVEC = sp.Matrix([QX, QY, QZ])
Q2 = QX**2 + QY**2 + QZ**2
X, Y, Z = sp.symbols("x y z", real=True)
R = tpe.R
PREF = (GA / (2 * F)) ** 2


def momentum_space() -> tuple[list[FieldToolRow], list[FieldToolCheck]]:
    acc: dict[tuple[int, int, int, int], sp.Expr] = {}
    for a in range(3):
        x1 = chiral.pinn(
            a, (sp.Integer(0), QVEC)
        )  # nucleon 1 absorbs the pion: momentum q = p1' - p1
        x2 = chiral.pinn(a, (sp.Integer(0), -QVEC))  # nucleon 2 emits it
        c1, c2 = tpe._pauli_coeffs(x1), tpe._pauli_coeffs(x2)
        for i1, j1, i2, j2 in itertools.product(range(4), repeat=4):
            key = (i1, j1, i2, j2)
            v = c1[i1][j1] * c2[i2][j2]
            if v != 0:
                acc[key] = acc.get(key, sp.Integer(0)) + sp.expand(v) / 16
    # V = i (i M), i M = sum X1 X2 * i/(q0^2 - q^2 - m^2) at q0 = 0
    v = {k: sp.simplify(val / (Q2 + MPI**2)) for k, val in acc.items()}
    expected = {
        (c, i + 1, c, j + 1): -PREF * QVEC[i] * QVEC[j] / (Q2 + MPI**2)
        for c in (1, 2, 3)
        for i in range(3)
        for j in range(3)
    }
    keys = set(v) | set(expected)
    exact = all(sp.simplify(v.get(k, 0) - expected.get(k, 0)) == 0 for k in keys)
    ident = pauli.identity_check(
        r"(\sigma_1\cdot q)(\sigma_2\cdot q) = \frac{q^2}{3}(\sigma_1\cdot\sigma_2 + S_{12}(\hat q))",
        ["q"],
        [],
    )
    checks = [
        FieldToolCheck(
            name="the operator built from the derived pi N N vertices equals the closed form, every "
            "spin-isospin component, exactly",
            passed=exact,
        ),
        FieldToolCheck(
            name="(sigma1.q)(sigma2.q) = (q^2/3)(sigma1.sigma2 + S_12(q)) as 16 x 16 operators (exact)",
            passed=ident.exact,
        ),
    ]
    rows = [
        FieldToolRow(
            label="one-pion exchange, momentum space",
            latex=r"V_{1\pi}(\mathbf{q}) = -\frac{g_A^2}{4F^2}\,\boldsymbol{\tau}_1\cdot\boldsymbol{\tau}_2\,"
            r"\frac{(\boldsymbol{\sigma}_1\cdot\mathbf{q})(\boldsymbol{\sigma}_2\cdot\mathbf{q})}{\mathbf{q}^2+m_\pi^2}",
            condition="q = p' - p, the momentum transferred to nucleon 1; static limit (q^0 = 0)",
        ),
        FieldToolRow(
            label="the same, spin-spin and tensor parts",
            latex=r"V_{1\pi}(\mathbf{q}) = -\frac{g_A^2}{12F^2}\,\boldsymbol{\tau}_1\cdot\boldsymbol{\tau}_2\,"
            r"\frac{\mathbf{q}^2}{\mathbf{q}^2+m_\pi^2}\left[\boldsymbol{\sigma}_1\cdot\boldsymbol{\sigma}_2"
            r" + S_{12}(\hat{\mathbf{q}})\right]",
        ),
    ]
    return rows, checks


def _hessian_parts() -> tuple[sp.Expr, sp.Expr]:
    """d_i d_j Y = A(r) delta_ij + B(r) rhat_i rhat_j for r > 0, read off exact derivatives."""
    rr = sp.sqrt(X**2 + Y**2 + Z**2)
    yfun = sp.exp(-MPI * rr) / (4 * sp.pi * rr)
    dxy = sp.diff(yfun, X, Y)
    dxx = sp.diff(yfun, X, 2)
    sub = {X: R / sp.sqrt(3), Y: R / sp.sqrt(3), Z: R / sp.sqrt(3)}
    b = sp.simplify(dxy.subs(sub) * 3)  # rhat_x rhat_y = 1/3 at this point
    a = sp.simplify(dxx.subs(sub) - b / 3)
    # the same split at a second direction must hold (exactness of the tensor form)
    sub2 = {X: R * sp.Rational(3, 13), Y: R * sp.Rational(4, 13), Z: R * sp.Rational(12, 13)}
    ok = (
        sp.simplify(dxy.subs(sub2) - b * sp.Rational(12, 169)) == 0
        and sp.simplify(dxx.subs(sub2) - a - b * sp.Rational(9, 169)) == 0
    )
    if not ok:
        raise ArithmeticError("internal: d_i d_j Y is not of the form A delta + B rhat rhat")
    return a, b


def coordinate_space() -> tuple[list[FieldToolRow], list[FieldToolCheck]]:
    a, b = _hessian_parts()
    c = PREF  # V(r) = -C' sigma_i sigma_j (-d_i d_j Y) tau.tau with C' = -PREF... see the docstring
    # V(q) = -PREF tau.tau sigma_i sigma_j q_i q_j/(q^2+m^2);  FT[q_i q_j f] = -d_i d_j FT[f]
    # => V(r) = PREF tau.tau sigma_i sigma_j d_i d_j Y = PREF tau.tau [A sigma.sigma + B (S12 + sigma.sigma)/3]
    v_sigma = sp.simplify(c * (a + b / 3))
    v_tensor = sp.simplify(c * b / 3)
    yuk = sp.exp(-MPI * R) / R
    closed_sigma = GA**2 * MPI**2 / (48 * sp.pi * F**2) * yuk
    closed_tensor = closed_sigma * (1 + 3 / (MPI * R) + 3 / (MPI * R) ** 2)
    exact = sp.simplify(v_sigma - closed_sigma) == 0 and sp.simplify(v_tensor - closed_tensor) == 0
    checks = [
        FieldToolCheck(
            name="r-space spin-spin and tensor functions from exact derivatives of the Yukawa function "
            "equal the stated closed forms",
            passed=exact,
        )
    ]
    # numerical Hankel transforms of the momentum-space parts (m = 1, g_A = 1.3, F = 0.7)
    mp.mp.dps = 25
    ga, fv = mp.mpf("1.3"), mp.mpf("0.7")
    pref = (ga / (2 * fv)) ** 2
    worst = mp.mpf(0)
    for rv in (mp.mpf("0.6"), mp.mpf("1.5"), mp.mpf("3.2")):
        # sigma.sigma part of V(q): -(pref/3) q^2/(q^2+1) = -(pref/3) + (pref/3)/(q^2+1); the constant is the contact term
        f_s = lambda q: q * mp.sin(q * rv) * (pref / 3) / (q * q + 1)  # noqa: B023, E731
        num_s = mp.quadosc(f_s, [0, mp.inf], omega=rv) / (2 * mp.pi**2 * rv)
        # S12 part: coefficient -(pref/3) q^2/(q^2+1) = -(pref/3) [1 - 1/(q^2+1)]. The constant is NOT a contact
        # term here: its l = 2 transform is int_0^oo q^2 j_2(q r) dq = 3 pi/(2 r^3) (Mellin moment of j_2), so
        # V_T(r) = -(1/2 pi^2) int q^2 j_2(q r) V_T(q) dq = (pref/3)(1/2 pi^2)[3 pi/(2 r^3) - int q^2 j_2/(q^2+1) dq].
        f_t = lambda q: q * q * _j2(q * rv) / (q * q + 1)  # noqa: B023, E731
        num_t = (
            (pref / 3)
            * (3 * mp.pi / (2 * rv**3) - mp.quadosc(f_t, [0, mp.inf], omega=rv))
            / (2 * mp.pi**2)
        )
        ref_s = float(
            closed_sigma.subs(
                {GA: sp.Rational(13, 10), F: sp.Rational(7, 10), MPI: 1, R: sp.Float(str(rv))}
            )
        )
        ref_t = float(
            closed_tensor.subs(
                {GA: sp.Rational(13, 10), F: sp.Rational(7, 10), MPI: 1, R: sp.Float(str(rv))}
            )
        )
        worst = max(worst, abs(num_s - ref_s) / abs(ref_s), abs(num_t - ref_t) / abs(ref_t))
    checks.append(
        FieldToolCheck(
            name="numerical Hankel transforms (j_0 and j_2, oscillatory quadrature) of the "
            f"momentum-space parts agree at m_pi r = 0.6, 1.5, 3.2 ({gap_label(worst)})",
            passed=worst < 1e-9,
        )
    )
    rows = [
        FieldToolRow(
            label="one-pion exchange, coordinate space",
            latex=r"V_{1\pi}(\mathbf{r}) = \frac{g_A^2 m_\pi^2}{48\pi F^2}\,\boldsymbol{\tau}_1\cdot"
            r"\boldsymbol{\tau}_2\left[\boldsymbol{\sigma}_1\cdot\boldsymbol{\sigma}_2 + S_{12}(\hat{\mathbf{r}})"
            r"\left(1+\frac{3}{m_\pi r}+\frac{3}{(m_\pi r)^2}\right)\right]\frac{e^{-m_\pi r}}{r}"
            r" - \frac{g_A^2}{12F^2}\,\boldsymbol{\tau}_1\cdot\boldsymbol{\tau}_2\,"
            r"\boldsymbol{\sigma}_1\cdot\boldsymbol{\sigma}_2\,\delta^{3}(\mathbf{r})",
            condition="the delta term comes from del^2 Y = m^2 Y - delta^3(r); it is usually absorbed in a "
            "contact term",
        ),
    ]
    _ = to_latex
    return rows, checks


def _j2(x: mp.mpf) -> mp.mpf:
    if x < mp.mpf("1e-3"):
        return x * x / 15
    return (3 / x**3 - 1 / x) * mp.sin(x) - 3 * mp.cos(x) / x**2
