"""Spatial derivatives of radial powers by meromorphic continuation in three dimensions."""

from __future__ import annotations

import mpmath as mp
import sympy as sp

from ..models import Status
from .context import Context, Refused
from .expressions import Div, Grad, Lap
from .models import VectorResult, VectorVerification
from .printing import vector_latex


def inverse_power_pairings(n: sp.Rational, grad: bool, bulk: sp.Expr, contact: sp.Expr) -> bool:
    """Compare the returned finite part and contact term to derivatives on test functions.

    Use f=r^k(1-r²)^4 inside the unit ball (zero outside), or x_i f for one gradient
    component. Each monomial integrates to 1/(s+d) by continuation; its constant
    term at unit reference length is zero when d=0. The test is smooth at the pole
    and has more vanishing boundary derivatives than the operators require.
    """
    base = max(0, 2 * int((n - 1) // 2))
    for k in {0, max(0, base - 2), base, base + 2}:
        weak = regular = point = sp.S.Zero
        for j in range(5):
            p = k + 2 * j
            a = (-1) ** j * sp.binomial(4, j)
            d = p + (3 if grad else 1) - n
            if d:
                weak += a * (-(3 + p) if grad else p * (p + 1)) / d
                regular += a * bulk / d
            else:
                # Delta derivatives acting on the matching Taylor monomial.
                jet = -(p + 3) * sp.factorial(p + 1) if grad else sp.factorial(p + 1)
                point += a * contact * jet / (4 * sp.pi)
        if sp.simplify(weak - regular - point) != 0:
            return False
    return True


def inverse_power(ctx: Context, expr: sp.Expr, result: VectorResult) -> bool:
    if ctx.system.name != "spherical":
        return False
    outer, op = expr.as_coeff_Mul()
    if isinstance(op, Div) and isinstance(op.args[0], Grad):
        op = Lap(op.args[0].args[0])
    if not isinstance(op, Grad | Lap):
        return False
    r = ctx.system.symbols()[0]
    operand = ctx.low.lower(op.args[0])
    if not isinstance(operand, sp.Expr):
        return False
    inner, power = operand.as_coeff_Mul()
    base, exponent = power.as_base_exp()
    if not (inner.is_Rational and outer.is_Rational):
        return False
    if base != r or not isinstance(exponent, sp.Rational) or exponent >= 0:
        return False
    n = -exponent
    grad = isinstance(op, Grad)
    if n == 1 and not grad:
        return False  # Existing shrinking-sphere derivation, with flux and target checks.
    if n >= 3 and not ctx.inp.inverse_power_extension:
        raise Refused(
            Status.UNSUPPORTED,
            "This power is not locally integrable in 3D. Specify an extension at the origin, such as analytic finite part with a common reference length.",
            "extension_required",
        )
    if n > 128 or ctx.inp.target:
        raise Refused(
            Status.UNSUPPORTED,
            "This inverse-power calculation supports exponents up to 128 and does not check proposed identities.",
            "unsupported_singular_field",
        )

    # Differentiate r^(s-n) for Re(s) large, continue both sides, then extract
    # their constant terms. A simple pole also contributes multiplier'(0)*residue.
    s = sp.Dummy("s")
    radial = r ** (s - n)
    derivative = sp.diff(radial, r)
    if not grad:
        derivative = sp.diff(r**2 * derivative, r) / r**2
    multiplier = sp.simplify(derivative / r ** (s - n - (1 if grad else 2)))
    bulk = multiplier.subs(s, 0)
    contact = sp.S.Zero
    delta = r"\delta^{(3)}(\mathbf r)"
    if n.is_Integer and n.is_odd and n >= 3:
        order = int((n - (3 if grad else 1)) / 2)
        # Spherical Taylor average of degree 2j is 4π Δ^j phi(0)/(2j+1)!.
        residue = -4 * sp.pi / (n * sp.factorial(n - 2)) if grad else 4 * sp.pi / sp.factorial(n)
        contact = sp.diff(multiplier, s).subs(s, 0) * residue
        if order:
            delta = (r"\Delta" if order == 1 else rf"\Delta^{{{order}}}") + delta
        if grad:
            delta = r"\nabla " + delta
    # Sample the classical operator independently. Only the weak pairings can
    # detect an incorrect point term.
    with mp.workdps(50):
        exponent_mpf = mp.mpf(int(n.p)) / int(n.q)
        coefficient_mpf = mp.mpf(int(bulk.p)) / int(bulk.q)

        def field(x: mp.mpf) -> mp.mpf:
            return x ** (-exponent_mpf)

        errors = []
        for radius in (mp.mpf("0.91"), mp.mpf("1.07"), mp.mpf("1.25")):
            observed = mp.diff(field, radius)
            if not grad:
                observed = mp.diff(field, radius, 2) + 2 * observed / radius
            expected = coefficient_mpf * radius ** (-exponent_mpf - (1 if grad else 2))
            errors.append(float(abs(observed - expected) / max(1, abs(expected))))
    if max(errors) > 1e-12 or not inverse_power_pairings(n, grad, bulk, contact):
        raise Refused(
            Status.NOT_VERIFIED,
            "The weak derivative disagreed with the finite-part and contact terms.",
            "verification_failed",
        )

    strength = outer * inner
    kernel = r"\hat{\mathbf r}" if grad else "1"
    kernel = rf"\frac{{{kernel}}}{{r^{{{sp.latex(n + (1 if grad else 2))}}}}}"
    ordinary = (grad and n < 2) or (not grad and n < 1)

    def fp(latex: str) -> str:
        return rf"\operatorname{{Fp}}_{{\ell}}\!\left[{latex}\right]"

    def term(c: sp.Expr, latex: str) -> str:
        return ("-" if c == -1 else "" if c == 1 else sp.latex(c)) + latex

    rhs = term(strength * bulk, kernel if ordinary else fp(kernel))
    if contact:
        coefficient = strength * contact
        rhs += (" - " if coefficient < 0 else " + ") + term(abs(coefficient), delta)
    lhs = result.input_latex
    if n >= 3:
        lhs = term(strength, (r"\nabla " if grad else r"\Delta ") + fp(vector_latex(power)))
    result.result_latex = rhs
    result.equations_latex = [lhs + " = " + rhs]
    if not ordinary:
        result.equations_latex.append(
            result.input_latex + " = " + term(strength * bulk, kernel) + r",\quad r>0"
        )
        result.equations_latex.append(
            r"\operatorname{Fp}_{\ell}[K]=\operatorname{CT}_{s=0}\!\left[(r/\ell)^s K\right],\quad \ell>0"
        )
    result.message = (
        "Three-dimensional distributional derivative. Fp denotes the constant Laurent coefficient after analytic continuation, with the same positive reference length throughout."
        if not ordinary
        else "The spatial gradient is locally integrable."
        if grad
        else "The spatial Laplacian is locally integrable."
    )
    result.verification = VectorVerification(
        method="inverse_power_weak_pairings",
        numeric_passed=True,
        points_checked=len(errors),
        points_agreed=len(errors),
        max_residual=max(errors),
        symbolic_zero=True,
        note="Compared the ordinary derivative at three positive radii and checked the full distribution against test functions by exact integration.",
    )
    result.result_kind = "vector" if grad else "scalar"
    result.status = Status.OK
    return True
