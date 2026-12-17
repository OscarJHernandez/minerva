"""Weak radial Laplacians in R^3. The spherical mean keeps arbitrary angular test data."""

from __future__ import annotations

import sympy as sp

from ..models import Status
from .context import Context, Refused
from .inverse_powers import inverse_power_pairings
from .models import VectorResult


def _has_radial_root(expr: sp.Expr, radius: sp.Symbol) -> bool | None:
    """Decide zeros on [0, infinity) exactly for univariate rational polynomials."""
    if expr.free_symbols == {radius} and expr.is_polynomial(radius):
        polynomial = sp.Poly(expr, radius)
        if polynomial.domain.is_ZZ or polynomial.domain.is_QQ:
            return bool(polynomial.count_roots(0, sp.oo))
    return None


def smooth_profile(profile: sp.Expr, radius: sp.Symbol, constants: set[sp.Symbol]) -> bool:
    """Certify analyticity on the closed radial half-line by composition.

    The coordinate itself is positive in the punctured chart. Include zero
    explicitly when certifying reciprocals, since the boundary flux uses it.
    """
    if profile.free_symbols - {radius} - constants or profile.has(sp.nan, sp.zoo, sp.oo, -sp.oo):
        return False
    nonnegative_r = sp.Dummy(nonnegative=True)

    def analytic(expr: sp.Expr) -> bool:
        if not expr.has(radius) or expr == radius:
            return True
        if expr.is_Add or expr.is_Mul:
            return all(analytic(term) for term in expr.args)
        if expr.func in (sp.exp, sp.sin, sp.cos):
            return analytic(expr.args[0])
        if expr.is_Pow:
            base, power = expr.args
            if not power.is_Integer or not analytic(base):
                return False
            if power >= 0 or base.subs(radius, nonnegative_r).is_zero is False:
                return True
            return _has_radial_root(base, radius) is False
        return False

    return analytic(profile)


def _green_rows(r: sp.Symbol, potential: sp.Expr) -> list[str]:
    # The boundary term is evaluated at the lower end of the radial integral.
    f, g = (sp.Function(name)(r) for name in ("f", "g"))
    boundary = r**2 * (f.diff(r) * g - f * g.diff(r))
    if (
        sp.expand(
            boundary.diff(r) - g * (r**2 * f.diff(r)).diff(r) + f * (r**2 * g.diff(r)).diff(r)
        )
        != 0
    ):
        raise Refused(Status.NOT_VERIFIED, "Radial Green identity failed.", "verification_failed")
    return [
        r"\Phi(r)=" + sp.latex(potential),
        r"\bar\psi(r)=\frac1{4\pi}\int_{S^2}\psi(r\omega)\,d\Omega",
        r"\Phi\in L^1_{\rm loc}(\mathbb R^3)\quad\Longrightarrow\quad"
        r"\langle\Delta\Phi,\psi\rangle=4\pi\int_0^\infty\Phi(r)(r^2\bar\psi')'\,dr",
        r"\Phi\in L^1_{\rm loc},\ \Phi\in C^2(0,\infty)\quad\Longrightarrow\quad"
        r"\langle\Delta\Phi,\psi\rangle=4\pi\lim_{\epsilon\downarrow0}\left["
        r"\int_\epsilon^\infty(r^2\Phi')'\bar\psi\,dr"
        r"+\epsilon^2(\Phi'\bar\psi-\Phi\bar\psi')(\epsilon)\right]",
    ]


def radial_weak(ctx: Context, expr: sp.Expr, potential: sp.Expr, result: VectorResult) -> bool:
    r = ctx.system.symbols()[0]
    potential = sp.factor_terms(sp.together(ctx.low.display(potential)))
    constants = set(ctx.low.constants.values())
    if potential.free_symbols - constants - {r}:
        return False
    n = -potential.as_powers_dict().get(r, sp.S.Zero)
    if n.is_nonpositive or n.has(r) or n == 0:
        return False
    profile = sp.cancel(potential * r**n)
    if smooth_profile(sp.cancel(r * potential), r, constants):
        return False  # Preserve the existing Coulomb derivation and target checks.
    analytic = smooth_profile(profile, r, constants)
    if not analytic and _has_radial_root(sp.denom(profile), r):
        return False  # A further singular sphere needs its own analysis.
    rows = _green_rows(r, potential)
    result.derivation = "radial_weak_form"
    result.equations_latex = rows
    result.status = Status.OK
    result.message = (
        "Conditional weak derivation for smooth compactly supported test functions. "
        "Check that the integral of r² times the absolute potential is finite on every bounded radial interval. "
        "The punctured-ball limit additionally requires twice continuous differentiability for positive radius. "
        "Keep its volume and boundary terms together. The point coefficient is undetermined."
    )
    result.evidence = "conditional"
    if not analytic or not isinstance(n, sp.Rational) or n > 128:
        return True

    # Taylor-expand only the singular part. The remaining analytic profile times
    # a power softer than 1/r has vanishing boundary term and integrable Laplacian.
    singular = sp.S.Zero
    stronger = sp.S.Zero
    contact = sp.S.Zero
    finite_parts: dict[sp.Symbol, str] = {}
    bulk_parts = sp.S.Zero
    derivative = profile
    for j in range(int(sp.floor(n))):
        coefficient = derivative.subs(r, 0) / sp.factorial(j)
        derivative = derivative.diff(r)
        if coefficient == 0:
            continue
        p = n - j
        if p >= 3:
            if ctx.inp.inverse_power_extension:
                rows.append(
                    r"\langle\Delta\operatorname{Fp}_{\ell}\Phi,\psi\rangle="
                    r"4\pi\operatorname{CT}_{s=0}\int_0^\infty(r/\ell)^s\Phi(r)(r^2\bar\psi')'\,dr,\quad\ell>0"
                )
                result.message = "Analytic finite-part extension at the chosen common reference length. Take the constant Laurent coefficient after continuation. The point terms have not been separated."
                return True
            if coefficient.is_zero is None:
                result.message += (
                    " Local integrability depends on whether the leading coefficient vanishes."
                )
                return True
            raise Refused(
                Status.UNSUPPORTED,
                "The leading radial power is not locally integrable. Specify an extension at the origin.",
                "extension_required",
            )
        singular += coefficient / r**p
        bulk = p * (p - 1)
        point = -4 * sp.pi if p == 1 else sp.S.Zero
        if not inverse_power_pairings(p, False, bulk, point):
            raise Refused(
                Status.NOT_VERIFIED,
                "The inverse-power weak pairings disagreed.",
                "verification_failed",
            )
        contact += coefficient * point
        if bulk:
            stronger += coefficient / r**p
            fp = sp.Dummy()
            finite_parts[fp] = rf"\operatorname{{Fp}}\!\left[{sp.latex(r ** (-p - 2))}\right]"
            bulk_parts += coefficient * bulk * fp
    remainder = sp.cancel(potential - singular)
    regular = sp.factor((r**2 * remainder.diff(r)).diff(r) / r**2)
    classical = ctx.evaluate(expr)
    if (
        classical.status != "ok"
        or sp.simplify(classical.comps[0] - regular - (r**2 * singular.diff(r)).diff(r) / r**2) != 0
    ):
        raise Refused(
            Status.NOT_VERIFIED,
            "The radial decomposition failed the independent classical check.",
            "verification_failed",
        )
    # Remove the stronger homogeneous kernels before measuring the Coulomb flux.
    residual = sp.cancel(potential - stronger)
    flux = sp.limit(4 * sp.pi * r**2 * residual.diff(r), r, 0, dir="+")
    if sp.simplify(flux - contact) != 0:
        raise Refused(
            Status.NOT_VERIFIED,
            "The limiting flux disagreed with the point coefficient.",
            "verification_failed",
        )
    rows.extend(
        [
            r"\Phi_{\rm rem}(r)=" + sp.latex(residual),
            r"4\pi\lim_{r\downarrow0}r^2\Phi_{\rm rem}'(r)=" + sp.latex(flux),
        ]
    )
    rhs = regular + bulk_parts
    latex = sp.latex(rhs, symbol_names=finite_parts) if rhs != 0 else ""
    if contact != 0:
        minus = contact.could_extract_minus_sign()
        magnitude = -contact if minus else contact
        coefficient_tex = sp.latex(magnitude)
        if magnitude.is_Add:
            coefficient_tex = rf"\left({coefficient_tex}\right)"
        latex += (" - " if minus else " + ") if latex else ("-" if minus else "")
        latex += (coefficient_tex if magnitude != 1 else "") + r"\,\delta^{(3)}(\mathbf r)"
    result.result_latex = latex or "0"
    rows.append(result.input_latex + " = " + result.result_latex)
    if finite_parts:
        rows.append(
            r"\operatorname{Fp}[K]=\operatorname{CT}_{s=0}\left[(r/\ell)^s K\right],\quad\ell>0"
        )
    result.verification = classical.verification
    result.result_kind = "scalar"
    result.evidence = None
    result.message = "Derived from radial Green's identity by isolating the singular Taylor terms. Their exact test-function pairings fix the point coefficient. The remaining potential has vanishing inner boundary term."
    return True
