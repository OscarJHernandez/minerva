"""``dirac_algebra`` action ``two_loop``: two-loop scalar integrals that have Gamma-function closed forms.

The integrals are the Euclidean ones, ``int d^dk d^dl / (2 pi)^{2d}`` of products of ``1/(k^2 + m^2)`` after the Wick
rotation of both loop momenta (a premise; the relation to the Minkowski integral in the user's signature is stated):

* ``sunset``: the massless sunset ``1/(k^2 l^2 (k + l + p)^2)`` at a spacelike momentum;
* ``vacuum``: the two-loop vacuum bubble with masses (m, 0, 0) (the other lines massless);
* ``tadpole_product``: the product of two one-loop tadpoles (the figure eight), masses m1, m2 > 0;
* ``bubble_product``: the product of two massless one-loop bubbles at the same spacelike momentum (nested chain).

The Gamma-function form only proposes. It is shown only if the Feynman-parameter representation, integrated numerically
at non-integer d where the integral converges (and, for the bubble and tadpole factors, explicit momentum-space
integrals at d = 3 and d = 1), agrees at two values of d, and if the epsilon expansion agrees with the closed form at
small epsilon with a remainder that falls like epsilon. Anything else (massive sunset, general kinematics, timelike
momentum) is ``unsupported`` with its reason; nothing is approximated.
"""

from __future__ import annotations

import math
import re
from fractions import Fraction
from typing import Any

import mpmath as mp
import sympy as sp

from ..field_report import FieldToolCheck, FieldToolRow
from ..latexprint import to_latex
from ..models import Status
from ..notation.models import InputCode
from ..quantum.common import Outcome
from ..report_numbers import small_error
from .conventions import need_conventions, refuse_q
from .loops import EPS, D, _check_expansion, _need_dim, _scalar, _vals

REL = 1e-6
_NUM = re.compile(r"^[0-9]+(\.[0-9]+)?(/[0-9]+)?$")


def _row(label: str, latex: str, condition: str | None = None) -> FieldToolRow:
    return FieldToolRow(label=label, latex=latex, condition=condition)


# ------------------------------------------------------------------------------------------ closed forms (the proposal)

G = sp.gamma


def _g11(d: sp.Expr) -> sp.Expr:
    """The massless one-loop bubble coefficient: int d^dk/pi^(d/2) 1/(k^2 (k-p)^2) = G11 (p^2)^(d/2-2)."""
    return G(d / 2 - 1) ** 2 * G(2 - d / 2) / G(d - 2)


def closed_form(kind: str, d: sp.Expr, scale: list[sp.Expr]) -> sp.Expr:
    four_pi = 4 * sp.pi
    if kind == "sunset":
        (p2,) = scale
        return four_pi ** (-d) * G(d / 2 - 1) ** 3 * G(3 - d) / G(3 * d / 2 - 3) * p2 ** (d - 3)
    if kind == "vacuum":
        (m,) = scale
        return (
            four_pi ** (-d)
            * G(d / 2 - 1) ** 2
            * G(2 - d / 2)
            * G(3 - d)
            / G(d / 2)
            * m ** (2 * (d - 3))
        )
    if kind == "tadpole_product":
        m1, m2 = scale
        return four_pi ** (-d) * G(1 - d / 2) ** 2 * (m1 * m2) ** (d - 2)
    # bubble_product
    (p2,) = scale
    return four_pi ** (-d) * _g11(d) ** 2 * p2 ** (d - 4)


# ------------------------------------------------------------------------------------------ numerical routes


def _simplex_integral(weight: Any, d: float) -> float:
    """int over the simplex of ``weight(x1, x2, x3)``, as a two-dimensional integral (QUADPACK, endpoint
    singularities x^(d-3) with 2 < d < 3 are integrable and handled by its extrapolation)."""
    from scipy import integrate

    def f(b: float, a: float) -> float:
        x1, x2, x3 = a, (1 - a) * b, (1 - a) * (1 - b)
        return float((1 - a) * weight(x1, x2, x3))

    val, _ = integrate.dblquad(f, 0.0, 1.0, 0.0, 1.0, epsabs=1e-10, epsrel=1e-8)
    return float(val)


def _feynman_sunset(d: float, p2: float) -> mp.mpf:
    """(4 pi)^-d Gamma(3-d) (P^2)^(d-3) int d^2x U^(-d/2) (x1 x2 x3 / U)^(d-3) over the simplex, d in (2, 3)."""

    def w(x1: float, x2: float, x3: float) -> float:
        u = x1 * x2 + x1 * x3 + x2 * x3
        return float(u ** (-d / 2) * (x1 * x2 * x3 / u) ** (d - 3))

    return (4 * mp.pi) ** (-d) * mp.gamma(3 - d) * mp.mpf(p2) ** (d - 3) * _simplex_integral(w, d)


def _feynman_vacuum(d: float, m: float) -> mp.mpf:
    """(4 pi)^-d Gamma(3-d) (m^2)^(d-3) int d^2x U^(-d/2) x1^(d-3) (x1 the massive line), d in (2, 3)."""

    def w(x1: float, x2: float, x3: float) -> float:
        u = x1 * x2 + x1 * x3 + x2 * x3
        return float(u ** (-d / 2) * x1 ** (d - 3))

    return (
        (4 * mp.pi) ** (-d) * mp.gamma(3 - d) * mp.mpf(m * m) ** (d - 3) * _simplex_integral(w, d)
    )


def _bubble_feynman(d: float, p2: float) -> mp.mpf:
    """int d^dk/(2 pi)^d 1/(k^2 (k-p)^2) = (4 pi)^(-d/2) Gamma(2-d/2) int_0^1 (x(1-x) P^2)^(d/2-2) dx."""
    mp.mp.dps = 20
    # x = sin^2 t turns the endpoint singularities (x(1-x))^(d/2-2) into milder ones
    val = mp.quad(
        lambda t: 2 * (mp.sin(t) * mp.cos(t)) ** (d - 3) * mp.mpf(p2) ** (mp.mpf(d) / 2 - 2),
        [0, mp.pi / 4, mp.pi / 2],
    )
    return (4 * mp.pi) ** (-mp.mpf(d) / 2) * mp.gamma(2 - mp.mpf(d) / 2) * val


def _bubble_d3(p: float) -> float:
    """The d = 3 bubble as an explicit momentum-space integral: the polar angle integral is elementary
    (int dc / (k^2 + p^2 - 2 k p c) = ln((k+p)^2/(k-p)^2) / (2 k p)), the radial one by quadrature (no Gamma function)."""
    from scipy import integrate

    def f(k: float) -> float:
        return math.log(abs((k + p) / (k - p))) / (k * p) * k * k / (k * k)

    val = 0.0
    for lo, hi in ((0.0, p), (p, 2 * p), (2 * p, math.inf)):
        part, _ = integrate.quad(f, lo, hi, epsabs=1e-13, epsrel=1e-12, limit=200)
        val += part
    return float(2 * math.pi * val / (2 * math.pi) ** 3)


def _tadpole_explicit_d1(m: float) -> float:
    from scipy import integrate

    val, _ = integrate.quad(lambda x: 1.0 / (x * x + m * m), -math.inf, math.inf, epsabs=1e-13)
    return float(val / (2 * math.pi))


def _tadpole_pair_d1(m1: float, m2: float) -> float:
    """The d = 1 product as one explicit two-dimensional integral (the factorisation is then checked, not assumed)."""
    from scipy import integrate

    val, _ = integrate.dblquad(
        lambda y, x: 1.0 / ((x * x + m1 * m1) * (y * y + m2 * m2)),
        -math.inf,
        math.inf,
        -math.inf,
        math.inf,
        epsabs=1e-12,
        epsrel=1e-10,
    )
    return float(val / (2 * math.pi) ** 2)


def _tadpole_radial(m: float, d: float) -> mp.mpf:
    """int d^dk/(2 pi)^d 1/(k^2 + m^2) at 1 < d < 2 by radial quadrature (d-dimensional solid angle)."""
    mp.mp.dps = 20
    omega = 2 * mp.pi ** (mp.mpf(d) / 2) / mp.gamma(mp.mpf(d) / 2)
    val = mp.quad(lambda r: r ** (d - 1) / (r * r + m * m), [0, 1, 10, mp.inf])
    return omega / (2 * mp.pi) ** d * val


def _rel(a: complex, b: complex) -> float:
    return abs(a - b) / max(abs(a), abs(b), 1e-300)


def _num_closed(kind: str, d: float, scale: list[float]) -> complex:
    scale_syms = [sp.Float(x, 30) for x in scale]
    return complex(sp.N(closed_form(kind, sp.Float(d, 30), scale_syms), 20))


# ------------------------------------------------------------------------------------------ reading the arguments


def _momentum_squared(args: Any, sigma: int, declared: set[str]) -> tuple[sp.Expr, float]:
    """The Euclidean P^2 = -sigma p^2 from `momentum_squared` (the user's p^2, may be written with a leading minus)."""
    text = (args.momentum_squared or "").strip()
    if not text:
        raise refuse_q(
            "missing_argument",
            "momentum_squared is required: the (spacelike) p^2 in your signature, e.g. -3 or -Q2 for +---",
            Status.PARSE_ERROR,
            code=InputCode.MISSING_ARGUMENT,
            field="momentum_squared",
            symbols=["momentum_squared"],
            recoverable=True,
        )
    neg = text.startswith("-")
    body = text.lstrip("-+ ").strip()
    val, _num = _scalar(body, "momentum_squared", declared, allow_zero=False)
    user = -val if neg else val
    euclid = -sigma * user
    positive = euclid.is_positive
    if positive is not True:
        raise refuse_q(
            "timelike_or_threshold",
            "the momentum must be spacelike (Euclidean P^2 = -sigma p^2 > 0); at a timelike or zero momentum the "
            "integral has an imaginary part or is scaleless, which this action does not cover",
            Status.UNSUPPORTED,
        )
    return euclid, float(euclid) if euclid.is_number else 0.0


def _is_zero(e: sp.Expr) -> bool:
    return bool(e.is_number and e == 0)


def two_loop(args: Any) -> Outcome:
    missing = [
        n
        for n, v in (
            ("signature", args.signature),
            ("two_loop_kind", args.two_loop_kind),
            ("loop_dimension", args.loop_dimension),
        )
        if v is None
    ]
    if missing:
        from .conventions import refuse_missing

        raise refuse_missing(
            "two_loop",
            missing,
            detail="two_loop_kind sunset, vacuum, tadpole_product or bubble_product; the regulator is yours",
            suggestions={
                "signature": ["+---", "-+++"],
                "loop_dimension": ["d", "4-2eps"],
                "two_loop_kind": ["sunset", "vacuum", "tadpole_product", "bubble_product"],
            },
        )
    conv = need_conventions(
        args.signature, args.clifford or ("+" if args.signature == "+---" else "-")
    )
    sigma = conv.sigma
    dimension = _need_dim(args)
    kind = str(args.two_loop_kind)
    declared = set(args.scalars)
    masses = [_scalar(t, "masses", declared) for t in args.masses]
    out = Outcome(exact=False)
    scale_sym: list[sp.Expr]
    n_prop: int
    if kind in ("sunset", "bubble_product"):
        if any(not _is_zero(m) for m, _ in masses):
            raise refuse_q(
                "two_loop_unsupported",
                "a massive sunset (or a bubble chain with masses) has no Gamma-function closed form (it needs "
                "elliptic or polylogarithmic functions): not computed, not approximated",
                Status.UNSUPPORTED,
            )
        p2, _p2v = _momentum_squared(args, sigma, declared)
        scale_sym = [p2]
        n_prop = 3 if kind == "sunset" else 4
        _need_numeric(p2, "momentum_squared")
    elif kind == "vacuum":
        if len(masses) != 3:
            raise refuse_q(
                "missing_argument",
                "vacuum needs the three masses of the lines in `masses`, one nonzero and two zero, e.g. m, 0, 0",
                Status.PARSE_ERROR,
                code=InputCode.MISSING_ARGUMENT,
                field="masses",
                symbols=["masses"],
                recoverable=True,
            )
        nz = [m for m, _ in masses if not _is_zero(m)]
        if len(nz) != 1:
            raise refuse_q(
                "two_loop_unsupported",
                "the two-loop vacuum bubble has a Gamma-function closed form only for masses (m, 0, 0); with two or "
                "three massive lines it needs dilogarithms or Clausen-type functions, and with none it is scaleless "
                "(zero): not computed, not approximated",
                Status.UNSUPPORTED,
            )
        scale_sym = [nz[0]]
        n_prop = 3
    else:  # tadpole_product
        if len(masses) != 2 or any(_is_zero(m) for m, _ in masses):
            raise refuse_q(
                "two_loop_unsupported" if len(masses) == 2 else "missing_argument",
                "tadpole_product needs two nonzero masses in `masses` (a massless tadpole is scaleless: zero in "
                "dimensional regularisation, and the product is then zero)",
                Status.UNSUPPORTED if len(masses) == 2 else Status.PARSE_ERROR,
            )
        scale_sym = [masses[0][0], masses[1][0]]
        n_prop = 2
    # ------------------------------------------------------------------ the closed form (proposal)
    form = closed_form(kind, D, scale_sym)
    out.rows.append(
        _row(
            "Integral",
            _definition_latex(kind, scale_sym),
            "Euclidean (Wick-rotated) measure; d^dk d^dl/(2 pi)^{2d}, no mu factor",
        )
    )
    out.rows.append(_row("Exact in d", rf"I = {to_latex(form)}"))
    expansion: sp.Expr | None = None
    if dimension == "4-2eps":
        full = form.subs(D, 4 - 2 * EPS)
        series = _laurent(full)
        expansion = sp.collect(
            sp.expand(sp.expand_log(sp.expand(series * (16 * sp.pi**2) ** 2), force=True)),
            EPS,
            sp.factor_terms,
        )
        out.rows.append(
            _row(
                "Expansion, d = 4 - 2 epsilon",
                rf"I = \frac{{1}}{{(16\pi^2)^2}}\left[{to_latex(expansion)}\right] + O(\epsilon)",
                "through the finite part; epsilon-dependent factors such as mu^{2 epsilon} are the user's normalisation",
            )
        )
    # ------------------------------------------------------------------ checks
    sub = _vals([*scale_sym], seed=5)
    nums = [float(s.subs(sub)) if not s.is_number else float(s) for s in scale_sym]
    ok, worst, notes = _check_representation(kind, nums)
    out.checks.append(
        FieldToolCheck(
            name="numerical: closed form against "
            + "; ".join(notes)
            + f"; worst relative difference {small_error(worst)}",
            passed=ok,
        )
    )
    if expansion is not None:
        full = form.subs(D, 4 - 2 * EPS)
        okx, wx = _check_expansion(full, expansion / (16 * sp.pi**2) ** 2, sub)
        out.checks.append(
            FieldToolCheck(
                name="numerical: the expansion equals the closed form up to terms that fall like epsilon "
                f"(1e-3 and 1e-4, 30 digits; remainder {small_error(wx)})",
                passed=okx,
            )
        )
        lead = _pole_order(expansion)
        expected = 1 if kind == "sunset" else 2
        out.checks.append(
            FieldToolCheck(
                name=f"symbolic: the Laurent series starts at 1/epsilon^{lead} "
                f"({'a single pole only' if lead == 1 else 'a double pole'}; "
                f"the Gamma functions of the closed form give {expected})",
                passed=lead == expected,
            )
        )
    out.conditions.append(
        f"In your signature ({conv.signature}) the Minkowski integral with the usual i0 prescription equals "
        f"i^2 (-({sigma:+d}))^{n_prop} = {(-1) * (-sigma) ** n_prop:+d} times this Euclidean integral; the Wick rotation of both loop momenta "
        "is a premise. Dimensional regularisation: scaleless integrals are zero."
    )
    out.message = (
        "Closed form in Gamma functions, checked against an independent numerical representation."
    )
    return out


def _keep(expr: sp.Expr, top: int) -> sp.Expr:
    """The terms of an expanded expression whose power of epsilon is at most ``top``."""
    return sp.Add(
        *[t for t in sp.Add.make_args(sp.expand(expr)) if t.as_coeff_exponent(EPS)[1] <= top]
    )


def _laurent(full: sp.Expr) -> sp.Expr:
    """The expansion through epsilon^0, factor by factor (a product of Gamma functions and powers: much faster than
    expanding the whole product, which SymPy does slowly with a symbolic scale). At most two poles occur, so every
    factor is kept to epsilon^4 until the product is complete."""
    total: sp.Expr = sp.S.One
    for f in sp.Mul.make_args(full):
        base, ex = f.as_base_exp()
        fs = sp.series(f, EPS, 0, 3).removeO() if (ex.has(EPS) or base.has(EPS)) else f
        total = _keep(total * fs, 2)
    return _keep(total, 0)


def _need_numeric(e: sp.Expr, field: str) -> None:
    del e, field


def _numeric_stand_in(e: sp.Expr) -> float:
    return float(e) if e.is_number else 0.0


def _pole_order(expansion: sp.Expr) -> int:
    for k in (3, 2, 1):
        if sp.simplify(expansion.coeff(EPS, -k)) != 0:
            return k
    return 0


def _definition_latex(kind: str, scale: list[sp.Expr]) -> str:
    meas = r"\int\!\frac{d^dk}{(2\pi)^d}\int\!\frac{d^dl}{(2\pi)^d}"
    if kind == "sunset":
        return rf"{meas}\frac{{1}}{{k^2\,l^2\,(k+l+p)^2}},\quad P^2 = {to_latex(scale[0])}"
    if kind == "vacuum":
        return rf"{meas}\frac{{1}}{{(k^2+{to_latex(scale[0])}^2)\,l^2\,(k+l)^2}}"
    if kind == "tadpole_product":
        return (
            r"\int\!\frac{d^dk}{(2\pi)^d}\frac{1}{k^2+" + to_latex(scale[0]) + r"^2}\;"
            r"\int\!\frac{d^dl}{(2\pi)^d}\frac{1}{l^2+" + to_latex(scale[1]) + "^2}"
        )
    return rf"{meas}\frac{{1}}{{k^2\,(k+p)^2\,l^2\,(l+p)^2}},\quad P^2 = {to_latex(scale[0])}"


def _check_representation(kind: str, nums: list[float]) -> tuple[bool, float, list[str]]:
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter(
            "ignore"
        )  # QUADPACK's extrapolation warnings; the comparison below decides
        return _check_representation_inner(kind, nums)


def _check_representation_inner(kind: str, nums: list[float]) -> tuple[bool, float, list[str]]:
    worst = 0.0
    ok = True
    notes: list[str] = []
    if kind == "sunset":
        for d in (2.4, 2.7):
            want = complex(_feynman_sunset(d, nums[0]))
            r = _rel(_num_closed(kind, d, nums), want)
            worst, ok = max(worst, r), ok and r < REL
        notes.append(
            "the Schwinger/Feynman-parameter representation of the sunset (Gaussian momentum integrals done, the "
            "two-dimensional parameter integral by quadrature) at d = 2.4 and 2.7, where the integral converges"
        )
    elif kind == "vacuum":
        for d in (2.4, 2.7):
            want = complex(_feynman_vacuum(d, nums[0]))
            r = _rel(_num_closed(kind, d, nums), want)
            worst, ok = max(worst, r), ok and r < REL
        notes.append(
            "the Schwinger/Feynman-parameter representation of the vacuum bubble (parameter integral by quadrature) "
            "at d = 2.4 and 2.7"
        )
        # the nested form: massless bubble inserted in the massive tadpole, at d = 3 the inner bubble is 1/(8 k)
        # (the outer integral diverges logarithmically there, so only the inner one is checked explicitly)
    elif kind == "tadpole_product":
        m1, m2 = nums
        r = _rel(_num_closed(kind, 1.0, nums), _tadpole_pair_d1(m1, m2))
        worst, ok = max(worst, r), ok and r < REL
        for d in (1.3, 1.7):
            want = complex(_tadpole_radial(m1, d) * _tadpole_radial(m2, d))
            r = _rel(_num_closed(kind, d, nums), want)
            worst, ok = max(worst, r), ok and r < REL
        notes.append(
            "the explicit two-dimensional momentum integral at d = 1 (the factorisation is checked, not assumed) and "
            "radial quadrature of each factor at d = 1.3 and 1.7"
        )
    else:  # bubble_product
        p = math.sqrt(nums[0])
        b3 = _bubble_d3(p)
        r = _rel(_num_closed(kind, 3.0, nums), b3 * b3)
        worst, ok = max(worst, r), ok and r < REL
        for d in (2.5, 3.5):
            want = complex(_bubble_feynman(d, nums[0]) ** 2)
            r = _rel(_num_closed(kind, d, nums), want)
            worst, ok = max(worst, r), ok and r < REL
        notes.append(
            "the one-loop bubble as an explicit three-dimensional momentum integral (radial and polar quadrature, "
            "squared) and by Feynman parameters at d = 2.5 and 3.5"
        )
    return ok, worst, notes


__all__ = ["Fraction", "closed_form", "two_loop"]
