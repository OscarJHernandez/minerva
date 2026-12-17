"""``dirac_algebra`` action ``counterterm``: the one-loop counterterms of a real scalar phi^4 theory.

The user writes the interaction term of the Lagrangian (the normalisation is theirs: ``-\\frac{\\lambda}{4!}\\phi^4``,
``-\\frac{\\lambda}{4}\\phi^4``...), the mass, the regulator ``4-2eps`` and the scheme (``MS``: the pole only; ``MSbar``:
the pole together with ``-gamma_E + ln 4 pi``). Nothing here has a default.

Route 1 (exact): the vertex factor ``-i g`` and the symmetry factors come from the Wick enumeration of
``feynman_diagrams`` (one tadpole with symmetry factor 2; three one-loop bubbles, one per channel, each with symmetry
factor 2), and the pole parts of ``A_0`` and ``B_0`` from the closed Gamma-function form of the master integral. With
``1/(16 pi^2)`` kept::

    delta m^2 = (g / 2) m^2 / (16 pi^2) * D,   delta g = 3 (g^2 / 2) / (16 pi^2) * D,   delta Z = 0   (D = 1/eps, or
    1/eps - gamma_E + ln 4 pi),

each counterterm cancelling the pole of its one-loop 1PI function. Route 2 (independent, numerical): the Euclidean
loop integrals are evaluated by quadrature in momentum space (the tadpole through the dimensional-regularisation
identity ``int 1/(l^2 + m^2) = -m^2 int 1/(l^2 (l^2 + m^2))``, whose integral converges for 2 < d < 4; the bubble at zero
momentum, and by its Feynman-parameter integral at a spacelike momentum) at several small epsilon, and the pole
coefficient is recovered by polynomial extrapolation to epsilon = 0. Only a result on which both routes agree is shown.
"""

from __future__ import annotations

from fractions import Fraction
from typing import Any

import mpmath as mp
import sympy as sp

from ..field_report import FieldToolCheck, FieldToolRow
from ..latexprint import to_latex
from ..models import Status
from ..notation.models import InputCode
from ..quantum.common import Outcome
from .conventions import need_conventions, refuse_missing, refuse_q

EPS = sp.Symbol("epsilon", positive=True)
_EPS0 = mp.mpf("0.1")
_POINTS = 7
_TOLERANCE = 1e-8
_PHI = {"phi": "real_scalar"}
_LOOP = 16 * sp.pi**2  # the loop factor kept in every counterterm


def _row(label: str, latex: str, condition: str | None = None) -> FieldToolRow:
    return FieldToolRow(label=label, latex=latex, condition=condition)


def _read_vertex(text: str, coupling_names: set[str]) -> tuple[Fraction, str]:
    """(g / lambda, the coupling's name): the vertex factor is ``-i g`` with ``g = k lambda``, for one term
    ``coefficient * lambda * phi^4``. Anything else (another degree, a second term, a power of the coupling) is refused."""
    from . import diagrams

    try:
        term = diagrams.read_term(0, text, _PHI, {diagrams._norm(c) for c in coupling_names})
    except diagrams._Refusal as exc:
        raise refuse_q(
            "interaction_unreadable",
            f"{exc.message} Write one term such as -\\frac{{\\lambda}}{{4!}}\\phi^4, with the coupling named in scalars",
            Status.PARSE_ERROR,
            code=InputCode.CONVENTION_MISSING,
            field="interaction",
            symbols=["interaction"],
        ) from exc
    if term.scalars != (("phi", 4),) or len(term.couplings) != 1 or term.couplings[0][1] != 1:
        raise refuse_q(
            "interaction_unsupported",
            "this action covers a single phi^4 term with the coupling to the first power (the user's normalisation)",
            Status.UNSUPPORTED,
        )
    return -term.coeff * term.multiplicity(), term.couplings[0][0]


def _enumerate(text: str, coupling: str, external: int, order: int) -> list[str]:
    """The conditions column of every amputated 1PI diagram feynman_diagrams lists for this order."""
    from . import diagrams

    rows = diagrams.op_feynman_diagrams(
        {
            "action": "diagrams",
            "fields": _PHI,
            "couplings": [coupling],
            "interaction": [text],
            "external": ["phi"] * external,
            "order": {coupling: order},
            "select": "one_particle_irreducible",
            "amputated": True,
        }
    )
    if rows.get("status") != "ok":
        raise refuse_q(
            "diagram_enumeration_failed",
            "the Wick enumeration did not give a checked list of diagrams",
            Status.NOT_VERIFIED,
        )
    return [
        str(r.get("condition") or "")
        for r in rows["rows"]
        if str(r.get("label", "")).startswith("diagram:")
    ]


def _symmetry(condition: str) -> int:
    import re

    found = re.search(r"symmetry factor (\d+)", condition)
    return int(found.group(1)) if found else 0


def _omega(d: mp.mpf) -> mp.mpf:
    """The solid angle of S^{d-1} over (2 pi)^d."""
    return 2 * mp.pi ** (d / 2) / mp.gamma(d / 2) / (2 * mp.pi) ** d


def _tadpole_euclid(eps: mp.mpf, m: mp.mpf) -> mp.mpf:
    """int d^dl_E/(2pi)^d 1/(l^2 + m^2) at d = 4 - 2 eps as -m^2 int 1/(l^2 (l^2 + m^2)) (scaleless integrals vanish),
    by quadrature in s = ln r, where the integrand decays exponentially at both ends (convergent for 0 < eps < 1)."""
    d = 4 - 2 * eps
    f = lambda s: mp.exp((2 - 2 * eps) * s) / (mp.exp(2 * s) + m * m)  # noqa: E731
    pts = [-mp.inf, -10, 0, 10, 10 / eps, 60 / eps, mp.inf]
    return -m * m * _omega(d) * mp.quad(f, pts)


def _bubble_euclid_zero(eps: mp.mpf, m: mp.mpf) -> mp.mpf:
    """int d^dl_E/(2pi)^d 1/(l^2 + m^2)^2 at d = 4 - 2 eps, by the same logarithmic radial quadrature."""
    d = 4 - 2 * eps
    f = lambda s: mp.exp((4 - 2 * eps) * s) / (mp.exp(2 * s) + m * m) ** 2  # noqa: E731
    pts = [-mp.inf, -10, 0, 10, 10 / eps, 60 / eps, mp.inf]
    return _omega(d) * mp.quad(f, pts)


def _bubble_feynman(eps: mp.mpf, m: mp.mpf, p2: mp.mpf) -> mp.mpf:
    """The same integral at spacelike P^2 = p2 from its Feynman-parameter form Gamma(eps) (4 pi)^(eps-2) int dx Delta^-eps."""

    def delta(x: mp.mpf) -> mp.mpf:
        return m * m + x * (1 - x) * p2

    return mp.gamma(eps) / (4 * mp.pi) ** (2 - eps) * mp.quad(lambda x: delta(x) ** (-eps), [0, 1])


def _pole_coefficient(fn: Any) -> mp.mpf:
    """Extrapolate eps * fn(eps) to eps = 0 from points eps0 / 2^k by the interpolating polynomial."""
    mp.mp.dps = 30
    es = [_EPS0 / 2**k for k in range(_POINTS)]
    a = mp.matrix(_POINTS, _POINTS)
    b = mp.matrix(_POINTS, 1)
    for i, e in enumerate(es):
        for j in range(_POINTS):
            a[i, j] = e**j
        b[i] = e * fn(e)
    return mp.lu_solve(a, b)[0]


def _agrees(value: mp.mpf, want: mp.mpf) -> tuple[bool, float]:
    rel = float(abs(value - want) / abs(want))
    return rel < _TOLERANCE, rel


def counterterm(args: Any) -> Outcome:
    missing = [
        n
        for n, v in (
            ("signature", args.signature),
            ("loop_dimension", args.loop_dimension),
            ("scheme", args.scheme),
            ("interaction", args.interaction),
            ("masses", args.masses),
        )
        if v in (None, [])
    ]
    if missing:
        raise refuse_missing(
            "counterterm",
            missing,
            detail="the interaction term (your normalisation), the mass in masses (declared in scalars with the coupling), "
            "loop_dimension 4-2eps and the scheme (MS or MSbar) are yours; none has a default",
            suggestions={
                "signature": ["+---", "-+++"],
                "loop_dimension": ["4-2eps"],
                "scheme": ["MS", "MSbar"],
            },
        )
    need_conventions(
        args.signature, args.clifford or ("+" if args.signature == "+---" else "-")
    )  # the pole parts do not depend on it; asked for like every loop action
    if args.loop_dimension != "4-2eps":
        raise refuse_q(
            "counterterm_dimension",
            "counterterms are poles in epsilon: use loop_dimension 4-2eps",
            Status.UNSUPPORTED,
        )
    if len(args.masses) != 1 or args.masses[0] not in args.scalars:
        raise refuse_q(
            "missing_argument",
            "give the mass as one declared scalar in masses (and declare it, with the coupling, in scalars)",
            Status.PARSE_ERROR,
            code=InputCode.CONVENTION_MISSING,
            field="masses",
            symbols=["masses"],
        )
    mass = args.masses[0]
    couplings = [s for s in args.scalars if s != mass]
    if len(couplings) != 1:
        raise refuse_q(
            "missing_argument",
            "declare exactly the coupling and the mass in scalars (the coupling is the symbol of the interaction term)",
            Status.PARSE_ERROR,
            code=InputCode.CONVENTION_MISSING,
            field="scalars",
            symbols=["scalars"],
        )
    ratio, cname = _read_vertex(str(args.interaction), set(couplings))
    k = sp.Rational(ratio.numerator, ratio.denominator)
    lam = sp.Symbol(cname, positive=True)
    m = sp.Symbol(mass, positive=True)

    # route 1: symmetry factors from the Wick enumeration, pole parts from the closed forms
    tadpoles = _enumerate(str(args.interaction), cname, 2, 1)
    bubbles = _enumerate(str(args.interaction), cname, 4, 2)
    s_tad = [_symmetry(c) for c in tadpoles]
    s_bub = [_symmetry(c) for c in bubbles]
    if not tadpoles or not bubbles or 0 in s_tad + s_bub:
        raise refuse_q(
            "diagram_enumeration_failed",
            "the Wick enumeration did not list the one-loop diagrams with symmetry factors",
            Status.NOT_VERIFIED,
        )
    g = k * lam
    # the coefficient of the pole (unit = 1/epsilon); the scheme only decides what multiplies it
    coef_m2 = sp.simplify(sum((g / s) for s in s_tad) * m**2 / _LOOP)
    coef_g = sp.simplify(sum((g**2 / s) for s in s_bub) / _LOOP)
    coef_lam = sp.simplify(coef_g / k)
    delta = (
        r"\frac{1}{\epsilon}"
        if args.scheme == "MS"
        # `\ln(4\pi)`, never `\ln 4\pi`: the claim parser refuses an unbracketed argument of `\ln` as ambiguous,
        # so a reply restating the counterterm could not be linked to it (QA re-test).
        else r"\left(\frac{1}{\epsilon} - \gamma_E + \ln(4\pi)\right)"
    )

    out = Outcome(exact=False)
    scheme = "MS" if args.scheme == "MS" else r"\overline{\mathrm{MS}}"
    out.rows.append(
        _row(
            f"Mass counterterm ({scheme})",
            rf"\delta m^2 = {to_latex(coef_m2)}\,{delta}",
            "d = 4 - 2 epsilon; cancels the pole of the one-loop tadpole self-energy; 1/(16 pi^2) kept",
        )
    )
    out.rows.append(
        _row(
            f"Coupling counterterm ({scheme})",
            rf"\delta {to_latex(lam)} = {to_latex(coef_lam)}\,{delta}",
            "cancels the pole of the three one-loop bubbles (s, t and u channels) of the four-point function",
        )
    )
    out.rows.append(
        _row(
            f"Field-strength counterterm ({scheme})",
            r"\delta Z = 0",
            "the one-loop two-point function is the momentum-independent tadpole",
        )
    )

    # checks: the structure Wick enumeration gave
    out.checks.append(
        FieldToolCheck(
            name=f"enumeration: one-loop 1PI two-point diagrams {len(tadpoles)} (tadpole, symmetry factor "
            f"{', '.join(map(str, s_tad))}) and four-point diagrams {len(bubbles)} (bubbles, symmetry factors "
            f"{', '.join(map(str, s_bub))}), by the automorphism count of feynman_diagrams",
            passed=sorted(s_tad) == [2] and sorted(s_bub) == [2, 2, 2],
        )
    )
    out.checks.append(
        FieldToolCheck(
            name="the two-point diagram has one vertex and a self-loop, so its value does not depend on the external "
            "momentum and has no p^2-dependent pole: delta Z = 0",
            passed=all("vertices: 1 x" in c for c in tadpoles),
        )
    )
    # route 2: epsilon extrapolation of the integrals by quadrature, against the SHOWN coefficients
    mv = mp.mpf("1.3")
    lv = mp.mpf("0.7")
    p2 = mp.mpf("2.3") * mv * mv
    at = {m: sp.Float(str(mv), 30), lam: sp.Float(str(lv), 30)}
    tad = _pole_coefficient(lambda e: _tadpole_euclid(e, mv))  # pole of int_E 1/(l^2 + m^2)
    bub0 = _pole_coefficient(lambda e: _bubble_euclid_zero(e, mv))
    bubf = _pole_coefficient(lambda e: _bubble_feynman(e, mv, p2))
    gv = mp.mpf(str(k)) * lv if k.q == 1 else mp.mpf(k.p) / mp.mpf(k.q) * lv
    # the loop's pole is (g/2) x tadpole for the self-energy and (g^2/2) x bubble per channel for the four-point
    # function; the counterterm is minus that pole
    shown_m2 = mp.mpf(str(sp.N(coef_m2.subs(at), 30)))
    shown_g = mp.mpf(str(sp.N((coef_lam * k).subs(at), 30)))
    t_ok, t_rel = _agrees(shown_m2, -sum(gv / s for s in s_tad) * tad)
    b_ok, b_rel = _agrees(shown_g, sum(gv**2 / s for s in s_bub) * bub0)
    f_ok, f_rel = _agrees(shown_g, sum(gv**2 / s for s in s_bub) * bubf)
    out.checks.append(
        FieldToolCheck(
            name="numerical: the shown delta m^2 cancels the pole of the one-loop tadpole self-energy, with the "
            "tadpole integral evaluated by momentum-space quadrature at epsilon = 0.1 ... 0.0016 and extrapolated "
            f"to epsilon = 0 (relative difference {t_rel:.1e})",
            passed=t_ok,
        )
    )
    out.checks.append(
        FieldToolCheck(
            name="numerical: the shown coupling counterterm cancels the pole of the three one-loop bubbles, with the "
            "bubble integral by momentum-space quadrature at zero momentum and by its Feynman-parameter integral at "
            f"a spacelike momentum, extrapolated in epsilon (relative differences {b_rel:.1e}, {f_rel:.1e})",
            passed=b_ok and f_ok,
        )
    )
    if args.scheme == "MSbar":
        e1, e2 = mp.mpf("1e-3"), mp.mpf("1e-4")

        def diff(e: mp.mpf) -> mp.mpf:
            return abs(mp.gamma(e) * (4 * mp.pi) ** e - (1 / e - mp.euler + mp.log(4 * mp.pi)))

        out.checks.append(
            FieldToolCheck(
                name="numerical: Gamma(epsilon)(4 pi)^epsilon equals 1/epsilon - gamma_E + ln 4 pi up to terms that fall "
                "like epsilon (the MS-bar subtraction)",
                passed=bool(diff(e2) < diff(e1) * 0.2 and diff(e1) < 0.5),
            )
        )
    out.conditions += [
        f"Vertex factor -i g with g = {to_latex(g)} read from your interaction term; real scalar, d = 4 - 2 epsilon; "
        "the counterterms are the pole parts only (no mu dependence) and each cancels the pole of its one-loop 1PI function.",
        "Scheme "
        + (
            "MS: delta = (coefficient)/epsilon."
            if args.scheme == "MS"
            else "MS-bar: delta = (coefficient)(1/epsilon - gamma_E + ln 4 pi)."
        ),
        "One loop only: the 1/(16 pi^2) is part of the counterterm (an A_0 or B_0 carries it outside).",
    ]
    return out
