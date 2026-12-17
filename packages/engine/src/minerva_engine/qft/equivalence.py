"""``dirac_algebra`` action ``equivalent``: are two gamma-matrix expressions equal as 4x4 matrices?

The exact route proposes (both sides reduced by the Clifford relation, summed indices removed) and is reported apart;
the deciding check is explicit Dirac and Weyl matrices at random rational momenta and scalar values, every value of
each free index, compared at 40 digits and a disagreement confirmed at 80. A disagreement is a witness: the free
index values and the momenta where the two matrices differ. Agreement is "no disagreement found at these points".
"""

from __future__ import annotations

import itertools
import random
from collections import Counter
from fractions import Fraction
from typing import Any

import mpmath as mp
import sympy as sp

from ..field_report import FieldToolCheck, FieldToolRow
from ..latexprint import to_latex
from ..models import Status
from ..notation.models import InputCode
from ..quantum.common import Outcome
from . import algebra, exactmat
from .conventions import Convention, need_conventions, refuse_missing, refuse_q
from .notation import (
    GREEK,
    WPoly,
    canon_momentum,
    dot_pairs,
    free_labels,
    momentum_tex,
    read_dirac,
)

EQUAL_TOL = mp.mpf("1e-30")
FAIL_TOL = mp.mpf("1e-12")
POINTS = 3


def _scalars(names: list[str]) -> dict[str, sp.Symbol]:
    out: dict[str, sp.Symbol] = {}
    for n in names:
        if n in ("d", "i", "I"):
            raise refuse_q(
                "reserved_scalar_name",
                f"'{n}' is reserved (dimension or imaginary unit)",
                Status.PARSE_ERROR,
            )
        out[n] = sp.Symbol(n, positive=True)
    return out


def _free_of(poly: WPoly) -> set[str]:
    out: set[str] = set()
    for w in poly:
        out |= set(free_labels(w))
    return out


def _coef(c: sp.Expr, sub: dict[sp.Symbol, Fraction], dps: int) -> mp.mpc:
    val = sp.N(
        c.subs({k: sp.Rational(v.numerator, v.denominator) for k, v in sub.items()}), dps + 8
    )
    re, im = val.as_real_imag()
    return mp.mpc(mp.mpf(str(re)), mp.mpf(str(im)))


def eval_poly(
    poly: WPoly,
    gam: list[Any],
    g5: Any,
    eta: list[int],
    moms: dict[str, list[mp.mpf]],
    sub: dict[sp.Symbol, Fraction],
    free: dict[str, int],
    dps: int,
) -> tuple[Any, mp.mpf]:
    """The matrix of ``poly`` at the free-index values ``free`` and the sum of the terms' sizes."""
    total = exactmat.zeros()
    scale = mp.mpf(0)
    slashes = {n: exactmat.slash(gam, eta, v) for n, v in moms.items()}
    for word, coef in poly.items():
        cnt = Counter(it[1] for it in word if it[0] == "i" and not it[1].startswith("#"))
        summed = sorted(k for k, n in cnt.items() if n == 2)
        cval = _coef(coef, sub, dps)
        term = exactmat.zeros()
        for vals in itertools.product(range(4), repeat=len(summed)):
            assign = {**free, **dict(zip(summed, vals, strict=True))}
            weight = 1
            for v in vals:
                weight *= eta[v]
            m = exactmat.eye()
            for it in word:
                if it[0] == "i":
                    idx = int(it[1][1:]) if it[1].startswith("#") else assign[it[1]]
                    m = m @ gam[idx]
                elif it[0] == "p":
                    m = m @ slashes[it[1]]
                else:
                    m = m @ g5
            term = term + weight * m
        total = total + cval * term
        scale += abs(cval) * exactmat.max_abs(term)
    return total, scale


def _refuse_free(left: set[str], right: set[str]) -> Exception:
    return refuse_q(
        "free_indices_differ",
        "the two sides have different free indices ("
        + ", ".join(sorted(left))
        + " against "
        + ", ".join(sorted(right))
        + "); both sides must carry the same free Lorentz indices",
        Status.PARSE_ERROR,
        code=InputCode.INDEX_POSITION,
        field="other",
        symbols=sorted(left ^ right),
    )


def _same_words(a: WPoly, b: WPoly) -> bool:
    keys = set(a) | set(b)
    return all(sp.expand(a.get(k, 0) - b.get(k, 0)) == 0 for k in keys)


def equivalent(args: Any) -> Outcome:
    missing = [
        n
        for n, v in (
            ("signature", args.signature),
            ("clifford", args.clifford),
            ("dimension", args.dimension),
            ("expression", args.expression),
            ("other", args.other),
        )
        if v is None
    ]
    if missing:
        raise refuse_missing(
            "equivalent",
            missing,
            detail="two gamma-matrix expressions `expression` and `other`; the conventions are yours",
            suggestions={"signature": ["+---", "-+++"], "clifford": ["+", "-"], "dimension": ["4"]},
        )
    conv: Convention = need_conventions(args.signature, args.clifford)
    if args.dimension != "4":
        raise refuse_q(
            "dimension_unsupported",
            "equality of two gamma-matrix expressions is decided with explicit 4x4 matrices, so dimension 4 only "
            "(an identity that holds only for symbolic d is not a statement about 4x4 matrices)",
            Status.UNSUPPORTED,
        )
    sc = _scalars(args.scalars)
    moms = [canon_momentum(m) for m in args.momenta]
    left = read_dirac(args.expression, moms, sc, numeric_indices=True, dot_products=True)
    right = read_dirac(args.other, moms, sc, numeric_indices=True, dot_products=True)
    fl, fr = _free_of(left), _free_of(right)
    if left and right and fl != fr:
        raise _refuse_free(fl, fr)
    free_names = sorted(fl | fr)
    has_hash = any(it[0] == "i" and it[1].startswith("#") for w in (*left, *right) for it in w)

    out = Outcome(exact=False)
    # ------------------------------------------------------------------ route 1: Clifford reduction (proposes)
    reduced_equal: bool | None = None
    if not has_hash:
        lr = algebra.eliminate_contractions(left, conv, sp.Integer(4), True)
        rr = algebra.eliminate_contractions(right, conv, sp.Integer(4), True)
        reduced_equal = _same_words(lr, rr)
    # ------------------------------------------------------------------ route 2: explicit matrices at exact points
    witness: dict[str, Any] | None = None
    names = list(moms)
    sym_values = list(sc.values())
    seen = 0
    first_ok: dict[str, Any] | None = None
    for rep in exactmat.REPS:
        gam = exactmat.gamma_mats(conv, rep)
        g5 = exactmat.gamma5_mat(gam)
        eta = [conv.sigma * (1 if mu == 0 else -1) for mu in range(4)]
        for k in range(POINTS):
            rng = random.Random(1000 * k + (7 if rep == "weyl" else 3))  # noqa: S311
            mv = {n: exactmat.rational_vector(rng) for n in names}
            sv = {s: exactmat.rational_value(rng) for s in sym_values}
            for vals in itertools.product(range(4), repeat=len(free_names)):
                free = dict(zip(free_names, vals, strict=True))
                diff, size = _diff(left, right, gam, g5, eta, mv, sv, free, 40)
                seen += 1
                ctx = {"rep": rep, "free": free, "moms": mv, "scalars": sv}
                if first_ok is None:
                    first_ok = {**ctx, "size": size}
                if diff > EQUAL_TOL * size:
                    witness = {**ctx, "diff": diff, "size": size}
                    break
            if witness:
                break
        if witness:
            break
    if witness is None:
        if first_ok is None:  # pragma: no cover
            raise RuntimeError("no first point")
        gam = exactmat.gamma_mats(conv, "dirac")
        eta = [conv.sigma * (1 if mu == 0 else -1) for mu in range(4)]
        d80, s80 = _diff(
            left,
            right,
            gam,
            exactmat.gamma5_mat(gam),
            eta,
            first_ok["moms"],
            first_ok["scalars"],
            {n: 0 for n in free_names},
            80,
        )
        agree80 = d80 <= mp.mpf("1e-70") * s80
        out.rows.append(
            FieldToolRow(
                label="Verdict",
                latex=r"\text{the two expressions are equal as }4\times4\text{ matrices}",
                condition="no disagreement found at the points checked (evidence, not a proof for all momenta)",
            )
        )
        out.checks.append(
            FieldToolCheck(
                name=(
                    f"numerical: explicit 4x4 matrices in the Dirac and Weyl representations, {seen} points "
                    f"(rational momenta and scalar values, every value of the free indices "
                    f"{', '.join(free_names) or '(none)'}), the matrices agree to 40 digits and the first point at 80"
                ),
                passed=agree80,
            )
        )
        out.message = "equal: the two gamma-matrix expressions agree as explicit matrices at every point checked."
    else:
        gam = exactmat.gamma_mats(conv, witness["rep"])
        g5 = exactmat.gamma5_mat(gam)
        eta = [conv.sigma * (1 if mu == 0 else -1) for mu in range(4)]
        d80, s80 = _diff(
            left, right, gam, g5, eta, witness["moms"], witness["scalars"], witness["free"], 80
        )
        confirmed = witness["diff"] > FAIL_TOL * witness["size"] and d80 > FAIL_TOL * s80
        rel = float(d80 / s80) if s80 else 0.0
        out.rows.append(
            FieldToolRow(
                label="Verdict",
                latex=r"\text{the two expressions are not equal as }4\times4\text{ matrices}",
                condition="a witness is below",
            )
        )
        fv = ", ".join(f"{k} = {v}" for k, v in witness["free"].items()) or "no free index"
        mv_tex = r",\quad ".join(
            f"{momentum_tex(n)} = {exactmat.vec_latex(v)}" for n, v in witness["moms"].items()
        )
        sv_tex = r",\quad ".join(
            f"{to_latex(s)} = {to_latex(sp.Rational(v.numerator, v.denominator))}"
            for s, v in witness["scalars"].items()
        )
        out.rows.append(
            FieldToolRow(
                label="Witness",
                latex=r"\text{"
                + f"{witness['rep']} representation, {fv}"
                + r"}"
                + (r",\quad " + mv_tex if mv_tex else "")
                + (r",\quad " + sv_tex if sv_tex else ""),
                condition=f"largest entry of (left - right) is {rel:.2e} of the size of the terms",
            )
        )
        out.checks.append(
            FieldToolCheck(
                name="numerical: the difference of the explicit matrices is large at 40 and again at 80 digits "
                "(a confirmed disagreement, not rounding)",
                passed=confirmed,
            )
        )
        out.message = "not equal: the explicit matrices differ at the witness shown."
    # ------------------------------------------------------------------ the exact route, reported apart
    if reduced_equal is True:
        out.conditions.append(
            "exact route: after removing every summed index with the Clifford relation the two sides are the same sum of gamma words"
        )
    elif reduced_equal is False:
        out.conditions.append(
            "exact route: the reduced words differ as written (the sides may still be equal after reordering gamma matrices); the explicit matrices decide"
        )
    else:
        out.conditions.append("exact route skipped: numeric indices gamma^0..gamma^3 are used")
    sign = "+" if conv.c == 1 else "-"
    out.conditions.append(
        f"Metric signature {conv.signature}; {{gamma^mu, gamma^nu}} = {sign}2 g^(mu nu); p-slash = gamma^mu p_mu; "
        "gamma5 = i gamma^0 gamma^1 gamma^2 gamma^3; four dimensions; summed indices are written out over 0..3."
    )
    return out


def _diff(
    left: WPoly,
    right: WPoly,
    gam: list[Any],
    g5: Any,
    eta: list[int],
    mv: dict[str, list[Fraction]],
    sv: dict[sp.Symbol, Fraction],
    free: dict[str, int],
    dps: int,
) -> tuple[mp.mpf, mp.mpf]:
    # A scalar product p.q the user wrote is computed from the same momenta in the user's metric: sum eta_mu p^mu q^mu.
    dots = {**dot_pairs(left), **dot_pairs(right)}
    sv = {
        **sv,
        **{
            sym: sum((Fraction(eta[mu]) * mv[a][mu] * mv[b][mu] for mu in range(4)), Fraction(0))
            for sym, (a, b) in dots.items()
        },
    }
    with mp.workdps(dps):
        moms = {n: [exactmat.frac_mp(x) for x in v] for n, v in mv.items()}
        lm, ls = eval_poly(left, gam, g5, eta, moms, sv, free, dps)
        rm, rs = eval_poly(right, gam, g5, eta, moms, sv, free, dps)
        size = max(ls, rs, mp.mpf("1e-300"))
        return exactmat.max_abs(lm - rm), size


__all__ = ["GREEK", "equivalent"]
