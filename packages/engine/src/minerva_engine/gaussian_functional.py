"""Finite Euclidean Gaussian integrals, signed fermion contractions and formal perturbations."""

from __future__ import annotations

import itertools
import math
import re
from collections.abc import Callable
from fractions import Fraction
from functools import cache
from typing import Annotated, Any, Literal

import sympy as sp
from pydantic import BaseModel, ConfigDict, Field, ValidationError

Entry = Annotated[str, Field(min_length=1, max_length=32)]
Index = Annotated[int, Field(ge=0, le=3, strict=True)]
_RATIONAL = re.compile(r"[+-]?[0-9]{1,10}(?:/[1-9][0-9]{0,9})?")
Moment = Callable[[tuple[int, ...]], Any]


class GaussianFunctionalInput(BaseModel):
    """Dimensionless fields on a finite regulator. Matrix entries are exact rational numbers."""

    model_config = ConfigDict(extra="forbid")
    kernel: list[Annotated[list[Entry], Field(min_length=1, max_length=4)]] = Field(
        min_length=1, max_length=4, description="Quadratic kernel K as exact integers or fractions."
    )
    statistics: Literal["boson", "fermion"] = "boson"
    action: Literal[
        "generating_functional", "correlator", "connected", "perturbation", "oscillatory"
    ] = "generating_functional"
    regularisation: Literal["gaussian_damping"] | None = Field(
        default=None,
        description="oscillatory only, required: gaussian_damping = convergence factor exp(-eps x^T x), eps -> 0+.",
    )
    source: list[Entry] | None = Field(
        default=None,
        max_length=4,
        description="oscillatory only: real source J as exact rationals (omit for J = 0).",
    )
    indices: list[Index] = Field(
        default_factory=list,
        max_length=8,
        description="Ordered zero-based field insertions; fermion pairs are psi[i], bar-psi[j].",
    )
    interaction: list[Index] = Field(
        default_factory=list,
        max_length=4,
        description="Indices of one monomial V for a formal exp(-g V) perturbation; no factorial.",
    )
    order: Literal[1, 2] = 1


def _result(
    status: str,
    message: str,
    *,
    rows: list[dict[str, str]] | None = None,
    checks: list[str] | None = None,
    conditions: list[str] | None = None,
) -> dict[str, Any]:
    return dict(
        status=status,
        message=message,
        rows=rows or [],
        checks=checks or [],
        conditions=conditions or [],
    )


def _row(label: str, expression: Any) -> dict[str, str]:
    return {"label": label, "latex": sp.latex(expression)}


def _moments(covariance: Any) -> Moment:
    @cache
    def wick(indices: tuple[int, ...]) -> Any:
        if len(indices) % 2:
            return sp.S.Zero
        if not indices:
            return sp.S.One
        first, rest = indices[0], indices[1:]
        return sum(
            covariance[first, other] * wick(rest[:i] + rest[i + 1 :])
            for i, other in enumerate(rest)
        )

    return wick


def _check_moment(kernel: Any, indices: tuple[int, ...], moment: Moment) -> bool:
    """Check all coordinates of Gaussian integration by parts against the original action."""
    if not indices:
        return bool(moment(()) == 1)
    rest = indices[1:]
    for i in range(kernel.rows):
        lhs = sum(kernel[i, j] * moment(tuple(sorted((j, *rest)))) for j in range(kernel.cols))
        rhs = sum(moment(rest[:k] + rest[k + 1 :]) for k, item in enumerate(rest) if i == item)
        if lhs != rhs:
            return False
    return True


def _cumulant(indices: tuple[int, ...], moment: Moment) -> Any:
    """Invert the full-moment to connected-moment relation, anchoring each block at index 0."""

    @cache
    def connected(items: tuple[int, ...]) -> Any:
        value = moment(items)
        for mask in range(1 << (len(items) - 1)):
            take = (items[0], *(i for k, i in enumerate(items[1:]) if mask & (1 << k)))
            rest = tuple(i for k, i in enumerate(items[1:]) if not mask & (1 << k))
            if rest:
                value -= connected(take) * moment(rest)
        return value

    return connected(indices)


def _bosons(args: GaussianFunctionalInput, kernel: Any, inverse: Any) -> dict[str, Any]:
    if kernel != kernel.T or any(kernel[:i, :i].det() <= 0 for i in range(1, kernel.rows + 1)):
        return _result(
            "unsupported", "The real Euclidean Gaussian needs a symmetric positive-definite kernel."
        )
    conditions = [
        "Real Euclidean Gaussian on the stated finite regulator; centered measure, normalized at zero source."
    ]
    checks = [
        "All leading principal minors are positive and K times the covariance is exactly the identity."
    ]
    sources = sp.Matrix(sp.symbols(f"J_0:{kernel.rows}", real=True))
    log_z = (sources.T * inverse * sources)[0] / 2
    if sp.hessian(log_z, sources) != inverse or log_z.subs(dict.fromkeys(sources, 0)) != 0:
        return _result(
            "not_verified", "The Gaussian source derivatives or normalization did not agree."
        )
    checks.append(
        "The source Hessian equals the covariance and the normalized log functional vanishes at zero source."
    )
    rows = [_row("Covariance", inverse)]
    if args.action == "generating_functional":
        rows += [
            _row("Normalized log generating function", log_z),
            _row(
                "Zero-source integral with flat Lebesgue measure",
                (2 * sp.pi) ** (sp.Rational(kernel.rows, 2)) / sp.sqrt(kernel.det()),
            ),
        ]
        return _result(
            "ok",
            "Completed the square in the supplied quadratic action.",
            rows=rows,
            checks=checks,
            conditions=conditions,
        )
    ids = tuple(sorted(args.indices))
    moment = _moments(inverse)
    if args.action != "perturbation":
        if not _check_moment(kernel, ids, moment):
            return _result("not_verified", "Wick contraction failed Gaussian integration by parts.")
        checks.append(
            "The requested Wick moment satisfies integration by parts in every coordinate of the input action."
        )
        value = moment(ids)
        if args.action == "connected":
            if not ids:
                return _result(
                    "unsupported", "Specify at least one insertion for a connected correlator."
                )
            value = _cumulant(ids, moment)
            expected = inverse[ids[0], ids[1]] if len(ids) == 2 else 0
            if value != expected:
                return _result(
                    "not_verified",
                    "Connected contractions disagree with the log-source derivative.",
                )
            checks.append(
                "The moment-cumulant relation agrees with the derivative of the quadratic log generating function."
            )
        rows.append(
            _row("Connected correlator" if args.action == "connected" else "Full correlator", value)
        )
    else:
        if not args.interaction:
            return _result("unsupported", "Specify the monomial multiplying the formal coupling g.")
        terms: list[Any] = []
        norm: list[Any] = []
        coefficients: list[Any] = []
        for n in range(args.order + 1):
            v = tuple(sorted(args.interaction * n))
            inserted = tuple(sorted(ids + v))
            if not all(_check_moment(kernel, indices, moment) for indices in (v, inserted)):
                return _result(
                    "not_verified", "A perturbative coefficient failed integration by parts."
                )
            factor = sp.Rational((-1) ** n, math.factorial(n))
            terms.append(factor * moment(inserted))
            norm.append(factor * moment(v))
            coefficients.append(
                terms[n] - sum(norm[k] * coefficients[n - k] for k in range(1, n + 1))
            )
        if any(
            sum(norm[k] * coefficients[n - k] for k in range(n + 1)) != term
            for n, term in enumerate(terms)
        ):
            return _result(
                "not_verified", "The normalized series did not reconstruct its numerator."
            )
        g = sp.Symbol("g")
        rows.append(
            _row(
                f"Normalized full correlator through order {args.order}",
                sum(v * g**n for n, v in enumerate(coefficients)),
            )
        )
        checks.append(
            "Every inserted moment satisfies Gaussian integration by parts; series multiplication cancels vacuum factors through the requested order."
        )
        conditions.append(
            "Formal expansion of exp(-g V); no convergence or continuum limit is asserted."
        )
    return _result(
        "ok",
        "Computed the requested finite-regulator insertion.",
        rows=rows,
        checks=checks,
        conditions=conditions,
    )


def _wedge(left: int, right: int) -> int:
    if left & right:
        return 0
    swaps = sum(
        (right & ((1 << i) - 1)).bit_count() for i in range(left.bit_length()) if left & (1 << i)
    )
    return -1 if swaps % 2 else 1


def _fermions(args: GaussianFunctionalInput, kernel: Any, inverse: Any) -> dict[str, Any]:
    if args.action not in ("generating_functional", "correlator"):
        return _result(
            "unsupported",
            "Finite Grassmann integrals support the Gaussian generating functional and ordered full correlators.",
        )
    n = kernel.rows
    ids = tuple(args.indices)
    if len(ids) % 2:
        return _result("unsupported", "Give complete ordered psi, bar-psi pairs.")
    # Exterior basis: psi_i,bar-psi_i interleaved. The top ordered monomial integrates to +1.
    exponential = {0: sp.S.One}
    for i, j in itertools.product(range(n), repeat=2):
        a, b = 1 << (2 * i + 1), 1 << (2 * j)
        monomial = a | b
        coefficient = -kernel[i, j] * _wedge(a, b)
        if coefficient:
            for mask, value in list(exponential.items()):
                sign = _wedge(mask, monomial)
                if sign:
                    key = mask | monomial
                    exponential[key] = exponential.get(key, 0) + sign * coefficient * value
    top = (1 << (2 * n)) - 1
    determinant = kernel.det()
    if exponential.get(top, 0) != determinant:
        return _result("not_verified", "Berezin integration disagrees with the determinant.")

    def insertion(indices: tuple[int, ...]) -> Any:
        mask, sign = 0, 1
        for offset, i in enumerate(indices):
            bit = 1 << (2 * i + (offset % 2))
            sign *= _wedge(mask, bit)
            mask |= bit
        remaining = top ^ mask
        return sign * _wedge(mask, remaining) * exponential.get(remaining, 0) / determinant

    def minor(indices: tuple[int, ...]) -> Any:
        return inverse.extract(indices[::2], indices[1::2]).det() if indices else sp.S.One

    conditions = [
        "Complex paired Grassmann fields on a finite regulator. Weight exp(-bar-psi K psi). The ordered interleaved volume monomial integrates to +1."
    ]
    checks = [
        "The top exterior coefficient equals det K and K times its inverse equals the identity."
    ]
    rows = [
        _row("Zero-source Berezin integral", determinant),
        _row("Ordered two-point kernel", inverse),
    ]
    if args.action == "generating_functional":
        for k in range(1, n + 1):
            for left, right in itertools.product(itertools.combinations(range(n), k), repeat=2):
                indices = tuple(i for pair in zip(left, right, strict=True) for i in pair)
                if insertion(indices) != minor(indices):
                    return _result(
                        "not_verified", "A source coefficient disagrees with exterior integration."
                    )
        checks.append("Every ordered source minor agrees with direct exterior-algebra integration.")
        rows.append(
            {
                "label": "Normalized functional with independent Grassmann sources",
                "latex": r"Z[\bar\eta,\eta]/Z[0]=\exp\!\left(\bar\eta K^{-1}\eta\right)",
            }
        )
    else:
        value = insertion(ids)
        if value != minor(ids):
            return _result(
                "not_verified", "The signed Wick determinant disagrees with direct insertion."
            )
        checks.append("An explicit Berezin insertion agrees with the signed Wick determinant.")
        rows.append(_row("Ordered full correlator", value))
    return _result(
        "ok",
        "Computed the finite Grassmann Gaussian.",
        rows=rows,
        checks=checks,
        conditions=conditions,
    )


def matrix_of(args: GaussianFunctionalInput) -> Any:
    return sp.Matrix([[sp.Rational(Fraction(x.strip())) for x in row] for row in args.kernel])


def _oscillatory(args: GaussianFunctionalInput, matrix: Any, n: int) -> dict[str, Any]:
    from . import oscillatory_gaussian as osc

    if args.regularisation is None:
        return _result(
            "parse_error",
            "Name the regularisation: the value is defined by a convergence factor, "
            "regularisation=gaussian_damping (exp(-eps x^T x), eps -> 0+). There is no default.",
        )
    if (
        args.statistics != "boson"
        or args.indices
        or args.interaction
        or "order" in args.model_fields_set
    ):
        return _result(
            "unsupported", "The oscillatory action takes only a real bosonic kernel and source."
        )
    source_entries = args.source if args.source is not None else ["0"] * n
    if len(source_entries) != n or any(not _RATIONAL.fullmatch(x.strip()) for x in source_entries):
        return _result("parse_error", "The source needs one exact rational per kernel row.")
    if matrix != matrix.T:
        return _result(
            "unsupported", "The kernel A must be real symmetric; it is never symmetrised."
        )
    if matrix.det() == 0:
        return _result(
            "unsupported",
            "A is degenerate: a zero mode makes the oscillatory integral divergent or ill-defined.",
        )
    source = sp.Matrix([sp.Rational(Fraction(x.strip())) for x in source_entries])
    value, sgn, det = osc.closed_form(matrix, source)
    checks = osc.check(matrix, source, value)
    if not all(checks.values()):
        return _result(
            "not_verified",
            "The oscillatory Gaussian closed form disagreed with an independent check.",
            checks=[f"{k}: {'passed' if v else 'FAILED'}" for k, v in checks.items()],
        )
    return _result(
        "ok",
        "Computed the oscillatory Gaussian integral, checked numerically.",
        rows=[
            {
                "label": "Oscillatory integral",
                "latex": osc.closed_form_latex(
                    n, sgn, det, sp.nsimplify((source.T * matrix.inv() * source)[0, 0])
                ),
            },
            {"label": "Signature (positive minus negative)", "latex": str(sgn)},
            {"label": "Determinant of A", "latex": sp.latex(det)},
        ],
        checks=[
            "Contour rotation x = exp(i pi sgn/4) y in each numerical eigen-direction, Gaussian quadrature.",
            "The damped integral exp(-eps x^2) by composite quadrature, error shrinking at eps = 0.08, 0.04, 0.02."
            + (" mpmath Fresnel integrals agree." if n == 1 else ""),
        ],
        conditions=[
            "Defined by the convergence factor exp(-eps x^T x) as eps -> 0+ (the researcher's choice); "
            "value = (2 pi)^{n/2} |det A|^{-1/2} exp(i pi sgn(A)/4) exp(-i J^T A^{-1} J / 2).",
            "A real symmetric nondegenerate; J real. Not an absolutely convergent integral.",
        ],
    )


def op_gaussian_functional(payload: dict[str, Any]) -> dict[str, Any]:
    try:
        args = GaussianFunctionalInput.model_validate(payload.get("input", payload))
    except ValidationError:
        return _result(
            "parse_error", "Provide a bounded finite Gaussian kernel and valid insertion indices."
        )
    n = len(args.kernel)
    if any(len(row) != n for row in args.kernel) or any(
        i >= n for i in (*args.indices, *args.interaction)
    ):
        return _result(
            "parse_error", "The kernel must be square and each index must name a kernel row."
        )
    if any(not _RATIONAL.fullmatch(x.strip()) for row in args.kernel for x in row):
        return _result(
            "parse_error",
            "Kernel entries must be bounded exact integers or fractions with positive denominator.",
        )
    if args.action == "oscillatory":
        return _oscillatory(args, matrix_of(args), n)
    if args.regularisation is not None or args.source is not None:
        return _result("unsupported", "regularisation and source belong to the oscillatory action.")
    if (args.interaction or "order" in args.model_fields_set) and args.action != "perturbation":
        return _result("unsupported", "Interaction inputs require the perturbation action.")
    if args.action == "generating_functional" and args.indices:
        return _result("unsupported", "Use the correlator action for supplied insertions.")
    matrix = sp.Matrix([[sp.Rational(Fraction(x.strip())) for x in row] for row in args.kernel])
    if matrix.det() == 0:
        return _result(
            "unsupported",
            "The quadratic kernel has a zero mode; specify a regulator or a constrained subspace.",
        )
    inverse = matrix.inv()
    if matrix * inverse != sp.eye(n):
        return _result("not_verified", "The proposed covariance did not invert the input kernel.")
    return (_bosons if args.statistics == "boson" else _fermions)(args, matrix, inverse)
