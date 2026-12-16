"""Estimation theory: the Cramér-Rao bound, exponential-family form and the delta method.

Each result is derived by differentiation or by splitting the log density, and then checked by a route
that does not produce it:

* `cramer_rao` and `delta_method` give g'(theta)^2 / (n I(theta)). The information is checked against the
  variance of the score by quadrature (`fisher._verify`), g' against a central difference of g, and the
  whole bound against a number built from the quadrature information and the central difference alone.
* `exponential_family` splits log f(x; theta) into h(x) exp(eta(theta) T(x) - A(theta)); the split is checked
  against the density at sampled (x, theta) points and A'(eta) against E[T] by quadrature or summation.

The Cramér-Rao inequality holds for estimators that are unbiased for g(theta) with finite variance, under
regularity conditions (a support that does not depend on theta, differentiation under the integral sign,
0 < I(theta) < infinity). Those are premises of the result, stated as such: the user's estimator is never
examined. The delta method is an asymptotic statement about the maximum-likelihood estimator and is never
called exact.
"""

from __future__ import annotations

import time
from collections.abc import Callable

import mpmath as mp
import sympy as sp

from ..distributions.models import Condition
from ..errors import ParseError
from ..latexprint import to_latex, to_text
from ..models import ExpressionInput, Limits, Status
from ..ops import parse_expression
from . import fisher
from .models import StatCheck, StatModelInput, StatModelResult, StatStep
from .numeric import DPS, Numeric
from .statmodel_types import Reading, Refusal

REL = mp.mpf(10) ** -9  # numerical derivatives and quadratures are good to about 1e-12
STEP = sp.Rational(1, 10**10)

ASYMPTOTIC_NOTE = "asymptotic (large n), not exact"
CRB_PREMISE = (
    "the estimator is unbiased for g(theta) and has finite variance, and the regularity conditions of the "
    "Cramér-Rao inequality hold (the support does not depend on theta, differentiation under the integral "
    "sign is allowed, 0 < I(theta) < infinity); Minerva never examines the estimator"
)
DELTA_PREMISE = (
    "the estimator is the maximum-likelihood estimator, which under regularity conditions is consistent and "
    "asymptotically normal with variance 1 / (n I(theta)); this is a limit statement for large n, not an "
    "exact variance at any finite n"
)
IID_PREMISE = "the observations are independent and identically distributed"


# ---------------------------------------------------------------------------------- shared pieces


def _theta(data: StatModelInput, reading: Reading) -> sp.Symbol:
    if len(data.estimate) != 1:
        raise Refusal(
            Status.PARSE_ERROR,
            "parse_error",
            "name exactly one parameter in `estimate`: this action is for a one-parameter question "
            "(the other parameters are given values)",
        )
    return reading.family.symbols[data.estimate[0]]


def _read_function(
    data: StatModelInput, reading: Reading, theta: sp.Symbol, limits: Limits, *, required: bool
) -> sp.Expr:
    """The user's g(theta): an expression in the estimated parameter (and the given parameters' symbols)."""
    if data.function is None:
        if required:
            raise Refusal(
                Status.CONDITIONS_NOT_SATISFIED,
                "parameter_missing",
                "give the function g of the parameter whose estimator is wanted (for example 'lam**2'); "
                "it is the user's choice and is never assumed",
            )
        return theta
    g = parse_expression(
        ExpressionInput(input=data.function, format="text", assumptions=data.assumptions), limits
    )
    known = {s.name: s for e in reading.exprs.values() for s in e.free_symbols}
    known[theta.name] = theta
    stray = sorted(s.name for s in g.free_symbols if s.name not in known)
    if stray:
        raise Refusal(
            Status.PARSE_ERROR,
            "parse_error",
            f"g may use only the parameter {theta.name} and the symbols of the given parameters; "
            f"found {stray}",
        )
    g = g.xreplace({s: known[s.name] for s in g.free_symbols})
    if not g.has(theta):
        raise Refusal(
            Status.UNSUPPORTED,
            "unsupported_form",
            f"g does not depend on {theta.name}: there is nothing to bound or estimate",
        )
    return g


def _count_and_premises(
    data: StatModelInput, reading: Reading
) -> tuple[sp.Expr, list[str], sp.Expr | None]:
    """(factor, premises, n): the information of n iid observations is n times that of one."""
    count = reading.count
    assert count is not None  # noqa: S101 - read_model fills it for every action but moments
    premises: list[str] = []
    factor: sp.Expr = sp.Integer(1)
    if count.n is not None and count.n != 1:
        if data.iid is not True:
            raise Refusal(
                Status.CONDITIONS_NOT_SATISFIED,
                "independence_not_declared",
                "the information of several observations is n times that of one only if they are "
                "independent and identically distributed; state that",
            )
        premises.append(IID_PREMISE)
        factor = count.n
    return factor, premises, count.n


def _regular(reading: Reading) -> None:
    if not reading.family.regular:
        raise Refusal(
            Status.UNSUPPORTED,
            "regularity_not_satisfied",
            f"the support of the {reading.family.title} family depends on its parameter: "
            "differentiation under the integral sign is not allowed, so the Fisher information and the "
            "Cramér-Rao inequality are not available (the bound is not valid for this family)",
        )


def _evaluate(expr: sp.Expr, point: dict[sp.Symbol, sp.Rational]) -> mp.mpf:
    with mp.workdps(DPS):
        return mp.mpf(str(sp.N(expr.subs(point), DPS + 10)))


def _close(a: mp.mpf, b: mp.mpf, tol: mp.mpf = REL) -> bool:
    return bool(abs(a - b) <= tol * max(1, abs(b)))


def _check_derivative(reading: Reading, g: sp.Expr, gp: sp.Expr, theta: sp.Symbol) -> StatCheck:
    """g' against a central difference of g at sampled parameter points (no symbolic differentiation)."""
    check = StatCheck(
        kind="derivative",
        method="g' against a central difference of g at sampled parameter values",
    )
    for point, _ in fisher._samples(reading):
        if theta not in point:
            continue
        theta0 = point[theta]
        plus = {**point, theta: theta0 + STEP}
        minus = {**point, theta: theta0 - STEP}
        with mp.workdps(DPS):
            numeric = (_evaluate(g, plus) - _evaluate(g, minus)) / (2 * mp.mpf(str(float(STEP))))
            shown = _evaluate(gp, point)
        check.points_checked += 1
        check.points_agreed += _close(shown, numeric)
    check.passed = check.points_checked >= 3 and check.points_agreed == check.points_checked
    return check


def _numeric_bound(
    data: StatModelInput,
    reading: Reading,
    g: sp.Expr,
    theta: sp.Symbol,
    bound: sp.Expr,
    factor: sp.Expr,
    deadline: float,
) -> StatCheck:
    """The whole bound against (central difference of g)^2 / (n * quadrature information), point by point."""
    check = StatCheck(
        kind="bound",
        method="the bound against (central difference of g)^2 / (n times the variance of the score by "
        "quadrature or summation), at sampled parameter values",
    )
    symbols = [s for s in (bound.free_symbols | factor.free_symbols) if isinstance(s, sp.Symbol)]
    for k, (point, values) in enumerate(fisher._samples(reading)):
        if time.monotonic() > deadline:
            break
        if theta not in point:
            continue
        reference = fisher._numeric_information(data, reading, values, deadline)
        if reference is None:
            continue
        info1 = reference[0][0, 0]
        extra = sorted(set(symbols) - set(point), key=lambda s: s.name)
        full = {**point, **{s: sp.Integer(2 + (k + i) % 5) for i, s in enumerate(extra)}}
        theta0 = point[theta]
        with mp.workdps(DPS):
            derivative = (
                _evaluate(g, {**point, theta: theta0 + STEP})
                - _evaluate(g, {**point, theta: theta0 - STEP})
            ) / (2 * mp.mpf(str(float(STEP))))
            n_value = _evaluate(factor, full)
            expected = derivative**2 / (n_value * info1)
            shown = _evaluate(bound, full)
        check.points_checked += 1
        check.points_agreed += _close(shown, expected)
    check.passed = check.points_checked >= 3 and check.points_agreed == check.points_checked
    return check


def _read_bound_candidate(
    data: StatModelInput, factor: sp.Expr, reading: Reading, limits: Limits
) -> sp.Expr:
    text = (data.candidate or {}).get("bound")
    if text is None or set(data.candidate or {}) - {"bound"}:
        raise ParseError("give the candidate as {'bound': '<expression>'}")
    expr = parse_expression(
        ExpressionInput(input=text, format="text", assumptions=data.assumptions), limits
    )
    known = {s.name: s for e in reading.exprs.values() for s in e.free_symbols}
    known.update({s.name: s for s in factor.free_symbols if isinstance(s, sp.Symbol)})
    return expr.xreplace({s: known[s.name] for s in expr.free_symbols if s.name in known})


def _bound_core(
    data: StatModelInput, reading: Reading, limits: Limits, deadline: float, *, delta: bool
) -> tuple[StatModelResult, sp.Expr, sp.Expr, sp.Expr, sp.Expr]:
    _regular(reading)
    theta = _theta(data, reading)
    g = _read_function(data, reading, theta, limits, required=delta)
    factor, premises, n = _count_and_premises(data, reading)
    if delta and (n is None or n == 1):
        raise Refusal(
            Status.PARSE_ERROR,
            "sample_size_invalid",
            "the delta method is a statement about large n: give the sample size (a name such as n, "
            "or the number of observations)",
        )
    gp = sp.simplify(sp.diff(g, theta))
    if gp == 0:
        raise Refusal(
            Status.UNSUPPORTED, "unsupported_form", "g' is identically 0: no bound exists"
        )

    info1, _, _ = fisher.symbolic_information(data, reading, deadline)
    info_total = sp.simplify(factor * info1[0, 0])
    form, mean = fisher._verify(data, reading, sp.Matrix([[info_total]]), factor, deadline)
    if not (form.passed and mean.passed):
        raise Refusal(
            Status.NOT_VERIFIED,
            "verification_failed",
            "the information did not agree with the variance of the score; not shown",
        )
    derived = sp.simplify(gp**2 / info_total)
    bound = derived
    if data.candidate is not None:
        bound = _read_bound_candidate(data, factor, reading, limits)
    derivative_check = _check_derivative(reading, g, gp, theta)
    bound_check = _numeric_bound(data, reading, g, theta, bound, factor, deadline)
    if not (derivative_check.passed and bound_check.passed):
        raise Refusal(
            Status.NOT_VERIFIED,
            "verification_failed",
            "the bound does not equal g'^2 / (n I) computed from a numerical derivative and the variance "
            "of the score by quadrature; not accepted",
        )
    result = StatModelResult(
        status=Status.OK,
        action=data.action,
        checks=[form, mean, derivative_check, bound_check],
        premises=premises,
        conditions=reading.conditions,
        evidence="conditional",
    )
    return result, g, gp, info_total, bound


# ---------------------------------------------------------------------------------- Cramér-Rao


def run_cramer_rao(
    data: StatModelInput, reading: Reading, limits: Limits, deadline: float
) -> StatModelResult:
    result, g, gp, info_total, bound = _bound_core(data, reading, limits, deadline, delta=False)
    result.premises.append(CRB_PREMISE)
    result.expressions = {
        "g": to_text(g),
        "g_prime": to_text(gp),
        "fisher_information": to_text(info_total),
        "cramer_rao_bound": to_text(bound),
    }
    result.expressions_latex = {
        "g": to_latex(g),
        "g_prime": to_latex(gp),
        "fisher_information": to_latex(info_total),
        "cramer_rao_bound": to_latex(bound),
    }
    result.steps = [
        StatStep(
            title="Fisher information of the sample (checked against the variance of the score)",
            after_latex=to_latex(info_total),
            after_text=to_text(info_total),
            evidence="conditional",
        ),
        StatStep(
            title="Derivative g'(theta) (checked by a central difference)",
            after_latex=to_latex(gp),
            after_text=to_text(gp),
            evidence="identity",
        ),
        StatStep(
            title="Cramér-Rao lower bound on the variance of an unbiased estimator of g(theta)",
            after_latex=to_latex(bound),
            after_text=to_text(bound),
            evidence="conditional",
        ),
    ]
    result.message = (
        "a lower bound g'^2 / (n I) on Var of any estimator that is unbiased for g(theta), under the "
        "regularity conditions stated as premises; whether an estimator attains it is not decided here. "
        "Checked against a central difference of g and the variance of the score by quadrature "
        "(numerical agreement is evidence, not a proof)"
    )
    return result


# ---------------------------------------------------------------------------------- delta method


def run_delta_method(
    data: StatModelInput, reading: Reading, limits: Limits, deadline: float
) -> StatModelResult:
    result, g, gp, info_total, bound = _bound_core(data, reading, limits, deadline, delta=True)
    theta = _theta(data, reading)
    result.premises.extend([DELTA_PREMISE])
    nonzero = gp.is_nonzero is True
    result.conditions = [
        *reading.conditions,
        Condition(
            latex=rf"g'({to_latex(theta)}) \neq 0",
            established=nonzero,
            how="g' is provably nonzero"
            if nonzero
            else "the limit is degenerate where g' vanishes",
            parameter=theta.name,
            role="given",
        ),
    ]
    count = reading.count
    assert count is not None and count.n is not None  # noqa: S101
    unit = sp.simplify(bound * count.n)
    result.expressions = {
        "g": to_text(g),
        "g_prime": to_text(gp),
        "asymptotic_variance": to_text(bound),
        "limit_variance_of_sqrt_n_error": to_text(unit),
    }
    result.expressions_latex = {
        "g": to_latex(g),
        "g_prime": to_latex(gp),
        "asymptotic_variance": to_latex(bound),
        "limit_variance_of_sqrt_n_error": to_latex(unit),
    }
    result.steps = [
        StatStep(
            title=f"Fisher information of the sample ({ASYMPTOTIC_NOTE} use below)",
            after_latex=to_latex(info_total),
            after_text=to_text(info_total),
            evidence="conditional",
        ),
        StatStep(
            title="Derivative g'(theta) (checked by a central difference)",
            after_latex=to_latex(gp),
            after_text=to_text(gp),
            evidence="identity",
        ),
        StatStep(
            title=f"Approximate variance of g(theta-hat) for the maximum-likelihood estimator: {ASYMPTOTIC_NOTE}",
            after_latex=to_latex(bound),
            after_text=to_text(bound),
            evidence="conditional",
        ),
        StatStep(
            title="Limit of the variance of sqrt(n) (g(theta-hat) - g(theta)) as n grows",
            after_latex=to_latex(unit),
            after_text=to_text(unit),
            evidence="conditional",
        ),
    ]
    result.message = (
        f"{ASYMPTOTIC_NOTE}: for large n, g(theta-hat) is approximately Normal with variance g'^2 / (n I). "
        "This is the delta method for the maximum-likelihood estimator, a limit statement and never an "
        "exact variance at finite n. The factor g'^2 / I was checked against a central difference of g and "
        "the variance of the score by quadrature (numerical agreement is evidence, not a proof)"
    )
    return result


# ---------------------------------------------------------------------------------- exponential family


def split_log_density(
    logf: sp.Expr, x: sp.Symbol, theta: sp.Symbol
) -> tuple[sp.Expr, sp.Expr, sp.Expr, sp.Expr]:
    """(log h, -A, eta, T) of log f = log h(x) + eta(theta) T(x) - A(theta), or a Refusal.

    Every term of the expanded log density depends on x only, on theta only, on neither, or on both; a
    term that depends on both must be a product a(theta) b(x), and all of them must share one b(x)
    (otherwise there is more than one natural statistic for this parameter).
    """
    log_h: sp.Expr = sp.Integer(0)
    minus_a: sp.Expr = sp.Integer(0)
    mixed: dict[sp.Expr, sp.Expr] = {}
    for term in sp.Add.make_args(sp.expand(logf)):
        has_x, has_theta = term.has(x), term.has(theta)
        if not has_theta:
            log_h += term
        elif not has_x:
            minus_a += term
        else:
            coefficient, shape = term.as_independent(x, as_Add=False)
            if coefficient.has(x) or shape.has(theta) or shape == 1:
                raise Refusal(
                    Status.UNSUPPORTED,
                    "not_exponential_family",
                    f"the term {to_text(term)} of the log density does not separate into a function of "
                    f"{theta.name} times a function of x, so the density is not h(x) exp(eta T - A) in "
                    f"{theta.name}",
                )
            mixed[shape] = mixed.get(shape, sp.Integer(0)) + coefficient
    if not mixed:
        raise Refusal(
            Status.UNSUPPORTED,
            "not_exponential_family",
            f"the log density has no term that couples x and {theta.name}: there is no natural parameter",
        )
    shapes = list(mixed)
    reference = shapes[0]
    eta = mixed[reference]
    statistic = reference
    for shape in shapes[1:]:
        # several functions of x are one natural statistic only if their coefficients keep a fixed ratio
        # that does not involve theta (T = x^2 - 2 m x for a Normal variance with the mean m given)
        ratio = sp.simplify(mixed[shape] / eta)
        if ratio.has(theta):
            raise Refusal(
                Status.UNSUPPORTED,
                "not_exponential_family",
                f"more than one function of x multiplies a function of {theta.name} "
                f"({', '.join(to_text(sh) for sh in shapes)}) with coefficients whose ratio depends on "
                f"{theta.name}: not a one-parameter exponential family in {theta.name}",
            )
        statistic += ratio * shape
    return log_h, minus_a, sp.simplify(eta), sp.expand(statistic)


def _x_grid(num: Numeric) -> list[mp.mpf]:
    """A few observations inside the support at one parameter value."""
    candidates = [
        -2,
        -1,
        sp.Rational(-1, 2),
        0,
        sp.Rational(1, 4),
        sp.Rational(1, 2),
        1,
        2,
        3,
        5,
        7,
    ]
    out: list[mp.mpf] = []
    lo_open, hi_open = num.family.support_open
    for c in candidates:
        v = mp.mpf(str(sp.N(sp.sympify(c), DPS)))
        if num.family.discrete and v != int(v):
            continue
        if v < num.lo or v > num.hi or (lo_open and v == num.lo) or (hi_open and v == num.hi):
            continue
        out.append(v)
    return out[:7]


def verify_representation(
    reading: Reading,
    data: StatModelInput,
    x: sp.Symbol,
    pieces: tuple[sp.Expr, sp.Expr, sp.Expr, sp.Expr],
) -> StatCheck:
    """h(x) exp(eta T(x) - A) against the density at sampled (x, theta) points."""
    h, eta, statistic, a = pieces
    check = StatCheck(
        kind="density_representation",
        method="h(x) exp(eta(theta) T(x) - A(theta)) against the density at sampled (x, theta) points",
    )
    density = reading.family.density(reading.exprs, x)
    for point, values in fisher._samples(reading):
        num = Numeric(reading.family, data.parametrization, values)
        for xv in _x_grid(num):
            rational = sp.nsimplify(xv, rational=True)
            with mp.workdps(DPS):
                shown = _evaluate(h * sp.exp(eta * statistic - a), {**point, x: rational})
                expected = _evaluate(density, {**point, x: rational})
            check.points_checked += 1
            check.points_agreed += bool(
                abs(shown - expected) <= mp.mpf(10) ** -18 * max(1, abs(expected))
            )
    check.passed = check.points_checked >= 6 and check.points_agreed == check.points_checked
    return check


def _apply(fn: Callable[[mp.mpf], mp.mpf]) -> Callable[[mp.mpf], mp.mpf]:
    return lambda t: fn(t)


def verify_log_partition(
    reading: Reading,
    data: StatModelInput,
    x: sp.Symbol,
    theta: sp.Symbol,
    pieces: tuple[sp.Expr, sp.Expr, sp.Expr, sp.Expr],
) -> StatCheck:
    """dA/d(eta) against E[T] by quadrature or summation (A differentiated numerically, never symbolically)."""
    _, eta, statistic, a = pieces
    check = StatCheck(
        kind="log_partition",
        method="dA/d(eta) (central differences of A and eta) against E[T] (quadrature or summation)",
    )
    for point, values in fisher._samples(reading):
        if theta not in point:
            continue
        # T may carry the given parameters (T = x^2 - 2 m x for a Normal variance): evaluate at this point
        t_fn = sp.lambdify(x, statistic.subs(point), "mpmath")
        theta0 = point[theta]
        num = Numeric(reading.family, data.parametrization, values)
        mean, error = num.expectation(_apply(t_fn))
        if error > mp.mpf(10) ** -9 * max(1, abs(mean)):
            continue
        plus, minus = {**point, theta: theta0 + STEP}, {**point, theta: theta0 - STEP}
        with mp.workdps(DPS):
            d_eta = _evaluate(eta, plus) - _evaluate(eta, minus)
            if abs(d_eta) < mp.mpf(10) ** -30:
                continue
            slope = (_evaluate(a, plus) - _evaluate(a, minus)) / d_eta
        check.points_checked += 1
        check.points_agreed += _close(slope, mean, mp.mpf(10) ** -8)
    check.passed = check.points_checked >= 3 and check.points_agreed == check.points_checked
    return check


def run_exponential_family(
    data: StatModelInput, reading: Reading, limits: Limits, deadline: float
) -> StatModelResult:
    family = reading.family
    theta = _theta(data, reading)
    if not family.regular:
        raise Refusal(
            Status.UNSUPPORTED,
            "not_exponential_family",
            f"the support of the {family.title} family depends on {theta.name}: the density has an "
            "indicator of the support that cannot be written as exp(eta T - A) times h(x), so it is not "
            "an exponential family",
        )
    x = sp.Symbol("x", **family.observation)
    logf = sp.expand_log(sp.log(family.density(reading.exprs, x)), force=True)
    log_h, minus_a, eta, statistic = split_log_density(logf, x, theta)
    h, a = sp.exp(log_h), sp.simplify(-minus_a)
    pieces = (h, eta, statistic, a)

    representation = verify_representation(reading, data, x, pieces)
    partition = verify_log_partition(reading, data, x, theta, pieces)
    if not (representation.passed and partition.passed):
        raise Refusal(
            Status.NOT_VERIFIED,
            "verification_failed",
            "the split h(x) exp(eta T - A) did not reproduce the density, or dA/d(eta) did not equal "
            "E[T]; not shown",
        )

    _factor, premises, n = _count_and_premises(data, reading)
    name = data.observation or "x"
    element = sp.IndexedBase(name)[sp.Symbol("i", integer=True)]
    index = sp.Symbol("i", integer=True)
    if n is None:
        sufficient = statistic.subs(x, sp.Symbol(name, real=True))
    else:
        sufficient = sp.Sum(statistic.subs(x, element), (index, 1, n))
    shown = {
        "eta": eta,
        "T": statistic,
        "A": a,
        "h": h,
        "sufficient_statistic": sufficient,
    }
    result = StatModelResult(
        status=Status.OK,
        action="exponential_family",
        expressions={k: to_text(v) for k, v in shown.items()},
        expressions_latex={k: to_latex(v) for k, v in shown.items()},
        steps=[
            StatStep(
                title=f"Natural parameter eta({theta.name}) and statistic T(x), with the density "
                "h(x) exp(eta T(x) - A)",
                after_latex=to_latex(eta) + r"\,,\quad T(x) = " + to_latex(statistic),
                after_text=f"eta = {to_text(eta)}, T(x) = {to_text(statistic)}",
                evidence="identity",
            ),
            StatStep(
                title=f"Log-partition A({theta.name}), with A'(eta) = E[T]",
                after_latex=to_latex(a),
                after_text=to_text(a),
                evidence="identity",
            ),
            StatStep(
                title="Base measure h(x)",
                after_latex=to_latex(h),
                after_text=to_text(h),
                evidence="identity",
            ),
            StatStep(
                title="Sufficient statistic of the sample (Fisher-Neyman factorisation)",
                after_latex=to_latex(sufficient),
                after_text=to_text(sufficient),
                evidence="conditional" if premises else "identity",
            ),
        ],
        checks=[representation, partition],
        premises=premises,
        conditions=reading.conditions,
        evidence="conditional" if premises else "identity",
        message=(
            f"the {family.title} density is h(x) exp(eta T(x) - A) in {theta.name} (the other parameters "
            "given); T is fixed only up to a constant factor, which moves into eta. For n independent "
            "observations the joint density is the product of the h(x_i) times exp(eta * sum T(x_i) - n A), "
            "so sum T(x_i) is sufficient. Checked against the density at sampled points and against "
            "E[T] by quadrature or summation (numerical agreement is evidence, not a proof)"
        ),
    )
    return result
