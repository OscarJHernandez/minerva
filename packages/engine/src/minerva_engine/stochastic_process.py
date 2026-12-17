"""Verified additive linear transition laws and general scalar diffusion operators."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Annotated, Any, Literal

import sympy as sp
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sympy.core.expr import Expr
from sympy.core.function import AppliedUndef

from .errors import LimitError, ParseError, diagnostic_of
from .heat_kernel import IsotropicDiffusionInput, isotropic_diffusion_law
from .latexprint import to_latex
from .models import Limits, Status
from .stochastic_multivariate import (
    LinearStochasticSystemInput,
    MultivariateRefusal,
    multivariate_law,
)
from .textparse import parse_text

Formula = Annotated[str, Field(min_length=1, max_length=400)]
Assumption = Literal["real", "positive", "nonnegative"]
_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,31}")
_RESERVED = frozenset({"t", "s", "r", "u", "v", "T", "x", "x_0", "x_s", "J", "E", "I", "pi", "oo"})
_t, _s = sp.symbols("t s", nonnegative=True)
_x, _xs = sp.symbols("x x_s", real=True)
_ANALYTIC = frozenset({sp.exp, sp.log, sp.sin, sp.cos, sp.sinh, sp.cosh})


class StochasticProcessInput(BaseModel):
    """The deterministic coefficients of dX = (a(t) X + b(t)) dt + sigma(t) dW."""

    model_config = ConfigDict(extra="forbid")
    drift_linear: Formula = Field(
        default="0", description="Real deterministic coefficient a(t), plain text syntax."
    )
    drift_offset: Formula = Field(
        default="0", description="Real deterministic offset b(t), plain text syntax."
    )
    diffusion: Formula | None = Field(
        default=None, description="Scalar Brownian amplitude sigma(t), plain text syntax."
    )
    linear_system: LinearStochasticSystemInput | None = None
    isotropic: IsotropicDiffusionInput | None = None
    initial_value: Formula | None = Field(
        default=None,
        description="Deterministic X(0), plain text syntax. Omit for a symbolic real x_0.",
    )
    initial_law: Formula | None = Field(
        default=None, description="Random initial distributions are currently unsupported."
    )
    time: str = Field(default="t", pattern=r"^[A-Za-z][A-Za-z0-9_]{0,31}$")
    parameters: dict[str, Assumption] = Field(default_factory=dict, max_length=12)
    source_convention: Literal["characteristic", "moment"] = Field(
        default="characteristic",
        description="For analyze: insert i J X (characteristic) or J X (real moment source) in the path expectation.",
    )
    time_functions: list[str] = Field(
        default_factory=list,
        max_length=6,
        description="Names of real continuous deterministic time functions used only in b(t), such as f.",
    )
    calculus: Literal["ito", "stratonovich"] | None = None
    drift: Formula | None = Field(
        default=None,
        description="Full scalar drift as a function of state and time, for generator only.",
    )
    state: str = Field(default="x", pattern=r"^[A-Za-z][A-Za-z0-9_]{0,31}$")
    state_domain: Literal["real", "positive"] = "real"
    noise: str = Field(
        default="brownian", max_length=32, description="Only standard Brownian noise is supported."
    )
    function: Formula | None = Field(
        default=None,
        description="ito_lemma: f(t, x); ito_integral and stratonovich_integral: the integrand g(t, x) with x the Brownian W_t. Plain text syntax.",
    )
    horizon: Formula | None = Field(
        default=None,
        description="Integral actions only: the upper limit T > 0 of the integral from 0, plain text syntax.",
    )
    action: Literal[
        "analyze",
        "characteristic",
        "generator",
        "multivariate",
        "isotropic_diffusion",
        "ito_lemma",
        "ito_integral",
        "stratonovich_integral",
        "convert",
    ] = "analyze"
    sample_times: list[Formula] = Field(
        default_factory=list,
        max_length=6,
        description="Characteristic action only: nonnegative times, one per source weight. Omit for analyze, which returns the symbolic two-time covariance.",
    )
    source_weights: list[Formula] = Field(
        default_factory=list,
        max_length=6,
        description="Characteristic action only: one real source weight per sample time.",
    )


class _Refusal(Exception):
    def __init__(self, status: Status, message: str, diagnostic: dict[str, Any] | None = None):
        super().__init__(message)
        self.status = status
        self.diagnostic = diagnostic


@dataclass(frozen=True)
class _Coefficients:
    a: Expr
    b: Expr
    sigma: Expr
    initial: Expr


@dataclass(frozen=True)
class _Law:
    coefficients: _Coefficients
    growth: Expr
    offset: Expr
    noise_integral: Expr

    def mean(self, at: Expr) -> Expr:
        return (self.growth * (self.coefficients.initial + self.offset)).subs(_t, at)

    def variance(self, at: Expr) -> Expr:
        return (self.growth**2 * self.noise_integral).subs(_t, at)

    def covariance(self, first: Expr, second: Expr) -> Expr:
        return (
            self.growth.subs(_t, first)
            * self.growth.subs(_t, second)
            * self.noise_integral.subs(_t, sp.Min(first, second))
        )

    def transition(self) -> tuple[Expr, Expr]:
        start_growth = self.growth.subs(_t, _s)
        mean = self.growth * (_xs / start_growth + self.offset - self.offset.subs(_t, _s))
        variance = self.growth**2 * (self.noise_integral - self.noise_integral.subs(_t, _s))
        return mean, variance


def _is_regular(expr: Expr, allowed_functions: set[str]) -> bool:
    """A closed sufficient test for finiteness and continuity on the given domain."""
    if isinstance(expr, AppliedUndef):
        return expr.func.__name__ in allowed_functions
    if expr.is_Atom:
        return expr.is_real is True and expr.is_finite is True
    if isinstance(expr, sp.Pow):
        base, exponent = expr.args
        safe_power = base.is_positive is True or (
            exponent.is_Integer and (exponent.is_nonnegative is True or base.is_nonzero is True)
        )
        return bool(safe_power) and all(_is_regular(part, allowed_functions) for part in expr.args)
    if expr.func == sp.log and expr.args[0].is_positive is not True:
        return False
    return (expr.is_Add or expr.is_Mul or expr.func in _ANALYTIC) and all(
        _is_regular(part, allowed_functions) for part in expr.args
    )


def _read(
    formula: str,
    field: str,
    request: StochasticProcessInput,
    limits: Limits,
    *,
    time: bool,
    state: sp.Symbol | None = None,
) -> Expr:
    assumptions: dict[str, list[str]] = {name: [kind] for name, kind in request.parameters.items()}
    if (
        field == "initial_value"
        and _NAME.fullmatch(formula)
        and (formula == "x_0" or formula not in _RESERVED)
        and formula not in {request.time, *request.time_functions}
    ):
        # The input itself declares a named, real deterministic starting value.
        # It supplies no positivity or independence assumption about other quantities.
        assumptions.setdefault(formula, ["real"])
    if time:
        assumptions[request.time] = ["nonnegative"]
    if state is not None:
        assumptions[request.state] = [request.state_domain]
    functions: dict[str, tuple[str, ...]] = (
        {name: (request.time,) for name in request.time_functions}
        if field == "drift_offset"
        else {}
    )
    denominators: list[Expr] = []
    try:
        expr = parse_text(
            formula, assumptions, limits, denominators, functions=functions, strict_calls=True
        )
    except ParseError as exc:
        diagnostic = diagnostic_of(exc, field)
        raise _Refusal(
            Status.PARSE_ERROR,
            f"{field}: {exc}",
            diagnostic.model_dump(mode="json") if diagnostic else None,
        ) from exc
    encountered = expr.free_symbols.union(*(item.free_symbols for item in denominators))
    undeclared = {symbol.name for symbol in encountered if symbol.name not in assumptions}
    if undeclared:
        raise _Refusal(
            Status.UNSUPPORTED,
            f"{field}: undeclared names {', '.join(sorted(undeclared))}. Coefficients must be"
            " deterministic functions of declared variables. State-dependent coefficients require"
            " action generator; the Gaussian path law only supports deterministic noise amplitude.",
        )
    if expr.has(sp.Float):
        raise _Refusal(Status.UNSUPPORTED, f"{field}: use exact integers or rational numbers.")
    if not _is_regular(expr, set(functions)) or any(
        item.is_nonzero is not True or not _is_regular(item, set(functions))
        for item in denominators
    ):
        raise _Refusal(
            Status.CONDITIONS_NOT_SATISFIED,
            f"{field}: could not establish a finite real continuous expression on the declared time and state domain."
            " A possible pole, non-real power or nonsmooth coefficient requires a separate treatment.",
        )
    substitutions = {symbol: _t for symbol in encountered if time and symbol.name == request.time}
    if state is not None:
        substitutions.update(
            {symbol: state for symbol in encountered if symbol.name == request.state}
        )
    return expr.xreplace(substitutions)


def _zero(expr: Expr) -> bool:
    return expr == 0 or sp.simplify(expr).is_zero is True


def _from_zero(expr: Expr) -> Expr:
    if expr == 0:
        return sp.S.Zero
    bound = sp.Dummy("r", nonnegative=True)
    integral = sp.Integral(expr.xreplace({_t: bound}), (bound, 0, _t))
    if sp.count_ops(expr) > 18 or expr.has(sp.Integral, AppliedUndef):
        return integral
    # Keep the integrand if symbolic integration introduces unresolved exceptional parameter cases.
    try:
        exact = integral.doit()
    except (NotImplementedError, ValueError):
        return integral
    if (
        exact.has(sp.Piecewise, sp.Integral, sp.nan, sp.zoo, sp.oo)
        or not _zero(exact.subs(_t, 0))
        or not _zero(sp.diff(exact, _t) - expr)
    ):
        return integral
    return exact


def _construct(coefficients: _Coefficients) -> _Law:
    growth = sp.exp(_from_zero(coefficients.a))
    offset = _from_zero(coefficients.b / growth)
    noise = _from_zero((coefficients.sigma / growth) ** 2)
    return _Law(coefficients, growth, offset, noise)


def _moment_checks(
    coefficients: _Coefficients, mean: Expr, variance: Expr, start: Expr, value: Expr
) -> dict[str, bool]:
    return {
        "mean_ode": _zero(sp.diff(mean, _t) - coefficients.a * mean - coefficients.b),
        "variance_ode": _zero(
            sp.diff(variance, _t) - 2 * coefficients.a * variance - coefficients.sigma**2
        ),
        "initial_mean": _zero(mean.subs(_t, start) - value),
        "initial_variance": _zero(variance.subs(_t, start)),
    }


def _normal(mean: Expr, variance: Expr) -> Expr:
    return sp.exp(-((_x - mean) ** 2) / (2 * variance)) / sp.sqrt(2 * sp.pi * variance)


def _gaussian_checks() -> dict[str, bool]:
    """Independently verify the normal kernel for generic linear drift and noise."""
    mean, a, b = sp.symbols("m a b", real=True)
    variance, sigma2 = sp.symbols("V D", positive=True)
    kernel = _normal(mean, variance)
    from_moments = sp.diff(kernel, mean) * (a * mean + b) + sp.diff(kernel, variance) * (
        2 * a * variance + sigma2
    )
    current = (a * _x + b) * kernel - sigma2 * sp.diff(kernel, _x) / 2
    z = sp.Symbol("z", real=True)
    standard_normal = sp.exp(-(z**2) / 2) / sp.sqrt(2 * sp.pi)
    return {
        "fokker_planck_residual": _zero(from_moments + sp.diff(current, _x)),
        "gaussian_normalization": _zero(sp.integrate(standard_normal, (z, -sp.oo, sp.oo)) - 1),
    }


def _row(label: str, expr: Expr, condition: str | None = None) -> dict[str, str]:
    result = {"label": label, "latex": to_latex(expr)}
    if condition:
        result["condition"] = condition
    return result


def _source_functional(law: _Law, moment_source: bool = False) -> tuple[Expr, dict[str, bool]]:
    u, v, horizon = sp.symbols("u v T", nonnegative=True)
    source = sp.Function("J", real=True)
    linear = sp.Integral(source(u) * law.mean(u), (u, 0, horizon))
    # Itô isometry / stochastic Fubini: integrate the square of the future response to noise at u.
    response = sp.Integral(source(v) * law.growth.subs(_t, v), (v, u, horizon)) / law.growth.subs(
        _t, u
    )
    quadratic = sp.Integral((law.coefficients.sigma.subs(_t, u) * response) ** 2, (u, 0, horizon))
    coupling = sp.S.One if moment_source else sp.I
    exponent = coupling * linear + coupling**2 * quadratic / 2
    scale = sp.Dummy("q", real=True)
    scaled = exponent.xreplace({source(u): scale * source(u), source(v): scale * source(v)})
    return sp.exp(exponent), {
        "zero_source_normalization": _zero(scaled.subs(scale, 0)),
        "first_log_source_derivative": _zero(
            sp.diff(scaled, scale).subs(scale, 0) - coupling * linear
        ),
        "second_log_source_derivative": _zero(sp.diff(scaled, scale, 2) - coupling**2 * quadratic),
        "source_response_adjoint_ode": _zero(
            sp.diff(response, u) + law.coefficients.a.subs(_t, u) * response + source(u)
        ),
        "source_response_terminal_value": _zero(response.subs(u, horizon)),
    }


def _analysis(
    law: _Law, moment_source: bool
) -> tuple[list[dict[str, str]], dict[str, bool], list[str]]:
    coeff = law.coefficients
    mean, variance = law.mean(_t), law.variance(_t)
    tm, tv = law.transition()
    checks = _moment_checks(coeff, mean, variance, sp.S.Zero, coeff.initial)
    checks.update(
        {
            f"transition_{key}": result
            for key, result in _moment_checks(coeff, tm, tv, _s, _xs).items()
        }
    )
    covariance = law.covariance(_s, _t)
    checks["covariance_diagonal"] = _zero(covariance.subs(_s, _t) - variance)
    checks["covariance_symmetry"] = _zero(covariance - law.covariance(_t, _s))
    ordered = law.growth * law.growth.subs(_t, _s) * law.noise_integral.subs(_t, _s)
    checks["ordered_covariance_ode"] = _zero(sp.diff(ordered, _t) - coeff.a * ordered)
    checks["ordered_covariance_boundary"] = _zero(ordered.subs(_t, _s) - law.variance(_s))
    source, source_checks = _source_functional(law, moment_source)
    checks.update(source_checks)

    conditions = [
        "Standard Brownian motion and deterministic initial value at t = 0.",
        "The transition is from state x_s at time s with 0 <= s <= t.",
        (
            "The source row is E[exp(integral_0^T J(u) X(u) du)] for real deterministic"
            if moment_source
            else "The source row is E[exp(i integral_0^T J(u) X(u) du)] for real deterministic"
        )
        + " square-integrable J and finite T >= 0.",
    ]
    rows = [
        _row("mean", mean),
        _row("variance", variance),
        _row("transition_mean", tm),
        _row("transition_variance", tv),
        _row("covariance", covariance),
        _row("full_two_time_moment", covariance + law.mean(_t) * law.mean(_s)),
        _row("gaussian_source_functional", source),
    ]
    if coeff.sigma.is_zero is not True:
        p = _normal(mean, variance)
        rows.extend(
            [
                _row("marginal_density", p, "V(0,t) > 0"),
                _row("transition_density", _normal(tm, tv), "V(s,t) > 0"),
                _row(
                    "probability_current",
                    (coeff.a * _x + coeff.b) * p - coeff.sigma**2 * sp.diff(p, _x) / 2,
                    "V(0,t) > 0",
                ),
            ]
        )
        # Markov composition must recover the same mean and variance when we integrate
        # out a position at an intermediate time. This also checks the grid path measure.
        u = sp.Dummy("u", nonnegative=True)
        mid_mean = tm.subs(_t, u)
        mid_var = tv.subs(_t, u)
        from_mid = tm.subs(_s, u)
        checks["markov_mean_composition"] = _zero(from_mid.subs(_xs, mid_mean) - tm)
        checks["markov_variance_composition"] = _zero(
            from_mid.diff(_xs) ** 2 * mid_var + tv.subs(_s, u) - tv
        )
        index, size = sp.symbols("i N", integer=True, positive=True)
        times, positions = sp.IndexedBase("t"), sp.IndexedBase("x")
        density = sp.Function("p")
        rows.append(
            _row(
                "conditional_joint_density_on_a_time_grid",
                sp.Product(
                    density(positions[index], times[index], positions[index - 1], times[index - 1]),
                    (index, 1, size),
                ),
                "Increasing times and positive transition variance on each interval; p is the displayed transition density.",
            )
        )
        checks.update(_gaussian_checks())
    rows.extend(
        [
            _row("marginal_point_mass", sp.DiracDelta(_x - mean), "V(0,t) = 0"),
            _row("transition_point_mass", sp.DiracDelta(_x - tm), "V(s,t) = 0"),
        ]
    )
    conditions.append(
        "Use each Gaussian density and the probability current only at positive variance."
        " At zero variance the corresponding law is the displayed point mass, including at"
        " t = 0 for the marginal and s = t for the transition. The variance is nonnegative"
        " by its integral-of-a-square representation."
    )
    return rows, checks, conditions


def _characteristic(
    law: _Law, request: StochasticProcessInput, limits: Limits
) -> tuple[list[dict[str, str]], dict[str, bool], list[str]]:
    if not request.sample_times or len(request.sample_times) != len(request.source_weights):
        raise _Refusal(
            Status.PARSE_ERROR,
            "Provide one or more sample times and the same number of source weights.",
        )
    times = [
        _read(time, "sample_times", request, limits, time=False) for time in request.sample_times
    ]
    weights = [
        _read(weight, "source_weights", request, limits, time=False)
        for weight in request.source_weights
    ]
    if any(time.is_nonnegative is not True for time in times):
        raise _Refusal(
            Status.CONDITIONS_NOT_SATISFIED, "Each sample time must be provably nonnegative."
        )
    covariance = sp.Matrix([[law.covariance(t, s) for s in times] for t in times])
    weights_column = sp.Matrix(weights)
    projected_mean = sp.simplify(
        sum(weight * law.mean(t) for weight, t in zip(weights, times, strict=True))
    )
    projected_variance = sp.simplify((weights_column.T * covariance * weights_column)[0])
    characteristic = sp.exp(sp.I * projected_mean - projected_variance / 2)
    q = sp.Dummy("q", real=True)
    generating = sp.exp(sp.I * q * projected_mean - q**2 * projected_variance / 2)
    checks = {
        "covariance_symmetric": covariance == covariance.T,
        "zero_source_normalization": _zero(generating.subs(q, 0) - 1),
        "first_moment": _zero(sp.diff(generating, q).subs(q, 0) - sp.I * projected_mean),
        "second_cumulant": _zero(
            sp.diff(generating, q, 2).subs(q, 0) + projected_mean**2 + projected_variance
        ),
    }
    rows = [
        _row("projected_mean", projected_mean),
        _row("projected_variance", projected_variance),
        _row("joint_characteristic", characteristic),
    ]
    return (
        rows,
        checks,
        ["Sample times may coincide; characteristic functions also cover singular joint laws."],
    )


def _generator(
    request: StochasticProcessInput, limits: Limits
) -> tuple[list[dict[str, str]], dict[str, bool], list[str]]:
    if request.drift is None or request.calculus is None or request.diffusion is None:
        raise _Refusal(
            Status.PARSE_ERROR,
            "Provide the full drift and diffusion and explicitly select ito or stratonovich.",
        )
    if (
        request.drift_linear != "0"
        or request.drift_offset != "0"
        or request.initial_value is not None
        or request.time_functions
        or request.sample_times
        or request.source_weights
    ):
        raise _Refusal(
            Status.PARSE_ERROR,
            "The generator takes the full drift, diffusion, state domain and convention. "
            "Remove path-law coefficients, initial value, forcing declarations or sample arguments.",
        )
    if request.state == request.time or request.state in request.parameters:
        raise _Refusal(Status.PARSE_ERROR, "Use distinct state, time and parameter names.")
    x = sp.Symbol("x", **{request.state_domain: True})
    drift = _read(request.drift, "drift", request, limits, time=True, state=x)
    sigma = _read(request.diffusion, "diffusion", request, limits, time=True, state=x)
    mu = drift
    if request.calculus == "stratonovich":
        mu += sigma * sp.diff(sigma, x) / 2
    density = sp.Function("p", real=True)(_t, x)
    test = sp.Function("phi", real=True)(x)
    diffusion_density = sigma**2 * density
    backward = mu * sp.diff(test, x) + sigma**2 * sp.diff(test, x, 2) / 2
    forward = -sp.diff(mu * density, x) + sp.diff(diffusion_density, x, 2) / 2
    current = mu * density - sp.diff(diffusion_density, x) / 2
    boundary = test * current + diffusion_density * sp.diff(test, x) / 2
    checks = {
        "forward_continuity_identity": _zero(forward + sp.diff(current, x)),
        "adjoint_green_identity": _zero(density * backward - test * forward - sp.diff(boundary, x)),
    }
    if request.calculus == "stratonovich":
        direct_backward = (
            drift * sp.diff(test, x) + sigma * sp.diff(sigma * sp.diff(test, x), x) / 2
        )
        direct_forward = (
            -sp.diff(drift * density, x) + sp.diff(sigma * sp.diff(sigma * density, x), x) / 2
        )
        checks["stratonovich_backward_equivalence"] = _zero(backward - direct_backward)
        checks["stratonovich_forward_equivalence"] = _zero(forward - direct_forward)
    rows = [
        _row("ito_drift", sp.expand(mu)),
        _row("backward_generator", sp.expand(backward)),
        _row("forward_equation_rhs", sp.expand(forward)),
        _row("probability_current", sp.expand(current)),
        _row("adjoint_boundary_term", sp.expand(boundary)),
    ]
    domain = "x > 0" if request.state_domain == "positive" else "x on the real line"
    conditions = [
        f"Local operator on {domain}, written in canonical state x and time t; the forward equation is"
        " partial_t p = forward_equation_rhs.",
        "Adjoint duality holds for a compactly supported test function in the interior, or when"
        " the displayed boundary term vanishes at the endpoints. Total mass is conserved only"
        " when the net endpoint probability current is zero.",
        "This operator identity does not establish a boundary prescription, non-explosion,"
        " or a closed-form transition density.",
    ]
    return rows, checks, conditions


_CALCULUS_ACTIONS = ("ito_lemma", "ito_integral", "stratonovich_integral", "convert")
_CALCULUS_FIELDS = {
    "ito_lemma": {"drift", "diffusion", "function", "calculus"},
    "convert": {"drift", "diffusion", "calculus"},
    "ito_integral": {"function", "horizon"},
    "stratonovich_integral": {"function", "horizon"},
}


def _calculus(
    request: StochasticProcessInput, limits: Limits
) -> tuple[str, list[dict[str, str]], dict[str, bool], list[str]]:
    from . import stochastic_calculus as sc

    action = request.action
    stray = (
        request.model_fields_set
        - _CALCULUS_FIELDS[action]
        - {
            "action",
            "time",
            "state",
            "parameters",
            "state_domain",
        }
    )
    if stray:
        raise _Refusal(
            Status.PARSE_ERROR,
            f"Action {action} does not take: {', '.join(sorted(stray))}.",
        )
    if request.state == request.time or request.state in request.parameters:
        raise _Refusal(Status.PARSE_ERROR, "Use distinct state, time and parameter names.")
    needed = _CALCULUS_FIELDS[action]
    missing = [name for name in sorted(needed) if getattr(request, name) is None]
    if missing:
        raise _Refusal(
            Status.PARSE_ERROR,
            f"Action {action} needs {', '.join(missing)} from the researcher "
            "(there is no default for a coefficient, function, horizon or interpretation).",
        )
    x = sp.Symbol("x", **{request.state_domain: True})
    try:
        return _calculus_run(request, limits, sc, x)
    except sc.CalculusRefusal as exc:
        raise _Refusal(Status(exc.status), str(exc)) from exc


def _calculus_run(
    request: StochasticProcessInput, limits: Limits, sc: Any, x: sp.Symbol
) -> tuple[str, list[dict[str, str]], dict[str, bool], list[str]]:
    action = request.action
    if action in ("ito_integral", "stratonovich_integral"):
        return _integral_action(request, limits, sc, x)
    if request.drift is None or request.diffusion is None or request.calculus is None:
        raise _Refusal(Status.PARSE_ERROR, "Give drift, diffusion and calculus.")
    mu = _read(request.drift, "drift", request, limits, time=True, state=x)
    sigma = _read(request.diffusion, "diffusion", request, limits, time=True, state=x)
    strat = request.calculus == "stratonovich"
    mu_ito = mu + sigma * sp.diff(sigma, x) / 2 if strat else mu
    rows: list[dict[str, str]] = []
    checks: dict[str, bool] = {}
    conditions: list[str] = []
    if action == "convert":
        mu_strat = mu if strat else mu - sigma * sp.diff(sigma, x) / 2
        samples = sc.parameter_samples([mu, sigma], {request.time, request.state})
        sym = sp.simplify(
            mu_strat * sp.Function("p")(x).diff(x)
            + sigma * sp.diff(sigma * sp.Function("p")(x).diff(x), x) / 2
            - mu_ito * sp.Function("p")(x).diff(x)
            - sigma**2 * sp.Function("p")(x).diff(x, 2) / 2
        )
        checks["generator_symbolic_identity"] = sym == 0
        checks["generator_central_differences"] = sc.check_conversion(
            sigma, mu_ito, mu_strat, _t, x, samples
        )
        rows.append(_row("ito_drift", sp.expand(mu_ito)))
        rows.append(_row("stratonovich_drift", sp.expand(mu_strat)))
        rows.append(_row("correction", sp.expand(sigma * sp.diff(sigma, x) / 2)))
        conditions.append(
            "Same diffusion amplitude in both; mu_S = mu_I - sigma sigma_x / 2. The two SDEs "
            "have the same generator on smooth test functions (checked numerically)."
        )
        return "Itô and Stratonovich forms of one SDE.", rows, checks, conditions
    if request.function is None:
        raise _Refusal(Status.PARSE_ERROR, "Give the function.")
    f = _read(request.function, "function", request, limits, time=True, state=x)
    drift_coeff = sp.expand(
        sp.diff(f, _t) + mu_ito * sp.diff(f, x) + sigma**2 * sp.diff(f, x, 2) / 2
    )
    noise = sp.expand(sigma * sp.diff(f, x))
    samples = sc.parameter_samples([f, mu, sigma], {request.time, request.state})
    checks["generator_central_differences"] = sc.check_ito_generator(
        f, mu_ito, sigma, drift_coeff, noise, _t, x, samples
    )
    if strat:
        mu_s_term = sp.diff(f, _t) + mu * sp.diff(f, x)
        converted = mu_s_term + sigma * sp.diff(sigma * sp.diff(f, x), x) / 2
        checks["stratonovich_chain_rule_agrees"] = _zero(converted - drift_coeff)
        rows.append(_row("stratonovich_dt_coefficient", sp.expand(mu_s_term)))
    expectation = sc.check_ito_expectation(f, drift_coeff, mu_ito, sigma, _t, x, samples)
    if expectation is None:
        conditions.append(
            "The Gaussian expectation check applies only to constant drift and amplitude with "
            "convergent moments; it was not run, the generator check alone decides."
        )
    else:
        checks["expectation_by_heat_kernel_quadrature"] = expectation
    rows += [
        _row("dt_coefficient", drift_coeff),
        _row("dW_coefficient", noise),
    ]
    conditions.append(
        "df = (f_t + mu f_x + sigma^2 f_xx / 2) dt + sigma f_x dW for the Itô form of the SDE "
        "(Stratonovich input is converted first); f must be C^{1,2}."
    )
    return "Itô's lemma for the stated SDE and function.", rows, checks, conditions


def _integral_action(
    request: StochasticProcessInput, limits: Limits, sc: Any, x: sp.Symbol
) -> tuple[str, list[dict[str, str]], dict[str, bool], list[str]]:
    if request.function is None or request.horizon is None:
        raise _Refusal(Status.PARSE_ERROR, "Give the function and horizon.")
    kind = "ito" if request.action == "ito_integral" else "stratonovich"
    scoped = request
    if "T" not in request.parameters:
        scoped = request.model_copy(update={"parameters": {**request.parameters, "T": "positive"}})
    g = _read(request.function, "function", scoped, limits, time=True, state=x)
    horizon = _read(request.horizon, "horizon", scoped, limits, time=False)
    if horizon.is_positive is not True:
        raise _Refusal(
            Status.CONDITIONS_NOT_SATISFIED,
            "The horizon must be provably positive (a positive number or a declared positive parameter).",
        )
    if not sc.supported_integrand(g, x):
        raise _Refusal(
            Status.UNSUPPORTED,
            "Integrands must be polynomials in the Brownian variable times exponentials "
            "of an affine function of it, with coefficients depending on time.",
        )
    samples = sc.parameter_samples([g, horizon], {request.time, request.state})
    out = sc.stochastic_integral(g, kind, horizon, _t, x, samples)
    w = sp.Symbol("W_T", real=True)
    checks = dict(out["checks"])
    rows: list[dict[str, str]] = []
    conditions: list[str] = []
    s = sp.Symbol("s", nonnegative=True)
    lhs = "int_0^T g dW" if kind == "ito" else "int_0^T g o dW"
    if out["closed"] is not None:
        rows.append(_row("closed_form", out["closed"], f"{lhs}, W_T = W(T)"))
        if kind == "ito":
            checks["second_moment_of_closed_form_equals_isometry"] = (
                sc.second_moment_of_closed_form(
                    out["closed"].xreplace({w: x}), g, horizon, x, _t, x, samples
                )
            )
    else:
        rows.append(_row("boundary_term", out["boundary"], "W_T = W(T)"))
        rows.append(
            _row(
                "path_integrand",
                out["remainder"].xreplace({_t: s}).xreplace({x: sp.Symbol("W_s", real=True)}),
                f"{lhs} = boundary_term - int_0^T path_integrand ds, a path functional with no closed form in W_T",
            )
        )
    rows.append(
        _row(
            "conversion_integrand",
            out["conversion"].xreplace({x: sp.Symbol("W_t", real=True)}),
            "Stratonovich = Itô + int_0^T conversion_integrand(s, W_s) ds",
        )
    )
    if kind == "ito":
        iso = out["isometry"]
        rows.append(_row("isometry", iso, "E[(int_0^T g dW)^2] = int_0^T E[g^2] ds"))
        checks["isometry_by_heat_kernel_quadrature"] = sc.check_isometry_claim(
            g, iso, horizon, _t, x, samples
        )
        conditions.append("Itô isometry needs int_0^T E[g^2] ds finite; checked at sampled values.")
    else:
        conditions.append(
            "The Stratonovich integral has no isometry; its mean is the conversion term."
        )
    if request.horizon.strip() == "T" and "T" not in request.parameters:
        conditions.append("T is read as a positive symbol.")
    conditions.append("W is standard Brownian motion with W(0) = 0.")
    name = "Itô" if kind == "ito" else "Stratonovich"
    return f"{name} integral of the stated function of Brownian motion.", rows, checks, conditions


def _result(
    status: Status,
    message: str,
    *,
    rows: list[dict[str, str]] | None = None,
    checks: dict[str, bool] | None = None,
    conditions: list[str] | None = None,
    diagnostic: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "status": status.value,
        "message": message,
        "rows": rows or [],
        "checks": [{"name": key, "passed": passed} for key, passed in (checks or {}).items()],
        "conditions": conditions or [],
        "diagnostic": diagnostic,
    }


def stochastic_process(request: StochasticProcessInput, limits: Limits) -> dict[str, Any]:
    try:
        if request.action != "analyze" and "source_convention" in request.model_fields_set:
            raise _Refusal(
                Status.PARSE_ERROR, "Choosing the path source convention requires action analyze."
            )
        if request.isotropic is not None and request.action != "isotropic_diffusion":
            raise _Refusal(Status.PARSE_ERROR, "Use action isotropic_diffusion with isotropic.")
        if request.action == "isotropic_diffusion":
            if request.isotropic is None or request.model_fields_set - {"action", "isotropic"}:
                raise _Refusal(
                    Status.PARSE_ERROR,
                    "Isotropic free-space diffusion takes only the nested isotropic input.",
                )
            rows, checks, conditions = isotropic_diffusion_law(request.isotropic, limits)
            if not all(checks.values()):
                return _result(
                    Status.NOT_VERIFIED, "Could not verify the heat kernel.", checks=checks
                )
            return _result(
                Status.OK,
                "Exact isotropic free-space heat kernel.",
                rows=rows,
                checks=checks,
                conditions=conditions,
            )
        if request.action == "multivariate":
            if request.linear_system is None:
                raise _Refusal(
                    Status.PARSE_ERROR, "Provide the nested linear_system for a multivariate law."
                )
            scalar_context = request.model_dump(
                exclude_defaults=True, exclude={"linear_system", "action"}
            )
            if scalar_context:
                raise _Refusal(
                    Status.PARSE_ERROR,
                    "Multivariate laws take only linear_system. Put the drift, instantaneous noise"
                    " covariance, initial Gaussian and elapsed time in that object.",
                )
            rows, checks, conditions = multivariate_law(request.linear_system, limits)
            if not all(checks.values()):
                return _result(
                    Status.NOT_VERIFIED,
                    "Could not verify the exact multivariate law.",
                    checks=checks,
                )
            return _result(
                Status.OK,
                "Exact finite-time linear Gaussian law with correlated noise.",
                rows=rows,
                checks=checks,
                conditions=conditions,
            )
        if request.action in _CALCULUS_ACTIONS:
            message, rows, checks, conditions = _calculus(request, limits)
            if not all(checks.values()):
                return _result(
                    Status.NOT_VERIFIED,
                    "Could not verify the stochastic-calculus result.",
                    checks=checks,
                )
            return _result(
                Status.OK,
                message + " Checked numerically (central differences or Gaussian quadrature).",
                rows=rows,
                checks=checks,
                conditions=conditions,
            )
        if request.linear_system is not None:
            raise _Refusal(
                Status.PARSE_ERROR, "Use action multivariate for a nested linear_system."
            )
        if request.diffusion is None:
            raise _Refusal(Status.PARSE_ERROR, "Provide the scalar diffusion amplitude.")
        if request.noise != "brownian":
            raise _Refusal(
                Status.UNSUPPORTED,
                "Only a single standard Brownian driver is supported.",
            )
        if request.initial_law is not None:
            raise _Refusal(
                Status.UNSUPPORTED,
                "Random initial laws are unsupported. Supply a deterministic initial value.",
            )
        if (
            request.time in request.parameters
            or any(not _NAME.fullmatch(name) or name in _RESERVED for name in request.parameters)
            or request.time in {"E", "I", "pi", "oo"}
        ):
            raise _Refusal(
                Status.PARSE_ERROR, "Use distinct parameter names away from reserved notation."
            )
        functions = set(request.time_functions)
        if (
            len(functions) != len(request.time_functions)
            or functions.intersection(_RESERVED | {request.time, *request.parameters})
            or any(not _NAME.fullmatch(name) for name in functions)
        ):
            raise _Refusal(
                Status.PARSE_ERROR, "Use distinct names for deterministic time functions."
            )
        if request.action == "generator":
            rows, checks, conditions = _generator(request, limits)
            if not all(checks.values()):
                return _result(
                    Status.NOT_VERIFIED,
                    "Could not verify the diffusion operator identities.",
                    checks=checks,
                )
            return _result(
                Status.OK,
                "Exact diffusion operator and adjoint checks.",
                rows=rows,
                checks=checks,
                conditions=conditions,
            )
        if request.drift is not None or request.state != "x" or request.state_domain != "real":
            raise _Refusal(
                Status.PARSE_ERROR, "Full drift and state-domain inputs require action generator."
            )
        if request.action == "analyze" and (request.sample_times or request.source_weights):
            raise _Refusal(
                Status.PARSE_ERROR,
                "For the general marginal and symbolic two-time covariance, use analyze without "
                "sample_times or source_weights. For a finite projection, use characteristic "
                "with one weight per sample time.",
            )
        coefficients = _Coefficients(
            _read(request.drift_linear, "drift_linear", request, limits, time=True),
            _read(request.drift_offset, "drift_offset", request, limits, time=True),
            _read(request.diffusion, "diffusion", request, limits, time=True),
            sp.Symbol("x_0", real=True)
            if request.initial_value is None
            else _read(request.initial_value, "initial_value", request, limits, time=False),
        )
        law = _construct(coefficients)
        if request.action == "characteristic":
            # The sampled joint law uses the same verified continuous moments.
            base_checks = _moment_checks(
                coefficients, law.mean(_t), law.variance(_t), sp.S.Zero, coefficients.initial
            )
            rows, checks, conditions = _characteristic(law, request, limits)
            checks = {**base_checks, **checks}
        else:
            rows, checks, conditions = _analysis(law, request.source_convention == "moment")
        if request.initial_value is None:
            conditions.append(
                "Initial-value conditioning: X(0) = x_0 for an unspecified real constant x_0."
            )
        if request.time_functions:
            conditions.append(
                "Declared time functions in the additive drift must be real and continuous."
            )
        if request.calculus == "stratonovich":
            conditions.append(
                "The Itô and Stratonovich laws agree here because the diffusion amplitude"
                " depends only on deterministic time."
            )
        if not all(checks.values()):
            return _result(
                Status.NOT_VERIFIED,
                "Could not establish an exact identity for the candidate law.",
                checks=checks,
            )
        return _result(
            Status.OK,
            "Exact Gaussian-process law and recorded symbolic checks.",
            rows=rows,
            checks=checks,
            conditions=conditions,
        )
    except _Refusal as exc:
        return _result(exc.status, str(exc), diagnostic=exc.diagnostic)
    except MultivariateRefusal as exc:
        return _result(exc.status, str(exc))
    except LimitError as exc:
        return _result(Status.RESOURCE_LIMIT, str(exc))


def op_stochastic_process(payload: dict[str, Any]) -> dict[str, Any]:
    """Sandbox worker entry point."""
    try:
        request = StochasticProcessInput.model_validate(payload.get("input", payload))
        limits = Limits(**payload.get("limits", {}))
    except ValidationError:
        return _result(Status.PARSE_ERROR, "Invalid stochastic-process arguments.")
    return stochastic_process(request, limits)
