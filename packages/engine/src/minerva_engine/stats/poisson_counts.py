"""A weighted sum of Poisson counts, with the joint-model premise made explicit."""

from __future__ import annotations

from collections import defaultdict
from math import factorial
from typing import Annotated, Literal

import sympy as sp
from pydantic import BaseModel, ConfigDict, Field
from sympy.polys.rings import ring

from ..distributions.models import Condition
from ..errors import LimitError, MinervaMathError
from ..latexprint import to_latex, to_text
from ..models import ExpressionInput, Limits, Status
from ..ops import parse_expression
from .models import StatCheck, StatModelResult, StatReason

Weight = Annotated[int, Field(strict=True, ge=1, le=1024)]
Count = Annotated[int, Field(strict=True, ge=0, le=24)]


class PoissonTerm(BaseModel):
    model_config = ConfigDict(extra="forbid")
    rate: str = Field(
        min_length=1,
        max_length=128,
        description="Poisson mean in plain text syntax, e.g. lambda*t.",
    )
    weight: Weight = Field(description="Positive integer multiplier of this distinct count.")


class PoissonCountsInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    terms: list[PoissonTerm] = Field(min_length=1, max_length=8)
    dependence: Literal["independent", "marginals_only"] = Field(
        default="marginals_only",
        description="Use independent only if the user explicitly states mutual independence.",
    )
    coefficients: list[Count] = Field(
        default_factory=list,
        max_length=8,
        description="Requested total values n for P(total=n), each between 0 and 24. Empty for PGF only.",
    )
    assumptions: dict[str, list[str]] = Field(
        default_factory=dict,
        max_length=32,
        description="Properties of rate symbols given by the user. Nonnegative rates are required.",
    )


def _refusal(status: Status, message: str, reason: StatReason) -> StatModelResult:
    return StatModelResult(status=status, action="pgf", reason=reason, message=message)


def _polynomials(weights: list[int], degree: int) -> tuple[list[sp.Dummy], list[sp.Expr]] | None:
    """Convolve the truncated exponentials, then check the log-derivative recurrence exactly."""
    variables = [sp.Dummy() for _ in weights]
    algebra, *rates = ring(variables, sp.QQ)
    coefficients = [algebra.one] + [algebra.zero] * degree
    for weight, rate in zip(weights, rates, strict=True):
        factor = [rate**k / factorial(k) for k in range(degree // weight + 1)]
        coefficients = [
            sum(
                (factor[k] * coefficients[n - k * weight] for k in range(n // weight + 1)),
                algebra.zero,
            )
            for n in range(degree + 1)
        ]
    for n in range(1, degree + 1):
        recurrence = sum(
            (
                weight * rate * coefficients[n - weight]
                for weight, rate in zip(weights, rates, strict=True)
                if weight <= n
            ),
            algebra.zero,
        )
        if recurrence != n * coefficients[n]:
            return None
    return variables, [coefficient.as_expr(*variables) for coefficient in coefficients]


def poisson_counts(data: PoissonCountsInput, limits: Limits) -> StatModelResult:
    conditions: list[Condition] = []
    grouped: dict[int, list[sp.Expr]] = defaultdict(list)
    marginal_rates: list[tuple[int, sp.Expr]] = []
    z = sp.Symbol("z")
    try:
        for index, term in enumerate(data.terms, start=1):
            denominators: list[sp.Expr] = []
            rate = parse_expression(
                ExpressionInput(input=term.rate, format="text", assumptions=data.assumptions),
                limits,
                denominators=denominators,
            )
            for denominator in dict.fromkeys(denominators):
                if denominator.is_zero is True:
                    return _refusal(
                        Status.CONDITIONS_NOT_SATISFIED,
                        f"Rate {index} is undefined because its denominator vanishes.",
                        "parameter_invalid",
                    )
                if denominator.is_zero is None:
                    conditions.append(
                        Condition(
                            latex=to_latex(sp.Ne(denominator, 0, evaluate=False)),
                            established=False,
                            how="the original rate expression requires a nonzero denominator",
                            parameter=f"rate {index}",
                            role="given",
                        )
                    )
            if any(
                symbol.name == z.name
                for expr in [rate, *denominators]
                for symbol in expr.free_symbols
            ):
                return _refusal(
                    Status.PARSE_ERROR,
                    "The PGF variable z cannot appear in a rate.",
                    "parameter_invalid",
                )
            if rate.is_nonnegative is False or rate.is_finite is False:
                return _refusal(
                    Status.CONDITIONS_NOT_SATISFIED,
                    f"Rate {index} must be finite and nonnegative.",
                    "parameter_invalid",
                )
            established = rate.is_nonnegative is True and rate.is_finite is True
            conditions.append(
                Condition(
                    latex=to_latex(sp.Ge(rate, 0, evaluate=False)),
                    established=established,
                    how="the Poisson rate must be finite and nonnegative",
                    parameter=f"rate {index}",
                    role="given",
                )
            )
            if rate.is_zero is not True:
                marginal_rates.append((term.weight, rate))
                grouped[term.weight].append(rate)
    except LimitError as exc:
        return _refusal(Status.RESOURCE_LIMIT, str(exc), "resource_limit")
    except MinervaMathError as exc:
        return _refusal(Status.PARSE_ERROR, str(exc), "parse_error")

    if data.dependence == "marginals_only" and len(marginal_rates) > 1:
        return _refusal(
            Status.CONDITIONS_NOT_SATISFIED,
            "The marginal Poisson laws do not by themselves determine the weighted total. "
            "Independent counts and counts with a shared Poisson component can have the same "
            "marginals and different totals. Specify a joint law or state mutual independence "
            "as a modeling premise. Dependence among events within a group does not decide the dependence "
            "between group counts.",
            "independence_not_declared",
        )

    weights = sorted(grouped)
    rates = [sp.Add(*grouped[weight]) for weight in weights]
    exponent = sp.Add(
        *(rate * (z**weight - 1) for weight, rate in zip(weights, rates, strict=True))
    )
    pgf = sp.exp(exponent)
    # The independent product of the marginal transforms solves this initial-value equation.
    log_derivative = sp.Add(*(weight * rate * z ** (weight - 1) for weight, rate in marginal_rates))
    if pgf.subs(z, 1) != 1 or sp.expand(sp.diff(exponent, z) - log_derivative) != 0:
        return _refusal(
            Status.NOT_VERIFIED,
            "The PGF failed the log-derivative or normalization check.",
            "verification_failed",
        )

    expressions = {"PGF": pgf}
    checks = [
        StatCheck(
            kind="normalisation",
            method="G(1)=1 and the exact log-derivative of the marginal product",
            passed=True,
        )
    ]
    if data.coefficients:
        checked = _polynomials(weights, max(data.coefficients)) if weights else ([], [sp.S.One])
        if checked is None:
            return _refusal(
                Status.NOT_VERIFIED,
                "The convolution disagreed with the exact coefficient recurrence.",
                "verification_failed",
            )
        symbols, polynomials = checked
        values = dict(zip(symbols, rates, strict=True))
        for count in sorted(set(data.coefficients)):
            polynomial = polynomials[count] if count < len(polynomials) else sp.S.Zero
            expressions[f"P(total={count})"] = pgf.subs(z, 0) * polynomial.xreplace(values)
        checks.append(
            StatCheck(
                kind="coefficient",
                method="Exact convolution of the marginal series against the PGF log-derivative recurrence",
                passed=True,
            )
        )

    premises = ["the supplied counts are mutually independent"] if len(marginal_rates) > 1 else []
    return StatModelResult(
        status=Status.OK,
        action="pgf",
        expressions={name: to_text(value) for name, value in expressions.items()},
        expressions_latex={name: to_latex(value) for name, value in expressions.items()},
        conditions=conditions,
        checks=checks,
        premises=premises,
        evidence="conditional"
        if premises or any(not c.established for c in conditions)
        else "identity",
        message="The algebra is exact under the stated model. The way events are grouped does not establish mutual independence or Poisson marginal laws.",
    )
