"""MGFs from exponential tilting of normalized densities, on their real convergence domains."""

from __future__ import annotations

import sympy as sp

from ..distributions.models import Condition
from ..latexprint import to_latex, to_text
from ..models import Status
from .models import StatCheck, StatModelInput, StatModelResult, StatStep
from .statmodel_types import Reading, Refusal


def generating_function(data: StatModelInput, reading: Reading) -> StatModelResult:
    if (
        data.sample_size is not None
        or data.data is not None
        or data.estimate
        or data.prior
        or data.candidate
        or data.iid is not None
    ):
        raise Refusal(
            Status.UNSUPPORTED,
            "unsupported_form",
            "Specify one distribution for one observation with known parameters.",
        )
    parameter_names = {s.name for expr in reading.exprs.values() for s in expr.free_symbols}
    if "t" in parameter_names:
        raise Refusal(
            Status.PARSE_ERROR,
            "parameter_invalid",
            "The transform variable t must be distinct from all parameter symbols.",
        )
    family = reading.family
    symbols = {p.name: family.symbols[p.name] for p in reading.params}
    subs = {symbols[name]: expr for name, expr in reading.exprs.items()}
    t = sp.Symbol("t", real=True)
    variable = "x"
    while variable in parameter_names:
        variable += "_0"
    x = (
        sp.Dummy(variable, nonnegative=True, integer=True)
        if family.discrete
        else sp.Dummy(variable, real=True)
    )
    tilted = dict(symbols)
    domain = sp.S.Reals
    conditions = list(reading.conditions)
    source = t
    if family.id == "normal":
        variance = symbols["v"] if "v" in symbols else symbols["sigma"] ** 2
        tilted["mu"] += variance * t
        factor = sp.exp(symbols["mu"] * t + variance * t**2 / 2)
        reason = "Completing the square translates the Gaussian mean. The Gaussian tails remain integrable for every real t."
    elif family.id == "poisson":
        tilted["lam"] *= sp.exp(t)
        factor = sp.exp(symbols["lam"] * (sp.exp(t) - 1))
        reason = "The tilted count mass has positive Poisson rate for every real t. Its exponential series converges."
    elif family.id == "gamma":
        rate, shape = symbols["beta"], symbols["alpha"]
        residual_rate = sp.Dummy("residual_rate", positive=True)
        source = rate - residual_rate
        tilted["beta"] = residual_rate
        factor = (rate / residual_rate) ** shape
        domain = sp.Interval.open(-sp.oo, reading.exprs["beta"])
        conditions.append(
            Condition(
                latex=to_latex(t < reading.exprs["beta"]),
                established=False,
                how="domain of the real transform",
            )
        )
        reason = "The tilted Gamma rate must be positive. At the boundary the tail is a power with exponent shape minus one; beyond it the exponential grows."
    else:
        raise Refusal(
            Status.UNSUPPORTED,
            "unsupported_family",
            "Exponential-tilt MGF derivations currently cover Normal, Poisson and Gamma laws.",
        )
    density = family.density(symbols, x)
    normalized = family.density(tilted, x)
    ratio = sp.simplify(sp.expand_power_base(sp.exp(source * x) * density / (factor * normalized)))
    if ratio != 1:
        raise Refusal(
            Status.NOT_VERIFIED,
            "verification_failed",
            "The tilted integrand did not reduce to the normalized family.",
        )
    if family.id == "gamma":
        factor = factor.subs(residual_rate, rate - t)
    if sp.simplify(factor.subs(t, 0) - 1) != 0:
        raise Refusal(
            Status.NOT_VERIFIED,
            "verification_failed",
            "The transform at zero did not reduce to one.",
        )
    if family.id == "gamma":
        normalized = normalized.subs(residual_rate, rate - t)
    weighted = sp.exp(t * x) * density
    definition = (
        sp.Sum(weighted, (x, 0, sp.oo))
        if family.discrete
        else sp.Integral(weighted, (x, *family.support(symbols)))
    )
    answer = factor.xreplace(subs)
    return StatModelResult(
        status=Status.OK,
        action=data.action,
        conditions=conditions,
        expressions={"MGF": to_text(answer), "real convergence domain": str(domain)},
        expressions_latex={"MGF": to_latex(answer), "real convergence domain": to_latex(domain)},
        steps=[
            StatStep(
                title="Weight the probability law by the exponential source",
                after_latex=to_latex(definition.xreplace(subs)),
                evidence="definition",
            ),
            StatStep(
                title="Extract the factor multiplying a normalized tilted law",
                after_latex=to_latex((factor * normalized).xreplace(subs)),
                evidence="conditional",
            ),
            StatStep(title=reason, after_latex=to_latex(answer), evidence="conditional"),
        ],
        checks=[
            StatCheck(
                kind="normalisation",
                method="symbolic tilted-integrand ratio equals one; normalized transform at t=0",
                passed=True,
            )
        ],
        evidence="conditional" if any(not c.established for c in conditions) else "identity",
        message=reason,
    )
