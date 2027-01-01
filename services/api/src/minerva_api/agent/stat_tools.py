"""Agent tools for finite sums, expectations and statistical models.

The model chooses an operation and passes what the USER said; the engine derives and verifies. Three rules
are repeated in every description because the model is the weak point: independence is stated by the
user or the tool refuses; sizes, data and priors are the user's, never invented; a result that holds
given a premise is said to hold *given* it.
"""

from __future__ import annotations

import re
import uuid
from decimal import Decimal, localcontext
from fractions import Fraction
from typing import Any, Literal

from minerva_engine import (
    ExpectationInput,
    PoissonCountsInput,
    StatModelInput,
    StatModelResult,
    SumsInput,
)
from minerva_engine.indexed.infinite import METHOD as INFINITE_SERIES
from pydantic import BaseModel, Field

from .events import Card
from .tools import SimplifyArgs, ToolContext, ToolOutput, _expr

CONDITIONAL = "holds only given a premise that Minerva does not check"


SAMPLE_MEANS_HELP = "Names x for which \\bar{x} is the mean of x_i"


class SumsArgs(SimplifyArgs):
    latex: str = Field(
        max_length=2000,
        description=(
            "An expression with finite sums or products in LaTeX, e.g. \\sum_{i=1}^{n}(x_i-\\mu)^2 "
            "or \\log\\prod_{i=1}^{n}x_i. The body of \\sum extends to the next + or -. A subscript "
            "that is the summation index makes x_i an element of the data x. Declare the upper bound "
            'an integer and positive in assumptions, e.g. {"n": ["integer", "positive"]}; infinite '
            "sums and x_{ij} are refused."
        ),
    )
    action: Literal[
        "expand",
        "evaluate_constant",
        "factor",
        "log_of_product",
        "differentiate",
        "combine_exponentials",
    ] = Field(
        default="expand",
        description="expand: linearity (split a sum, pull out what does not depend on the index). For a product of scalar exponentials, use expand to sum their exponents and raise a constant prefactor to the number of terms. "
        "combine_exponentials: rewrite the selected finite scalar product in its original notation. "
        "evaluate_constant: closed form of a sum whose summand has no data (n c, n(n+1)/2). factor: a "
        "double sum of a product becomes a product of sums. log_of_product: log of a product becomes "
        "a sum of logs, only if every factor is provably positive (declare it). differentiate needs "
        "`variable`.",
    )
    variable: str | None = Field(
        default=None,
        max_length=32,
        description="Variable of differentiation (action differentiate)",
    )
    sample_means: list[str] = Field(
        default_factory=list, max_length=8, description=SAMPLE_MEANS_HELP
    )


class ExpectationArgs(SimplifyArgs):
    latex: str = Field(
        max_length=2000,
        description="A LaTeX expression in E, Var and Cov, e.g. \\operatorname{Var}(X+Y) or "
        "\\mathbb{E}[aX+bY+c] or \\mathbb{E}[\\sum_{i=1}^{n}X_i].",
    )
    random: list[str] = Field(
        min_length=1,
        max_length=8,
        description="Names of the random variables in the expression. A symbol not listed here is a "
        "constant in a sum or product (and an expectation with none of them is refused), but an argument of "
        "Cov(...) with no random variable must be a number or be named in `constants`.",
    )
    constants: list[str] = Field(
        default_factory=list,
        max_length=16,
        description="Symbols the USER said are constants, e.g. ['b'] for Cov(X, b) = 0. A name here is never "
        "random. A name that is neither random nor a constant in Cov(...) is refused, never read as 0.",
    )
    independent: list[list[str]] = Field(
        default_factory=list,
        max_length=8,
        description='Groups of random variables the USER said are independent, e.g. [["X", "Y"]]; '
        '[["X"]] for an indexed X means its components are mutually independent. NEVER add a group '
        "on your own: without one, covariance terms are kept. A result that used a group holds "
        "only GIVEN that independence.",
    )
    action: Literal["expand", "to_moments"] = Field(
        default="expand",
        description="expand: linearity of E, bilinearity of Cov. to_moments: variance and covariance "
        "through raw moments E[X^2] - E[X]^2.",
    )


class StatModelArgs(BaseModel):
    """Arguments of `statistical_model`. Everything not given by the user stays empty."""

    family: str = Field(
        max_length=32,
        description="normal, bernoulli, binomial, poisson, beta, gamma (shape and rate), cauchy, "
        "uniform_0_theta, exponential (rate lam), geometric (trials, support 1, 2, ...), "
        "negative_binomial (r known positive integer, p; failures before the r-th success), lognormal, "
        "student_t (nu, optional loc and scale), chi_squared (k), weibull (k, lam) or laplace (mu, b). "
        "Anything else is refused.",
    )
    parametrization: str | None = Field(
        default=None,
        max_length=16,
        description='Only for normal: "sd" (parameters mu, sigma; the default) or "variance" (mu, v).',
    )
    parameters: dict[str, str] = Field(
        default_factory=dict,
        max_length=8,
        description="Parameters whose value is KNOWN, as expressions (names as in the family: normal "
        "mu/sigma or mu/v, bernoulli p, binomial n/p, poisson lam, beta/gamma alpha/beta, "
        "exponential lam, geometric p, negative_binomial r/p, lognormal mu/sigma, student_t nu/loc/scale, "
        "chi_squared k, weibull k/lam, laplace mu/b). "
        "A parameter to be estimated is listed in `estimate` instead, not here.",
    )
    observation: str | None = Field(
        default=None, max_length=32, description="Name of the data, e.g. x (x_1 ... x_n)"
    )
    sample_size: str | None = Field(
        default=None,
        max_length=32,
        description="The number of observations: the NAME of a whole number (a letter such as n, never "
        "the name of the data or of a parameter) or a whole number of at least 1 as digits (4). Never "
        "an expression (n+1, 2n), a fraction or a negative number: those are refused. With `data`, "
        "leave it out (the data determine the count) or give exactly their number. A number without "
        "`data` is accepted only for fisher_information. Several observations need iid.",
    )
    iid: bool | None = Field(
        default=None,
        description="Set true ONLY if the USER said the observations are independent and identically "
        "distributed. Independence plus an explicitly shared distribution with the same parameters "
        "states both premises. Never assume either premise. Ask if either is missing.",
    )
    estimate: list[str] = Field(
        default_factory=list,
        max_length=4,
        description="Parameters to estimate (mle), to differentiate by (score), whose information is "
        "wanted (fisher_information) or to update (posterior: one, or mu and v with a normal_inverse_gamma prior).",
    )
    action: Literal[
        "moments",
        "mgf",
        "log_likelihood",
        "score",
        "mle",
        "fisher_information",
        "posterior",
        "cramer_rao",
        "exponential_family",
        "delta_method",
    ] = Field(
        description="mgf: derive the moment-generating function and real convergence domain for one Normal, Gamma (shape/rate) or Poisson observation. moments: mean, variance and E[X^2] derived from the density. log_likelihood and "
        "score. mle: the maximum-likelihood estimator, with its admissibility conditions and whether "
        "the optimum is global (only when concavity is proved) or local. fisher_information. "
        "posterior: needs `prior`; found by matching the kernel, never from a table. "
        "cramer_rao: the bound g'(theta)^2/(n I(theta)) for an unbiased estimator of g(theta), under "
        "stated regularity conditions; needs `function` (the USER's g) and one `estimate` name. "
        "delta_method: asymptotic (large n, not exact) variance of g(theta-hat); needs `function`, a "
        "sample size and iid. exponential_family: the natural form eta, T, A, h and the sufficient "
        "statistic, or a refusal when the family is not one.",
    )
    function: str | None = Field(
        default=None,
        max_length=200,
        description="Only for cramer_rao and delta_method: the USER's function g of the estimated "
        "parameter, written in that parameter's name (for example lam**2 or exp(-lam)). Never "
        "choose or suggest g.",
    )
    prior: dict[str, Any] | None = Field(
        default=None,
        description='Only the USER\'s prior: {"family": "beta", "parameters": {"alpha": "1", "beta": "1"}}. '
        "Never choose a prior. The result holds for the prior given. An inverse_gamma prior takes "
        "alpha (shape) and beta (scale in exp(-beta/v)). For a Normal variance v, use normal "
        'parametrization "variance" and estimate v. If the user gave that prior on variance and '
        'wants the posterior of standard deviation sigma, use normal parametrization "sd", estimate '
        'sigma, and set parametrization "sqrt" inside the prior to apply the square-root transformation. '
        "For a joint prior mu|v ~ Normal(m0, variance v/kappa0) and v ~ inverse-gamma(alpha, beta), "
        "use prior family normal_inverse_gamma with m0, kappa0, alpha, beta, normal parametrization "
        '"variance", estimate ["mu","v"], and concrete data. It returns checked marginals of mu, v and sigma.',
    )
    data: list[str] | None = Field(
        default=None,
        max_length=64,
        description="Concrete observations, only if the USER gave them (numbers as text, never an empty "
        "list). Each must lie in the support of the family (Bernoulli 0 or 1, Poisson and Binomial "
        "integers from 0, Binomial at most n, Beta strictly between 0 and 1, Gamma above 0): otherwise "
        "the tool refuses with observation_outside_support and no estimate exists. They also fix the "
        "number of observations (fisher_information counts them).",
    )
    assumptions: dict[str, list[str]] = Field(
        default_factory=dict,
        description='Properties of symbols, e.g. {"n": ["integer", "positive"], "sigma": ["positive"]}',
    )


# ---------------------------------------------------------------------------------- helpers


def _lines_for_checks(result: Any) -> list[str]:
    return [
        f"- check ({c.kind}): {c.method}"
        + (f": {c.points_agreed}/{c.points_checked}" if c.points_checked else "")
        + ("" if c.passed else " FAILED")
        for c in result.checks
    ]


def _conditions(result: Any) -> list[str]:
    return [
        f"- condition ${c.latex}$: {'established' if c.established else 'NOT established (' + c.how + ')'}"
        for c in result.conditions
    ]


def _known_and_quoted(
    formulas: list[str], conditional: bool, premises: list[str]
) -> tuple[list[str], list[tuple[str, str]]]:
    """A result that holds given a premise is quoted, never marked verified."""
    formulas = [f for f in formulas if f]
    if not conditional:
        return formulas, []
    why = f"{CONDITIONAL}: " + "; ".join(premises)
    return [], [(f, why) for f in formulas]


# ---------------------------------------------------------------------------------- sums


def run_sums(args: SumsArgs, ctx: ToolContext) -> ToolOutput:
    request = SumsInput(
        expression=_expr(args),
        action=args.action,
        variable=args.variable,
        sample_means=args.sample_means,
        comparison_latex=ctx.selected_product_comparison
        if args.action == "combine_exponentials"
        else None,
    )
    result = ctx.engine.sums(request)
    if args.action == "combine_exponentials":
        # A correction is explicitly attributed in the reply. Show just the requested
        # equation; the trace still records the selected input and bounded operation.
        result = result.model_copy(
            update={
                "result_latex": result.corrected_result_latex or result.result_latex,
                "result_text": result.corrected_result_latex or result.result_text,
                "verification": result.corrected_verification or result.verification,
                "input_latex": None,
                "steps": [],
            }
        )
    return sums_output(args, request, result)


_RATIONAL = re.compile(r"^(-?)(?:\\frac\{(\d+)\}\{(\d+)\}|(\d+))$")


def rational_decimal(latex: str) -> str | None:
    """15 significant digits of a result that is one exact rational written out (`\\frac{p}{q}`, an
    integer), computed exactly from its digits; None for anything else. A finite sum of numbers often
    gives a rational too long to read or to pass on (QA 2026-12-16)."""
    match = _RATIONAL.match("".join(latex.split()))
    if match is None:
        return None
    sign, num, den, whole = match.groups()
    value = Fraction(int(num), int(den)) if num is not None else Fraction(int(whole))
    if value.denominator == 1 and len(str(value.numerator)) <= 15:
        return None  # an integer that is already short says it all
    with localcontext() as context:
        context.prec = 15
        text = format(Decimal(value.numerator) / Decimal(value.denominator), "g")
    return f"-{text}" if sign else text


def sums_output(args: SimplifyArgs, request: SumsInput, result: Any) -> ToolOutput:
    card = Card(
        id=uuid.uuid4().hex[:8],
        tool="sums",
        type="sums",
        title="Finite sums",
        data={
            "result": result.model_dump(mode="json"),
            "request": {
                **request.model_dump(mode="json", exclude={"expression", "comparison_latex"}),
                "latex": args.latex,
                "assumptions": args.assumptions,
            },
        },
    )
    head = f"status={result.status.value}; action={result.action}"
    if result.input_latex:
        head += f"; input_as_read=${result.input_latex}$"
    lines: list[str] = []
    if result.status.value == "ok":
        head += f"; result=${result.result_latex}$"
        if result.verification and result.verification.method == INFINITE_SERIES:
            head += f"; {result.message}. Say 'checked numerically', and state any condition listed below"
        elif result.verification:
            head += (
                f"; {result.verification.instances_agreed}/{result.verification.instances_checked} "
                f"explicit instances agree ({result.message}). This is NOT a proof for every n: say "
                "'checked for these sizes'"
            )
        decimal = rational_decimal(result.result_latex or "")
        if decimal is not None:
            head += (
                f"; decimal={decimal} (the exact rational above rounded to 15 significant digits; "
                "quote the exact value as the result)"
            )
        elif result.decimal is not None:
            head += f"; decimal={result.decimal} (the exact value above, rounded)"
        lines.extend(_conditions(result))
    elif result.decimal is not None:
        head += f"; value=${result.input_latex}$; decimal={result.decimal} ({result.message})"
    else:
        head += f"; result=none ({result.reason or result.message})"
        lines.append(result.message)
        lines.extend(_conditions(result))
    known = [
        result.input_latex or "",
        result.result_latex or "",
        *[s.after_latex for s in result.steps],
    ]
    quoted: list[tuple[str, str]] = []
    if (
        result.verification
        and result.verification.method == INFINITE_SERIES
        and result.result_latex
    ):
        known.append(f"{result.input_latex} = {result.result_latex}")
        # Outside its region of convergence the value is no value: shown as what the tool said, not as checked.
        if any(not c.established for c in result.conditions):
            why = (
                "holds only where the series converges, which the declared assumptions do not show"
            )
            quoted, known = [(k, why) for k in known if k], []
    return ToolOutput(
        card,
        "\n".join([head, *lines]),
        [k for k in known if k],
        result.status.value,
        quoted_latex=quoted,
        gave_value=result.decimal is not None,
    )


# ---------------------------------------------------------------------------------- expectation


def run_expectation(args: ExpectationArgs, ctx: ToolContext) -> ToolOutput:
    request = ExpectationInput(
        expression=_expr(args),
        random=args.random,
        independent=args.independent,
        constants=args.constants,
        action=args.action,
    )
    result = ctx.engine.expectation(request)
    card = Card(
        id=uuid.uuid4().hex[:8],
        tool="expectation",
        type="expectation",
        title="Expectation, variance, covariance",
        data={
            "result": result.model_dump(mode="json"),
            "request": {
                **request.model_dump(mode="json", exclude={"expression"}),
                "latex": args.latex,
                "assumptions": args.assumptions,
            },
        },
    )
    head = f"status={result.status.value}; action={result.action}"
    if result.input_latex:
        head += f"; input_as_read=${result.input_latex}$"
    lines: list[str] = []
    conditional = result.evidence == "conditional"
    if result.status.value == "ok":
        head += f"; result=${result.result_latex}$; evidence={result.evidence}"
        if conditional:
            head += (
                "; the result HOLDS GIVEN: "
                + "; ".join(result.given)
                + ". Minerva did not check that "
                "this is true: say 'given', never 'proved'"
            )
        else:
            head += "; no independence was used"
        if result.verification:
            head += f"; {result.message}"
    elif result.status.value == "unchanged":
        head += "; result=none: nothing more follows without further assumptions (independence is never assumed)"
    else:
        head += f"; result=none ({result.reason or result.message})"
        lines.append(result.message)
    formulas = [
        result.input_latex or "",
        result.result_latex or "",
        *[s.after_latex for s in result.steps],
    ]
    known, quoted = _known_and_quoted(formulas[1:], conditional, result.given)
    if result.input_latex:
        known.insert(0, result.input_latex)
    return ToolOutput(
        card, "\n".join([head, *lines]), known, result.status.value, quoted_latex=quoted
    )


# ---------------------------------------------------------------------------------- statistical models


def run_statistical_model(args: StatModelArgs, ctx: ToolContext) -> ToolOutput:
    request = StatModelInput(**args.model_dump())
    return _statistical_output(
        "statistical_model",
        "Statistical model",
        args.family,
        request,
        ctx.engine.statistical_model(request),
    )


def run_poisson_counts(args: PoissonCountsInput, ctx: ToolContext) -> ToolOutput:
    return _statistical_output(
        "poisson_counts",
        "Weighted Poisson counts",
        "poisson",
        args,
        ctx.engine.poisson_counts(args),
    )


def _involves_gamma(family: str, request: BaseModel, result: StatModelResult) -> bool:
    prior = getattr(request, "prior", None)
    posterior = result.posterior
    names = [family, getattr(prior, "family", None)]
    if posterior:
        names += [posterior.family, *(m.family for m in posterior.marginals)]
    return "gamma" in names


def _statistical_output(
    tool: str, title: str, family: str, request: BaseModel, result: StatModelResult
) -> ToolOutput:
    card = Card(
        id=uuid.uuid4().hex[:8],
        tool=tool,
        type="statistics",
        title=title,
        data={
            "result": result.model_dump(mode="json"),
            "request": request.model_dump(mode="json"),
        },
    )
    head = f"status={result.status.value}; action={result.action}; family={family}"
    lines: list[str] = []
    formulas: list[str] = []
    # A given parameter whose constraint the declarations cannot establish makes the result hold only
    # given it (the engine says so too; the tool does not depend on that alone).
    unestablished = [c.latex for c in result.conditions if c.role == "given" and not c.established]
    premises = list(result.premises)
    for latex in unestablished:
        text = f"the parameter space of the model: {latex} (not established by the declared assumptions)"
        if text not in premises:
            premises.append(text)
    conditional = result.evidence == "conditional" or bool(unestablished)
    if result.status.value == "ok":
        head += f"; evidence={'conditional' if conditional else result.evidence}"
        for name, text in result.moments.items():
            lines.append(f"- {name} = ${result.moments_latex.get(name, text)}$")
            formulas.append(result.moments_latex.get(name, ""))
        for name, latex in result.expressions_latex.items():
            lines.append(f"- {name}: ${latex}$")
            formulas.append(latex)
        if result.action == "mgf":
            formulas.append(f"M(t) = {result.expressions_latex['MGF']}")
            premises.extend(
                c.latex for c in result.conditions if c.role != "given" and not c.established
            )
            lines.extend(f"{step.title}: ${step.after_latex}$" for step in result.steps[:2])
        for e in result.estimates:
            optimum = f"; optimum={e.optimum} ({e.optimum_evidence})" if e.optimum else ""
            lines.append(f"- estimate {e.parameter} = ${e.latex}${optimum}")
            lines.extend(f"  - valid only if ${c.latex}$ ({c.how})" for c in e.admissible_if)
            formulas.append(e.latex)
        if result.matrix_latex:
            lines.append(
                "- matrix: "
                + "; ".join(
                    "[" + ", ".join(f"${x}$" for x in row) + "]" for row in result.matrix_latex
                )
            )
            formulas.extend(x for row in result.matrix_latex for x in row)
        if result.posterior:
            lines.append(
                f"- posterior is the {result.posterior.family} family with "
                + ", ".join(f"{k} = ${v}$" for k, v in result.posterior.parameters_latex.items())
            )
            formulas.extend(result.posterior.parameters_latex.values())
            if result.posterior.family == "normal_inverse_gamma":
                lines.append(
                    "- in the joint posterior, v follows the displayed inverse-gamma marginal and "
                    "mu given v is Normal with updated mean m and variance v/kappa"
                )
            for marginal in result.posterior.marginals:
                params = ", ".join(
                    f"{key} = ${value}$" for key, value in marginal.parameters_latex.items()
                )
                lines.append(
                    f"- marginal posterior of {marginal.parameter} is {marginal.family} ({params}); "
                    f"normalized density ${marginal.density_latex}$ on ${marginal.support_latex}$"
                )
                formulas.extend([marginal.density_latex, *marginal.parameters_latex.values()])
            endpoint = result.posterior.right_limit_at_zero_latex or next(
                (
                    m.right_limit_at_zero_latex
                    for m in result.posterior.marginals
                    if m.parameter == "sigma"
                ),
                None,
            )
            if endpoint:
                lines.append(
                    f"- exact density limit: ${endpoint}$. The density tends to zero as sigma approaches 0 from above."
                )
                formulas.append(endpoint)
            if result.posterior.density_latex and result.posterior.support_latex:
                lines.append(
                    f"- normalized posterior density of {result.posterior.parameter} is "
                    f"${result.posterior.density_latex}$ for ${result.posterior.support_latex}$, "
                    "and zero elsewhere"
                )
                formulas.append(result.posterior.density_latex)
        if _involves_gamma(family, request, result):
            lines.append("- Gamma(alpha, beta): beta is the RATE (mean alpha/beta)")
        lines.extend(_lines_for_checks(result))
        lines.extend(_conditions(result))
        if premises:
            head += (
                "; the result HOLDS GIVEN: " + "; ".join(premises) + ". Minerva did not check "
                "these: say 'given', never 'proved'"
            )
        lines.append(result.message)
    else:
        head += f"; result=none (reason={result.reason or result.status.value}); {result.message}"
        if result.reason == "independence_not_declared" and tool == "statistical_model":
            head += (
                ". If the user already gave independent observations from one distribution with shared "
                "parameters, retry with iid=true. Ask the user for any premise that is still missing."
            )
        if result.reason == "candidate_inadmissible":
            head += ". Do not invent an estimate; explain that no maximum-likelihood estimate exists for these data"
    formulas.extend(s.after_latex for s in result.steps)
    known, quoted = _known_and_quoted(formulas, conditional or bool(premises), premises)
    return ToolOutput(
        card, "\n".join([head, *lines]), known, result.status.value, quoted_latex=quoted
    )
