"""Finite probability on the user's own numbers (operation `finite_probability`), in exact rational arithmetic.

Four actions, each shown only if a second route that does not use the first one's formula agrees exactly:

- `bayes_table`: hypotheses with priors and the likelihood of the observed data (given, or from success
  probabilities and observed trials). Second route: odds, with the likelihood rebuilt one trial at a time.
- `random_pairing`: 2n people, `type_a` of type A, paired uniformly at random: the distribution of the number of
  mixed, AA and BB pairs from a counting formula. Second route: a recursion that pairs one person at a time.
- `matching`: fixed points of a uniform random permutation (derangement recursion; second route: inclusion-exclusion).
- `enumerate`: a finite sample space of draws, an event given as conditions read by the strict parser (never
  `eval`). Exact rational enumeration; second route: a vectorised pass over a separate grid, in exact integers
  and fractions too (a floating-point tolerance would call two large unequal values equal).

Priors are never silently normalised. Nothing is defaulted that changes the answer.
"""

from __future__ import annotations

import itertools
import math
import re
import time
from collections.abc import Callable
from fractions import Fraction
from typing import Any, Literal

import numpy as np
import sympy as sp
from pydantic import BaseModel, ConfigDict, Field

from .errors import MinervaMathError
from .field_report import FieldToolCheck, FieldToolReport, FieldToolRow
from .latexprint import to_latex
from .models import Limits, Status
from .numeric.compute import NumericRefusal, read_number
from .textparse import parse_text

MAX_HYPOTHESES = 20
MAX_TRIALS = 500
MAX_PEOPLE = 400
MAX_PERMUTATION = 200
MAX_OUTCOMES = 200_000
MAX_DRAWS = 12
MAX_VALUES = 200
MAX_CONDITIONS = 6
MAX_FRACTION_CHARS = 120
MAX_MAGNITUDE = 1_000_000
MAX_ROWS = 60


class Hypothesis(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str = Field(
        min_length=1, max_length=40, description="The user's name of the hypothesis."
    )
    prior: str = Field(
        max_length=40,
        description="Prior probability (or weight with normalise), e.g. '1/3', '0.2', '20%'.",
    )
    likelihood: str | None = Field(
        default=None,
        max_length=40,
        description="P(observed data | hypothesis), if the user gave numbers.",
    )
    success_probability: str | None = Field(
        default=None,
        max_length=40,
        description="P(success on one trial | hypothesis), if the data are successes in trials.",
    )


class Draw(BaseModel):
    model_config = ConfigDict(extra="forbid")

    names: list[str] = Field(
        min_length=1,
        max_length=MAX_DRAWS,
        description="One variable per draw taken from this same source, e.g. ['d1', 'd2'] for two dice.",
    )
    values: list[str] = Field(
        default_factory=list,
        max_length=MAX_VALUES,
        description="The outcomes of one draw as numbers (repeats are separate faces or cards). Give `values` or "
        "`low` and `high`.",
    )
    low: int | None = Field(
        default=None, ge=-MAX_MAGNITUDE, le=MAX_MAGNITUDE, description="First integer outcome."
    )
    high: int | None = Field(
        default=None, ge=-MAX_MAGNITUDE, le=MAX_MAGNITUDE, description="Last integer outcome."
    )
    probabilities: list[str] = Field(
        default_factory=list,
        max_length=MAX_VALUES,
        description="Only for a loaded die or biased coin, one per value, summing to 1. Empty: equally likely.",
    )
    replacement: bool = Field(
        description="true: independent draws (dice, coins, cards put back). false: the draws of this entry are "
        "distinct positions of `values` (cards not put back). From the user's words; ask if unclear."
    )


class FiniteProbabilityInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["bayes_table", "random_pairing", "matching", "enumerate"] = Field(
        description="bayes_table: posterior table over hypotheses. random_pairing: pair 2n people of two types at "
        "random. matching: fixed points of a random permutation. enumerate: probability of an event over draws."
    )
    # bayes_table
    hypotheses: list[Hypothesis] = Field(default_factory=list, max_length=MAX_HYPOTHESES)
    normalise: bool = Field(
        default=False,
        description="true only if the user gave the priors as weights that need not sum to 1.",
    )
    successes: int | None = Field(
        default=None, ge=0, le=MAX_TRIALS, description="Observed successes k."
    )
    trials: int | None = Field(default=None, ge=0, le=MAX_TRIALS, description="Observed trials n.")
    sequence: str | None = Field(
        default=None,
        max_length=MAX_TRIALS,
        description="Instead of successes and trials: the observed order, '1'/'S' success and '0'/'F' failure.",
    )
    # random_pairing
    people: int | None = Field(
        default=None, ge=2, le=MAX_PEOPLE, description="Total number of people (even)."
    )
    type_a: int | None = Field(
        default=None, ge=0, le=MAX_PEOPLE, description="How many of them are of type A."
    )
    label_a: str = Field(default="A", max_length=20, description="The user's word for type A.")
    label_b: str = Field(
        default="B", max_length=20, description="The user's word for the other type."
    )
    # matching
    size: int | None = Field(
        default=None, ge=1, le=MAX_PERMUTATION, description="n of the random permutation."
    )
    fixed_points: int | None = Field(
        default=None, ge=0, le=MAX_PERMUTATION, description="k, if one k is asked."
    )
    # enumerate
    draws: list[Draw] = Field(default_factory=list, max_length=MAX_DRAWS)
    event: list[str] = Field(
        default_factory=list,
        max_length=MAX_CONDITIONS,
        description="Conditions in plain text on the draw names, one relation each: 'd1 + d2 = 7', 'x >= y', "
        "'Max(x, y) != 6', 'abs(x - y) <= 1', 'x - 2*floor(x/2) = 0' (a remainder is written with floor).",
    )
    event_combine: Literal["all", "any"] = Field(default="all", description="all: and. any: or.")
    given: list[str] = Field(
        default_factory=list,
        max_length=MAX_CONDITIONS,
        description="Conditions the user conditions on (all must hold). Empty: no conditioning.",
    )


class _Refusal(Exception):
    def __init__(self, status: Status, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


def _bad(message: str, status: Status = Status.PARSE_ERROR) -> _Refusal:
    return _Refusal(status, message)


def _read(text: str, what: str) -> Fraction:
    source = text.strip()
    percent = source.endswith("%")
    if percent:  # `0.1%` and `0.1\\%` are exactly 1/1000
        source = source.removesuffix("%").removesuffix("\\")
    try:
        return read_number(source, what) / (100 if percent else 1)
    except NumericRefusal as exc:
        raise _bad(str(exc)) from exc


def _decimal(x: Fraction) -> str:
    if x == 0:
        return "0"
    exact = x.numerator / x.denominator if abs(x.numerator).bit_length() < 900 else None
    if exact is None:  # huge integers: go through a decimal quotient
        return str(sp.N(sp.Rational(x.numerator, x.denominator), 10))
    return f"{exact:.10g}"


def _latex(x: Fraction) -> str:
    """The exact fraction when it is short enough to read, with its decimal value."""
    if x.denominator == 1:
        return str(x.numerator) if len(str(x.numerator)) <= MAX_FRACTION_CHARS else _decimal(x)
    exact = f"\\frac{{{x.numerator}}}{{{x.denominator}}}"
    if len(str(x.numerator)) + len(str(x.denominator)) <= MAX_FRACTION_CHARS:
        return f"{exact} \\approx {_decimal(x)}"
    return f"\\approx {_decimal(x)}"


def _eq(name: str, x: Fraction) -> str:
    value = _latex(x)
    return f"{name} {value}" if value.startswith("\\approx") else f"{name} = {value}"


def _text(label: str) -> str:
    return "\\text{" + re.sub(r"[\\{}$&#^_%~]", " ", label) + "}"


def _checked(
    rows: list[FieldToolRow], checks: list[FieldToolCheck], message: str, conditions: list[str]
) -> FieldToolReport:
    failed = [c.name for c in checks if not c.passed]
    if failed:
        return FieldToolReport(
            status=Status.NOT_VERIFIED,
            message="An independent check disagreed, so nothing is shown: " + "; ".join(failed),
            checks=list(checks),
        )
    return FieldToolReport(
        status=Status.OK, message=message, rows=rows, checks=list(checks), conditions=conditions
    )


# --------------------------------------------------------------------------------------- Bayes table


def bayes_posterior(
    priors: list[Fraction], likelihoods: list[Fraction]
) -> tuple[list[Fraction], Fraction]:
    """Proposal: prior times likelihood over the evidence."""
    joint = [p * like for p, like in zip(priors, likelihoods, strict=True)]
    evidence = sum(joint, Fraction(0))
    return ([j / evidence for j in joint] if evidence else []), evidence


def _odds_posterior(weights: list[Fraction], likelihoods: list[Fraction]) -> list[Fraction]:
    """Second route: 1 / posterior_i = sum_j (w_j L_j) / (w_i L_i), from the unnormalised weights."""
    out = []
    for w, like in zip(weights, likelihoods, strict=True):
        if not w * like:
            out.append(Fraction(0))
            continue
        out.append(
            1
            / sum(
                ((v / w) * (m / like) for v, m in zip(weights, likelihoods, strict=True)),
                Fraction(0),
            )
        )
    return out


def _sequential_likelihood(p: Fraction, outcomes: str) -> Fraction:
    value = Fraction(1)
    for step in outcomes:
        value *= p if step == "1" else 1 - p
    return value


def _orderings(n: int, k: int) -> int:
    """The number of orders with k successes in n trials, by Pascal's recursion."""
    row = [1] + [0] * k
    for _ in range(n):
        for i in range(k, 0, -1):
            row[i] += row[i - 1]
    return row[k]


def _data(args: FiniteProbabilityInput) -> tuple[str, bool] | None:
    """(outcomes as a 0/1 string, whether the order was observed)."""
    counted = args.successes is not None or args.trials is not None
    if args.sequence is not None and counted:
        raise _bad("give the data as `sequence` or as `successes` and `trials`, not both")
    if args.sequence is not None:
        source = args.sequence.replace(" ", "").replace(",", "").upper()
        if not source or not set(source) <= set("01SF"):
            raise _bad("`sequence` is made of 1 or S (success) and 0 or F (failure)")
        return source.replace("S", "1").replace("F", "0"), True
    if counted:
        if args.successes is None or args.trials is None or args.successes > args.trials:
            raise _bad("`successes` and `trials` go together, with successes at most trials")
        return "1" * args.successes + "0" * (args.trials - args.successes), False
    return None


def _bayes(args: FiniteProbabilityInput) -> FieldToolReport:
    hs = args.hypotheses
    if len(hs) < 2:
        raise _bad("bayes_table needs at least two hypotheses with priors")
    if len({h.label.strip() for h in hs}) != len(hs):
        raise _bad("two hypotheses have the same label")
    weights = [_read(h.prior, f"the prior of {h.label}") for h in hs]
    if any(w < 0 for w in weights) or not sum(weights):
        raise _bad("priors must be nonnegative and not all zero")
    total = sum(weights, Fraction(0))
    if total != 1 and not args.normalise:
        raise _bad(
            f"the priors sum to {total}, not 1. Ask the user; set normalise only if they are meant as weights"
        )
    priors = [w / total for w in weights]
    given = [h.likelihood is not None for h in hs]
    rates = [h.success_probability is not None for h in hs]
    data = _data(args)
    probabilities: list[Fraction] = []
    coefficient = 1
    if all(given) and not any(rates):
        if data is not None:
            raise _bad("with a likelihood per hypothesis, do not also give trial data")
        likelihoods = [_read(h.likelihood or "", f"the likelihood of {h.label}") for h in hs]
        if any(x < 0 for x in likelihoods):
            raise _bad("a likelihood cannot be negative")
        second = likelihoods
    elif all(rates) and not any(given):
        if data is None:
            raise _bad(
                "with success probabilities, give the observed data: `successes` and `trials`, or `sequence`"
            )
        probabilities = [
            _read(h.success_probability or "", f"the success probability of {h.label}") for h in hs
        ]
        if any(not 0 <= p <= 1 for p in probabilities):
            raise _bad("a success probability lies between 0 and 1")
        outcomes, ordered = data
        k, n = outcomes.count("1"), len(outcomes)
        coefficient = 1 if ordered else math.comb(n, k)
        likelihoods = [coefficient * p**k * (1 - p) ** (n - k) for p in probabilities]
        factor = 1 if ordered else _orderings(n, k)
        second = [factor * _sequential_likelihood(p, outcomes) for p in probabilities]
    else:
        raise _bad("give every hypothesis the same one of `likelihood` or `success_probability`")
    posterior, evidence = bayes_posterior(priors, likelihoods)
    if not evidence:
        raise _bad(
            "the observed data have probability zero under every hypothesis: there is no posterior",
            Status.UNSUPPORTED,
        )
    checks = [
        FieldToolCheck(
            name="odds form with the likelihood rebuilt trial by trial gives the same posterior",
            passed=_odds_posterior(weights, second) == posterior,
        ),
        FieldToolCheck(
            name="the likelihoods agree with the second computation", passed=second == likelihoods
        ),
        FieldToolCheck(name="posteriors sum to 1", passed=sum(posterior, Fraction(0)) == 1),
    ]
    rows = []
    for i, h in enumerate(hs):
        product = priors[i] * likelihoods[i]
        rows.append(
            FieldToolRow(
                label=h.label.strip(),
                latex=", ".join(
                    [
                        _eq("\\text{prior}", priors[i]),
                        _eq("\\text{likelihood}", likelihoods[i]),
                        _eq("\\text{product}", product),
                        _eq("\\text{posterior}", posterior[i]),
                    ]
                ),
            )
        )
    rows.append(FieldToolRow(label="Evidence P(data)", latex=_eq("P(\\text{data})", evidence)))
    conditions = [
        "The priors and the model of the data are the user's; the table holds given them."
    ]
    if probabilities:
        predictive = sum(
            (q * p for q, p in zip(posterior, probabilities, strict=True)), Fraction(0)
        )
        outcomes = data[0] if data else ""
        longer = sum(
            (
                priors[i] * _sequential_likelihood(p, outcomes + "1")
                for i, p in enumerate(probabilities)
            ),
            Fraction(0),
        )
        shorter = sum(
            (priors[i] * _sequential_likelihood(p, outcomes) for i, p in enumerate(probabilities)),
            Fraction(0),
        )
        checks.append(
            FieldToolCheck(
                name="predictive probability equals P(data and success) / P(data)",
                passed=longer / shorter == predictive,
            )
        )
        rows.append(
            FieldToolRow(
                label="Predictive probability of the next success",
                latex=_eq("P(\\text{success next})", predictive),
            )
        )
        conditions.append(
            "Trials are independent with the same success probability under each hypothesis."
        )
        if data and not data[1]:
            conditions.append(
                f"The count likelihood includes the binomial coefficient {coefficient}; it does not change the posterior."
            )
    if total != 1:
        conditions.append(
            f"The priors were weights summing to {total} and were divided by that, as asked."
        )
    return _checked(rows, checks, "Bayes table", conditions)


# --------------------------------------------------------------------------------------- random pairing


def pairing_counts(a: int, b: int) -> dict[int, Fraction]:
    """P(k mixed pairs): choose the k mixed A and B, match them, pair the rest within their type."""

    def within(m: int) -> int:  # perfect matchings of m (even) people: (m - 1)!!
        return math.prod(range(m - 1, 0, -2))

    total = within(a + b)
    return {
        k: Fraction(
            math.comb(a, k) * math.comb(b, k) * math.factorial(k) * within(a - k) * within(b - k),
            total,
        )
        for k in range(min(a, b) + 1)
        if (a - k) % 2 == 0
    }


def pairing_recursion(a: int, b: int) -> dict[int, Fraction]:
    """Second route: take one person, draw the partner uniformly, recurse on who is left."""
    table: dict[tuple[int, int], dict[int, Fraction]] = {(0, 0): {0: Fraction(1)}}
    for people in range(2, a + b + 1, 2):
        for x in range(max(0, people - b), min(a, people) + 1):
            y = people - x
            out: dict[int, Fraction] = {}
            moves: list[tuple[Fraction, tuple[int, int], int]] = []
            if x:  # an A picks
                moves.append((Fraction(x - 1, people - 1), (x - 2, y), 0))
                moves.append((Fraction(y, people - 1), (x - 1, y - 1), 1))
            else:  # everybody left is B
                moves.append((Fraction(1), (0, y - 2), 0))
            for p, state, mixed in moves:
                if not p:
                    continue
                for k, q in table[state].items():
                    out[k + mixed] = out.get(k + mixed, Fraction(0)) + p * q
            table[(x, y)] = out
    return table[(a, b)]


def _moments(dist: dict[int, Fraction], value: Callable[[int], int]) -> tuple[Fraction, Fraction]:
    mean = sum((p * value(k) for k, p in dist.items()), Fraction(0))
    square = sum((p * value(k) ** 2 for k, p in dist.items()), Fraction(0))
    return mean, square - mean * mean


def _pairing(args: FiniteProbabilityInput) -> FieldToolReport:
    if args.people is None or args.type_a is None:
        raise _bad("random_pairing needs `people` (an even total) and `type_a`, both from the user")
    total, a = args.people, args.type_a
    if total % 2:
        raise _bad("an odd number of people cannot all be paired: ask who is left out")
    if a > total:
        raise _bad("`type_a` cannot exceed `people`")
    b, n = total - a, total // 2
    dist = pairing_counts(a, b)
    other = pairing_recursion(a, b)
    mean_aa, var_aa = _moments(dist, lambda k: (a - k) // 2)
    mean_mixed, var_mixed = _moments(dist, lambda k: k)
    mean_bb, var_bb = _moments(dist, lambda k: (b - k) // 2)
    # indicators: P(a given pair is AA), P(two given disjoint pairs are both AA)
    one = Fraction(a * (a - 1), total * (total - 1))
    two = (
        one * Fraction((a - 2) * (a - 3), (total - 2) * (total - 3)) if total >= 4 else Fraction(0)
    )
    checks = [
        FieldToolCheck(
            name="pair-by-pair recursion gives the same distribution", passed=other == dist
        ),
        FieldToolCheck(name="probabilities sum to 1", passed=sum(dist.values(), Fraction(0)) == 1),
        FieldToolCheck(
            name="mean number of AA pairs equals n times P(a pair is AA)", passed=mean_aa == n * one
        ),
        FieldToolCheck(
            name="variance of AA pairs from pair indicators agrees",
            passed=var_aa == n * one + n * (n - 1) * two - (n * one) ** 2,
        ),
    ]
    A, B = args.label_a.strip() or "A", args.label_b.strip() or "B"
    none_aa = sum((p for k, p in dist.items() if k == a), Fraction(0))
    rows = [
        FieldToolRow(
            label=f"Probability that no pair is {A} with {A}",
            latex=_eq(f"P({_text(f'no {A}-{A} pair')})", none_aa),
        )
    ]
    shown = sorted(dist)
    if len(shown) > MAX_ROWS:
        shown = sorted(sorted(dist, key=lambda k: -dist[k])[:MAX_ROWS])
    for k in shown:
        rows.append(
            FieldToolRow(
                label=f"{k} mixed, {(a - k) // 2} {A}-{A}, {(b - k) // 2} {B}-{B}",
                latex=_eq(f"P({_text('mixed pairs')} = {k})", dist[k]),
            )
        )
    for name, mean, var in (
        (f"{A}-{A}", mean_aa, var_aa),
        ("mixed", mean_mixed, var_mixed),
        (f"{B}-{B}", mean_bb, var_bb),
    ):
        rows.append(
            FieldToolRow(
                label=f"Number of {name} pairs: expectation and variance",
                latex=_eq("E", mean) + ", \\quad " + _eq("\\operatorname{Var}", var),
            )
        )
    conditions = [
        f"All pairings of the {total} people into {n} unordered pairs are equally likely ({a} {A}, {b} {B})."
    ]
    if len(dist) > MAX_ROWS:
        conditions.append(f"Only the {MAX_ROWS} most probable values have a row.")
    return _checked(rows, checks, "Uniform random pairing, exact", conditions)


# --------------------------------------------------------------------------------------- fixed points


def fixed_point_distribution(n: int) -> list[Fraction]:
    """P(k fixed points) = C(n, k) D(n - k) / n!, with the derangement recursion."""
    d = [1, 0]
    for m in range(2, n + 1):
        d.append((m - 1) * (d[m - 1] + d[m - 2]))
    return [Fraction(math.comb(n, k) * d[n - k], math.factorial(n)) for k in range(n + 1)]


def _inclusion_exclusion(n: int, k: int) -> Fraction:
    return sum(
        (Fraction((-1) ** j, math.factorial(j)) for j in range(n - k + 1)), Fraction(0)
    ) / math.factorial(k)


def _matching(args: FiniteProbabilityInput) -> FieldToolReport:
    n = args.size
    if n is None:
        raise _bad("matching needs `size`, the number of items permuted")
    if args.fixed_points is not None and args.fixed_points > n:
        raise _bad("`fixed_points` cannot exceed `size`")
    dist = fixed_point_distribution(n)
    mean = sum((k * p for k, p in enumerate(dist)), Fraction(0))
    var = sum((k * k * p for k, p in enumerate(dist)), Fraction(0)) - mean * mean
    checks = [
        FieldToolCheck(
            name="inclusion-exclusion gives the same probabilities",
            passed=all(p == _inclusion_exclusion(n, k) for k, p in enumerate(dist)),
        ),
        FieldToolCheck(name="probabilities sum to 1", passed=sum(dist, Fraction(0)) == 1),
        FieldToolCheck(name="expected number of fixed points is 1 (linearity)", passed=mean == 1),
    ]
    shown = list(range(min(n, 10) + 1))
    wanted = shown if args.fixed_points is None else [args.fixed_points]
    rows = [
        FieldToolRow(label=f"Exactly {k} fixed points", latex=_eq(f"P(F = {k})", dist[k]))
        for k in wanted
    ]
    rows.append(
        FieldToolRow(
            label="Expectation and variance",
            latex=_eq("E[F]", mean) + ", \\quad " + _eq("\\operatorname{Var}(F)", var),
        )
    )
    return _checked(
        rows,
        checks,
        f"Fixed points of a uniform random permutation of {n} items",
        ["Every permutation is equally likely."],
    )


# --------------------------------------------------------------------------------------- enumeration

_RELATION = re.compile(r"(<=|>=|!=|==|=|<|>|≤|≥|≠|\\leq|\\geq|\\le|\\ge|\\neq|\\ne)")
_OPERATORS: dict[str, str] = {
    "<=": "le", "≤": "le", "\\le": "le", "\\leq": "le",
    ">=": "ge", "≥": "ge", "\\ge": "ge", "\\geq": "ge",
    "!=": "ne", "≠": "ne", "\\ne": "ne", "\\neq": "ne",
    "=": "eq", "==": "eq", "<": "lt", ">": "gt",
}  # fmt: skip
_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,11}")


def _exact(expr: sp.Expr, index: dict[str, int]) -> Callable[[tuple[Fraction, ...]], Fraction]:
    """A closed evaluator of the parsed tree in rationals; anything outside the list is refused."""
    if expr.is_Rational:
        value = Fraction(int(expr.p), int(expr.q))
        return lambda _row: value
    if expr.is_Symbol and expr.name in index:
        i = index[expr.name]
        return lambda row: row[i]
    args = [_exact(a, index) for a in expr.args]
    if isinstance(expr, sp.Add):
        return lambda row: sum((f(row) for f in args), Fraction(0))
    if isinstance(expr, sp.Mul):
        return lambda row: math.prod((f(row) for f in args), start=Fraction(1))
    if isinstance(expr, sp.Pow):
        power = expr.exp
        if power.is_Integer and abs(int(power)) <= 16:
            base, k = args[0], int(power)
            return lambda row: base(row) ** k
    if isinstance(expr, sp.Max):
        return lambda row: max(f(row) for f in args)
    if isinstance(expr, sp.Min):
        return lambda row: min(f(row) for f in args)
    if isinstance(expr, sp.Abs):
        return lambda row: abs(args[0](row))
    if isinstance(expr, sp.floor):
        return lambda row: Fraction(math.floor(args[0](row)))
    if isinstance(expr, sp.ceiling):
        return lambda row: Fraction(math.ceil(args[0](row)))
    raise _bad(
        f"a condition may use +, -, *, /, whole powers, abs, Max, Min, floor and ceil of the draws; not {str(expr)[:40]}",
        Status.UNSUPPORTED,
    )


_floor = np.frompyfunc(math.floor, 1, 1)
_ceil = np.frompyfunc(math.ceil, 1, 1)
# zero only on outcomes the first route has already excluded (it refuses a division by zero itself)
_reciprocal = np.frompyfunc(lambda v: Fraction(1) / v if v else Fraction(0), 1, 1)


def _column_values(expr: sp.Expr, columns: dict[str, np.ndarray]) -> Any:
    """The second evaluator: exact numbers (object arrays), on whole columns at once."""
    if expr.is_Rational:
        return int(expr.p) if expr.q == 1 else Fraction(int(expr.p), int(expr.q))
    if expr.is_Symbol:
        return columns[expr.name]
    values = [_column_values(a, columns) for a in expr.args]
    if isinstance(expr, sp.Add):
        return sum(values[1:], values[0])
    if isinstance(expr, sp.Mul):
        return math.prod(values[1:], start=values[0])
    if isinstance(expr, sp.Pow):
        power = int(expr.exp)
        base = values[0] if power >= 0 else _reciprocal(values[0])
        return np.asarray(base, dtype=object) ** abs(power)
    if isinstance(expr, sp.Max | sp.Min):
        pick = np.maximum if isinstance(expr, sp.Max) else np.minimum
        out = values[0]
        for v in values[1:]:
            out = np.asarray(pick(out, v), dtype=object)
        return out
    if isinstance(expr, sp.Abs):
        return np.abs(np.asarray(values[0], dtype=object))
    step = _floor if isinstance(expr, sp.floor) else _ceil
    return np.asarray(step(values[0]), dtype=object)


_REMAINDER = re.compile(r"%|\b[Mm]od\b")
_BARS = re.compile(r"\|([^|]+)\|")


def _condition_side(text: str) -> str:
    """One pair of bars is an absolute value; more are ambiguous and left to the parser's refusal."""
    return _BARS.sub(r"abs(\1)", text) if text.count("|") == 2 else text


class _Condition:
    def __init__(self, text: str, index: dict[str, int]) -> None:
        if _REMAINDER.search(text):
            raise _bad(
                "a remainder is written with floor: for '(x + y) mod 3 = 0' write "
                "'x + y - 3*floor((x + y)/3) = 0'"
            )
        parts = _RELATION.split(text.strip())
        if len(parts) != 3 or not parts[0].strip() or not parts[2].strip():
            raise _bad(f"a condition is one relation such as 'x + y = 7' (got {text[:60]!r})")
        self.operator = _OPERATORS[parts[1]]
        self.denominators: list[sp.Expr] = []
        limits = Limits()
        try:
            self.sides = [
                parse_text(
                    _condition_side(part), {n: ["real"] for n in index}, limits, self.denominators
                )
                for part in (parts[0], parts[2])
            ]
        except MinervaMathError as exc:
            hint = " (write an absolute value as abs(x - y))" if "|" in text else ""
            raise _bad(f"condition {text[:60]!r}: {exc}{hint}") from exc
        for expr in [*self.sides, *self.denominators]:
            unknown = sorted(s.name for s in expr.free_symbols if s.name not in index)
            if unknown:
                raise _bad(
                    f"condition {text[:60]!r} uses names that are not draws: {', '.join(unknown)[:60]}"
                )
        self.left, self.right = (_exact(e, index) for e in self.sides)
        self.divisors = [_exact(e, index) for e in self.denominators]
        symbol = {"eq": "=", "ne": "\\neq", "lt": "<", "gt": ">", "le": "\\leq", "ge": "\\geq"}[
            self.operator
        ]
        self.latex = f"{to_latex(self.sides[0])} {symbol} {to_latex(self.sides[1])}"

    def holds(self, row: tuple[Fraction, ...]) -> bool:
        if any(d(row) == 0 for d in self.divisors):
            raise _bad("a condition divides by zero at some outcome", Status.UNSUPPORTED)
        x, y = self.left(row), self.right(row)
        match self.operator:
            case "eq":
                return x == y
            case "ne":
                return x != y
            case "lt":
                return x < y
            case "gt":
                return x > y
            case "le":
                return x <= y
        return x >= y

    def mask(self, columns: dict[str, np.ndarray], size: int) -> np.ndarray:
        x, y = (
            np.broadcast_to(np.asarray(_column_values(e, columns), dtype=object), (size,))
            for e in self.sides
        )
        compare = {
            "eq": np.equal,
            "ne": np.not_equal,
            "lt": np.less,
            "gt": np.greater,
            "le": np.less_equal,
            "ge": np.greater_equal,
        }[self.operator]
        return np.asarray(compare(x, y), dtype=bool)


def _source(draw: Draw) -> tuple[list[Fraction], list[Fraction]]:
    if draw.values and draw.low is None and draw.high is None:
        values = [_read(v, "an outcome") for v in draw.values]
    elif (
        not draw.values and draw.low is not None and draw.high is not None and draw.low <= draw.high
    ):
        if draw.high - draw.low >= MAX_VALUES:
            raise _bad(f"a draw has at most {MAX_VALUES} outcomes", Status.RESOURCE_LIMIT)
        values = [Fraction(v) for v in range(draw.low, draw.high + 1)]
    else:
        raise _bad("give each draw either `values` or `low` and `high` (low at most high)")
    if any(abs(v) > MAX_MAGNITUDE or v.denominator > MAX_MAGNITUDE for v in values):
        raise _bad("an outcome is too large or too fine", Status.RESOURCE_LIMIT)
    if not draw.probabilities:
        return values, [Fraction(1, len(values))] * len(values)
    if not draw.replacement:
        raise _bad("probabilities apply to independent draws only")
    probabilities = [_read(p, "a probability") for p in draw.probabilities]
    if (
        len(probabilities) != len(values)
        or any(p < 0 for p in probabilities)
        or sum(probabilities) != 1
    ):
        raise _bad("`probabilities` must be nonnegative, one per value, and sum to exactly 1")
    return values, probabilities


def _enumerate(args: FiniteProbabilityInput) -> FieldToolReport:
    if not args.draws or not args.event:
        raise _bad("enumerate needs `draws` and at least one `event` condition")
    names = [name for d in args.draws for name in d.names]
    if len(names) > MAX_DRAWS or len(set(names)) != len(names):
        raise _bad(f"draw names must be different, at most {MAX_DRAWS} in all")
    for name in names:
        try:
            read = parse_text(name) if _NAME.fullmatch(name) else None
        except MinervaMathError:
            read = None
        if not (isinstance(read, sp.Symbol) and read.name == name):
            raise _bad(
                f"{name[:12]!r} cannot be used as a variable name (e, E, I, pi and functions are reserved)"
            )
    sources = [_source(d) for d in args.draws]
    size = 1
    for draw, (values, _) in zip(args.draws, sources, strict=True):
        count = len(draw.names)
        if not draw.replacement and count > len(values):
            raise _bad("more draws without replacement than there are items")
        size *= len(values) ** count if draw.replacement else math.perm(len(values), count)
        if size > MAX_OUTCOMES:
            raise _bad(
                f"the sample space has more than {MAX_OUTCOMES} outcomes", Status.RESOURCE_LIMIT
            )
    index = {name: i for i, name in enumerate(names)}
    event = [_Condition(text, index) for text in args.event]
    given = [_Condition(text, index) for text in args.given]

    # route 1: itertools, rationals
    blocks: list[list[tuple[tuple[Fraction, ...], Fraction]]] = []
    for draw, (values, probabilities) in zip(args.draws, sources, strict=True):
        count = len(draw.names)
        positions = (
            itertools.product(range(len(values)), repeat=count)
            if draw.replacement
            else itertools.permutations(range(len(values)), count)
        )
        flat = None if draw.replacement else Fraction(1, math.perm(len(values), count))
        blocks.append(
            [
                (
                    tuple(values[i] for i in chosen),
                    flat
                    if flat is not None
                    else math.prod((probabilities[i] for i in chosen), start=Fraction(1)),
                )
                for chosen in positions
            ]
        )
    combine = all if args.event_combine == "all" else any
    both = base = Fraction(0)
    hits = base_count = 0
    for parts in itertools.product(*blocks):
        row = tuple(v for values, _ in parts for v in values)
        weight = math.prod((w for _, w in parts), start=Fraction(1))
        if not all(c.holds(row) for c in given):
            continue
        base += weight
        base_count += 1
        if combine([c.holds(row) for c in event]):
            both += weight
            hits += 1
    if not base:
        raise _bad(
            "the condition given has probability zero: the conditional probability is undefined",
            Status.UNSUPPORTED,
        )
    probability = both / base

    # route 2: a grid of draw positions, floating point; repeated positions removed for draws without replacement
    sizes = [
        len(values) for d, (values, _) in zip(args.draws, sources, strict=True) for _ in d.names
    ]
    grid = np.indices(sizes).reshape(len(sizes), -1)
    keep = np.ones(grid.shape[1], dtype=bool)
    weights = np.ones(
        grid.shape[1], dtype=object
    )  # integers over a common denominator that cancels
    columns: dict[str, np.ndarray] = {}
    at = 0
    for draw, (values, probabilities) in zip(args.draws, sources, strict=True):
        block = range(at, at + len(draw.names))
        common = math.lcm(*(p.denominator for p in probabilities))
        for axis in block:
            column = np.array(
                [v.numerator if v.denominator == 1 else v for v in values], dtype=object
            )
            columns[names[axis]] = column[grid[axis]]
            weights *= np.array([int(p * common) for p in probabilities], dtype=object)[grid[axis]]
        if not draw.replacement:
            for i, j in itertools.combinations(block, 2):
                keep &= grid[i] != grid[j]
        at += len(draw.names)
    length = grid.shape[1]
    conditioned = keep.copy()
    for c in given:
        conditioned &= c.mask(columns, length)
    masks = [c.mask(columns, length) for c in event]
    together = (
        np.logical_and.reduce(masks) if args.event_combine == "all" else np.logical_or.reduce(masks)
    )
    total = sum(weights[conditioned].tolist())
    second = Fraction(sum(weights[conditioned & together].tolist()), total) if total else None
    checks = [
        FieldToolCheck(
            name="a second enumeration counts the same outcomes",
            passed=int((conditioned & together).sum()) == hits
            and int(conditioned.sum()) == base_count,
        ),
        FieldToolCheck(
            name="the second enumeration gives the same exact probability",
            passed=second == probability,
        ),
    ]
    joiner = "\\text{ and }" if args.event_combine == "all" else "\\text{ or }"
    described = f" {joiner} ".join(c.latex for c in event)
    condition = " \\text{ and } ".join(c.latex for c in given)
    name = f"P({described} \\mid {condition})" if given else f"P({described})"
    rows = [
        FieldToolRow(label="Probability", latex=_eq(name, probability)),
        FieldToolRow(
            label="Favourable and possible outcomes",
            latex=f"{hits} \\text{{ of }} {base_count} \\text{{ outcomes}}",
            condition=f"of {size} outcomes in the sample space",
        ),
    ]
    conditions = [
        "; ".join(
            f"{', '.join(d.names)}: "
            + ("independent draws" if d.replacement else "drawn without replacement")
            + (" with the given probabilities" if d.probabilities else ", equally likely")
            for d in args.draws
        )
    ]
    return _checked(rows, checks, "Exact enumeration of the sample space", conditions)


_ACTIONS = {
    "bayes_table": _bayes,
    "random_pairing": _pairing,
    "matching": _matching,
    "enumerate": _enumerate,
}


def finite_probability(args: FiniteProbabilityInput) -> FieldToolReport:
    started = time.monotonic()
    try:
        report = _ACTIONS[args.action](args)
    except _Refusal as exc:
        return FieldToolReport(status=exc.status, message=exc.message)
    report.duration_ms = int((time.monotonic() - started) * 1000)
    return report
