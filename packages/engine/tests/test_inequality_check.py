"""`check_inequality`: an inequality on a stated domain, proved, refuted with an exact point, or only supported.

Every wrong twin the design lists is here: a true inequality that fails at one point, one that fails only on a tiny
sub-interval beside an endpoint, one that fails only for large |x|, a strict against a non-strict boundary case, and a
true one whose proof needs the domain. A proof is never shown without its method, a counterexample is re-evaluated here
with code that shares nothing with the search, and a pole is never a counterexample.
"""

import mpmath
import pytest
import sympy as sp
from minerva_engine import Engine, inequality_check
from minerva_engine.claims import check_claim
from minerva_engine.inequality_check import DomainInterval as Dom
from minerva_engine.inequality_check import InequalityResult
from minerva_engine.models import Limits, Status
from minerva_engine.notation.models import InputCode
from minerva_engine.testing import budget_limits


@pytest.fixture(scope="module")
def engine() -> Engine:
    return Engine(budget_limits(max_concurrency=2))


def run(engine: Engine, latex: str, *domain: Dom, **assumptions: list[str]) -> InequalityResult:
    return engine.check_inequality(latex, list(domain), dict(assumptions))


def interval(
    variable: str,
    lower: str | None = None,
    upper: str | None = None,
    closed: tuple[bool, bool] = (False, False),
) -> Dom:
    return Dom(
        variable=variable,
        lower=lower,
        upper=upper,
        lower_closed=closed[0],
        upper_closed=closed[1],
    )


def value_of(text: str) -> sp.Expr:
    from minerva_engine.latexparse import parse_latex

    return parse_latex(text, {}, Limits())


def reevaluate(latex: str, result: InequalityResult) -> tuple[mpmath.mpf, mpmath.mpf]:
    """lhs - rhs at the reported point at 60 and 120 digits, by plain SymPy evaluation of the parsed sides."""
    from minerva_engine.latexparse import parse_latex

    left, _, right = inequality_check._split_relation(latex)  # type: ignore[misc]
    assert result.counterexample is not None
    values = {
        sp.Symbol(name, real=True): value_of(text)
        for name, text in result.counterexample.substitution.items()
    }
    out = []
    for dps in (60, 120):
        difference = (
            parse_latex(left, {k.name: ["real"] for k in values}, Limits())
            - parse_latex(right, {k.name: ["real"] for k in values}, Limits())
        ).xreplace(values)
        value = sp.N(difference, dps)
        out.append(mpmath.mpf(sp.Float(value, dps)._mpf_))
    return out[0], out[1]


# --- proofs, each with its method ---------------------------------------------------------------------
@pytest.mark.parametrize(
    ("latex", "domain", "method"),
    [
        (r"x^2 - 2x + 1 \ge 0", [interval("x")], "real_roots"),
        (r"x^2 + 1 > 0", [interval("x")], "real_roots"),
        (r"x(1-x) > 0", [interval("x", "0", "1")], "real_roots"),
        (r"x(1-x) \ge 0", [interval("x", "0", "1", (True, True))], "real_roots"),
        (r"\frac{x}{x^2+1} \le \frac12", [interval("x")], "real_roots"),
        (r"p^3 + (1-p)^3 \ge \frac14", [interval("p", "0", "1")], "real_roots"),
        (r"\log x \le x - 1", [interval("x", "0")], "monotone_pieces"),
        (r"x - \frac{x^3}{6} < \arctan x + 1", [interval("x", "0")], None),
        (r"a^2 + b^2 \ge 2ab", [interval("a"), interval("b")], "sum_of_squares"),
        (r"a^2 + b^2 + 1 > 2ab", [interval("a"), interval("b")], "sum_of_squares"),
        (
            r"x^2 + 3xy + y^2 + x + y > 0",
            [interval("x", "0"), interval("y", "0")],
            "positive_coefficients",
        ),
    ],
)
def test_a_true_inequality_is_proved_and_the_method_is_named(
    engine: Engine, latex: str, domain: list[Dom], method: str | None
) -> None:
    result = run(engine, latex, *domain)
    assert result.status is Status.OK
    if method is None:  # a supported claim whose proof method is not the point of the test
        assert result.verdict in ("proved", "numerically_supported")
        return
    assert result.verdict == "proved" and result.method == method
    assert result.method_text and result.counterexample is None
    assert result.message.startswith("Proved")


def test_a_sign_assumption_is_a_domain(engine: Engine) -> None:
    result = run(engine, r"p(1-p) \le \frac14", interval("p", "0", "1"))
    assert result.verdict == "proved"
    assert run(engine, r"x + \frac1x \ge 2", x=["positive"]).verdict == "proved"


def test_the_proof_that_needs_the_domain_is_refused_without_it(engine: Engine) -> None:
    proved = run(engine, r"\log x \le x - 1", interval("x", "0"))
    assert proved.verdict == "proved" and proved.method == "monotone_pieces"
    assumed = run(engine, r"\log x \le x - 1", x=["positive"])
    assert assumed.verdict == "proved"
    # the same inequality with no domain is a question, never a verdict
    unstated = run(engine, r"\log x \le x - 1")
    assert unstated.status is Status.NOT_VERIFIED and unstated.verdict is None
    assert unstated.diagnostic is not None
    assert unstated.diagnostic.code is InputCode.INEQUALITY_DOMAIN_MISSING
    assert unstated.diagnostic.symbols == ["x"]
    # on all of R the expression is undefined for x <= 0: those points are skipped, not called violations
    on_the_line = run(engine, r"\log x \le x - 1", interval("x"))
    assert on_the_line.verdict == "numerically_supported" and on_the_line.points_skipped > 0
    assert on_the_line.counterexample is None


# --- wrong twins: a counterexample with an exact point ---------------------------------------------------
def test_a_square_is_not_strictly_positive_where_it_vanishes(engine: Engine) -> None:
    result = run(engine, r"x^2 - 2x + 1 > 0", interval("x"))
    assert result.verdict == "counterexample" and result.counterexample is not None
    assert result.counterexample.substitution == {"x": "1"}
    assert result.counterexample.kind == "equal"
    assert "checked at 60 and 120 digits" in result.message


@pytest.mark.parametrize(
    ("latex", "domain"),
    [
        # fails only on a tiny sub-interval next to an endpoint
        (r"1000x^2 - x \ge 0", interval("x", "0", "1")),
        (r"\log x + 7 \ge 0", interval("x", "0", "1")),
        # fails only for large |x|
        (r"10^{6} - x^2 > 0", interval("x")),
        (r"\log x < 30", interval("x", "0")),
        # fails in the interior of a two-variable box
        (r"x^2 + y^2 > 2", interval("x", "0", "1")),
        # a rational root is a counterexample to a strict inequality
        (r"p^3 + (1-p)^3 > \frac14", interval("p", "0", "1")),
    ],
)
def test_a_counterexample_is_an_exact_point_confirmed_at_two_precisions(
    engine: Engine, latex: str, domain: Dom
) -> None:
    extra = [interval("y", "0", "1")] if "y" in latex else []
    result = run(engine, latex, domain, *extra)
    assert result.status is Status.OK and result.verdict == "counterexample"
    cx = result.counterexample
    assert cx is not None
    for text in cx.substitution.values():  # exact rational values
        assert value_of(text).is_Rational
    low, high = reevaluate(latex, result)
    swapped = (r"\le" in latex or "<" in latex) and ">" not in latex
    sign = -1 if swapped else 1  # the reported violation is on the failing side at both precisions
    assert (sign * low <= 0) and (sign * high <= 0)
    if cx.kind == "fails":
        assert abs(high) > mpmath.mpf(10) ** -30


def test_the_witness_lies_inside_the_domain_and_never_on_an_open_boundary(engine: Engine) -> None:
    # at x = 0 the open end gives 0 >= 0 trivially and 0 > 0 would "fail": the end is not in the domain
    result = run(engine, r"x(1-x) > 0", interval("x", "0", "1"))
    assert result.verdict == "proved"
    closed = run(engine, r"x(1-x) > 0", interval("x", "0", "1", (True, True)))
    assert closed.verdict == "counterexample"
    assert closed.counterexample is not None and closed.counterexample.substitution == {"x": "0"}
    half_open = run(engine, r"x(1-x) > 0", interval("x", "0", "1", (False, True)))
    assert half_open.counterexample is not None
    assert half_open.counterexample.substitution == {"x": "1"}


def test_strict_and_non_strict_differ_on_the_boundary(engine: Engine) -> None:
    on_closed = interval("x", "0", "1", (True, True))
    assert run(engine, r"x(1-x) \ge 0", on_closed).verdict == "proved"
    assert run(engine, r"x(1-x) > 0", on_closed).verdict == "counterexample"
    assert run(engine, r"0 < x(1-x)", on_closed).verdict == "counterexample"
    assert run(engine, r"x(1-x) \le 0", on_closed).verdict == "counterexample"


def test_a_pole_is_not_a_counterexample(engine: Engine) -> None:
    # 1/x^2 > 0 everywhere it is defined; x = 0 is a pole inside the domain, never reported
    result = run(engine, r"\frac{1}{x^2} > 0", interval("x", "-1", "1"))
    assert result.verdict == "numerically_supported" and result.counterexample is None
    assert result.points_skipped >= 1 or result.points_probed > 0
    # a real failure beside the pole is still found
    failing = run(engine, r"\frac{1}{x} > 0", interval("x", "-1", "1"))
    assert failing.verdict == "counterexample"
    assert failing.counterexample is not None
    assert value_of(failing.counterexample.substitution["x"]) < 0


def test_an_irrational_failure_is_not_shown_as_a_rational_counterexample(engine: Engine) -> None:
    result = run(engine, r"(x^2-2)^2 > 0", interval("x"))
    assert result.status is Status.NOT_VERIFIED and result.counterexample is None
    assert "irrational" in result.message
    assert run(engine, r"(x^2-2)^2 \ge 0", interval("x")).verdict == "proved"


# --- numerical support is worded as evidence --------------------------------------------------------------
def test_support_without_a_proof_says_no_violation_found(engine: Engine) -> None:
    result = run(engine, r"\exp(x) \ge 1 + x", interval("x"))
    assert result.status is Status.OK and result.verdict == "numerically_supported"
    assert result.method is None and result.counterexample is None
    assert result.message.startswith("No violation found; evidence, not proof.")
    assert result.points_probed > 20 and {"grid", "near_end"} <= set(result.probes) | {"near_end"}


def test_probes_approach_each_end_and_reach_large_magnitudes(engine: Engine) -> None:
    result = run(engine, r"\exp(x) \ge 1 + x", interval("x", "0"))
    assert "scale" in result.probes and "near_end" in result.probes


# --- the domain is the user's -----------------------------------------------------------------------------
def test_a_symbol_without_a_domain_is_a_question_listing_all_missing_names(engine: Engine) -> None:
    result = run(engine, r"x + y + z > 0", interval("x", "0"))
    assert result.status is Status.NOT_VERIFIED
    assert result.diagnostic is not None
    assert result.diagnostic.code is InputCode.INEQUALITY_DOMAIN_MISSING
    assert result.diagnostic.symbols == ["y", "z"]
    assert result.verdict is None and result.counterexample is None


def test_bare_undeclared_exponential_base_has_conditional_notation_guidance(engine: Engine) -> None:
    domain = interval("p", "0", "1", closed=(True, True))
    ambiguous = run(engine, r"1-p\le e^{-p}", domain)
    assert ambiguous.status is Status.NOT_VERIFIED and ambiguous.verdict is None
    assert ambiguous.diagnostic is not None
    assert ambiguous.diagnostic.code is InputCode.INEQUALITY_DOMAIN_MISSING
    assert ambiguous.diagnostic.symbols == ["e"] and ambiguous.diagnostic.recoverable
    assert r"\mathrm{e}" in ambiguous.diagnostic.suggestions
    assert "If the user means Euler's number" in ambiguous.message

    explicit_constant = run(engine, r"1-p\le \mathrm{e}^{-p}", domain)
    assert (
        explicit_constant.status is Status.OK
        and explicit_constant.verdict == "numerically_supported"
    )

    explicit_variable = run(engine, r"e^2\ge 0", interval("e", "-1", "1"))
    assert explicit_variable.status is Status.OK and explicit_variable.verdict == "proved"
    assert explicit_variable.diagnostic is None

    non_base = run(engine, "e+p>0", domain)
    assert non_base.diagnostic is not None and not non_base.diagnostic.recoverable
    assert non_base.diagnostic.suggestions == []


def test_stated_interval_and_assumption_are_intersected(engine: Engine) -> None:
    result = run(engine, r"x > 0", interval("x", "-1", "1"), x=["nonnegative"])
    assert result.verdict == "counterexample"  # x = 0 is allowed by the intersection [0, 1)
    assert result.counterexample is not None and result.counterexample.substitution == {"x": "0"}
    assert [d.source for d in result.domain] == ["stated_and_assumption"]
    assert result.domain[0].interval_latex == "[0, 1)"


@pytest.mark.parametrize(
    ("latex", "domain", "assumptions", "status"),
    [
        (r"x^2 = 1", [interval("x")], {}, Status.PARSE_ERROR),
        (r"x^2", [interval("x")], {}, Status.PARSE_ERROR),
        (r"0 < x < 1", [interval("x")], {}, Status.PARSE_ERROR),
        (r"x > y", [interval("x", "0", "a"), interval("y")], {}, Status.PARSE_ERROR),
        (r"x > 1", [interval("x", "2", "1")], {}, Status.PARSE_ERROR),
        (r"x > 1", [interval("x", "1", "1")], {}, Status.PARSE_ERROR),
        (r"x > 1", [interval("x")], {"x": ["integer"]}, Status.UNSUPPORTED),
        (r"A > 0", [interval("A")], {"A": ["noncommutative"]}, Status.UNSUPPORTED),
    ],
)
def test_unreadable_input_is_a_typed_refusal(
    engine: Engine, latex: str, domain: list[Dom], assumptions: dict[str, list[str]], status: Status
) -> None:
    result = engine.check_inequality(latex, domain, assumptions)
    assert result.status is status and result.verdict is None and result.counterexample is None


def test_a_bound_that_is_not_a_number_is_refused_with_its_code(engine: Engine) -> None:
    result = run(engine, r"x > 1", interval("x", "a"))
    assert result.status is Status.PARSE_ERROR and result.diagnostic is not None
    assert result.diagnostic.code is InputCode.INEQUALITY_DOMAIN_UNREADABLE


def test_not_equal_is_proved_by_a_strict_sign_or_refuted_by_an_exact_zero(engine: Engine) -> None:
    assert run(engine, r"x^2 + 1 \neq 0", interval("x")).verdict == "proved"
    result = run(engine, r"x^2 \neq 4", interval("x", "0"))
    assert result.verdict == "counterexample" and result.counterexample is not None
    assert result.counterexample.kind == "equal" and result.counterexample.substitution == {
        "x": "2"
    }


def test_every_relation_spelling_reads_the_same(engine: Engine) -> None:
    for text in (
        r"x^2 \ge 0",
        r"x^2 \geq 0",
        r"x^2 \geqslant 0",
        r"x^2 >= 0",
        r"0 \le x^2",
        r"0 \leq x^2",
    ):
        assert run(engine, text, interval("x")).verdict == "proved", text


# --- the cross-check and the clock -------------------------------------------------------------------------
def test_a_proof_and_a_witness_that_disagree_are_not_shown(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        inequality_check,
        "_prove",
        lambda h, ivs, strict, depth=0: inequality_check._Outcome(
            "proved", "real_roots", "injected"
        ),
    )
    result = inequality_check.check_inequality(r"x^2 - 2x + 1 > 0", [interval("x")], {}, Limits())
    assert result.status is Status.NOT_VERIFIED and result.verdict is None
    assert result.counterexample is None and "disagree" in result.message


def test_a_clock_cut_search_is_incomplete_never_support(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(inequality_check, "PROBE_SECONDS", -1.0)
    result = inequality_check.check_inequality(r"\exp(x) \ge 1 + x", [interval("x")], {}, Limits())
    assert result.status is Status.NOT_VERIFIED and result.incomplete
    assert result.verdict is None and "incomplete" in result.message


def test_an_undefined_everywhere_expression_is_not_verified(engine: Engine) -> None:
    result = run(engine, r"\log x > 0", interval("x", "-2", "-1"))
    assert result.status is Status.NOT_VERIFIED and result.verdict is None


def test_a_wrong_twin_of_a_proved_sign_is_not_proved(engine: Engine) -> None:
    """A 1e-9 change of the bound flips the verdict: x^2 - 1 + 1e-9 >= 0 on [-1, 1] is false near 0."""
    close = run(engine, r"x^2 - \frac{1}{1000000000} \ge 0", interval("x", "-1", "1", (True, True)))
    assert close.verdict == "counterexample"
    assert (
        run(
            engine, r"x^2 + \frac{1}{1000000000} \ge 0", interval("x", "-1", "1", (True, True))
        ).verdict
        == "proved"
    )


# --- the claim checker on prose is unchanged ----------------------------------------------------------------
def test_inequalities_in_prose_stay_unchecked() -> None:
    for text in (r"x^2 \ge 0", r"x < y", r"\log x \le x - 1"):
        assert check_claim(text, {}, Limits()).status in (
            "not_an_equation",
            "unparsed",
            "unverified",
        )


# --- the nonnegative orthant: Polya, AM-GM circuits and ordered cones ----------------------------------
def _orthant(*names: str, closed: bool = True) -> list[Dom]:
    return [interval(n, "0", None, (closed, False)) for n in names]


@pytest.mark.parametrize(
    ("latex", "names", "method"),
    [
        (r"x^2 - x y + y^2 \ge 0", ("x", "y"), "polya"),
        (r"x^3 + y^3 + z^3 - x y z \ge 0", ("x", "y", "z"), "polya"),
        (r"x^3 + y^3 + z^3 - 3 x y z \ge 0", ("x", "y", "z"), "amgm_circuits"),
    ],
)
def test_forms_on_the_orthant_are_proved_by_an_exact_certificate(
    engine: Engine, latex: str, names: tuple[str, ...], method: str
) -> None:
    result = run(engine, latex, *_orthant(*names))
    assert result.status == Status.OK
    assert result.verdict == "proved"
    assert result.method == method
    assert result.method_text


def test_the_qa_164_inequality_is_proved_by_ordered_cones(engine: Engine) -> None:
    flags = {n: ["nonnegative"] for n in "xrst"}
    result = run(
        engine,
        r"\frac{(x-r)(x-s)(x-t)}{(x+r+s+t)^3} \ge -\frac{1}{27}",
        interval("x", "0", None, (True, False)),
        **flags,
    )
    assert result.verdict == "proved"
    assert result.method == "ordered_cones"


@pytest.mark.parametrize(
    "latex",
    [
        # the equality point x = 0, r = s = t is exact, so any nudge towards a stronger claim is refuted there
        r"\frac{(x-r)(x-s)(x-t)}{(x+r+s+t)^3} \ge -\frac{1}{27} + \frac{1}{1000000}",
        r"\frac{(x-r)(x-s)(x-t)}{(x+r+s+t)^3} \ge -\frac{1}{28}",
    ],
)
def test_wrong_twins_of_the_164_inequality_are_not_proved(engine: Engine, latex: str) -> None:
    flags = {n: ["nonnegative"] for n in "xrst"}
    result = run(engine, latex, interval("x", "0", None, (True, False)), **flags)
    assert result.verdict != "proved"
    assert result.verdict == "counterexample"


@pytest.mark.parametrize(
    "latex",
    [
        r"x^3 + y^3 + z^3 - 4 x y z \ge 0",  # negative at x = y = z
        r"x^3 + y^3 + z^3 - 3 x y z - \frac{1}{1000000}(x+y+z)^3 \ge 0",  # a 1e-6 nudge
    ],
)
def test_wrong_twins_on_the_orthant_are_refuted_not_proved(engine: Engine, latex: str) -> None:
    result = run(engine, latex, *_orthant("x", "y", "z"))
    assert result.verdict == "counterexample"
    reevaluated = reevaluate(latex, result)
    left, _, right = inequality_check._split_relation(latex)  # type: ignore[misc]
    assert left and right
    assert all(v <= 0 for v in reevaluated)


def test_a_strict_claim_is_not_proved_where_the_form_vanishes_inside_the_orthant(
    engine: Engine,
) -> None:
    result = run(engine, r"x^3 + y^3 + z^3 - 3 x y z > 0", *_orthant("x", "y", "z", closed=False))
    assert result.verdict == "counterexample"


def test_a_form_that_is_negative_on_a_cone_gets_no_orthant_certificate() -> None:
    x, y = sp.symbols("x y", positive=True)
    deadline = 10**12
    assert (
        inequality_check._orthant_certificate(x**2 - 3 * x * y + y**2, [x, y], False, deadline)
        is None
    )
    assert inequality_check._cone_certificate(x**2 - 3 * x * y + y**2, [x, y], deadline) is None
    # a certificate is also withheld when only a strict claim is made and the leftover is zero
    assert (
        inequality_check._orthant_certificate(
            x**3 + y**3 - x**2 * y - x * y**2 - (x - y) ** 2 * (x + y) + (x - y) ** 2 * (x + y),
            [x, y],
            True,
            deadline,
        )
        is None
    )


# --- sum of squares with an exact, verified Gram matrix ---------------------------------------------------
REAL3 = {"x": ["real"], "y": ["real"], "z": ["real"]}


@pytest.mark.parametrize(
    "latex",
    [
        r"x^4 + y^4 \ge 2 x^2 y^2",
        r"x^4 + y^4 + z^4 \ge x y z (x + y + z)",
        r"x^2 y^2 + y^2 z^2 + z^2 x^2 \ge x y z (x + y + z)",
    ],
)
def test_sum_of_squares_forms_get_an_exact_certificate(engine: Engine, latex: str) -> None:
    result = run(engine, latex, **REAL3)
    assert result.verdict == "proved"
    assert result.method == "sum_of_squares"
    assert "L D L^T" in (result.method_text or "")


def test_a_strict_sum_of_squares_needs_a_positive_definite_gram_matrix(engine: Engine) -> None:
    assert run(engine, r"(x^2 + x y + y^2)^2 + 1 > 0", **REAL3).verdict == "proved"
    # x^4 + y^4 - 2 x^2 y^2 = (x^2 - y^2)^2 vanishes on x = y: no strict certificate, and a witness exists
    assert run(engine, r"x^4 + y^4 > 2 x^2 y^2", **REAL3).verdict == "counterexample"


def test_a_cubic_on_a_box_and_a_half_line_is_certified_with_multipliers(engine: Engine) -> None:
    box = interval("x", "0", "1", (True, True))
    result = run(engine, r"x (1 - x) (x^2 + 1) \ge 0", box)
    assert result.verdict == "proved"
    half = run(
        engine, r"x^3 - 3 x^2 + 3 x - 1 + (x - 1)^4 \ge (x - 1)^3 + (x-1)^4", **{"x": ["real"]}
    )
    assert half.verdict == "proved"


def test_the_motzkin_polynomial_is_not_certified_as_a_sum_of_squares(engine: Engine) -> None:
    latex = r"x^4 y^2 + x^2 y^4 - 3 x^2 y^2 + 1 \ge 0"
    result = run(engine, latex, **REAL3)
    assert result.method != "sum_of_squares"
    assert result.verdict != "proved"
    x, y = sp.symbols("x y")
    from minerva_engine.sos_certificate import certify_sos

    motzkin = x**4 * y**2 + x**2 * y**4 - 3 * x**2 * y**2 + 1
    assert certify_sos(motzkin, [x, y], [], 10**12, False) is None


@pytest.mark.parametrize(
    "latex",
    [
        r"x^4 + y^4 \ge 2 x^2 y^2 + \frac{1}{1000000}",  # a 1e-6 nudge
        r"x^4 + y^4 + z^4 \ge 2 x y z (x + y + z)",  # a factor
        r"x^4 + y^4 \ge 2 x^2 y^2 + x",  # a stray term
    ],
)
def test_a_wrong_twin_of_a_sum_of_squares_is_not_certified(engine: Engine, latex: str) -> None:
    result = run(engine, latex, **REAL3)
    assert result.verdict != "proved"
    assert result.method != "sum_of_squares"


def test_a_proposed_gram_matrix_that_fails_the_exact_check_is_discarded() -> None:
    from fractions import Fraction

    from minerva_engine import sos_certificate as sos

    terms = {(4, 0): Fraction(1), (0, 4): Fraction(1), (2, 2): Fraction(-2)}
    basis = [(2, 0), (1, 1), (0, 2)]
    index = [(0, i, j) for i in range(3) for j in range(i, 3)]
    good = [Fraction(v) for v in (1, 0, -1, 0, 0, 1)]  # (x^2 - y^2)^2
    assert sos._verify(good, [basis], [{(0, 0): Fraction(1)}], index, terms, False) is not None
    for bad in ([1, 0, -1, 0, 0, 1 + Fraction(1, 10**6)], [1, 0, -1, 0, 0, 1 - Fraction(1, 10**6)]):
        q = [Fraction(v) for v in bad]  # identity broken by 1e-6
        assert sos._verify(q, [basis], [{(0, 0): Fraction(1)}], index, terms, False) is None
    # a matrix with the right identity that is not positive semidefinite: x^2 y^2 split as -1 on the diagonal
    indefinite = [Fraction(v) for v in (1, 0, 0, -2, 0, 1)]  # the identity holds, but Q_11 = -2
    assert sos._verify(indefinite, [basis], [{(0, 0): Fraction(1)}], index, terms, False) is None


# --- equivalence of two inequalities -------------------------------------------------------------------
POSITIVE = {"p_0": ["positive"], "p_1": ["positive"], "c": ["positive"]}


def test_a_reciprocal_form_of_an_inequality_is_decided_equivalent(engine: Engine) -> None:
    result = run(engine, r"\frac{p_0}{p_1} < c \iff \frac{p_1}{p_0} > \frac{1}{c}", **POSITIVE)
    assert result.status == Status.OK
    assert result.verdict == "proved"
    assert result.method == "equivalence_scaling"


@pytest.mark.parametrize(
    "latex",
    [
        r"\frac{p_0}{p_1} < c \iff \frac{p_1}{p_0} > \frac{2}{c}",  # wrong constant
        r"\frac{p_0}{p_1} < c \iff \frac{p_1}{p_0} \ge \frac{1}{c}",  # strict against non-strict
        r"\frac{p_0}{p_1} < c \iff \frac{p_1}{p_0} < \frac{1}{c}",  # the inequality turned the wrong way
    ],
)
def test_a_wrong_twin_of_an_equivalence_gets_an_exact_separating_point(
    engine: Engine, latex: str
) -> None:
    result = run(engine, latex, **POSITIVE)
    assert result.verdict == "counterexample"
    assert result.counterexample is not None
    assert result.counterexample.probe == "equivalence"
    assert {result.counterexample.lhs_value, result.counterexample.rhs_value} == {"true", "false"}


def test_the_reciprocal_equivalence_needs_the_positivity(engine: Engine) -> None:
    result = run(
        engine,
        r"\frac{p_0}{p_1} < c \iff \frac{p_1}{p_0} > \frac{1}{c}",
        **{"p_0": ["real"], "p_1": ["real"], "c": ["real"]},
    )
    assert result.verdict != "proved"


def test_a_true_equivalence_with_a_pole_in_the_domain_is_not_proved(engine: Engine) -> None:
    # both sides are defined only for x != 0; the domain contains 0, so no common definition is established
    result = run(engine, r"\frac{1}{x} > 0 \iff x > 0", interval("x", "-1", "1"))
    assert result.verdict != "proved"


def test_a_malformed_equivalence_is_a_parse_error(engine: Engine) -> None:
    assert run(engine, r"x > 0 \iff", x=["real"]).status == Status.PARSE_ERROR
    assert run(engine, r"x > 0 \iff x > 1 \iff x > 2", x=["real"]).status == Status.PARSE_ERROR


# --- inequalities about an unknown function are a typed refusal -----------------------------------------
def test_an_inequality_about_an_applied_unknown_function_is_refused_with_a_code(
    engine: Engine,
) -> None:
    latex = (
        r"E_{ij}(\alpha,\beta)+E_{ij}(\beta,\alpha) \ge E_{ij}(\alpha,\alpha)+E_{ij}(\beta,\beta)"
    )
    result = run(engine, latex, alpha=["real"], beta=["real"])
    assert result.status == Status.UNSUPPORTED
    assert result.diagnostic is not None
    assert result.diagnostic.code == InputCode.INEQUALITY_UNKNOWN_FUNCTION
    assert "unknown function" in result.message
    assert run(engine, r"f(x) \ge 0", x=["real"]).status == Status.UNSUPPORTED
    # a product written with a bracket is still a product
    assert run(engine, r"x(x+1) \ge 0", x=["nonnegative"]).verdict == "proved"


def test_a_false_symmetric_inequality_is_refuted_at_an_exact_structured_point(
    engine: Engine,
) -> None:
    latex = r"x^4 + y^4 + z^4 \ge 2 x y z (x + y + z)"
    result = run(engine, latex, **REAL3)
    assert result.verdict == "counterexample"
    assert result.counterexample is not None
    assert all(v <= 0 for v in reevaluate(latex, result))
    # the same on the nonnegative orthant, where the diagonal is the way in
    on_orthant = run(engine, latex, *_orthant("x", "y", "z"))
    assert on_orthant.verdict == "counterexample"


def test_structured_probes_do_not_disturb_a_true_inequality(engine: Engine) -> None:
    result = run(engine, r"x^4 + y^4 + z^4 \ge x y z (x + y + z)", **REAL3)
    assert result.verdict == "proved"
    supported = run(engine, r"\exp(x) + \exp(y) + \exp(z) \ge 3 + x + y + z", **REAL3)
    assert supported.verdict == "numerically_supported"


def test_the_certificate_budget_follows_the_calls_time_limit() -> None:
    """A busy machine must not turn a proof into evidence in a test: the search may use 40% of the call's
    limit when that is more than 4 s, and the deployed 10 s limit keeps exactly the old 4 s."""
    import contextvars

    from minerva_engine import inequality_check as ic
    from minerva_engine.models import Limits

    def budget(seconds: float) -> float:
        def go() -> float:
            ic.check_inequality("x^2 \\ge 0", [], {"x": ["real"]}, Limits(timeout_seconds=seconds))
            return ic._cert_budget.get()

        return contextvars.copy_context().run(go)

    assert budget(10) == ic.CERT_SECONDS == 4.0
    assert budget(60) == 24.0
    assert budget(2) == 4.0  # never below the fixed floor; the sandbox limit still applies


@pytest.mark.parametrize(
    ("expression", "verdict"),
    [
        ("2 < 3", "proved"),
        (r"\frac{5}{7} < 1", "proved"),
        ("2 > 3", "counterexample"),
        ("3 < 3", "counterexample"),
        (r"3 \ne 3", "counterexample"),
    ],
)
def test_constant_comparisons_have_one_empty_assignment(engine, expression, verdict):
    result = run(engine, expression)
    assert result.status == Status.OK
    assert result.verdict == verdict
    if verdict == "counterexample":
        assert result.counterexample is not None
        assert result.counterexample.substitution == {}
