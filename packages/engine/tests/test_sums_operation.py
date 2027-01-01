"""The instance checker rejects wrong identities; the sums operation shows only verified rewrites."""

import pytest
import sympy as sp
from minerva_engine import Engine, ExpressionInput, Status, SumsInput, parse_text
from minerva_engine.indexed.instantiate import (
    check_derivative_indexed,
    explicit,
    size_assignments,
    verify_equal_indexed,
)

A = {"n": ["integer", "positive"], "x": ["real"], "y": ["real"], "mu": ["real"], "c": ["real"]}


def P(source: str, **assumptions: list[str]) -> sp.Expr:
    return parse_text(source, {**A, **assumptions}, allow_sums=True)


def test_sizes_always_include_a_size_of_at_least_two() -> None:
    sizes = [
        a for assignment in size_assignments(P("Sum(x[i], (i, 1, n))")) for a in assignment.values()
    ]
    assert 1 in sizes and any(s >= 2 for s in sizes)


def test_explicit_expansion_uses_independent_symbols_and_no_closed_forms() -> None:
    n = sp.Symbol("n", integer=True, positive=True)
    expanded = explicit(P("Sum(x[i]**2, (i, 1, n))").subs(n, 3))
    names = sorted(s.name for s in expanded.free_symbols)
    assert names == ["x__1", "x__2", "x__3"]
    assert explicit(P("Product(x[i], (i, 1, n))").subs(n, 2)).is_Mul


@pytest.mark.parametrize(
    "wrong",
    [
        "Sum(x[i], (i, 1, n))**2/n",  # true only for n = 1
        "Sum(x[i]**2, (i, 1, n - 1))",  # range off by one
        "Sum(x[i]**2, (i, 2, n))",  # starts at 2
        "Sum(x[i]**2, (i, 1, n)) + 1/1000000",  # 1e-6
        "n*x[1]**2",  # all elements equal the first
        "Sum(x[i]**2, (i, 1, n)) + Sum(x[i], (i, 1, n))",  # an extra term
    ],
)
def test_wrong_identities_are_rejected(wrong: str) -> None:
    assert verify_equal_indexed(P("Sum(x[i]**2, (i, 1, n))"), P(wrong)).passed is False


def test_the_classic_false_identity_holds_at_n_equal_1_so_one_size_proves_nothing() -> None:
    v = verify_equal_indexed(P("Sum(x[i]**2, (i, 1, n))"), P("Sum(x[i], (i, 1, n))**2/n"))
    assert v.passed is False and 0 < v.instances_agreed < v.instances_checked
    assert {"n": 1} in v.sizes and any(s["n"] >= 2 for s in v.sizes)


@pytest.mark.parametrize(
    ("original", "right"),
    [
        (
            "Sum((x[i] - mu)**2, (i, 1, n))",
            "Sum(x[i]**2, (i, 1, n)) - 2*mu*Sum(x[i], (i, 1, n)) + n*mu**2",
        ),
        ("Sum(x[i] + y[i], (i, 1, n))", "Sum(x[i], (i, 1, n)) + Sum(y[i], (i, 1, n))"),
        ("Sum(c*x[i], (i, 1, n))", "c*Sum(x[i], (i, 1, n))"),
        ("Sum(Sum(x[i]*y[j], (j, 1, n)), (i, 1, n))", "Sum(x[i], (i, 1, n))*Sum(y[j], (j, 1, n))"),
        ("Sum(x[i], (i, 1, n))", "Sum(x[i], (i, 1, n - 1)) + x[n]"),
    ],
)
def test_right_identities_are_accepted(original: str, right: str) -> None:
    v = verify_equal_indexed(P(original), P(right))
    assert v.passed and v.exact_zero_instances == v.instances_checked


def test_a_wrong_derivative_is_rejected_on_every_instance() -> None:
    f = P("Sum((x[i] - mu)**2, (i, 1, n))")
    mu = next(s for s in f.free_symbols if isinstance(s, sp.Symbol) and s.name == "mu")
    right = P("-2*Sum(x[i] - mu, (i, 1, n))")
    assert check_derivative_indexed(f, mu, right)[0].passed is True
    for wrong in ["-Sum(x[i] - mu, (i, 1, n))", "2*Sum(x[i] - mu, (i, 1, n))", "-2*(x[1] - mu)"]:
        assert check_derivative_indexed(f, mu, P(wrong))[0].passed is False


@pytest.fixture(scope="module")
def run(engine: Engine):
    def go(source: str, action: str = "expand", assumptions=None, **kw):
        return engine.sums(
            SumsInput(
                expression=ExpressionInput(
                    input=source, format="text", assumptions=assumptions or A
                ),
                action=action,  # type: ignore[arg-type]
                **kw,
            )
        )

    return go


def test_expand_the_sample_variance_identity(run) -> None:
    r = run("Sum((x[i] - Sum(x[j], (j, 1, n))/n)**2, (i, 1, n))")
    assert r.status is Status.OK and r.verification and r.verification.passed
    assert verify_equal_indexed(
        P(r.result_text or ""), P("Sum(x[i]**2, (i, 1, n)) - Sum(x[i], (i, 1, n))**2/n")
    ).passed
    assert "not proved for every size" in r.message


def test_nothing_to_do_is_unchanged_not_a_made_up_result(run) -> None:
    assert run("Sum(x[i], (i, 1, n))").status is Status.UNCHANGED


def test_log_of_a_product_needs_positive_factors(run) -> None:
    refused = run("log(Product(x[i], (i, 1, n)))", "log_of_product")
    assert refused.status is Status.CONDITIONS_NOT_SATISFIED and refused.result_text is None
    ok = run("log(Product(x[i], (i, 1, n)))", "log_of_product", {**A, "x": ["positive"]})
    assert ok.status is Status.OK and ok.conditions and ok.conditions[0].established


def test_differentiate_through_a_sum(run) -> None:
    r = run("Sum((x[i] - mu)**2, (i, 1, n))", "differentiate", variable="mu")
    assert r.status is Status.OK and r.derivative_verification and r.derivative_verification.passed


@pytest.mark.parametrize(
    ("source", "assumptions", "status", "reason"),
    [
        (
            "Sum(x[i], (i, 1, m))",
            {"x": ["real"]},
            Status.CONDITIONS_NOT_SATISFIED,
            "range_not_provable",
        ),
        ("Sum(x[i], (i, 1, oo))", A, Status.UNSUPPORTED, "unsupported_form"),
        ("Sum(x[i], (i, 1, n)) + i", A, Status.PARSE_ERROR, "parse_error"),
        ("x[1]" + "+x[1]" * 700, A, Status.RESOURCE_LIMIT, "resource_limit"),
    ],
)
def test_refusals_carry_a_status_and_a_reason(run, source, assumptions, status, reason) -> None:
    r = run(source, assumptions=assumptions)
    assert (r.status, r.reason) == (status, reason)
    assert r.result_text is None


def test_check_rejects_a_wrong_answer_and_accepts_a_right_one(run) -> None:
    wrong = run(
        "Sum(x[i]**2, (i, 1, n))", "check", candidate={"result": "Sum(x[i], (i, 1, n))**2/n"}
    )
    assert wrong.status is Status.NOT_VERIFIED and wrong.result_text is None
    right = run(
        "Sum(x[i]**2, (i, 1, n))",
        "check",
        candidate={"result": "Sum(x[i]**2, (i, 1, n-1)) + x[n]**2"},
    )
    assert right.status is Status.OK
    assert run("Sum(x[i], (i, 1, n))", "check").status is Status.PARSE_ERROR  # nothing to check


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("Product(c*exp(mu), (i, 1, n))", "c**n*exp(n*mu)"),
        ("Product(c*exp(x[i]), (i, 1, n))", "c**n*exp(Sum(x[i], (i, 1, n)))"),
        ("Product(c*exp(x[i]), (i, 0, n))", "c**(n+1)*exp(Sum(x[i], (i, 0, n)))"),
        (
            "Product(-2*exp(x[i])*exp(-y[i]), (i, 1, n))",
            "(-2)**n*exp(Sum(x[i]-y[i], (i, 1, n)))",
        ),
        (
            "Product(y[i]*exp(x[i]), (i, 1, n))",
            "Product(y[i], (i, 1, n))*exp(Sum(x[i], (i, 1, n)))",
        ),
    ],
)
def test_collect_exponential_product(run, source: str, expected: str) -> None:
    result = run(source)
    assert result.status is Status.OK and result.verification and result.verification.passed
    assert P(result.result_text) == P(expected)


def test_exponential_product_does_not_distribute_over_addition(run) -> None:
    assert run("Product(c+exp(x[i]), (i, 1, n))").status is Status.UNCHANGED
    assert not verify_equal_indexed(
        P("Product(c*exp(x[i]), (i, 0, n))"), P("c**n*exp(Sum(x[i], (i, 0, n)))")
    ).passed


@pytest.mark.parametrize(
    "exponent",
    [
        "-(x[i]-mu)**2/2",
        "x[i]*y[i]-mu*x[i]**2",
        "sin(x[i])+cos(y[i])",
        "x[i]/(1+y[i]**2)",
        "exp(-x[i]**2)",
        "i*x[i]-i**2",
    ],
)
def test_product_preserves_the_whole_exponent(run, exponent: str) -> None:
    result = run(f"Product(c*exp({exponent}), (i, 1, n))")
    assert result.status is Status.OK and result.verification and result.verification.passed
    assert P(result.result_text) == P(f"c**n*exp(Sum({exponent}, (i, 1, n)))")


# -- long sums of numbers (QA 2026-12-22: a harmonic number H_100 was refused at 64 terms) ----------------------


def constant(engine: Engine, latex: str, action: str = "evaluate_constant", **assumptions):
    return engine.sums(
        SumsInput(
            expression=ExpressionInput(input=latex, format="latex", assumptions=assumptions),
            action=action,
        )
    )


def test_a_long_sum_of_numbers_is_added_up_exactly(engine: Engine) -> None:
    gauss = constant(engine, r"2\sum_{i=1}^{100} i + 1")
    assert gauss.status is Status.OK and gauss.result_latex == "10101"  # 2 * 5050 + 1
    # H_100 = 5.187377517639620260805... (OEIS A001008 / A002805)
    harmonic = constant(engine, r"\sum_{i=1}^{100}\frac{1}{i}")
    assert harmonic.status is Status.OK
    assert "14466636279520351160221518043104131447711" in harmonic.result_latex


def test_a_total_too_long_to_write_is_a_decimal_without_a_fraction(engine: Engine) -> None:
    # 5000 terms: numerator and denominator have thousands of digits, more than Python will print.
    result = constant(engine, r"\sum_{i=1}^{5000}\frac{1}{i^2}")
    assert result.status is Status.UNCHANGED and result.result_latex is None
    # pi^2/6 minus the tail 1/N - 1/(2 N^2) + 1/(6 N^3)
    tail = sp.Rational(1, 5000) - sp.Rational(1, 2 * 5000**2) + sp.Rational(1, 6 * 5000**3)
    assert abs(sp.Float(result.decimal, 20) - sp.N(sp.pi**2 / 6 - tail, 20)) < 1e-14


@pytest.mark.parametrize(
    ("latex", "action"),
    [
        (r"\sum_{i=1}^{100001} i", "evaluate_constant"),
        (r"\sum_{i=1}^{100} x^i", "evaluate_constant"),
        (r"\sum_{i=1}^{100} x_i", "evaluate_constant"),
        (r"\prod_{i=1}^{100} x i", "evaluate_constant"),
    ],
)
def test_every_other_long_range_is_still_refused(engine: Engine, latex: str, action: str) -> None:
    result = constant(engine, latex, action)
    assert result.status is Status.RESOURCE_LIMIT and result.result_latex is None


def test_a_long_sum_with_an_undefined_term_has_no_value(engine: Engine) -> None:
    result = constant(engine, r"\sum_{i=0}^{100}\frac{1}{i}")
    assert result.status is Status.PARSE_ERROR and result.decimal is None


def test_the_second_addition_rejects_a_wrong_total() -> None:
    from minerva_engine.indexed.operation import _added_up

    i = sp.Symbol("i", integer=True)
    series = sp.Sum(1 / i, (i, 1, 100))
    right = sum(sp.Rational(1, k) for k in range(1, 101))
    assert _added_up(series, right)
    assert not _added_up(series, right - sp.Rational(1, 100))  # one term dropped
    assert not _added_up(series, right + sp.Rational(1, 10**30))


# -- sums and products of any numbers have a decimal value (QA 2026-12-22: log and root terms were refused) -------


@pytest.mark.parametrize(
    ("latex", "reference"),
    [
        (r"\sum_{k=1}^{100}\log k", lambda: sp.loggamma(101)),
        (r"\prod_{k=1}^{200}\left(1-\frac{k}{365}\right)", lambda: sp.ff(364, 200) / 365**200),
        (r"\log\prod_{k=1}^{100}\frac{k}{k+1}", lambda: -sp.log(101)),
        # Euler-Maclaurin: zeta(1/2) + 2 sqrt(N) + 1/(2 sqrt N) - 1/(24 N^(3/2)) + ...
        (
            r"\sum_{k=1}^{20000}\frac{1}{\sqrt{k}}",
            lambda: (
                sp.zeta(sp.Rational(1, 2))
                + 2 * sp.sqrt(20000)
                + 1 / (2 * sp.sqrt(20000))
                - sp.Integer(20000) ** sp.Rational(-3, 2) / 24
            ),
        ),
    ],
)
def test_a_sum_of_numbers_without_a_closed_form_is_a_decimal(
    engine: Engine, latex: str, reference
) -> None:
    result = constant(engine, latex)
    assert result.status is Status.UNCHANGED and result.result_latex is None
    expected = sp.N(reference(), 30)
    assert abs(sp.Float(result.decimal, 20) / expected - 1) < 2e-14
    assert result.verification and result.verification.passed


def test_a_closed_form_of_many_roots_carries_its_decimal(engine: Engine) -> None:
    result = constant(engine, r"\sum_{k=1}^{50}\sqrt{k}")
    assert result.status is Status.OK
    assert abs(float(result.decimal) - sum(k**0.5 for k in range(1, 51))) < 1e-10
    assert constant(engine, r"\sum_{k=1}^{4} k").decimal is None  # the exact 10 says it all


def test_a_sum_that_is_not_one_real_number_has_no_decimal(engine: Engine) -> None:
    complex_total = constant(engine, r"\sum_{k=1}^{100}\log(-k)")
    assert complex_total.status is Status.NOT_VERIFIED and complex_total.decimal is None
    pole = constant(engine, r"\sum_{k=1}^{100}\frac{1}{\sqrt{k-5}}")
    assert pole.status is Status.PARSE_ERROR and pole.decimal is None


def test_a_cancellation_deeper_than_the_working_digits_is_not_a_value() -> None:
    from minerva_engine.indexed.operation import _decimal_total

    k = sp.Symbol("k", integer=True)
    # 1/(2 k + 1) terms swamped by +-10^40: at 30 digits nothing of the sum is left.
    huge = sp.Integer(10) ** 40 * sp.sqrt(2)
    total = sp.Sum((-1) ** k * huge + 1 / sp.sqrt(k), (k, 1, 100))
    assert _decimal_total(total) is None
    plain = _decimal_total(sp.Sum(1 / sp.sqrt(k), (k, 1, 100)))
    assert plain is not None and abs(float(plain) - sum(j**-0.5 for j in range(1, 101))) < 1e-12


def test_an_undecided_range_says_how_to_state_the_order(engine: Engine) -> None:
    positive = ["integer", "positive"]
    refused = constant(engine, r"\sum_{j=k}^{h} 1", h=positive, k=positive)
    assert refused.status is Status.CONDITIONS_NOT_SATISFIED and "h = k + d" in refused.message
    stated = constant(engine, r"\sum_{j=k}^{k+d} 1", d=positive, k=positive)
    assert stated.status is Status.OK and stated.result_latex == "d + 1"


def test_an_unprovable_range_tells_the_model_to_rewrite_and_not_to_ask(engine: Engine) -> None:
    whole = ["integer", "positive"]
    refused = constant(engine, r"\sum_{j=p}^{q} 1", p=whole, q=whole)
    assert refused.reason == "range_not_provable"
    assert "do not ask the user" in refused.message and "h = k + d" in refused.message
    rewritten = constant(engine, r"\sum_{j=p}^{p+d} 1", p=whole, d=whole)
    assert rewritten.status is Status.OK
