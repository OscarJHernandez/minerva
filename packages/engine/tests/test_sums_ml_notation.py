"""Sums as machine-learning proofs write them: \\bar{x}, \\text{...} subscripts, a Gaussian density, equations.

Every check is on explicit instances (`checked for N = ...`), never proved for every size. Notation that cannot
be read exactly is refused with a typed code, never read as a product or guessed.
"""

import pytest
import sympy as sp
from minerva_engine import Engine, ExpressionInput, Status, SumsInput, parse_latex
from minerva_engine.errors import ParseError
from minerva_engine.notation.models import InputCode

A = {
    "N": ["integer", "positive"],
    "m": ["integer", "positive"],
    "x": ["real"],
    "y": ["real"],
    "w_1": ["real"],
    "p": ["real"],
    "mu": ["real"],
    "sigma": ["real", "positive"],
}

GOOD = (
    r"\sum_{i=1}^{N} x_i\left[(y_i - \bar y) - w_1(x_i - \bar x)\right] = "
    r"\sum_{i=1}^{N} x_i(y_i - \bar y) - w_1 \sum_{i=1}^{N} x_i(x_i - \bar x)"
)


def tex(source: str, **kw) -> sp.Expr:
    return parse_latex(source, A, allow_sums=True, **kw)


def sums(engine: Engine, source: str, action="expand", assumptions=None, **kw):
    return engine.sums(
        SumsInput(
            expression=ExpressionInput(input=source, format="latex", assumptions=assumptions or A),
            action=action,  # type: ignore[arg-type]
            **kw,
        )
    )


# --- check_identity with a sum ----------------------------------------------------------------
@pytest.mark.parametrize("means", [[], ["x", "y"]])
def test_the_regression_normal_equation_step_is_checked_on_instances(engine, means) -> None:
    r = engine.check_identity(GOOD, A, sample_means=means)
    assert r.status is Status.OK and r.verdict == "numerically_equal"
    assert r.verdict != "proved_equal"
    assert "not proved for every size" in r.message
    assert r.verification is not None and r.verification.symbolic_zero is False
    assert r.verification.numeric_points_agreed == r.verification.numeric_points_checked > 1


@pytest.mark.parametrize(
    "wrong",
    [
        GOOD.replace("- w_1 \\sum", "- \\sum"),  # drops the w_1 factor
        GOOD.replace("- w_1 \\sum", "+ w_1 \\sum"),  # a sign
        GOOD.replace("w_1 \\sum", "2 w_1 \\sum"),  # a factor
        GOOD.replace("x_i(y_i - \\bar y) -", "x_i(y_i - \\bar y) - 0.000001 -"),  # 1e-6 off
    ],
)
def test_wrong_twins_of_the_regression_step_are_rejected(engine, wrong) -> None:
    r = engine.check_identity(wrong, A, sample_means=["x", "y"])
    assert r.verdict == "not_identity" and r.counterexample is not None
    assert "N = " in r.message


def test_a_counterexample_names_the_elements_of_the_data(engine) -> None:
    r = engine.check_identity(GOOD.replace("- w_1 \\sum", "- \\sum"), A, sample_means=["x", "y"])
    assert r.counterexample is not None
    assert any(k.startswith(("x_{", "y_{")) for k in r.counterexample.substitution)


def test_a_true_statement_about_a_sample_mean_needs_the_declaration(engine) -> None:
    statement = r"\sum_{i=1}^{N}(x_i-\bar x) = 0"
    declared = engine.check_identity(statement, A, sample_means=["x"])
    assert declared.verdict == "numerically_equal"
    plain = engine.check_identity(statement, A)  # \bar x is then an independent symbol: no guessing
    assert plain.verdict == "not_identity" and "sample_means" in plain.message
    assert (
        engine.check_identity(r"\sum_{i=1}^{N}(x_i-\bar x) = 1", A, sample_means=["x"]).verdict
        == "not_identity"
    )


def test_the_classic_false_identity_with_sums_is_not_an_identity(engine) -> None:
    r = engine.check_identity(
        r"\sum_{i=1}^{N} x_i^2 = \frac{1}{N}\left(\sum_{i=1}^{N} x_i\right)^2", A
    )
    assert r.verdict == "not_identity"


def test_a_sum_in_an_equation_without_bounds_is_a_typed_refusal(engine) -> None:
    r = engine.check_identity(r"\sum_{x} p(x) = 1", A)
    assert r.status is Status.PARSE_ERROR
    assert r.diagnostic is not None and r.diagnostic.code is InputCode.SUM_RANGE_MISSING


# --- the sums operation ------------------------------------------------------------------------
def test_sample_mean_is_read_only_when_declared(engine) -> None:
    source = r"\sum_{i=1}^{N} x_i(y_i - \bar y)"
    plain = sums(engine, source)
    assert plain.status is Status.OK and "bar" in (plain.result_latex or "")
    declared = sums(engine, source, sample_means=["y"])
    assert declared.status is Status.OK
    assert "bar" not in (declared.result_latex or "")  # the mean was written out as a sum


def test_a_declared_mean_without_a_sum_over_its_data_is_refused(engine) -> None:
    r = sums(engine, r"\sum_{i=1}^{N} x_i \bar z", sample_means=["z"])
    assert r.status is Status.PARSE_ERROR
    assert r.diagnostic is not None and r.diagnostic.code is InputCode.SAMPLE_MEAN_RANGE


def test_two_different_ranges_have_no_single_mean(engine) -> None:
    r = sums(engine, r"\bar x \sum_{i=1}^{N} x_i + \sum_{i=2}^{N} x_i", sample_means=["x"])
    assert r.diagnostic is not None and r.diagnostic.code is InputCode.SAMPLE_MEAN_RANGE


def test_subscripts_that_are_names_are_read(engine) -> None:
    emp = tex(r"\sum_{i=1}^{N} p_{\text{emp}} x_i")
    assert any(s.name == "p_emp" for s in emp.free_symbols)
    hat = tex(r"\sum_{i=1}^{N} q_{\hat\theta} x_i")
    assert any(s.name == "q_theta_hat" for s in hat.free_symbols)
    r = sums(engine, r"\sum_{i=1}^{N} (p_{\text{emp}} + c) x_i", assumptions={**A, "c": ["real"]})
    assert r.status is Status.OK


def test_an_index_declared_integer_is_accepted_but_another_declaration_is_not(engine) -> None:
    ok = sums(
        engine,
        r"\sum_{i=1}^{N} (x_i + 1)",
        assumptions={**A, "i": ["integer", "positive"]},
    )
    assert ok.status is Status.OK
    bad = sums(engine, r"\sum_{i=1}^{N} x_i", assumptions={**A, "i": ["real"]})
    assert bad.diagnostic is not None and bad.diagnostic.code is InputCode.BOUND_INDEX_DECLARED


def test_a_sum_over_a_set_is_a_typed_refusal(engine) -> None:
    r = sums(engine, r"\sum_{x} p_{\text{emp}}(x)\log q(x)")
    assert r.status is Status.PARSE_ERROR
    assert r.diagnostic is not None and r.diagnostic.code is InputCode.SUM_RANGE_MISSING


def test_a_function_applied_to_data_is_not_read_as_a_product(engine) -> None:
    r = sums(engine, r"\sum_{i=1}^{N} q_{\hat\theta}(x_i)")
    assert r.status is Status.PARSE_ERROR
    assert r.diagnostic is not None and r.diagnostic.code is InputCode.AMBIGUOUS_NOTATION
    # a product of an element and a bracket is still a product
    assert sums(engine, r"\sum_{i=1}^{N} x_i(y_i - 1)").status is Status.OK


def test_a_primed_index_is_a_typed_refusal_that_says_to_rename_it(engine) -> None:
    r = sums(engine, r"\sum_{j'=1}^{N} x_{j'}")
    assert r.diagnostic is not None and r.diagnostic.code is InputCode.PRIME_NOTATION
    assert "Rename" in r.message


# --- the Gaussian density ----------------------------------------------------------------------
def test_the_gaussian_density_is_one_closed_rule() -> None:
    from_n = tex(r"N(x | \mu, \sigma^2)")
    from_cal = tex(r"\mathcal{N}(x | \mu, \sigma^2)")
    by_hand = tex(r"\frac{1}{\sqrt{2\pi\sigma^2}}\exp\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)")
    assert from_n == from_cal
    point = {s: sp.Rational(k + 2, 3) for k, s in enumerate(sorted(from_n.free_symbols, key=str))}
    assert sp.N((from_n - by_hand).subs(point)) == pytest.approx(0, abs=1e-12)
    wrong = from_n * 2
    assert abs(sp.N((wrong - by_hand).subs(point))) > 1e-3


@pytest.mark.parametrize(
    "source",
    [r"N(x, \mu, \sigma^2)", r"N(x | \mu)", r"\mathcal{N}(x)", r"\mathcal{M}(x | \mu, \sigma^2)"],
)
def test_other_density_forms_are_refused_not_read_as_products(source) -> None:
    with pytest.raises(ParseError) as caught:
        tex(source)
    assert caught.value.code is InputCode.NAMED_DENSITY_FORM or "mathcal" in str(caught.value)


def test_the_variance_must_be_a_square_or_declared_positive() -> None:
    with pytest.raises(ParseError) as caught:
        tex(r"N(x | \mu, p)")  # p is only declared real
    assert caught.value.code is InputCode.NAMED_DENSITY_FORM


def test_a_mixture_responsibility_is_read_with_the_density(engine) -> None:
    source = (
        r"\sum_{j=1}^{m}\frac{p_j N(x_n|\mu_j,\sigma_j^2)}"
        r"{\sum_{k=1}^{m} p_k N(x_n|\mu_k,\sigma_k^2)}"
    )
    r = sums(engine, source, assumptions={**A, "x_n": ["real"]})
    assert r.status in (Status.OK, Status.UNCHANGED)  # read, never refused as a product


# --- differentiate -----------------------------------------------------------------------------
def test_a_log_likelihood_is_differentiated_term_by_term(engine) -> None:
    source = r"\sum_{i=1}^{N} \left[-\frac{(x_i-\mu)^2}{2\sigma^2}\right]"
    r = sums(engine, source, "differentiate", variable="mu")
    assert r.status is Status.OK and r.derivative_verification is not None
    assert r.derivative_verification.passed
    assert "not proved for every size" in r.message


def test_a_derivative_in_the_index_is_refused(engine) -> None:
    r = sums(engine, r"\sum_{i=1}^{N} x_i", "differentiate", variable="i")
    assert r.status is not Status.OK and r.result_latex is None
