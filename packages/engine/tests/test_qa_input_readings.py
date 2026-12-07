"""Inputs the tutoring QA run found wrongly refused: `\\pi_c`, a repeated plain `\\theta` beside `\\theta(`,
`\\lvert \\rvert`, `\\min`/`\\max`, `\\tilde`/`\\hat`, `sign`, and the names of `evaluate_numeric`. Each has its wrong
twin (the reading must not make a wrong statement true) and its protecting refusal."""

import pytest
import sympy as sp
from minerva_engine import Engine, NumericInput, ParseError, parse_latex, parse_text
from minerva_engine.latexprint import to_latex
from minerva_engine.notation.names import read_command_name
from minerva_engine.numeric.compute import numeric
from minerva_engine.testing import budget_limits

L = budget_limits()
REAL = {k: ["real"] for k in ("a", "b", "c", "d", "x", "theta")}


def run(expression: str, values: dict[str, str], **kw):
    return numeric(NumericInput(action="evaluate", expression=expression, values=values, **kw), L)


# ------------------------------------------------------------------ \pi with a subscript
def test_pi_with_a_subscript_is_a_symbol_and_bare_pi_the_constant() -> None:
    assert parse_latex(r"\pi_c") == sp.Symbol("pi_c")
    assert parse_latex(r"\pi_{jc}x") == sp.Symbol("pi_jc") * sp.Symbol("x")
    assert parse_latex(r"\pi") == sp.pi
    assert read_command_name(r"\pi_c") == "pi_c"
    assert read_command_name(r"\pi") is None


def test_declaring_names_does_not_make_the_formula_unreadable() -> None:
    from minerva_engine import ExpressionInput

    r = Engine().simplify(
        ExpressionInput(
            input=r"\frac{\theta_{jc}\pi_c}{\theta_j\pi_c}",
            assumptions={
                r"\pi_c": ["nonzero"],
                "theta_j": ["positive"],
                "theta_jc": ["nonnegative"],
            },
        )
    )
    assert r.status.value in {"ok", "unchanged"}, r.message


# ------------------------------------------------------------------ \theta( beside a plain \theta
def test_theta_times_a_bracket_is_tested_when_theta_is_also_plain() -> None:
    e = Engine()
    true = r"\frac{1}{\theta(1-\theta)} = \frac{1}{\theta} + \frac{1}{1-\theta}"
    assert e.check_identity(true, REAL).verdict == "proved_equal"
    wrong = r"\frac{1}{\theta(1-\theta)} = \frac{1}{\theta} + \frac{1}{1-\theta} + 1"
    assert e.check_identity(wrong, REAL).verdict == "not_identity"


@pytest.mark.parametrize("latex", [r"\theta(x)\theta(x) = \theta(x)", r"\delta(x) = \delta(-x)"])
def test_theta_and_delta_that_only_appear_applied_keep_the_guard(latex: str) -> None:
    assert Engine().check_identity(latex, REAL).status.value == "unsupported"


# ------------------------------------------------------------------ absolute value spellings
def test_lvert_rvert_and_abs_are_the_absolute_value() -> None:
    x = sp.Symbol("x")
    assert parse_latex(r"\lvert x \rvert") == sp.Abs(x)
    assert parse_latex(r"\left\lvert x-1 \right\rvert") == sp.Abs(x - 1)
    assert parse_latex(r"\abs{x}") == sp.Abs(x)


@pytest.mark.parametrize("latex", [r"\lVert x \rVert", r"\|x\|", r"\Vert x \Vert"])
def test_norms_stay_refused_with_a_clear_message(latex: str) -> None:
    with pytest.raises(ParseError, match="norm"):
        parse_latex(latex)


def test_abs_identity_checks_and_a_wrong_twin() -> None:
    e = Engine()
    assert e.check_identity(r"\lvert x \rvert = \max(x, -x)", REAL).verdict in {
        "proved_equal",
        "numerically_equal",
    }
    # true only for x >= 0: never proved or numerically equal
    assert e.check_identity(r"\lvert x \rvert = x", REAL).verdict == "conditional"
    assert e.check_identity(r"\lvert x \rvert = -x", REAL).verdict in {
        "conditional",
        "not_identity",
    }
    assert e.check_identity(r"\lvert x \rvert = x + 1", REAL).verdict == "not_identity"


# ------------------------------------------------------------------ min and max
def test_min_and_max_in_both_syntaxes() -> None:
    a, b, c = sp.symbols("a b c")
    assert parse_latex(r"\min(a,b)") == sp.Min(a, b)
    assert parse_latex(r"\max(a,b,c)") == sp.Max(a, b, c)
    assert parse_latex(r"\operatorname{min}(a,b)") == sp.Min(a, b)
    assert parse_latex(r"\operatorname{Max}(a,b)") == sp.Max(a, b)
    assert parse_text("min(a, b)") == sp.Min(a, b)
    assert parse_text("max(a, b, c)") == sp.Max(a, b, c)


def test_min_with_one_argument_or_a_subscript_is_refused() -> None:
    with pytest.raises(ParseError):
        parse_latex(r"\min(a)")
    with pytest.raises(ParseError):
        parse_latex(r"\min_x f")
    with pytest.raises(ParseError):
        parse_text("max(a)")


def test_min_plus_max_is_a_sum_and_min_is_not_additive() -> None:
    e = Engine()
    true = e.check_identity(r"\min(a,b) + \max(a,b) = a + b", REAL)
    assert true.verdict in {"proved_equal", "numerically_equal"}
    false = e.check_identity(r"\min(a,b) + \min(c,d) = \min(a+c, b+d)", REAL)
    assert false.verdict == "not_identity"
    assert false.counterexample is not None


# ------------------------------------------------------------------ sign
def test_sign_spellings() -> None:
    x = sp.Symbol("x")
    for src in (r"\mathrm{sign}(x)", r"\operatorname{sign}(x)", r"\operatorname{sgn}(x)"):
        assert parse_latex(src) == sp.sign(x)
    assert parse_text("sign(x)") == sp.sign(x)
    assert parse_text("sgn(x)") == sp.sign(x)
    e = Engine()
    assert (
        e.check_identity(r"\operatorname{sign}(x)\lvert x\rvert = x", REAL).verdict
        == "proved_equal"
    )
    assert (
        e.check_identity(r"\operatorname{sign}(x)\lvert x\rvert = -x", REAL).verdict
        == "not_identity"
    )


# ------------------------------------------------------------------ decorated names
def test_tilde_hat_check_are_part_of_the_name_and_print_back() -> None:
    X = sp.Symbol("X_tilde")
    assert parse_latex(r"\tilde{X}") == X
    assert parse_latex(r"\tilde X") == X
    assert parse_latex(r"\ln\tilde\Lambda") == sp.log(sp.Symbol("Lambda_tilde"))
    assert parse_latex(r"\hat{\theta}_1") == sp.Symbol("theta_1_hat")
    assert parse_latex(r"\check{y}") == sp.Symbol("y_check")
    assert parse_latex(r"\tilde{X}") != parse_latex("X")  # a different symbol
    for src in (r"\tilde{X}+1", r"\hat{\theta}_{1}x", r"\check{y}^2"):
        expr = parse_latex(src)
        assert parse_latex(to_latex(expr)) == expr
    assert r"\tilde{X}" in to_latex(X)


def test_dot_and_bar_are_unchanged() -> None:
    assert parse_latex(r"\dot{q}") == sp.Symbol("q_dot")
    with pytest.raises(ParseError, match="ambiguous"):
        parse_latex(r"\bar{x}")
    with pytest.raises(ParseError):
        parse_latex(r"\tilde{x+y}")


def test_decorated_declared_names_are_read() -> None:
    assert read_command_name(r"\tilde{X}") == "X_tilde"
    assert read_command_name(r"\hat{\theta}_1") == "theta_1_hat"
    assert read_command_name(r"\bar{x}") is None


# ------------------------------------------------------------------ evaluate_numeric names
def test_value_keys_are_atomic_symbols() -> None:
    assert run("E1 - E0", {"E0": "0", "E1": "2"}).values[0].exact_text == "2"
    assert run("p00 + p11", {"p00": "1", "p11": "5"}).values[0].exact_text == "6"
    r = run("E_u(1) - E_u(0)", {"E_u(0)": "1", "E_u(1)": "4"})
    assert r.values[0].exact_text == "3"
    r = run("E_u(1) - E_u(0)", {"E_u(0)": "1", "E_u(1)": "4"}, format="text")
    assert r.values[0].exact_text == "3"
    assert run("p00", {"p00": "1/3"}).values[0].exact_text == "1/3"  # was read as p times 0
    assert run("p10 p01", {"p10": "2", "p01": "5"}).values[0].exact_text == "10"


def test_a_symbol_without_a_value_is_still_refused() -> None:
    r = run("p00 + p01", {"p00": "1", "p11": "5"})
    assert r.status.value == "parse_error" and r.reason == "missing_value"
    r = run("E1 + E2", {"E1": "1"})
    assert r.status.value == "parse_error"
    r = run("E1 + p2", {"E1": "1"})
    assert r.reason == "missing_value"
    r = run("E + 1", {"E1": "2"})
    assert r.status.value == "parse_error"  # a bare E is still Euler's number's reserved name


def test_a_longer_key_is_not_cut_inside() -> None:
    # key p0 must not match inside p00, and a key inside a longer word is not replaced
    r = run("p00 + p0", {"p00": "10", "p0": "1"})
    assert r.values[0].exact_text == "11"
