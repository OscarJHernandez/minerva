import pytest
import sympy as sp
from minerva_engine import LimitError, MinervaMathError, ParseError, parse_latex, parse_text
from minerva_engine.notation.models import InputCode

x, y = sp.symbols("x y")


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (r"\sin^2 x + \cos^2 x", sp.sin(x) ** 2 + sp.cos(x) ** 2),
        (r"\frac{x^2-1}{x-1}", (x**2 - 1) / (x - 1)),
        (r"\frac{1}{2}x", x / 2),
        (r"2x^2", 2 * x**2),
        (r"x^2 3", 3 * x**2),  # TeX: an unbraced exponent is one character
        (r"x^{y^2}", x ** (y**2)),
        (r"-x^2", -(x**2)),
        (r"\sqrt[3]{x}", x ** sp.Rational(1, 3)),
        (r"|x|", sp.Abs(x)),
        (r"\left(x+1\right)^2", (x + 1) ** 2),
        (r"\Gamma(x+1)", sp.gamma(x + 1)),
        (r"\ln(x)", sp.log(x)),
        (r"\sinh^2 x - \cosh^2 x", sp.sinh(x) ** 2 - sp.cosh(x) ** 2),
        (r"\exponentialE^{\imaginaryI\pi}", sp.Integer(-1)),
        (r"x \cdot y", x * y),
        (r"\sin x \cos x", sp.sin(x) * sp.cos(x)),
    ],
)
def test_latex_parses(source: str, expected: sp.Expr) -> None:
    assert sp.simplify(parse_latex(source) - expected) == 0


def test_latex_e_is_constant_and_i_is_plain() -> None:
    expr = parse_latex(r"e^{i}")
    assert expr == sp.exp(sp.Symbol("i"))


def test_latex_subscripts_and_greek() -> None:
    expr = parse_latex(r"\alpha_1 + \beta_{ij}")
    assert {s.name for s in expr.free_symbols} == {"alpha_1", "beta_ij"}


@pytest.mark.parametrize(
    "source",
    [
        r"\sin 2x",  # ambiguous bare argument
        r"\sin^{-1} x",  # ambiguous inverse
        r"\int x\,dx",
        r"\unknowncommand",
        r"x^",
        r"\frac{1}{",
        r"((x)",
        r"x = 1",
        r"\sin",
        "x # y",
        r"\frac{1}{0}",
    ],
)
def test_latex_rejects(source: str) -> None:
    with pytest.raises(MinervaMathError):
        parse_latex(source)


def test_latex_assumptions_reach_symbols() -> None:
    expr = parse_latex(r"\sqrt{x^2}", {"x": ["positive"]})
    assert expr == sp.Symbol("x", positive=True)


def test_unknown_assumption_rejected() -> None:
    with pytest.raises(ParseError):
        parse_latex("x", {"x": ["hackable"]})


@pytest.mark.parametrize(
    "source",
    [
        "__import__('os').system('true')",
        "x.real",
        "(lambda: 1)()",
        "[x for x in range(3)]",
        "a[0]",
        "open('/etc/passwd')",
        "x if y else 1",
        "f'{x}'",
        "'a' + 'b'",
        "x; y",
        "import os",
        "sin(x, y)",
        "sin(x=1)",
        "x__class__",
    ],
)
def test_text_parser_rejects_code(source: str) -> None:
    with pytest.raises(MinervaMathError):
        parse_text(source)


def test_text_parser_accepts_math() -> None:
    assert parse_text("sin(x)**2 + cos(x)^2") == sp.sin(x) ** 2 + sp.cos(x) ** 2
    assert parse_text("2**0.5") == sp.sqrt(2)
    assert parse_text("log(8, 2)") == 3


@pytest.mark.parametrize(
    "source",
    [
        "9**9**9",
        "10**100000",
        "2**(2**(2**5))",
        "9" * 200,
        "(x+1)**9999999",
        "x**100000",
        "factorial(10**6)",
        "gamma(500000)",
    ],
)
def test_numeric_explosions_rejected_before_evaluation(source: str) -> None:
    with pytest.raises(LimitError):
        parse_text(source)


def test_latex_numeric_explosion_rejected() -> None:
    with pytest.raises(LimitError):
        parse_latex(r"9^{9^{9}}")


def test_input_length_and_depth_limits() -> None:
    with pytest.raises(LimitError):
        parse_text("x+" * 5000 + "x")
    with pytest.raises(MinervaMathError):
        parse_text("(" * 500 + "x" + ")" * 500)
    with pytest.raises(MinervaMathError):
        parse_latex("{" * 500 + "x" + "}" * 500)


def test_reserved_names_cannot_be_symbols() -> None:
    with pytest.raises(ParseError):
        parse_text("sin + 1")


# -- Leibniz derivative notation is never read as a fraction of letters ---------------------------
@pytest.mark.parametrize(
    "source",
    [
        r"\frac{dx}{dy}",
        r"\frac{dy}{dx} + y",
        r"\frac{d^2x}{dt^2}",
        r"\frac{d}{dx} x^2",
        r"\dfrac{dx}{dt}",
        r"\tfrac{d^{2}y}{dx^{2}}",
        r"\sqrt{1+\left(\frac{dx}{dy}\right)^2}",
    ],
)
def test_leibniz_notation_is_refused_not_cancelled(source: str) -> None:
    # `\frac{dx}{dy}` used to be read as x/y: the d's cancelled and a derivative became a ratio.
    with pytest.raises(ParseError, match="derivative notation"):
        parse_latex(source)


def test_leibniz_shape_with_a_declared_d_is_an_ordinary_fraction() -> None:
    d, a, b = sp.symbols("d a b")
    assumed = {"d": ["positive"]}
    assert parse_latex(r"\frac{da}{db}", assumptions=assumed) == d * a / (d * b)
    assert parse_latex(r"\frac{d}{d+1}") == sp.Symbol("d") / (sp.Symbol("d") + 1)
    assert parse_latex(r"\frac{a}{b}") == a / b
    assert parse_latex(r"\frac{x_d}{d}") == sp.Symbol("x_d") / sp.Symbol("d")


# -- square and curly brackets group like parentheses ---------------------------------------------
_PHI, _TH = sp.symbols("phi theta")


@pytest.mark.parametrize(
    ("bracketed", "plain"),
    [
        (r"\frac{1}{2} \left[ a + b \right]^2", r"\frac{1}{2} \left( a + b \right)^2"),
        (r"\left[ a + b \right] c", r"\left( a + b \right) c"),
        (r"[a+b]", r"(a+b)"),
        (r"\sin\left[ a + b \right]", r"\sin\left( a + b \right)"),
        (r"\frac{1}{2} \left\{ a + b \right\}", r"\frac{1}{2} \left( a + b \right)"),
        (r"\left\lbrace a + b \right\rbrace", r"(a+b)"),
        (r"2 - [a - [b + c]]", r"2 - (a - (b + c))"),
    ],
)
def test_square_and_curly_brackets_group_like_parentheses(bracketed: str, plain: str) -> None:
    assert parse_latex(bracketed) == parse_latex(plain)


@pytest.mark.parametrize(
    "source",
    [
        r"[a, b]",  # a commutator or an interval: never guessed
        r"\left[ a + b \right)",  # mismatched pair
        r"\left( a + b \right]",
        r"\{ a + b \right)",
        r"x[2]",  # would be x*2: indexed data is written x_2
        r"x2[a+b]",
        r"[a + b",
    ],
)
def test_ambiguous_or_mismatched_brackets_are_refused(source: str) -> None:
    with pytest.raises(ParseError):
        parse_latex(source)


# --- unreadable notation is named, not just refused -------------------------------------------------
def test_a_prime_is_said_to_be_derivative_notation_read_elsewhere() -> None:
    with pytest.raises(ParseError, match=r"derivative notation.*variation.*differential equations"):
        parse_latex(r"f'(r) + 1")


def test_an_evaluation_bar_and_an_integral_are_named() -> None:
    with pytest.raises(ParseError, match="evaluation bar"):
        parse_latex(r"\left. x^2 \right|_{x=1}")
    with pytest.raises(ParseError, match=r"integral sign \(\\int\) is not read inside a formula"):
        parse_latex(r"\int_0^1 x \, dx")


def test_the_derivative_message_does_not_send_the_user_back_to_the_failing_tool_alone() -> None:
    with pytest.raises(ParseError) as caught:
        parse_latex(r"\frac{dx}{dy} + 1")
    text = str(caught.value)
    assert (
        "`variation`" in text
        and "differential equation tools" in text
        and "time_derivative" in text
    )


def test_ell_is_an_ordinary_letter() -> None:
    ell = sp.Symbol("ell")
    assert parse_latex(r"\ell^2 + \ell") == ell**2 + ell


# -- E and I are ordinary symbols in LaTeX (an energy, a current); the constants are commands ----------
def test_bare_e_and_i_are_plain_symbols_in_latex() -> None:
    from minerva_engine.latexprint import to_latex

    E, I_ = sp.Symbol("E"), sp.Symbol("I")
    assert parse_latex("E") == E and parse_latex("I") == I_
    assert parse_latex(r"\frac12 E^2") == E**2 / 2
    assert parse_latex("E_z") == sp.Symbol("E_z")
    assert parse_latex(r"I^2 R") == I_**2 * sp.Symbol("R")
    # the constants keep their commands and print so that they read back as themselves
    assert parse_latex(r"\exponentialE") is sp.E and parse_latex(r"\mathrm{e}") is sp.E
    assert parse_latex(r"\imaginaryI") is sp.I
    for expr in (E, sp.E, E + sp.E, I_ * E**2, sp.I):
        assert parse_latex(to_latex(expr)) == expr
    assert to_latex(sp.E) == r"\mathrm{e}" and to_latex(E) == "E"


def test_e_and_i_are_still_the_constants_in_text_syntax() -> None:
    assert parse_text("E") is sp.E and parse_text("I") is sp.I
    with pytest.raises(ParseError):
        parse_text("E(x)")


def test_an_applied_e_follows_the_rule_of_every_undeclared_name() -> None:
    E, t = sp.symbols("E t")
    assert parse_latex("E(t)") == E * t  # exactly as f(t) is f*t
    with pytest.raises(ParseError, match="declare"):
        parse_latex("E(t)", strict_calls=True)
    with pytest.raises(ParseError, match="ambiguous"):
        parse_latex("E(t)", reject_bare_symbol_calls=True)


def test_a_subscript_that_is_an_expression_is_a_typed_refusal() -> None:
    from minerva_engine.notation.models import InputCode

    for source in (r"a_{n+1}", r"a_{m+n}", r"x_{n-1} + 1"):
        with pytest.raises(ParseError) as caught:
            parse_latex(source)
        exc = caught.value
        # not recoverable by respelling, and no renamed symbol is offered: a_{mpn} would be unrelated to a_{m}
        assert exc.code is InputCode.INDEX_EXPRESSION_SUBSCRIPT and not exc.recoverable
        assert list(exc.suggestions) == ["solve_recurrence"] and "do not rename" in str(exc)
        assert list(exc.symbols) == [source.split(" ")[0]]
    # a plain multi-letter or numeric subscript is still a name
    assert parse_latex("a_{mn}") == sp.Symbol("a_mn") and parse_latex("a_{12}") == sp.Symbol("a_12")


def test_an_undeclared_name_with_several_arguments_is_a_typed_refusal() -> None:
    from minerva_engine.notation.models import InputCode

    with pytest.raises(ParseError) as caught:
        parse_latex(r"B(\alpha,\beta)")
    exc = caught.value
    assert (
        exc.code is InputCode.ARGUMENT_LIST_NOT_READ
        and exc.recoverable
        and list(exc.symbols) == ["B"]
    )
    assert next(iter(exc.suggestions)) == r"\operatorname{B}(\alpha, \beta)"
    assert "does not guess" in str(exc)
    with pytest.raises(ParseError) as other:
        parse_latex("f(x, y)")
    assert other.value.code is InputCode.ARGUMENT_LIST_NOT_READ
    assert r"\operatorname{B}(\alpha, \beta)" not in other.value.suggestions
    # the named forms are unchanged, and a single argument group is not a call with several arguments
    assert parse_latex(r"\operatorname{B}(a, b)") == sp.beta(*sp.symbols("a b"))
    assert parse_latex(r"x (y + z)") == sp.Symbol("x") * (sp.Symbol("y") + sp.Symbol("z"))


@pytest.mark.parametrize(
    "text, exact",
    [
        ("14.134725141734693790", sp.Rational(1413472514173469379, 10**17)),
        ("0.1", sp.Rational(1, 10)),
        ("1.5e-3", sp.Rational(3, 2000)),
        (".5", sp.Rational(1, 2)),
        ("2.", sp.Integer(2)),
        ("1_000.25", sp.Rational(4001, 4)),
    ],
)
def test_text_decimals_are_read_from_their_own_digits(text, exact):
    """A decimal keeps every digit written: Python's float keeps only about 17 (the 20-digit zeta zero lost three)."""
    assert parse_text(text) == exact


@pytest.mark.parametrize("name", ["E", "I"])
def test_declared_energy_or_current_is_never_silently_a_text_constant(name: str) -> None:
    from minerva_engine.notation.models import InputCode

    assumptions = {name: ["positive"]}
    with pytest.raises(ParseError) as caught:
        parse_text(f"2*{name}", assumptions)
    assert caught.value.code == InputCode.AMBIGUOUS_CONSTANT
    assert "latex" in str(caught.value) and caught.value.recoverable
    assert parse_latex(f"2{name}", assumptions) == 2 * sp.Symbol(name, positive=True)
    assert parse_text(f"{name}_0", assumptions) == sp.Symbol(f"{name}_0")


def test_lowercase_e_is_reserved_in_both_syntaxes() -> None:
    x = sp.Symbol("x")
    for parse in (parse_latex, parse_text):
        assert parse("e") is sp.E
        assert parse("e^x") == sp.exp(x)
        assert parse("x^e") == x**sp.E
        assert parse("e_1") == sp.Symbol("e_1")
        with pytest.raises(ParseError, match="Euler"):
            parse("e+x", {"e": ["positive"]})
    assert parse_latex(r"e^{-x}") == sp.exp(-x)
    assert parse_latex("i") == sp.Symbol("i")
    assert parse_text("energy") == sp.Symbol("energy")
    assert parse_text("1e-3") == sp.Rational(1, 1000)


@pytest.mark.parametrize(
    "latex", ["x^10", "2^10", "x^23", "x_10", "x^1.5", "\\sin^10 x", "\\log_10 x"]
)
def test_two_unbraced_digits_in_a_script_are_refused_not_split(latex: str) -> None:
    with pytest.raises(ParseError) as caught:
        parse_latex(latex)
    assert caught.value.code is InputCode.UNBRACED_DIGITS and caught.value.recoverable


def test_the_unambiguous_spellings_of_digit_scripts_are_still_read() -> None:
    assert parse_latex("x^{10}") == x**10 and parse_latex("x^2 3") == 3 * x**2
    assert parse_latex("10^5") == 100000 and parse_latex("\\frac12") == sp.Rational(1, 2)
    assert parse_latex("x_{10}") == sp.Symbol("x_10")


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("1e-3", sp.Rational(1, 1000)),
        ("-1.6E-19", -sp.Rational(16, 10**20)),
        ("+2.2e6", sp.Integer(2200000)),
        (".5e3", sp.Integer(500)),
    ],
)
def test_scientific_notation_is_an_exact_number_in_both_syntaxes(
    source: str, expected: sp.Expr
) -> None:
    assert parse_latex(source) == expected
    assert parse_text(source) == expected


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("2e", 2 * sp.E),
        ("2e^{x}", 2 * sp.exp(x)),
        ("3 e^{-x}", 3 * sp.exp(-x)),
        ("2 e - 3", 2 * sp.E - 3),
        ("x^2e-3", x**2 * sp.E - 3),  # the exponent is the one digit
        ("2ex", 2 * sp.E * x),
    ],
)
def test_eulers_number_after_a_digit_stays_eulers_number(source: str, expected: sp.Expr) -> None:
    assert parse_latex(source) == expected


@pytest.mark.parametrize("source", ["1e3 x", "0.5e-3 x", "x + 2E-3", r"\frac{1e-3}{x}"])
def test_scientific_notation_inside_a_formula_is_refused(source: str) -> None:
    with pytest.raises(ParseError) as caught:
        parse_latex(source)
    assert caught.value.code == InputCode.AMBIGUOUS_NOTATION
    assert all(parse_latex(s) is not None for s in caught.value.suggestions)


def test_an_exponent_of_astronomic_size_is_refused() -> None:
    with pytest.raises(LimitError):
        parse_latex("1e999999999")


@pytest.mark.parametrize(
    ("source", "together", "apart"),
    [
        (r"\cos\omega t", r"\cos(\omega t)", r"\cos(\omega) t"),
        (r"A\sin k x", r"\sin(kx)", r"\sin(k) x"),
        (r"\cos\pi t + 1", r"\cos(\pi t)", r"\cos(\pi) t"),
        (r"\cos\sqrt{k} t", r"\cos(\sqrt {k}t)", r"\cos(\sqrt {k}) t"),
        (r"\cos\theta\,r", r"\cos(\theta r)", r"\cos(\theta) r"),
        (r"\cos\omega (t)", r"\cos(\omega t)", r"\cos(\omega) t"),
        (r"\cos\omega\left(t\right)", r"\cos(\omega t)", r"\cos(\omega) t"),
    ],
)
def test_an_argument_without_brackets_is_refused_before_a_symbol(
    source: str, together: str, apart: str
) -> None:
    with pytest.raises(ParseError) as caught:
        parse_latex(source)
    assert caught.value.code == InputCode.AMBIGUOUS_NOTATION
    assert caught.value.suggestions == (together, apart)
    assert parse_latex(together) != parse_latex(apart)


def test_what_ends_an_argument_without_brackets() -> None:
    u, v, w = sp.symbols("theta phi r")
    dot = sp.Symbol("phi_dot")
    for source, expected in (
        (r"\cos\theta\sin\phi", sp.cos(u) * sp.sin(v)),
        (r"\cos\theta \cdot r", w * sp.cos(u)),
        (r"\cos\theta (r + 1)", (w + 1) * sp.cos(u)),
        (r"\cos\theta \frac{r}{2}", w * sp.cos(u) / 2),
        (r"\sin^2\theta\dot\phi^2", sp.sin(u) ** 2 * dot**2),
        (r"\sin x e^{-x}", sp.sin(x) * sp.exp(-x)),
        (r"r\cos\theta + 1", w * sp.cos(u) + 1),
    ):
        assert parse_latex(source) == expected, source


def test_the_root_of_one_digit_needs_no_braces() -> None:
    assert parse_latex(r"\sqrt2 x") == sp.sqrt(2) * x
    assert parse_latex(r"\sqrt[3]2") == sp.Integer(2) ** sp.Rational(1, 3)
    for source in (r"\sqrt12", r"\sqrt x"):
        with pytest.raises(ParseError):
            parse_latex(source)
