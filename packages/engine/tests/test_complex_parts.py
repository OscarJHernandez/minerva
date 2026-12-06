"""Real and imaginary parts (`\\Re`, `\\Im`, `\\operatorname{Re}`, text `re`, `im`, `conjugate`).

The parsers build the parts unevaluated and `complex_parts.resolve` writes them out, checked, before any operation
runs. With x, y declared real, Re and Im of a polynomial in x + iy become explicit real polynomials, so their partial
derivatives are ordinary verified derivatives (the Cauchy-Riemann equations hold between them); with a symbol that
may be complex, a derivative of a part stays `unsupported`.
"""

from __future__ import annotations

import pytest
import sympy as sp
from minerva_engine import Engine, ExpressionInput, Status, complex_parts
from minerva_engine.claims import ClaimChecker
from minerva_engine.differentiate import DiffVariable
from minerva_engine.errors import LimitError, MinervaMathError, ParseError, UnsupportedInput
from minerva_engine.latexparse import parse_latex
from minerva_engine.latexprint import to_latex
from minerva_engine.models import Limits
from minerva_engine.notation.models import Normalization, NormalizationKind
from minerva_engine.textparse import parse_text

REAL = {"x": ["real"], "y": ["real"]}
x, y = sp.symbols("x y", real=True)
u, z = sp.symbols("u z")
# The tutoring problem: f(z) = (1 + 2i) z^2 + (3 - i) z with z = x + iy.
F = r"(1+2\mathrm{i})(x+\mathrm{i}y)^2+(3-\mathrm{i})(x+\mathrm{i}y)"
U = x**2 - 4 * x * y + 3 * x - y**2 + y
V = 2 * x**2 + 2 * x * y - x - 2 * y**2 + 3 * y


# --- reading ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "source",
    [
        rf"\Re\left({F}\right)",
        rf"\operatorname{{Re}}\left({F}\right)",
        rf"\operatorname{{Re}}({F})",
    ],
)
def test_the_real_part_of_a_polynomial_in_x_plus_iy_is_written_out(source: str) -> None:
    changes: list[Normalization] = []
    assert sp.expand(parse_latex(source, REAL, normalizations=changes) - U) == 0
    [change] = changes
    assert change.kind is NormalizationKind.COMPLEX_PARTS
    assert change.source.startswith(r"\operatorname{Re}")
    assert "declared real" in change.note


@pytest.mark.parametrize(
    "source", [rf"\Im\left({F}\right)", rf"\operatorname{{Im}}\left({F}\right)"]
)
def test_the_imaginary_part_is_written_out(source: str) -> None:
    assert sp.expand(parse_latex(source, REAL) - V) == 0


def test_text_syntax_reads_re_im_and_conjugate() -> None:
    f = "(1+2*I)*(x+I*y)^2 + (3-I)*(x+I*y)"
    assert sp.expand(parse_text(f"re({f})", REAL) - U) == 0
    assert sp.expand(parse_text(f"im({f})", REAL) - V) == 0
    assert parse_text("conjugate(x + I*y)", REAL) == x - sp.I * y


def test_re_and_im_without_an_argument_stay_names() -> None:
    """Only the call is the function: `re` and `im` keep meaning a symbol, as before."""
    assert parse_text("re*x + im") == sp.Symbol("re") * sp.Symbol("x") + sp.Symbol("im")


def test_parts_of_a_symbol_that_may_be_complex_stay() -> None:
    """Nothing is assumed real: Re(u) of an undeclared u is re(u), and no change is reported for it."""
    changes: list[Normalization] = []
    assert parse_latex(r"\Re(u) + \Im(u)", normalizations=changes) == sp.re(u) + sp.im(u)
    assert changes == []
    mixed: list[Normalization] = []
    assert parse_text("re(x + I*u)", REAL, normalizations=mixed) == x - sp.im(u)
    assert "u is not declared real" in mixed[0].note


@pytest.mark.parametrize(
    ("source", "words"),
    [
        (r"\bar{z}", "ambiguous"),
        (r"\overline{z}", "ambiguous"),
        (r"\mathrm{Re}(z)", r"\operatorname{Re}"),
        (r"\Re^2(z)", "brackets"),
        (r"Re(z)", r"\operatorname{Re}"),
        (r"2 Im(z)", r"\operatorname{Im}"),
    ],
)
def test_ambiguous_or_misspelt_forms_are_refused_with_the_fix(source: str, words: str) -> None:
    with pytest.raises(ParseError, match=None) as caught:
        parse_latex(source)
    assert words in str(caught.value)


# --- printing ----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "expr",
    [
        sp.re(u),
        sp.im(u) ** 2,
        3 * sp.re(u) * sp.im(u + 1),
        sp.im(sp.exp(u) / u) + sp.re(sp.sin(u)),
        sp.re(u) / (1 + sp.im(z)),
    ],
)
def test_re_and_im_print_as_operatorname_and_read_back(expr: sp.Expr) -> None:
    latex = to_latex(expr)
    assert r"\operatorname{re}" not in latex
    assert r"\operatorname{Re}" in latex or r"\operatorname{Im}" in latex
    assert parse_latex(latex) == expr


def test_conjugate_reads_back_in_text_syntax() -> None:
    expr = sp.conjugate(u) * u + sp.conjugate(z)
    assert parse_text(str(expr)) == expr


# --- the rewrite is checked ---------------------------------------------------------------------------------------
def _written(kind: type[sp.Function]) -> sp.Expr:
    f = (1 + 2 * sp.I) * (x + sp.I * y) ** 2 + (3 - sp.I) * (x + sp.I * y)
    return kind(f, evaluate=False)


def test_the_rewrite_agrees_with_the_written_form() -> None:
    assert complex_parts.check_rewrite(_written(sp.re), U)[0]
    assert complex_parts.check_rewrite(_written(sp.im), V)[0]


@pytest.mark.parametrize(
    "twin",
    [
        V.subs(y, -y),  # Im with the sign of y flipped
        -V,  # the sign of the whole imaginary part
        V + 2 * x * y,  # a dropped cross term
        V * (1 + sp.Rational(1, 10**6)),  # off by 1e-6
        U,  # the real part where the imaginary one was asked for
    ],
)
def test_a_wrong_twin_of_the_imaginary_part_is_rejected(twin: sp.Expr) -> None:
    assert not complex_parts.check_rewrite(_written(sp.im), twin)[0]


def test_a_wrong_rewrite_is_refused_not_used(monkeypatch: pytest.MonkeyPatch) -> None:
    """If SymPy's evaluation were wrong, the parser refuses instead of computing with it."""
    monkeypatch.setattr(complex_parts, "_evaluate", lambda expr: -V)
    with pytest.raises(UnsupportedInput, match="could not be written out"):
        parse_latex(rf"\Im\left({F}\right)", REAL)


# --- operations ----------------------------------------------------------------------------------------------------
def _derivative(engine: Engine, source: str, variable: str, **assumptions: list[str]) -> sp.Expr:
    result = engine.differentiate(
        ExpressionInput(input=source, assumptions=assumptions or REAL),
        [DiffVariable(name=variable)],
    )
    assert result.status is Status.OK, result.message
    assert result.verification is not None and result.verification.passed
    assert result.result_latex is not None
    return parse_latex(result.result_latex, REAL)


def test_partial_derivatives_of_re_and_im_satisfy_cauchy_riemann(engine: Engine) -> None:
    re_f, im_f = rf"\operatorname{{Re}}\left({F}\right)", rf"\operatorname{{Im}}\left({F}\right)"
    u_x, u_y = _derivative(engine, re_f, "x"), _derivative(engine, re_f, "y")
    v_x, v_y = _derivative(engine, im_f, "x"), _derivative(engine, im_f, "y")
    assert sp.expand(u_x - (2 * x - 4 * y + 3)) == 0
    assert sp.expand(u_y - (-4 * x - 2 * y + 1)) == 0
    assert sp.expand(v_x - (4 * x + 2 * y - 1)) == 0
    assert sp.expand(v_y - (2 * x - 4 * y + 3)) == 0
    assert sp.expand(u_x - v_y) == 0
    assert sp.expand(u_y + v_x) == 0


def test_the_rewrite_is_shown_on_the_derivative(engine: Engine) -> None:
    result = engine.differentiate(
        ExpressionInput(input=rf"\Re\left({F}\right)", assumptions=REAL), [DiffVariable(name="x")]
    )
    assert result.reading is not None
    [change] = result.reading.normalizations
    assert change.kind is NormalizationKind.COMPLEX_PARTS
    assert "declared real" in change.describe()


@pytest.mark.parametrize(
    ("source", "variable", "assumptions"),
    [
        (r"\Re(z^2)", "z", {}),
        (r"\Im(z)", "z", {}),
        (r"\operatorname{Re}\left(x + \mathrm{i} u\right)", "u", {"x": ["real"]}),
        ("conjugate(z)*z", "z", {}),
    ],
)
def test_a_part_of_a_complex_variable_has_no_derivative(
    engine: Engine, source: str, variable: str, assumptions: dict[str, list[str]]
) -> None:
    fmt = "text" if "conjugate" in source else "latex"
    result = engine.differentiate(
        ExpressionInput(input=source, format=fmt, assumptions=assumptions),
        [DiffVariable(name=variable)],
    )
    assert result.status is Status.UNSUPPORTED
    assert result.result_latex is None


def test_a_real_variable_next_to_a_complex_part_is_still_differentiated(engine: Engine) -> None:
    """d/dx of x Im(u) with x real is Im(u): a partial derivative, verified, that keeps the part of u."""
    result = engine.differentiate(
        ExpressionInput(input=r"x \Im(u)", assumptions={"x": ["real"]}), [DiffVariable(name="x")]
    )
    assert result.status is Status.OK
    assert result.result_latex == r"\operatorname{Im}\left(u\right)"


def test_simplify_reports_the_rewrite(engine: Engine) -> None:
    result = engine.simplify(
        ExpressionInput(input=rf"\Re\left({F}\right) - \Im\left({F}\right)", assumptions=REAL)
    )
    assert result.status in (Status.OK, Status.UNCHANGED)
    assert result.result_latex is not None
    assert sp.expand(parse_latex(result.result_latex, REAL) - (U - V)) == 0
    assert result.reading is not None and result.reading.normalizations


def test_solve_works_on_the_written_out_part(engine: Engine) -> None:
    report = engine.solve(
        r"\operatorname{Re}\left((x+\mathrm{i})^2\right) = 0", "x", {"x": ["real"]}
    )
    assert report.status is Status.OK
    assert sorted(r.exact_latex for r in report.roots) == ["-1", "1"]
    assert report.reading is not None and report.reading.normalizations


def test_check_identity_on_parts(engine: Engine) -> None:
    good = engine.check_identity(rf"\Im\left({F}\right) = 2x^2 + 2xy - x - 2y^2 + 3y", REAL)
    assert good.status is Status.OK and good.verdict == "proved_equal"
    assert good.reading is not None
    wrong = engine.check_identity(rf"\Im\left({F}\right) = 2x^2 - 2xy - x - 2y^2 + 3y", REAL)
    assert wrong.verdict == "not_identity"


def test_claims_read_re_and_im_in_prose_as_parts_not_products() -> None:
    checker = ClaimChecker(REAL, Limits(), frozenset())
    holds = checker.check(rf"\operatorname{{Re}}\left({F}\right) = x^2 - 4xy + 3x - y^2 + y")
    assert holds.status == "holds"
    assert checker.check(r"\Re\left((x+\mathrm{i}y)^2\right) = x^2 - y^2").status == "holds"
    wrong = checker.check(r"\Im\left((x+\mathrm{i}y)^2\right) = -2xy")
    assert wrong.status not in ("holds", "supported")


# --- hostile inputs ------------------------------------------------------------------------------------------------
def test_deeply_nested_parts_are_stopped() -> None:
    source = r"\Re(" * 300 + "x" + ")" * 300
    with pytest.raises(MinervaMathError):
        parse_latex(source, REAL)
    with pytest.raises(MinervaMathError):
        parse_text("re(" * 300 + "x" + ")" * 300, REAL)


def test_a_huge_power_is_refused_before_it_is_expanded() -> None:
    with pytest.raises(LimitError):
        parse_latex(r"\Re\left((x+\mathrm{i}y)^{5000}\right)", REAL)


def test_hostile_input_through_the_sandbox_does_not_crash(engine: Engine) -> None:
    result = engine.simplify(
        ExpressionInput(input=r"\Im(" * 100 + "x" + ")" * 100, assumptions=REAL)
    )
    assert result.status in (Status.RESOURCE_LIMIT, Status.PARSE_ERROR)
