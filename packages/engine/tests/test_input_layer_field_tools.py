"""Input-layer defects of the field tools found by live QA: `lambda`, Greek-pi subscripts, typed refusals."""

import pytest
import sympy as sp
from minerva_engine.four_vectors import FourVectorsInput, four_vectors
from minerva_engine.latexparse import parse_latex
from minerva_engine.notation.models import InputCode
from minerva_engine.quantum.common import read_scalar, scalar_symbols
from minerva_engine.quantum.operators import QuantumOperatorsInput, quantum_operators
from minerva_engine.quantum.wkb import WkbInput, wkb
from minerva_engine.stats.markov import MarkovInput, markov_chain
from minerva_engine.stats.models import StatModelInput
from minerva_engine.stats.statmodel import stat_model
from minerva_engine.stats.transform import op_random_variable_transform
from minerva_engine.testing import budget_limits
from minerva_engine.textparse import parse_text


def test_lambda_is_a_plain_symbol_in_text_syntax() -> None:
    expr = parse_text("lambda*x^2 + 1")
    assert {s.name for s in expr.free_symbols} == {"lambda", "x"}
    assert parse_text("2*lambda") == 2 * sp.Symbol("lambda")


def test_lambda_is_not_executed() -> None:
    # a real lambda expression is still refused, never evaluated
    with pytest.raises(Exception):  # noqa: B017
        parse_text("(lambda: __import__('os').system('true'))()")
    with pytest.raises(Exception):  # noqa: B017
        parse_text("lambda(x)")  # a call of the keyword is not a symbol


def test_other_keywords_are_names_but_operators_stay_syntax() -> None:
    assert {s.name for s in parse_text("class + def").free_symbols} == {"class", "def"}
    with pytest.raises(Exception):  # noqa: B017
        parse_text("x if y else z")


@pytest.mark.parametrize("source", [r"m_\pi", r"m_{\pi}"])
def test_a_pi_subscript_is_one_symbol(source: str) -> None:
    expr = parse_latex(source)
    assert expr == sp.Symbol("m_pi")
    assert parse_latex(r"m_\pi^2") == sp.Symbol("m_pi") ** 2


def test_wkb_card_uses_one_symbol_for_m_pi() -> None:
    out = wkb(
        WkbInput(
            action="quantization",
            potential=r"\frac{1}{2} m_\pi \omega^2 x^2",
            symbols=["m_pi", "omega"],
            mass="m_pi",
            hbar="hbar",
            hard_walls=0,
            levels=[0],
        )
    )
    assert out.status.value == "ok"
    quartic = wkb(
        WkbInput(
            action="quantization",
            potential="k*x^4",
            symbols=["k", "m_pi"],
            mass="m_pi",
            hbar="hbar",
            hard_walls=0,
            levels=[1],
        )
    )
    assert quartic.status.value == "ok", quartic.message
    assert r"m_{\pi}" in " ".join(r.latex for r in quartic.rows)
    assert "mpi" not in " ".join(row.latex for row in out.rows).replace(" ", "")


def test_wkb_refuses_a_juxtaposed_name_in_latex_with_a_typed_code() -> None:
    out = wkb(
        WkbInput(
            action="quantization",
            potential=r"\frac{1}{2} mpi \omega^2 x^2",
            symbols=["mpi", "omega"],
            mass="mpi",
            hbar="hbar",
            hard_walls=0,
            levels=[0],
        )
    )
    assert out.status.value == "parse_error"
    assert out.diagnostic is not None
    assert out.diagnostic.code is InputCode.AMBIGUOUS_NOTATION
    assert out.diagnostic.symbols == ["mpi"]


def _wkb(**changes: object) -> WkbInput:
    base: dict[str, object] = {
        "action": "quantization",
        "potential": "x^2",
        "symbols": [],
        "mass": "1",
        "hbar": "1",
        "hard_walls": 0,
        "levels": [0],
    }
    return WkbInput(**{**base, **changes})  # type: ignore[arg-type]


def test_e_is_eulers_constant_in_both_potential_syntaxes() -> None:
    for fmt, potential in (("latex", r"e x^2"), ("text", "e*x^2")):
        out = wkb(_wkb(potential=potential, format=fmt))
        assert out.status.value == "ok", out.message
        assert out.diagnostic is None


def test_different_wkb_refusals_have_different_signatures() -> None:
    first = wkb(_wkb(potential="q*x^2", symbols=[]))
    second = wkb(_wkb(potential="r*x^2", symbols=[]))
    assert first.diagnostic is not None and second.diagnostic is not None
    assert first.diagnostic.code is InputCode.UNDECLARED_SYMBOL
    assert (first.diagnostic.code, first.diagnostic.symbols) != (
        second.diagnostic.code,
        second.diagnostic.symbols,
    )


def test_a_backslash_in_a_text_only_field_does_not_ask_for_a_format() -> None:
    out = wkb(_wkb(hbar=r"\hbar"))
    assert out.status.value == "parse_error"
    assert "format latex" not in out.message
    assert out.diagnostic is not None and out.diagnostic.field == "hbar"
    transform = op_random_variable_transform(
        {
            "input": {
                "action": "change_of_variables",
                "density": r"\frac{1}{2} x",
                "variable": "x",
                "support": ["0", "1"],
                "transform": ["x^2"],
                "outputs": ["y"],
            }
        }
    )
    assert transform["status"] == "parse_error"
    assert "format latex" not in transform["message"]
    assert transform["diagnostic"]["code"] == "latex_in_text"


def test_e_in_a_density_is_eulers_constant() -> None:
    out = op_random_variable_transform(
        {
            "input": {
                "action": "change_of_variables",
                "density": "e^(-x)",
                "variable": "x",
                "support": ["0", "oo"],
                "transform": ["x^2"],
                "outputs": ["y"],
            }
        }
    )
    assert out["status"] == "ok", out


def test_quantum_operators_refusals_are_typed_and_distinct() -> None:
    def refused(first: str) -> tuple[object, ...]:
        out = quantum_operators(
            QuantumOperatorsInput(
                action="commutator", relation="canonical", first=first, second="p"
            )
        )
        assert out.diagnostic is not None, first
        return (out.diagnostic.code, tuple(out.diagnostic.symbols))

    assert refused("q*x") != refused("w*x")
    out = quantum_operators(
        QuantumOperatorsInput(action="commutator", relation="canonical", first="e*x", second="p")
    )
    assert out.status.value == "ok", out.message


def test_operator_scalar_exponentials_use_eulers_constant() -> None:
    scalars = scalar_symbols(["g"])
    assert read_scalar("e^(-g)", scalars) == sp.exp(-scalars["g"])
    assert read_scalar("e^2", scalars) == sp.exp(2)
    refused = quantum_operators(
        QuantumOperatorsInput(
            action="commutator", relation="canonical", first="x", second="p", scalars=["e"]
        )
    )
    assert refused.status.value == "parse_error"


def test_four_vectors_and_markov_refusals_are_typed() -> None:
    out = four_vectors(
        FourVectorsInput(action="boost", signature="+---", velocity=["0", "0", r"\beta"]),
        budget_limits(),
    )
    assert out.status.value == "parse_error"
    assert out.diagnostic is not None
    assert "format latex" not in out.message
    missing = four_vectors(
        FourVectorsInput(action="boost", velocity=["0", "0", "1/2"]), budget_limits()
    )
    assert missing.diagnostic is not None
    assert missing.diagnostic.code is InputCode.MISSING_ARGUMENT
    assert missing.diagnostic.symbols == ["signature"]

    def chain(matrix: list[list[str]]) -> tuple[object, ...]:
        out = markov_chain(
            MarkovInput(
                action="classify",
                time="discrete",
                states=["a", "b"],
                matrix=matrix,  # type: ignore[arg-type]
            ),
            budget_limits(),
        )
        assert out.status.value == "parse_error", out.message
        assert out.diagnostic is not None
        return (out.diagnostic.code, tuple(out.diagnostic.symbols))

    assert chain([["x", "1"], ["1", "0"]]) != chain([["y", "1"], ["1", "0"]])


def test_statistical_model_refusals_are_typed_and_distinct() -> None:
    def refused(family: str) -> tuple[object, ...]:
        out = stat_model(StatModelInput(family=family, action="moments"), budget_limits())
        assert out.diagnostic is not None, out.message
        return (out.diagnostic.code, tuple(out.diagnostic.symbols))

    assert refused("zipf") != refused("pareto")
