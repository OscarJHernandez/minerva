"""A selected equation bounds both the input and the work requested on it."""

import pytest
from minerva_api.agent.equations import EquationTable
from minerva_api.agent.loop import TurnInfo
from minerva_api.agent.replay import ReplayLLM
from minerva_api.agent.selected_product import selected_product

from .test_equations import ctx, play  # noqa: F401


def products() -> EquationTable:
    table = EquationTable()
    for formula in (r"A=\prod_{j=1}^{3}\exp{(u_j)}", r"B=\prod_{k=1}^{4}\exp{(v_k)}"):
        table.number_for(formula, "yours", mode="user")
    return table


@pytest.mark.parametrize(
    "text",
    [
        "For Equation (1), turn the product of exponentials into one exponential with a sum over j. Keep my notation and stop there.",
        "Can we simplify this expression (1) I did not ask for extra notation",
        "Rewrite Eq. (1) as an exponential of a sum.",
        "Combine the exponents in Eq. (1)",
        "Can you simplify equation (1) by turning the product into a sum in my notation?",
        "Just collect the exponents from Eq. (1).",
    ],
)
def test_one_exact_reference(text):
    selection = selected_product([text], products().items)
    assert selection and selection.route and selection.route.arguments["latex"] == "@e1"


def test_scope_and_selection_expiry():
    eqs = products().items
    assert selected_product(["Use Eq. (1)", "Sum the exponents"], eqs).number == 1
    assert selected_product(["Use Eq. (1)", "Something else", "Sum the exponents"], eqs) is None
    rename = selected_product(["For Eq. (1), turn the product into a sum over i."], eqs)
    assert rename and rename.reply and not rename.route
    for request in ("Sum the exponents in Eq. (1) then differentiate", "Compare Eq. (1) with (2)"):
        assert selected_product([request], eqs) is None


@pytest.mark.parametrize(
    "text, phrase",
    [
        ("Yes, lets take Equation (1)", "What would you like"),
        ("Simplify this expression (3)", "cannot find equation (3)"),
    ],
)
def test_selection_or_absent_equation_stops_before_model(ctx, text, phrase):  # noqa: F811
    message = play(ReplayLLM([]), ctx, text, equations=products(), info=TurnInfo(routing=True))
    assert message["trace"] == []
    assert phrase in message["blocks"][0]["segments"][0]["value"]


def test_rewrite_of_one_selected_product_runs_once(ctx):  # noqa: F811
    message = play(
        ReplayLLM([]),
        ctx,
        "Rewrite Eq. (1) as an exponential of a sum.",
        equations=products(),
        info=TurnInfo(routing=True),
    )
    assert [(s["name"], s["status"]) for s in message["trace"]] == [("sums", "ok")]
    result = next(b["card"] for b in message["blocks"] if b["kind"] == "card")["data"]["result"]
    assert result["result_latex"].split("=")[0].strip() == "A"
    assert "u_" in result["result_latex"] and "v_" not in result["result_latex"]
    assert message["debug"]["llm_calls"] == []
