"""The selected-product route may compare only against its own checked iid-likelihood card."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from minerva_api.agent.equations import EquationTable, number_blocks
from minerva_api.agent.events import Block, Card, Segment
from minerva_api.agent.turn_context import turn_context

CHECKED_LIKELIHOOD = (
    r"\prod_{i=1}^{N} \frac{\exp\!\left[\frac{-Q_i}"
    r"{2\sigma_x^2\sigma_y^2(1-\rho^2)}\right]}"
    r"{2\pi\sigma_x\sigma_y\sqrt{1-\rho^2}}"
)
WRONG_LIKELIHOOD = (
    r"L(\mu_x,\mu_y,\sigma_x,\sigma_y,\rho\mid D)="
    r"\prod_{i=1}^{N} \frac{\exp\!\left[\frac{Q_i}"
    r"{2\sigma_x^2\sigma_y^2(1-\rho^2)}\right]}"
    r"{2\pi\sigma_x\sigma_y\sqrt{1-\rho^2}}"
)


class Stored:
    def __init__(self, role: str, content: dict[str, Any]) -> None:
        self.role = role
        self.content = content


def iid_card(*, likelihood: str = CHECKED_LIKELIHOOD, sample_size: str = "N") -> Card:
    return Card(
        id="mvn1",
        tool="multivariate_normal",
        type="multivariate_normal",
        title="Bivariate Normal",
        data={
            "request": {"action": "iid_likelihood", "sample_size": sample_size},
            "result": {
                "status": "ok",
                "action": "iid_likelihood",
                "likelihood_latex": likelihood,
                "log_likelihood_latex": r"\log L=-\sum_{i=1}^{N} Q_i",
                "conditions": [
                    {
                        "latex": r"N \in \mathbb{Z}_{>0}",
                        "established": False,
                        "how": "domain of the sample size",
                    }
                ],
                "checks": [
                    {
                        "kind": "iid_likelihood",
                        "passed": True,
                        "points_checked": 4,
                        "points_agreed": 4,
                    }
                ],
            },
        },
    )


def stored_turn(
    *,
    formula: str = WRONG_LIKELIHOOD,
    cards: list[Card] | None = None,
    put_card_in_same_turn: bool = True,
) -> tuple[list[Stored], int]:
    card_blocks = [
        Block(kind="card", card=c) for c in (cards if cards is not None else [iid_card()])
    ]
    formula_block = Block(
        kind="text",
        segments=[Segment(type="display_math", value=formula, status="unchecked")],
    )
    table = EquationTable()
    blocks = [*card_blocks, formula_block] if put_card_in_same_turn else [formula_block]
    number_blocks(blocks, table)
    content = {
        "text": formula,
        "trace": [],
        "blocks": [b.model_dump(mode="json") for b in blocks],
    }
    previous: list[Stored] = [Stored("assistant", content)]
    if not put_card_in_same_turn:
        other = Stored(
            "assistant",
            {
                "text": "",
                "trace": [],
                "blocks": [b.model_dump(mode="json") for b in card_blocks],
            },
        )
        previous = [other, *previous]
        # Re-number in conversation order: the comparison card must precede the selected formula.
        table = EquationTable()
        for block in [*card_blocks, formula_block]:
            number_blocks([block], table)
        content["blocks"] = [formula_block.model_dump(mode="json")]
        previous[-1] = Stored("assistant", content)
    selected_number = formula_block.segments[0].number
    assert selected_number is not None
    return previous, selected_number


def test_selected_model_likelihood_gets_only_its_same_turn_checked_comparison() -> None:
    previous, number = stored_turn()
    turn = turn_context(previous, f"Simplify equation ({number})")
    assert turn.shown_references[0]["number"] == number
    assert turn.selected_comparisons == {number: CHECKED_LIKELIHOOD}
    assert turn.selected_sample_sizes == {number: "N"}

    target = SimpleNamespace(selected_comparisons={}, selected_sample_sizes={})
    turn.apply_to(target)  # type: ignore[arg-type]
    assert target.selected_comparisons == {number: CHECKED_LIKELIHOOD}
    assert target.selected_sample_sizes == {number: "N"}


def test_non_likelihood_symbol_does_not_get_automatic_sign_comparison() -> None:
    previous, number = stored_turn(formula=WRONG_LIKELIHOOD.replace("L(", "G(", 1))
    turn = turn_context(previous, f"Simplify equation ({number})")
    assert turn.selected_comparisons == {}
    assert turn.selected_sample_sizes == {}


def test_selected_formula_needs_a_unique_checked_card_in_the_same_message() -> None:
    previous, number = stored_turn(
        cards=[iid_card(), iid_card(likelihood=r"\prod_{i=1}^{N} h_i", sample_size="n")]
    )
    turn = turn_context(previous, f"Simplify equation ({number})")
    assert turn.selected_comparisons == {}
    assert turn.selected_sample_sizes == {}

    previous, number = stored_turn(put_card_in_same_turn=False)
    turn = turn_context(previous, f"Simplify equation ({number})")
    assert turn.selected_comparisons == {}
    assert turn.selected_sample_sizes == {}


def test_prior_bare_equation_selection_carries_internal_comparison_without_phantom_reference() -> (
    None
):
    previous, number = stored_turn()
    previous.extend(
        [
            Stored("user", {"text": f"Use Eq. ({number})"}),
            Stored("assistant", {"text": f"What would you like to do with equation ({number})?"}),
        ]
    )
    turn = turn_context(previous, "Sum the exponents")
    assert turn.shown_references == []
    assert turn.selected_comparisons == {number: CHECKED_LIKELIHOOD}
    assert turn.selected_sample_sizes == {number: "N"}
    assert "equation" not in turn.history[-1]["content"].lower()


def test_numeric_sample_size_is_not_replayed_as_a_symbolic_assumption() -> None:
    previous, number = stored_turn(cards=[iid_card(sample_size="3")])
    turn = turn_context(previous, f"Simplify equation ({number})")
    assert turn.selected_sample_sizes == {}
