"""Cross-check handbook conditions against the actual statistical engine."""

import pytest
from minerva_engine import Engine, StatModelInput, Status
from minerva_knowledge import KnowledgeBase


@pytest.mark.parametrize("data", [["2"], ["3", "3"], ["1", "3"]])
def test_gaussian_variance_needs_nonconstant_data(
    kb: KnowledgeBase, engine: Engine, data: list[str]
) -> None:
    entry = kb.get("ml.gaussian_mle")
    assert entry and "two distinct observed values" in entry.validity
    result = engine.statistical_model(
        StatModelInput(
            family="normal",
            parametrization="variance",
            observation="x",
            data=data,
            iid=True,
            estimate=["mu", "v"],
            action="mle",
        )
    )
    if len(set(data)) == 1:
        assert result.status == Status.CONDITIONS_NOT_SATISFIED and not result.estimates
    else:
        assert result.status == Status.OK and len(result.estimates) == 2
