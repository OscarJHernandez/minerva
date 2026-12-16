"""Group keywords that live QA found missing or too broad (stats, physics and quantum round, Dec 2026)."""

from __future__ import annotations

import pytest
from minerva_api.agent.toolsets import groups_in_text


@pytest.mark.parametrize(
    ("text", "group"),
    [
        ("Find the density of a lognormal variable", "statistics"),
        ("What is the mean of a Weibull distribution?", "statistics"),
        ("Threshold beam energy for p p -> p p pi0 on a fixed target", "relativity"),
        ("A fixed-target collision at 10 GeV", "relativity"),
        ("compute the Poisson bracket of L_x and L_y", "hamiltonian"),
    ],
)
def test_the_group_is_loaded(text: str, group: str) -> None:
    assert group in groups_in_text(text)


def test_a_poisson_bracket_loads_neither_vector_calculus_nor_statistics() -> None:
    groups = groups_in_text("compute the Poisson bracket of L_x and L_y")
    assert "vector" not in groups and "statistics" not in groups
    # the Poisson equation and the Poisson distribution still load theirs
    assert "vector" in groups_in_text("Solve the Poisson equation in a sphere")
    assert "statistics" in groups_in_text("X is Poisson with mean 3")
