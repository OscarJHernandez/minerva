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


@pytest.mark.parametrize(
    ("text", "group"),
    [
        ("Six married couples sit down in random pairs of two people.", "statistics"),
        ("Twenty players are split at random into two teams of ten.", "statistics"),
        ("What is the expected number of empty boxes?", "statistics"),
        (
            "A belief network has rain R and sprinkler S as parents of wet grass W.",
            "statistics",
        ),
        ("In this Bayesian network, is R independent of S given W?", "statistics"),
        (r"Given $p(w=1 \mid r=1) = 0.9$ and p(r=1) = 0.2, update r.", "statistics"),
        ("P(D|+) if the test is 95% accurate?", "statistics"),
        ("X and Y have joint density 6xy^2 on the unit square", "statistics"),
        (r"Let $X \sim \mathrm{Bin}(n, p)$", "statistics"),
        (r"Let $Z\sim\mathcal{N}(0,1)$", "statistics"),
        ("X ~ Exp(2)", "statistics"),
        (r"Solve $a_n = 5a_{n-1} - 6a_{n-2} + 3^n$", "recurrence"),
        (r"$x_{k+1} = 2x_k + 1$, $x_0 = 1$", "recurrence"),
        ("f(n) = f(n-1) + n^2 with f(0) = 0", "recurrence"),
        ("Use an integrating factor", "ode"),
        ("Solve u'' + 9u = cos 3x", "ode"),
        ("Find r(t) from r' = -k r^2", "ode"),
    ],
)
def test_everyday_wordings_of_the_december_review_are_recognised(text: str, group: str) -> None:
    assert group in groups_in_text(text)


@pytest.mark.parametrize(
    ("text", "group"),
    [
        ("a couple of questions about integrals", "statistics"),
        ("the running time grows like $\\sim n \\log n$", "statistics"),
        (r"for large x, $f(x) \sim \exp(x)$", "statistics"),
        ("Show that |f(x)| = f(|x|) for even f", "statistics"),
        ("The energies are $E_n = \\hbar\\omega(n + 1/2)$", "recurrence"),
        ("The coefficients satisfy $c_n = b_n + b_{n-1}$", "recurrence"),
        ("H = -J s_i s_{i+1}", "recurrence"),
        # Two different indices: a relation between two sequences of labels, not a recurrence.
        ("$a_n = a_{m-1} + 1$", "recurrence"),
        ("$x_{k+1} = 2x_n$", "recurrence"),
        ("f(n) = f(m-1)", "recurrence"),
        ("Don't simplify it - just expand", "ode"),
    ],
)
def test_a_look_alike_does_not_load_the_group(text: str, group: str) -> None:
    assert group not in groups_in_text(text)
