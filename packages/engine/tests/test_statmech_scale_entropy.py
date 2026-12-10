"""Canonical common-scale paths against explicit finite spectra and wrong twins."""

import math

import pytest
import sympy as sp
from minerva_engine import Limits, StatMechInput
from minerva_engine.statmech import scale_entropy
from minerva_engine.statmech.operation import statmech


def run(
    energies: tuple[str, ...] = ("7", "7 + a", "7 + 3*a"),
    degeneracies: tuple[str, ...] = ("2", "3", "1"),
    *,
    parameters: tuple[str, ...] = ("a",),
    assumptions: dict[str, list[str]] | None = None,
):
    return statmech(
        StatMechInput(
            action="scale_entropy",
            energy_scale="a",
            temperature="T",
            parameters=list(parameters),
            assumptions=assumptions if assumptions is not None else {"a": ["positive"]},
            system={
                "kind": "levels",
                "levels": [
                    {"energy": energy, "degeneracy": degeneracy}
                    for energy, degeneracy in zip(energies, degeneracies, strict=True)
                ],
            },
        ),
        Limits(timeout_seconds=10),
    )


def test_unequal_degeneracies_distinguish_the_two_zero_scale_paths() -> None:
    result = run()
    assert result.status == "ok" and result.verification.passed
    assert [row.fixed_temperature_zero_scale_latex for row in result.level_probabilities] == [
        r"\frac{1}{3}",
        r"\frac{1}{2}",
        r"\frac{1}{6}",
    ]
    assert [row.energy_latex for row in result.level_probabilities] == ["7", "a + 7", "3 a + 7"]
    ratio = next(q for q in result.quantities if q.name == "fixed_entropy_scale_ratio")
    assert ratio.text.startswith("T_f/T_i = a_f/a_i")
    assert len(ratio.checks) == 4 and all(c.passed for c in ratio.checks)
    symbols = {name: sp.Symbol(name) for name in ("a", "T", "k_B")}
    weights = [2, 3 * math.exp(-0.5), math.exp(-1.5)]
    for row, weight in zip(result.level_probabilities, weights, strict=True):
        expr = sp.sympify(row.probability_text, locals=symbols)
        assert float(expr.subs({"a": 1, "T": 2, "k_B": 1})) == pytest.approx(weight / sum(weights))
    zero_entropy = next(
        q for q in result.quantities if q.name == "fixed_temperature_zero_scale_entropy"
    )
    assert zero_entropy.text == "k_B*log(6)"


def test_symmetric_spectrum_entropy_and_strict_slope() -> None:
    result = run(
        ("-mu*a", "mu*a"),
        ("1", "1"),
        parameters=("a", "mu"),
        assumptions={"a": ["positive"], "mu": ["positive"]},
    )
    assert result.status == "ok"
    entropy = next(q for q in result.quantities if q.name == "S")
    symbols = {name: sp.Symbol(name) for name in ("a", "T", "k_B", "mu")}
    value = sp.sympify(entropy.text, locals=symbols).subs({"a": 4, "mu": 3, "T": 6, "k_B": 1})
    assert float(value) == pytest.approx(math.log(2 * math.cosh(2)) - 2 * math.tanh(2))
    assert any("entropy slope" in c.subject and c.passed for c in entropy.checks)


def test_common_nonlinear_offset_cancels_but_must_be_finite_at_zero() -> None:
    shifted = run(("a**2", "a**2+a", "a**2+3*a"))
    assert shifted.status == "ok" and shifted.verification.passed
    unshifted = run(("0", "a", "3*a"))
    assert [row.probability_text for row in shifted.level_probabilities] == [
        row.probability_text for row in unshifted.level_probabilities
    ]
    singular = run(("1/a", "1/a+a", "1/a+3*a"))
    assert singular.reason == "unsupported_system" and not singular.quantities


@pytest.mark.parametrize(
    ("energies", "reason"),
    [
        (("a", "a", "a"), "assumptions_insufficient"),
        (("1+a", "2+a", "3-a"), "unsupported_system"),
        (("a", "a**2", "-a"), "unsupported_system"),
    ],
)
def test_non_scaling_spectra_do_not_get_an_isentropic_temperature_ratio(energies, reason) -> None:
    result = run(energies)
    assert result.reason == reason and result.quantities == [] and result.level_probabilities == []


def test_scale_must_be_continuous_and_positive() -> None:
    for assumption in (["real"], ["positive", "integer"]):
        result = run(assumptions={"a": assumption})
        assert result.reason == "assumptions_insufficient" and not result.quantities


def test_a_symbolic_gap_must_provably_be_nonzero() -> None:
    result = run(
        ("0", "mu*a"),
        ("1", "1"),
        parameters=("a", "mu"),
        assumptions={"a": ["positive"], "mu": ["real"]},
    )
    assert result.reason == "assumptions_insufficient" and not result.level_probabilities


def test_scale_name_uses_the_same_parser_as_the_declared_parameters() -> None:
    request = StatMechInput(
        format="latex",
        beta=r"\beta",
        action="scale_entropy",
        energy_scale=r"\lambda",
        parameters=[r"\lambda"],
        assumptions={"lambda": ["positive"]},
        system={"kind": "levels", "levels": [{"energy": "0"}, {"energy": r"2\lambda"}]},
    )
    result = statmech(request, Limits(timeout_seconds=10))
    assert result.status == "ok" and result.verification.passed


def test_scale_dependent_degeneracy_cannot_be_treated_as_fixed() -> None:
    result = run(("0", "2*a"), ("1+floor(a)", "2"))
    assert result.reason == "unsupported_system" and not result.quantities
    assert "degeneracies must be independent" in result.message


def test_fixed_temperature_transition_cannot_pass_as_fixed_entropy(monkeypatch) -> None:
    monkeypatch.setattr(
        scale_entropy, "_halved", lambda p, _problem, scale: {**p, scale: p[scale] / 2}
    )
    result = run()
    assert result.status == "not_verified" and result.reason == "verification_failed"
    assert not result.quantities and not result.level_probabilities
