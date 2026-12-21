"""Two-body lab ranges against independent hand-calculated cases."""

import pytest
from minerva_engine import NumericInput, Status
from minerva_engine.numeric import decay
from minerva_engine.numeric.compute import numeric
from minerva_engine.testing import budget_limits


def run(
    mass: str,
    target: str,
    other: str,
    momentum: str,
):
    return numeric(
        NumericInput(
            action="two_body_decay",
            values=dict(
                zip(
                    ("parent_mass", "daughter_mass", "other_mass", "parent_momentum"),
                    (mass, target, other, momentum),
                    strict=True,
                )
            ),
        ),
        budget_limits(),
    )


def test_unequal_masses_forward_for_both_lab_endpoints() -> None:
    # Parent lab four-momentum (13, 0, 0, 12). In its rest frame the
    # (massive, massless) daughters have energies 17/5 and 8/5, and p*=8/5.
    result = run("5", "3", "0", "12")
    assert result.status is Status.OK
    assert {v.key: v.exact_text for v in result.values} == {
        "energy_min": "5",
        "energy_max": "317/25",
        "longitudinal_min": "4",
        "longitudinal_max": "308/25",
        "transverse_min": "0",
        "transverse_max": "8/5",
        "rest_energy": "17/5",
        "rest_momentum": "8/5",
        "boost_beta": "12/13",
        "boost_gamma": "13/5",
    }
    assert result.directions == {"longitudinal_min": "forward", "longitudinal_max": "forward"}
    assert result.check is not None and result.check.passed


def test_selecting_the_massless_daughter_changes_the_report() -> None:
    result = run("5", "0", "3", "12")
    assert result.status is Status.OK
    values = {row.key: row.exact_text for row in result.values}
    assert values["longitudinal_min"] == "-8/25"
    assert values["energy_min"] == "8/25"
    assert values["longitudinal_max"] == values["energy_max"] == "8"
    assert result.directions == {"longitudinal_min": "backward", "longitudinal_max": "forward"}


def test_lab_stationary_endpoint_is_zero() -> None:
    # The boost speed 8/17 equals the massive daughter's rest-frame speed.
    result = run("5", "3", "0", "8/3")
    assert result.status is Status.OK
    values = {row.key: row.exact_text for row in result.values}
    assert values["energy_min"] == "3" and values["longitudinal_min"] == "0"
    assert result.directions["longitudinal_min"] == "zero"


def test_parent_at_rest_and_at_threshold() -> None:
    result = run("5", "3", "2", "0")
    assert result.status is Status.OK
    values = {row.key: row.exact_text for row in result.values}
    assert values["energy_min"] == values["energy_max"] == "3"
    assert values["transverse_max"] == "0"
    assert result.directions == {"longitudinal_min": "zero", "longitudinal_max": "zero"}
    assert any("no emission angle" in note for note in result.notes)

    result = run("5", "3", "0", "0")
    assert result.status is Status.OK
    assert any("energy is independent of emission angle" in note for note in result.notes)
    assert result.directions == {"longitudinal_min": "backward", "longitudinal_max": "forward"}


@pytest.mark.parametrize(
    ("mass", "target", "other", "momentum"),
    [("5", "3", "3", "0"), ("5", "3", "0", "-1"), ("0", "0", "0", "0"), ("5", "5", "0", "0")],
)
def test_nonphysical_or_degenerate_inputs_are_refused(mass, target, other, momentum) -> None:
    result = run(mass, target, other, momentum)
    assert result.status is not Status.OK and result.reason == "invalid_decay"
    assert result.values == [] and result.directions == {}


def test_independent_calculation_rejects_an_endpoint_sign_error(monkeypatch) -> None:
    boost = decay._boost

    def flipped(*args):
        values = boost(*args)
        return (*values[:2], -values[2], *values[3:])

    monkeypatch.setattr(decay, "_boost", flipped)
    result = run("5", "0", "3", "12")
    assert result.status is Status.NOT_VERIFIED and result.reason == "routes_disagree"
    assert result.values == [] and result.directions == {}


def test_conservation_rejects_a_shared_endpoint_error(monkeypatch):
    boost, shell = decay._boost, decay._lab_shell

    def shifted_boost(*args):
        values = boost(*args)
        return (values[0] + 1, *values[1:])

    def shifted_shell(*args):
        values, signs = shell(*args)
        return (values[0] + 1, *values[1:]), signs

    monkeypatch.setattr(decay, "_boost", shifted_boost)
    monkeypatch.setattr(decay, "_lab_shell", shifted_shell)
    result = run("5", "3", "0", "12")
    assert result.status == Status.NOT_VERIFIED and not result.values
