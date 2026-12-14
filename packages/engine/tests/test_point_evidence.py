"""The places a verified `complex_plane` result names are parameters of that call, not definitions (issue #306).

Regression: the prose said `z = 0` (the pole), the checker learned it as a definition of `z`, and `|z| = 1` (the
contour) was then marked contradicted. A place a verified result names is neither learned nor tested; a value no
result names (`z = 5`) is a definition as before, and the equation still fails when it is false.
"""

import pytest
from minerva_engine.claims import check_claims
from minerva_engine.point_evidence import PointEvidence
from minerva_engine.testing import budget_limits

POLE = PointEvidence(variable="z", points=[[0.0, 0.0]], circles=[[0.0, 0.0, 1.0]])
SHIFTED = PointEvidence(variable="z", points=[[0.0, 1.0]], circles=[[0.0, 1.0, 1.0]])


def run(relations: list[str], claims: list[str], places: list[PointEvidence]) -> list[str]:
    return [c.status for c in check_claims(claims, {}, relations, budget_limits(), places=places)]


def test_the_wrong_twin_a_definition_no_result_names_still_contradicts() -> None:
    # unchanged behaviour: `z = 5` is learned (no result names 5), so `|z| = 2` fails
    assert run(["z = 5"], [r"\left|z\right| = 2"], [POLE]) == ["fails"]
    # and without the record `z = 0` is the definition that contradicted the contour
    assert run(["z = 0"], [r"\left|z\right| = 1"], []) == ["fails"]


def test_a_pole_named_by_the_result_is_not_learned_as_a_definition() -> None:
    status = run(["z = 0"], [r"\left|z\right| = 1"], [POLE])
    assert status != ["fails"] and status == ["unverified"]


def test_the_statements_themselves_are_parameters_of_the_call() -> None:
    claims = ["z = 0", r"\left|z\right| = 1"]
    assert run([], claims, [POLE]) == ["unverified", "unverified"]


def test_a_centre_off_the_origin_and_a_pole_with_an_imaginary_part() -> None:
    claims = [r"z = \mathrm{i}", r"\left|z - \mathrm{i}\right| = 1"]
    assert run([claims[0]], [claims[1]], [SHIFTED]) == ["unverified"]
    assert run([claims[0]], [claims[1]], []) == ["fails"]
    assert run([], claims, [SHIFTED]) == ["unverified", "unverified"]


@pytest.mark.parametrize(
    "claim", [r"\left|z\right| = 2", r"\left|z + i\right| = 1", "z = 1", r"\left|z - 1\right| = 1"]
)
def test_a_place_the_result_did_not_name_is_not_a_parameter(claim: str) -> None:
    # `z = 0` is a place but |z| = 2 is a radius no contour had: with `z = 5` learned these fail as before
    assert run(["z = 5"], [claim], [POLE]) == run(["z = 5"], [claim], [])
