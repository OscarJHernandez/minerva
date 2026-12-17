"""Oriented limiting cases. Expected values are independent of the tool output."""

import pytest
from minerva_engine import Status, VectorInput
from minerva_engine.testing import budget_limits
from minerva_engine.vector import vector_calculus
from minerva_engine.vector.models import IntegralLawProblem
from pydantic import ValidationError


def run(**kwargs):
    problem = IntegralLawProblem.model_validate({"kind": "integral_law", **kwargs})
    return vector_calculus(
        VectorInput(expression="", format="text", action="em_compute", em=problem), budget_limits()
    )


@pytest.mark.parametrize(
    ("law", "geometry", "source", "radius", "target"),
    [
        ("gauss", "isolated_vacuum_point", "16", "2", r"\frac{1}{\pi \epsilon_{0}}"),
        ("ampere", "infinite_vacuum_wire", "4", "2", r"\frac{\mu_{0}}{\pi}"),
        ("faraday", "fixed_uniform_disk", "-3", "2", r"12 \pi"),
        ("gauss_d", "regular_interface", "2.5", None, r"\frac{5}{2}"),
    ],
)
def test_signs_and_sources(law, geometry, source, radius, target):
    for value, orientation, negative in [
        (source, "positive", False),
        (source, "negative", True),
        (str(-float(source)), "positive", True),
        ("0", "negative", False),
    ]:
        result = run(
            law=law, geometry=geometry, source_si=value, radius_m=radius, orientation=orientation
        )
        assert result.status == Status.OK and result.evidence == "conditional" and result.given
        assert result.em and result.em.checks and result.em.units == "SI"
        actual = result.em.items[-1].latex.split("=")[-1].replace(" ", "")
        assert actual == (
            "0" if value == "0" else ("-" if negative else "") + target.replace(" ", "")
        )


def test_reject_singular_or_broken_symmetry():
    args = dict(
        law="ampere", geometry="infinite_vacuum_wire", source_si="-1", orientation="positive"
    )
    for change in ({"radius_m": "0"}, {"radius_m": "1", "geometry": "fixed_uniform_disk"}, {}):
        r = run(**(args | change))
        assert r.status == Status.CONDITIONS_NOT_SATISFIED and r.em is None
    for change in (
        {"geometry": "finite_wire"},
        {"orientation": "left"},
        {"source_si": "1/0"},
        {"extra_field": "yes"},
    ):
        with pytest.raises(ValidationError):
            run(**(args | change))
