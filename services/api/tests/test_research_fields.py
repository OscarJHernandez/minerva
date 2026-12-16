"""Synthetic researcher checks with independently derived reference values."""

from dataclasses import replace

import pytest
from minerva_api.agent.tools import ToolContext, execute
from minerva_engine import Engine
from minerva_engine.testing import budget_limits
from minerva_knowledge import KnowledgeBase


@pytest.fixture(scope="module")
def ctx():
    return ToolContext(engine=Engine(budget_limits(max_concurrency=2)), kb=KnowledgeBase.load())


@pytest.mark.parametrize("scale", [1, 3])
def test_sphere_scalar_curvature(ctx, scale):
    # ds² = a² dθ² + a² sin²θ dφ². Γθφφ = -sinθ cosθ,
    # Γφθφ = cotθ, so K = 1/a² and R = 2/a².
    out = execute(
        "geometry",
        {
            "coordinates": ["theta", "phi"],
            "metric": [[str(scale**2), "0"], ["0", f"{scale**2}*sin(theta)^2"]],
            "format": "text",
            "quantities": ["ricci_scalar"],
        },
        ctx,
    )
    assert out.status == "ok", out.for_model
    result = out.card.data["result"]
    assert result["status"] == "ok"
    # Exact scalar row is compared against the independently derived value.
    (row,) = result["quantities"]
    assert row["kind"] == "ricci_scalar" and row["status"] == "ok"
    from fractions import Fraction

    assert Fraction(row["scalar_text"]) == Fraction(2, scale**2)
    assert Fraction(row["scalar_text"]) != Fraction(-2, scale**2)


@pytest.mark.parametrize(("direction", "expected"), [(1, "8*pi"), (-1, "-8*pi")])
def test_circulation_orientation(ctx, direction, expected):
    # F=(-y,x,0), r=(2 cos s, ±2 sin s,0); F·r' = ±4.
    out = execute(
        "vector_calculus",
        {
            "action": "integrate",
            "integral": "line",
            "expression": "F",
            "fields": [{"name": "F", "kind": "vector", "components": ["-y", "x", "0"]}],
            "curve": {
                "q": ["2*cos(s)", f"{direction * 2}*sin(s)", "0"],
                "parameter": {"name": "s", "lower": "0", "upper": "2*pi"},
            },
        },
        ctx,
    )
    assert out.status == "ok", out.for_model
    (value,) = out.card.data["result"]["integral"]["values"]
    assert value["text"] == expected and value["agreed"] is True
    assert value["text"] != ("-8*pi" if direction == 1 else "8*pi")


@pytest.mark.parametrize(("orientation", "expected"), [("ccw", "-12*pi"), ("cw", "12*pi")])
def test_faraday_signed_flux_derivative(ctx, orientation, expected):
    # Uniform dBz/dt=3 T/s, radius 2 m: -dΦ/dt = -3 π(2²).
    text = (
        "faraday SI: fixed circular loop in uniform axial field along +z, "
        f"dBz/dt=3 T/s, r=2 m, {orientation}"
    )
    out = execute(
        "electromagnetism", {"action": "integral_law"}, replace(ctx, user_messages=[text])
    )
    assert out.status == "ok", out.for_model
    result = out.card.data["result"]
    assert result["evidence"] == "conditional" and not out.known_latex
    assert result["em"]["items"][-1]["latex"].split("=")[-1].replace(" ", "") == expected.replace(
        "*", "\\"
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "gauss SI: isolated static vacuum point charge, Q=16 C, r=2 m, outward",
            r"\frac{1}{\pi \epsilon_{0}}",
        ),
        (
            "ampere SI: isolated infinite steady vacuum wire along +z, I=-4 A, r=2 m, ccw",
            r"- \frac{\mu_{0}}{\pi}",
        ),
        (
            "gauss_d SI: regular interface with bounded fields and bulk charge, sigma_free=2.5 C/m2, 2 to 1",
            r"- \frac{5}{2}",
        ),
    ],
)
def test_oriented_si_laws(ctx, text, expected):
    # Sphere area 4πr², wire circumference 2πr, and pillbox jump sigma.
    out = execute(
        "electromagnetism", {"action": "integral_law"}, replace(ctx, user_messages=[text])
    )
    assert out.status == "ok", out.for_model
    result = out.card.data["result"]
    assert result["evidence"] == "conditional" and result["em"]["checks"]
    assert result["em"]["items"][-1]["latex"].split("=")[-1] == expected


def test_singular_path_is_withheld(ctx):
    out = execute(
        "vector_calculus",
        {
            "action": "integrate",
            "integral": "line",
            "expression": "F",
            "fields": [{"name": "F", "kind": "vector", "components": ["1/x", "0", "0"]}],
            "curve": {
                "q": ["s", "0", "0"],
                "parameter": {"name": "s", "lower": "-1", "upper": "1"},
            },
        },
        ctx,
    )
    assert out.status != "ok" and not out.known_latex


def test_schwarzschild_vacuum_scalar_and_radial_connection(ctx):
    # For f=1-2M/r, Γ^r_θθ=-r f=2M-r and the vacuum Ricci scalar is zero.
    out = execute(
        "geometry",
        {
            "coordinates": ["t", "r", "theta", "phi"],
            "metric": [
                ["-(1-2M/r)", "0", "0", "0"],
                ["0", "(1-2M/r)^{-1}", "0", "0"],
                ["0", "0", "r^2", "0"],
                ["0", "0", "0", r"r^2 \sin^2\theta"],
            ],
            "assumptions": {"M": ["positive"], "r": ["positive"]},
            "quantities": ["ricci_scalar", "christoffel"],
        },
        ctx,
    )
    assert out.status == "ok", out.for_model
    rows = {r["kind"]: r for r in out.card.data["result"]["quantities"]}
    assert rows["ricci_scalar"]["scalar_text"] == "0"
    radial = next(c for c in rows["christoffel"]["components"] if c["indices"] == [1, 2, 2])
    assert radial["latex"] == "2 M - r"
    # This coefficient vanishes at the horizon in this chart, which is excluded.
    assert out.card.data["result"]["restrictions_latex"]


@pytest.mark.parametrize(
    ("target", "verdict"),
    [
        (r"\frac{\exp(-\frac{1}{4})}{2\sqrt{\pi}}", "confirmed"),
        (r"\frac{\exp(-\frac{1}{4})}{\sqrt{\pi}}", "differs"),
    ],
)
def test_euclidean_free_particle_two_step_kernel(ctx, target, verdict):
    # Units m=hbar=1. K_1(b,a)=(2π)^(-1/2) exp[-(b-a)^2/2].
    # K_2(1,0) = ∫dy K_1(1,y)K_1(y,0). Complete the square:
    # ((1-y)^2+y^2)/2=(y-1/2)^2+1/4.
    out = execute(
        "integrate",
        {
            "latex": r"\frac{1}{2\pi}\exp\left(-\frac{(1-y)^2+y^2}{2}\right)",
            "variable": "y",
            "lower": r"-\infty",
            "upper": r"\infty",
            "target": target,
        },
        ctx,
    )
    assert out.status == "ok", out.for_model
    assert f"the user's value: {verdict}" in out.for_model, out.card.data
