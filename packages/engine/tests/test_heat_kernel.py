from __future__ import annotations

import mpmath as mp
import pytest
import sympy as sp
from minerva_engine import Engine, Limits, Status
from minerva_engine.latexparse import parse_latex
from minerva_engine.latexprint import to_latex
from minerva_engine.stochastic_process import StochasticProcessInput, op_stochastic_process


def test_three_dimensional_symbolic_kernel_in_sandbox() -> None:
    report = Engine(Limits(timeout_seconds=8)).stochastic_process(
        StochasticProcessInput(
            action="isotropic_diffusion",
            isotropic={"dimension": 3, "diffusivity": "D", "parameters": {"D": "positive"}},
        )
    )
    assert report.status == Status.OK, report
    assert len(report.checks) == 12
    assert all(check.passed for check in report.checks)
    rows = {row.label: row.latex for row in report.rows}
    d, t, rho = sp.symbols("D t rho", positive=True)
    x, y, z = sp.symbols("x_1 x_2 x_3", real=True)
    assert rows["heat_kernel"] == to_latex(
        sp.exp(-(x**2 + y**2 + z**2) / (4 * d * t)) / (4 * sp.pi * d * t) ** sp.Rational(3, 2)
    )
    assert rows["heat_kernel_displacement_covariance"] == to_latex(2 * d * t * sp.eye(3))
    assert rows["heat_kernel_mean_square_displacement"] == to_latex(6 * d * t)
    assert rows["heat_kernel_radial_density"] == to_latex(
        4
        * sp.pi
        * rho**2
        * sp.exp(-(rho**2) / (4 * d * t))
        / (4 * sp.pi * d * t) ** sp.Rational(3, 2)
    )


def test_displaced_radial_density_matches_independent_angular_quadrature() -> None:
    result = op_stochastic_process(
        {
            "action": "isotropic_diffusion",
            "isotropic": {"dimension": 3, "diffusivity": "3/2"},
        }
    )
    assert result["status"] == "ok", result
    row = next(
        item for item in result["rows"] if item["label"] == "heat_kernel_displaced_radial_density"
    )
    density = parse_latex(row["latex"])
    radius, offset, time = sp.Rational(5, 4), sp.Rational(2, 3), sp.Rational(4, 5)
    substitutions = {"rho": radius, "b": offset, "t": time}
    with mp.workdps(45):
        candidate = mp.mpf(
            str(
                density.subs(
                    {item: substitutions[item.name] for item in density.free_symbols}
                ).evalf(45)
            )
        )
        rho, b, t = (mp.mpf(str(item.evalf(45))) for item in (radius, offset, time))
        width = 6 * t
        reference = (
            2
            * mp.pi
            * rho**2
            * mp.quad(
                lambda angle: (
                    mp.sin(angle)
                    * mp.exp(-(rho**2 + b**2 - 2 * rho * b * mp.cos(angle)) / width)
                    / (mp.pi * width) ** mp.mpf("1.5")
                ),
                [0, mp.pi],
            )
        )
        assert mp.almosteq(candidate, reference, abs_eps=mp.mpf("1e-40"))


@pytest.mark.parametrize("dimension", [1, 2, 3])
def test_exact_diffusivity_normalizes_each_dimension(dimension: int) -> None:
    result = op_stochastic_process(
        {
            "action": "isotropic_diffusion",
            "isotropic": {"dimension": dimension, "diffusivity": "3/2"},
        }
    )
    assert result["status"] == "ok", result
    assert all(check["passed"] for check in result["checks"])


@pytest.mark.parametrize(
    ("value", "parameters", "status"),
    [
        ("0", {}, "conditions_not_satisfied"),
        ("-1", {}, "conditions_not_satisfied"),
        ("D", {"D": "real"}, "conditions_not_satisfied"),
        ("D", {"D": "nonnegative"}, "conditions_not_satisfied"),
        ("D", {}, "unsupported"),
        ("1", {"D": "positive"}, "parse_error"),
        ("D*t", {"D": "positive"}, "unsupported"),
        ("1+x-x", {}, "unsupported"),
        ("rho", {"rho": "positive"}, "parse_error"),
        ("D(", {}, "parse_error"),
    ],
)
def test_refuses_unjustified_diffusivity(
    value: str, parameters: dict[str, str], status: str
) -> None:
    result = op_stochastic_process(
        {
            "action": "isotropic_diffusion",
            "isotropic": {"dimension": 3, "diffusivity": value, "parameters": parameters},
        }
    )
    assert result["status"] == status
    assert result["rows"] == []


def test_refuses_drift_alongside_isotropic_free_space_model() -> None:
    result = op_stochastic_process(
        {
            "action": "isotropic_diffusion",
            "drift_offset": "1",
            "isotropic": {"dimension": 3, "diffusivity": "1"},
        }
    )
    assert result["status"] == "parse_error"
    assert result["rows"] == []
