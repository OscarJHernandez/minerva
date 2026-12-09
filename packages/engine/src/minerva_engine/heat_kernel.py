"""Checked point-source laws for constant isotropic diffusion in free space."""

from __future__ import annotations

import re
from typing import Annotated, Literal

import sympy as sp
from pydantic import BaseModel, ConfigDict, Field

from .errors import ParseError
from .latexprint import to_latex
from .models import Limits, Status
from .stochastic_multivariate import MultivariateRefusal
from .textparse import parse_text

Formula = Annotated[str, Field(min_length=1, max_length=60)]


class IsotropicDiffusionInput(BaseModel):
    """Free space in one to three dimensions, with no drift and a point source."""

    model_config = ConfigDict(extra="forbid")
    dimension: Literal[1, 2, 3]
    diffusivity: Formula = Field(
        description="Constant D in the PDE dp/dt = D Laplacian(p), not the SDE noise amplitude. "
        "Supply a positive exact rational or a single parameter name in text syntax."
    )
    parameters: dict[str, Literal["real", "positive", "nonnegative"]] = Field(
        default_factory=dict,
        max_length=1,
        description='For symbolic diffusivity declare its name and sign, e.g. {"D": "positive"}.',
    )


def isotropic_diffusion_law(
    request: IsotropicDiffusionInput, limits: Limits
) -> tuple[list[dict[str, str]], dict[str, bool], list[str]]:
    assumptions: dict[str, list[str]] = {
        name: [kind]
        for name, kind in request.parameters.items()
        if re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,31}", name)
        and name not in {"E", "I", "pi", "oo", "r", "rho", "t", "z", "b", "u", "p"}
        and not re.fullmatch(r"[xz]_[123]", name)
    }
    if assumptions.keys() != request.parameters.keys():
        raise MultivariateRefusal(Status.PARSE_ERROR, "Choose a distinct diffusivity name.")
    try:
        coefficient = parse_text(request.diffusivity, assumptions, limits, strict_calls=True)
    except ParseError as exc:
        raise MultivariateRefusal(Status.PARSE_ERROR, f"diffusivity: {exc}") from exc
    if not isinstance(coefficient, sp.Rational) and not (
        isinstance(coefficient, sp.Symbol)
        and coefficient.name in assumptions
        and coefficient.name == request.diffusivity.strip()
    ):
        raise MultivariateRefusal(
            Status.UNSUPPORTED, "Use an exact rational or a declared single diffusivity parameter."
        )
    if isinstance(coefficient, sp.Rational) and not re.fullmatch(
        r"[+-]?[0-9]+(?:\s*/\s*[+-]?[0-9]+)?", request.diffusivity.strip()
    ):
        raise MultivariateRefusal(Status.UNSUPPORTED, "Use a literal exact rational diffusivity.")
    if assumptions and set(assumptions) != {str(coefficient)}:
        raise MultivariateRefusal(Status.PARSE_ERROR, "Declare only the diffusivity parameter.")
    if coefficient.is_positive is not True:
        raise MultivariateRefusal(
            Status.CONDITIONS_NOT_SATISFIED, "Diffusivity must be strictly positive."
        )

    n = request.dimension
    t, rho = sp.symbols("t rho", positive=True)
    z = sp.Symbol("z", real=True)
    displacement = sp.symbols(f"x_1:{n + 1}", real=True)
    variance = 2 * coefficient * t
    radius_squared = sum(item**2 for item in displacement)
    kernel = sp.exp(-radius_squared / (2 * variance)) / (2 * sp.pi * variance) ** sp.Rational(n, 2)
    current = [-coefficient * sp.diff(kernel, item) for item in displacement]
    density = sp.Function("p")(*displacement, t)
    divergence = sum(sp.diff(-coefficient * sp.diff(density, item), item) for item in displacement)
    laplacian = sum(sp.diff(density, item, 2) for item in displacement)
    radial_kernel = kernel.subs(dict(zip(displacement, [rho] + [0] * (n - 1), strict=True)))
    sphere_area = 2 * sp.pi ** sp.Rational(n, 2) / sp.gamma(sp.Rational(n, 2))
    radial_density = sphere_area * rho ** (n - 1) * radial_kernel

    unit_gaussian = sp.exp(-(z**2) / 2) / sp.sqrt(2 * sp.pi)
    bounds = (z, -sp.oo, sp.oo)
    scale = sp.sqrt(variance)
    standard_coordinates = sp.symbols(f"z_1:{n + 1}", real=True)
    scaled = dict(zip(displacement, (scale * value for value in standard_coordinates), strict=True))
    standard_density = sp.prod(unit_gaussian.subs(z, value) for value in standard_coordinates)
    checks = {
        "heat_equation_from_continuity": sp.expand(divergence + coefficient * laplacian) == 0,
        "heat_kernel_continuity_equation": sp.simplify(
            sp.diff(kernel, t)
            + sum(
                sp.diff(component, item)
                for item, component in zip(displacement, current, strict=True)
            )
        )
        == 0,
        "heat_kernel_positive": kernel.is_positive is True,
        "heat_kernel_standard_gaussian_scaling": sp.simplify(
            kernel.subs(scaled) * scale**n - standard_density
        )
        == 0,
        "heat_kernel_scale_vanishes": sp.limit(scale, t, 0, dir="+") == 0,
        "heat_kernel_unit_gaussian_normalization": sp.integrate(unit_gaussian, bounds) == 1,
        "heat_kernel_unit_gaussian_mean": sp.integrate(z * unit_gaussian, bounds) == 0,
        "heat_kernel_unit_gaussian_variance": sp.integrate(z**2 * unit_gaussian, bounds) == 1,
        "heat_kernel_radial_normalization": sp.simplify(
            sp.integrate(radial_density, (rho, 0, sp.oo)) - 1
        )
        == 0,
    }
    rows = [
        {
            "label": "heat_equation",
            "latex": to_latex(sp.Eq(sp.diff(density, t), coefficient * laplacian)),
        },
        {"label": "heat_kernel", "latex": to_latex(kernel)},
        {"label": "heat_kernel_current", "latex": to_latex(sp.Matrix(current))},
        {"label": "heat_kernel_mean_displacement", "latex": to_latex(sp.zeros(n, 1))},
        {"label": "heat_kernel_displacement_covariance", "latex": to_latex(variance * sp.eye(n))},
        {"label": "heat_kernel_mean_square_displacement", "latex": to_latex(n * variance)},
        {
            "label": "heat_kernel_radial_density",
            "latex": to_latex(radial_density),
            "condition": "rho >= 0",
        },
    ]
    if n == 3:
        # Align the polar axis with the source vector of length b. After the azimuthal
        # integration the angular measure is 2*pi*du for u = cos(theta).
        b = sp.Symbol("b", positive=True)
        u = sp.Symbol("u", real=True)
        angular_scale = rho * b / variance
        angular_factor = sp.integrate(sp.exp(angular_scale * u), (u, -1, 1))
        noncentral = (
            radial_density
            * sp.exp(-(b**2) / (2 * variance))
            * (sp.sinh(angular_scale) / angular_scale)
        )
        checks["heat_kernel_displaced_radial_angular_integral"] = (
            sp.simplify(angular_factor - 2 * sp.sinh(angular_scale).rewrite(sp.exp) / angular_scale)
            == 0
        )
        checks["heat_kernel_displaced_radial_centered_limit"] = (
            sp.simplify(sp.limit(noncentral, b, 0, dir="+") - radial_density) == 0
        )
        # The same expression is rho/b times the difference of the one-dimensional
        # Gaussians centered at b and -b. Their first-moment difference on rho >= 0
        # equals the full first moment of the Gaussian centered at b by reflection.
        shifted = unit_gaussian.subs(z, (rho - b) / scale) / scale
        reflected = unit_gaussian.subs(z, (rho + b) / scale) / scale
        checks["heat_kernel_displaced_radial_normalization"] = (
            sp.simplify(noncentral.rewrite(sp.exp) - rho * (shifted - reflected) / b) == 0
            and sp.integrate((b + scale * z) * unit_gaussian, bounds).expand() == b
        )
        rows.append(
            {
                "label": "heat_kernel_displaced_radial_density",
                "latex": to_latex(noncentral),
                "condition": "rho >= 0, b > 0",
            }
        )
    conditions = [
        "Constant positive diffusivity in Euclidean free space, zero drift and no boundaries. All rows use elapsed time t > 0.",
        "The x components are displacement from the initial point, and rho is distance from that point. The radial density uses d rho.",
        "The kernel solves continuity with current equal to minus diffusivity times the spatial gradient.",
        "The point-source initial limit is weak: the verified Gaussian scaling and vanishing scale imply convergence against bounded continuous test functions.",
        "For arbitrary nonnegative normalized initial density, convolve it with the point-source kernel. Positivity and unit mass follow by Tonelli; the displayed moments and radial law are for displacement from a fixed starting point.",
    ]
    if n == 3:
        conditions.append(
            "In the displaced radial row rho is distance from the chosen origin, and b is the distance from that origin to the source. At b = 0 use the centered radial row."
        )
    return rows, checks, conditions
