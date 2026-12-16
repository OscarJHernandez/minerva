"""Input and result of the `pde` operation (separation of variables, characteristics, Green's functions)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from ..field_report import FieldToolReport

Action = Literal["green", "separate", "characteristics"]
Equation = Literal["heat", "wave", "laplace"]
Domain = Literal["free", "half", "interval", "rectangle", "ball"]
Boundary = Literal["dirichlet", "neumann"]
Sign = Literal["delta", "minus_delta"]
WaveOperator = Literal["d_tt_minus_c2_laplacian", "c2inv_d_tt_minus_laplacian"]

Reason = Literal[
    "equation_missing",
    "dimension_missing",
    "domain_missing",
    "boundary_missing",
    "convention_missing",
    "coefficient_missing",
    "size_missing",
    "terms_missing",
    "data_missing",
    "coefficient_unreadable",
    "coefficient_not_positive",
    "name_clash",
    "unsupported_domain",
    "zero_mode",
    "nonlinear",
    "no_closed_form",
    "characteristics_not_invertible",
    "parameter_not_real",
    "check_failed",
    "resource_limit",
]

_EXPR = "LaTeX (e.g. `\\kappa`, `\\frac{1}{2}`, `\\sin(\\pi x / L)`)"


class PdeInput(BaseModel):
    """One PDE problem. Every field that shapes the answer is the user's: nothing here has a default."""

    action: Action = Field(
        description="green: a Green's function (fundamental solution) with its convention; separate: separation "
        "of variables on an interval or rectangle; characteristics: a linear first-order equation "
        "u_t + a(x,t) u_x = b(x,t) u + h(x,t) with u(x,0) = f(x)."
    )
    equation: Equation | None = Field(
        default=None,
        description="green and separate: a name, not a formula (no LaTeX or text syntax): heat u_t = D lap u, wave u_tt = c^2 lap u, laplace lap u = 0 (Poisson).",
    )
    dimension: int | None = Field(
        default=None, ge=1, le=3, description="green: the space dimension 1, 2 or 3."
    )
    domain: Domain | None = Field(
        default=None,
        description="green: free (all of R^n), half (x_n > 0; the half-line x > 0 in 1D), interval [0, L] (1D), "
        "rectangle [0, length] x [0, height] (2D), ball (disc or ball |x| < radius, 2D/3D).",
    )
    boundary: Boundary | None = Field(
        default=None,
        description="green on half/interval/rectangle/ball: the homogeneous condition on the whole boundary.",
    )
    left: Boundary | None = Field(
        default=None, description="separate (heat, wave): the condition at x = 0."
    )
    right: Boundary | None = Field(
        default=None, description="separate (heat, wave): the condition at x = L."
    )
    sign: Sign | None = Field(
        default=None,
        description="green: the convention L G = delta (`delta`) or L G = -delta (`minus_delta`), where L is "
        "the Laplacian (laplace), d/dt - D lap (heat) or the wave operator chosen in wave_operator.",
    )
    wave_operator: WaveOperator | None = Field(
        default=None,
        description="green, wave: L = d^2/dt^2 - c^2 lap (`d_tt_minus_c2_laplacian`) or "
        "c^{-2} d^2/dt^2 - lap (`c2inv_d_tt_minus_laplacian`).",
    )
    diffusivity: str | None = Field(
        default=None, max_length=200, description=f"heat: the diffusivity D > 0, in {_EXPR}."
    )
    wave_speed: str | None = Field(
        default=None, max_length=200, description=f"wave: the speed c > 0, in {_EXPR}."
    )
    length: str | None = Field(
        default=None,
        max_length=200,
        description=f"interval: its length L; rectangle: its width (x extent); in {_EXPR}.",
    )
    height: str | None = Field(
        default=None, max_length=200, description=f"rectangle: its height (y extent), in {_EXPR}."
    )
    radius: str | None = Field(
        default=None, max_length=200, description=f"ball/disc: its radius, in {_EXPR}."
    )
    terms: int | None = Field(
        default=None,
        ge=1,
        le=200,
        description="separate, and green on an interval or rectangle: the number of terms of the truncated "
        "series (at most 40 per direction on a rectangle).",
    )
    initial: str | None = Field(
        default=None,
        max_length=2_000,
        description=f"separate (heat, wave): u(x, 0) as a function of x; characteristics: u(x, 0) = f(x); in {_EXPR}.",
    )
    initial_velocity: str | None = Field(
        default=None,
        max_length=2_000,
        description=f"separate (wave): u_t(x, 0) as a function of x, in {_EXPR}.",
    )
    boundary_data: str | None = Field(
        default=None,
        max_length=2_000,
        description=f"separate (laplace on the rectangle): u(x, height) as a function of x (u = 0 on the other "
        f"three sides), in {_EXPR}.",
    )
    speed: str | None = Field(
        default=None,
        max_length=2_000,
        description=f"characteristics: a(x, t), the coefficient of u_x, in {_EXPR}.",
    )
    rate: str | None = Field(
        default=None,
        max_length=2_000,
        description=f"characteristics: b(x, t), the coefficient of u on the right (0 if none), in {_EXPR}.",
    )
    forcing: str | None = Field(
        default=None,
        max_length=2_000,
        description=f"characteristics: h(x, t), the source on the right (0 if none), in {_EXPR}.",
    )
    format: Literal["latex", "text"] = "latex"
    assumptions: dict[str, list[str]] = Field(default_factory=dict)


class PdeResult(FieldToolReport):
    action: Action | None = None
    reason: Reason | None = None
    convention: str | None = None
    result_latex: str | None = None
    measured: list[str] = Field(default_factory=list)
