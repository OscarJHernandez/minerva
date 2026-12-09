"""Finite-time laws for small constant linear systems with correlated Gaussian noise."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Annotated

import sympy as sp
from pydantic import BaseModel, ConfigDict, Field
from sympy.core.expr import Expr
from sympy.matrices.matrixbase import MatrixBase

from .errors import ParseError
from .latexprint import to_latex
from .models import Limits, Status
from .textparse import parse_text

RationalFormula = Annotated[str, Field(min_length=1, max_length=60)]
Vector = Annotated[list[RationalFormula], Field(min_length=2, max_length=3)]
Square = Annotated[list[Vector], Field(min_length=2, max_length=3)]
_t, _s = sp.symbols("t s", nonnegative=True)


class LinearStochasticSystemInput(BaseModel):
    """dX=(A X+b)dt+dM where d[M_i,M_j]_t=Q_ij dt."""

    model_config = ConfigDict(extra="forbid")
    drift_matrix: Square
    noise_covariance: Square
    drift_offset: Vector | None = None
    initial_mean: Vector | None = None
    initial_covariance: Square | None = None
    evaluation_time: RationalFormula | None = None


class MultivariateRefusal(Exception):
    def __init__(self, status: Status, message: str):
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class _System:
    drift: MatrixBase
    offset: MatrixBase
    noise: MatrixBase
    initial_mean: MatrixBase
    initial_covariance: MatrixBase
    evaluation_time: Expr


@dataclass(frozen=True)
class _Law:
    fundamental: MatrixBase
    offset: MatrixBase
    transition_covariance: MatrixBase
    mean: MatrixBase
    covariance: MatrixBase


def _rational(text: str, field: str, limits: Limits) -> Expr:
    try:
        expr = parse_text(text, limits=limits, strict_calls=True)
    except ParseError as exc:
        raise MultivariateRefusal(Status.PARSE_ERROR, f"{field}: {exc}") from exc
    if not isinstance(expr, sp.Rational):
        raise MultivariateRefusal(Status.UNSUPPORTED, f"{field}: use exact rational numbers.")
    if max(abs(int(expr.p)), int(expr.q)) > 1_000_000:
        raise MultivariateRefusal(
            Status.RESOURCE_LIMIT, f"{field}: rational entry exceeds the supported magnitude."
        )
    return expr


def _vector(raw: Vector | None, field: str, dimension: int, limits: Limits) -> MatrixBase:
    if raw is None:
        return sp.zeros(dimension, 1)
    if len(raw) != dimension:
        raise MultivariateRefusal(
            Status.PARSE_ERROR, f"{field}: dimension must agree with drift_matrix."
        )
    return sp.Matrix([_rational(value, field, limits) for value in raw])


def _matrix(raw: Square | None, field: str, dimension: int, limits: Limits) -> MatrixBase:
    if raw is None:
        return sp.zeros(dimension)
    if len(raw) != dimension or any(len(row) != dimension for row in raw):
        raise MultivariateRefusal(
            Status.PARSE_ERROR, f"{field}: expected a {dimension} by {dimension} matrix."
        )
    return sp.Matrix([[_rational(value, field, limits) for value in row] for row in raw])


def _positive_semidefinite(matrix: MatrixBase) -> bool:
    # All principal minors, not just leading ones: the matrix may be singular.
    return matrix == matrix.T and all(
        matrix.extract(indices, indices).det().is_nonnegative is True
        for size in range(1, matrix.rows + 1)
        for indices in combinations(range(matrix.rows), size)
    )


def _read(request: LinearStochasticSystemInput, limits: Limits) -> _System:
    n = len(request.drift_matrix)
    drift = _matrix(request.drift_matrix, "drift_matrix", n, limits)
    noise = _matrix(request.noise_covariance, "noise_covariance", n, limits)
    covariance = _matrix(request.initial_covariance, "initial_covariance", n, limits)
    for field, matrix in (("noise_covariance", noise), ("initial_covariance", covariance)):
        if not _positive_semidefinite(matrix):
            raise MultivariateRefusal(
                Status.CONDITIONS_NOT_SATISFIED,
                f"{field} must be symmetric and positive semidefinite.",
            )
    initial = (
        sp.Matrix([sp.Symbol(f"m_{i + 1}", real=True) for i in range(n)])
        if request.initial_mean is None
        else _vector(request.initial_mean, "initial_mean", n, limits)
    )
    time = (
        _t
        if request.evaluation_time is None
        else _rational(request.evaluation_time, "evaluation_time", limits)
    )
    if time.is_nonnegative is not True:
        raise MultivariateRefusal(
            Status.CONDITIONS_NOT_SATISFIED, "Evaluation time must be nonnegative."
        )
    return _System(
        drift,
        _vector(request.drift_offset, "drift_offset", n, limits),
        noise,
        initial,
        covariance,
        time,
    )


def _zero(expr: Expr) -> bool:
    return expr == 0 or sp.simplify(expr).is_zero is True


def _zero_matrix(matrix: MatrixBase) -> bool:
    return all(_zero(expr) for expr in matrix)


def _integrate(expr: Expr) -> Expr:
    u = sp.Dummy("u", real=True)
    integral = sp.Integral(expr.subs(_t, u), (u, 0, _t))
    if expr == 0:
        return sp.S.Zero
    if sp.count_ops(expr) <= 24:
        try:
            candidate = integral.doit()
        except (NotImplementedError, ValueError):
            return integral
        if (
            not candidate.has(sp.Integral, sp.Piecewise, sp.zoo, sp.nan)
            and _zero(candidate.subs(_t, 0))
            and _zero(sp.diff(candidate, _t) - expr)
        ):
            return candidate
    return integral


def _derive(system: _System) -> tuple[_Law, dict[str, bool]]:
    a, q = system.drift, system.noise
    n = a.rows
    # Keep cubic algebraic spectra out of the exponential's already sandboxed work budget.
    if n == 3 and sum(sp.polys.polytools.ground_roots(a.charpoly().as_poly()).values()) != n:
        raise MultivariateRefusal(
            Status.UNSUPPORTED,
            "Three-dimensional drift matrices require an exactly rational spectrum.",
        )
    try:
        fundamental = (a * _t).exp().applyfunc(sp.simplify)
    except (NotImplementedError, ValueError) as exc:
        raise MultivariateRefusal(
            Status.NOT_VERIFIED, "Could not compute an exact fundamental matrix."
        ) from exc
    drift_kernel = fundamental * system.offset
    noise_kernel = (fundamental * q * fundamental.T).applyfunc(sp.simplify)
    offset = drift_kernel.applyfunc(_integrate)
    gramian = noise_kernel.applyfunc(_integrate)
    mean = fundamental * system.initial_mean + offset
    propagated_covariance = fundamental * system.initial_covariance * fundamental.T
    covariance = propagated_covariance + gramian
    checks = {
        "noise_covariance_psd": _positive_semidefinite(q),
        "initial_covariance_psd": _positive_semidefinite(system.initial_covariance),
        "fundamental_matrix_ode": _zero_matrix(fundamental.diff(_t) - a * fundamental),
        "fundamental_matrix_initial": _zero_matrix(fundamental.subs(_t, 0) - sp.eye(n)),
        "fundamental_matrix_real": _zero_matrix(fundamental - fundamental.conjugate()),
        "deterministic_forcing_integral": _zero_matrix(offset.diff(_t) - drift_kernel)
        and _zero_matrix(offset.subs(_t, 0)),
        "deterministic_forcing_ode": _zero_matrix(drift_kernel.diff(_t) - a * drift_kernel)
        and _zero_matrix(drift_kernel.subs(_t, 0) - system.offset),
        "covariance_integral": _zero_matrix(gramian.diff(_t) - noise_kernel)
        and _zero_matrix(gramian.subs(_t, 0)),
        # Differentiate the Lyapunov residual and check its zero-time value. This also verifies
        # unevaluated integrals, since their derivatives are the already checked kernels.
        "lyapunov_kernel_ode": _zero_matrix(
            noise_kernel.diff(_t) - a * noise_kernel - noise_kernel * a.T
        )
        and _zero_matrix(noise_kernel.subs(_t, 0) - q),
        "initial_covariance_propagation": _zero_matrix(
            propagated_covariance.diff(_t) - a * propagated_covariance - propagated_covariance * a.T
        )
        and _zero_matrix(propagated_covariance.subs(_t, 0) - system.initial_covariance),
        "covariance_symmetry": _zero_matrix(covariance - covariance.T),
    }
    return _Law(fundamental, offset, gramian, mean, covariance), checks


def _row(label: str, value: Expr | MatrixBase, condition: str | None = None) -> dict[str, str]:
    row = {"label": label, "latex": to_latex(value)}
    if condition:
        row["condition"] = condition
    return row


def _density(mean: MatrixBase, covariance: MatrixBase, samples: MatrixBase) -> Expr:
    displacement = samples - mean
    determinant = sp.simplify(covariance.det())
    # The rank proof guarantees a nonzero determinant on the stated time domain.
    quadratic = (displacement.T * covariance.adjugate() * displacement)[0] / determinant
    return sp.exp(-quadratic / 2) / sp.sqrt((2 * sp.pi) ** covariance.rows * determinant)


def _characteristic(
    mean: MatrixBase, covariance: MatrixBase, frequencies: MatrixBase
) -> tuple[Expr, bool]:
    exponent = sp.I * (frequencies.T * mean)[0] - (frequencies.T * covariance * frequencies)[0] / 2
    zero = dict.fromkeys(frequencies, 0)
    gradient = sp.Matrix([sp.diff(exponent, frequency).subs(zero) for frequency in frequencies])
    return sp.exp(exponent), (
        _zero(exponent.subs(zero))
        and _zero_matrix(gradient - sp.I * mean)
        and _zero_matrix(sp.hessian(exponent, frequencies) + covariance)
    )


def multivariate_law(
    request: LinearStochasticSystemInput, limits: Limits
) -> tuple[list[dict[str, str]], dict[str, bool], list[str]]:
    system = _read(request, limits)
    law, checks = _derive(system)
    n = system.drift.rows
    at = system.evaluation_time
    point = sp.Matrix([sp.Symbol(f"x_{i + 1}", real=True) for i in range(n)])
    start = sp.Matrix([sp.Symbol(f"y_{i + 1}", real=True) for i in range(n)])
    frequencies = sp.Matrix([sp.Symbol(f"k_{i + 1}", real=True) for i in range(n)])
    fundamental, offset, gramian, mean, covariance = (
        matrix.subs(_t, at).applyfunc(sp.simplify)
        for matrix in (
            law.fundamental,
            law.offset,
            law.transition_covariance,
            law.mean,
            law.covariance,
        )
    )
    transition_mean = fundamental * start + offset
    characteristic, checks["marginal_characteristic_cumulants"] = _characteristic(
        mean, covariance, frequencies
    )
    transition_characteristic, checks["transition_characteristic_cumulants"] = _characteristic(
        transition_mean, gramian, frequencies
    )
    # Range of the transition Gramian is the span of A^k range(Q). Adding F P0 F^T adds
    # the propagated initial range. F is invertible and preserves the controllable span.
    controllability = sp.Matrix.hstack(*(system.drift**order * system.noise for order in range(n)))
    transition_nonsingular = at.is_zero is not True and controllability.rank() == n
    initial_nonsingular = system.initial_covariance.rank() == n
    marginal_nonsingular = initial_nonsingular or (
        at.is_zero is not True
        and sp.Matrix.hstack(controllability, system.initial_covariance).rank() == n
    )
    if not all(checks.values()):
        return [], checks, []
    rows = [
        _row("multivariate_fundamental_matrix", fundamental),
        _row("multivariate_transition_mean", transition_mean),
        _row("multivariate_transition_covariance", gramian),
        _row("multivariate_marginal_mean", mean),
        _row("multivariate_marginal_covariance", covariance),
        _row("multivariate_transition_characteristic", transition_characteristic),
        _row("multivariate_marginal_characteristic", characteristic),
    ]
    if at.is_zero is not True:
        earlier = law.covariance.subs(_t, _s)
        response = law.fundamental.subs(_t, _t - _s)
        two_time = earlier * response.T
        checks["two_time_covariance_boundary"] = _zero_matrix(two_time.subs(_t, _s) - earlier)
        checks["two_time_covariance_evolution"] = _zero_matrix(
            two_time.diff(_t) - two_time * system.drift.T
        )
        guard = "0 <= s <= t" if at == _t else f"0 <= s <= {at}"
        rows.append(_row("multivariate_two_time_covariance", two_time.subs(_t, at), guard))
    z = sp.Symbol("z", real=True)
    normal_integral = sp.integrate(sp.exp(-(z**2) / 2), (z, -sp.oo, sp.oo)) / sp.sqrt(2 * sp.pi)
    if transition_nonsingular or marginal_nonsingular:
        checks["gaussian_whitened_density_normalization"] = _zero(normal_integral**n - 1)
    if transition_nonsingular:
        rows.append(
            _row(
                "multivariate_transition_density",
                _density(transition_mean, gramian, point),
                "t > 0",
            )
        )
    if marginal_nonsingular:
        rows.append(
            _row(
                "multivariate_marginal_density",
                _density(mean, covariance, point),
                "t >= 0" if initial_nonsingular else "t > 0",
            )
        )
    conditions = [
        "Constant real drift coefficients and a centered multivariate Brownian driver with instantaneous"
        " quadratic covariation Q dt. Off-diagonal entries of Q are retained.",
        "The initial Gaussian (or deterministic initial state at zero covariance) is independent of future"
        " Brownian increments. Omitted initial mean means the displayed symbolic vector.",
        "Time is elapsed time t >= 0. The transition starts at the state vector y. The density"
        " argument is x, and characteristic functions use the displayed real frequency vector k.",
        "Density rows are ordinary normalized Lebesgue densities under their stated guards."
        " At a singular covariance use the characteristic function, including the point-mass case.",
    ]
    return rows, checks, conditions
