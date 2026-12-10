"""Exact finite Gaussian affine images and posteriors, checked through separate factorizations."""

from __future__ import annotations

import numpy as np
import sympy as sp
from scipy import linalg

from ..field_report import FieldToolCheck, FieldToolRow
from ..latexprint import to_latex, to_text
from ..models import Status
from .finite_numeric import exact_number
from .linear_gaussian_models import LinearGaussianInput, LinearGaussianResult, Reason

_PREMISE = "Given the stated Gaussian model and independence of the noise and prior state."
_CHECK = "Exact output against independent numerical factorization"


class _Refusal(ValueError):
    def __init__(self, status: Status, reason: Reason, message: str) -> None:
        super().__init__(message)
        self.status, self.reason = status, reason


def _entry(text: str) -> sp.Rational:
    try:
        value = exact_number(text)
    except ValueError as exc:
        raise _Refusal(Status.PARSE_ERROR, "parse_error", str(exc)) from exc
    return sp.Rational(value.numerator, value.denominator)


def _vector(entries: list[str]) -> sp.Matrix:
    return sp.Matrix([_entry(t) for t in entries])


def _matrix(rows: list[list[str]], n: int, m: int, name: str) -> sp.Matrix:
    if len(rows) != n or any(len(row) != m for row in rows):
        raise _Refusal(Status.PARSE_ERROR, "shape_mismatch", f"{name} must be {n} by {m}.")
    return sp.Matrix([[_entry(t) for t in row] for row in rows])


def _validate_covariance(matrix: sp.Matrix, name: str, semidefinite: bool = False) -> None:
    if matrix != matrix.T:
        raise _Refusal(
            Status.CONDITIONS_NOT_SATISFIED, "not_symmetric", f"{name} must be symmetric."
        )
    if semidefinite:
        if matrix.is_positive_semidefinite is not True:
            raise _Refusal(
                Status.CONDITIONS_NOT_SATISFIED,
                "not_positive_semidefinite",
                f"{name} must be positive semidefinite.",
            )
    elif matrix.is_positive_definite is not True:
        raise _Refusal(
            Status.CONDITIONS_NOT_SATISFIED,
            "not_positive_definite",
            f"{name} must be positive definite for this operation.",
        )


def _float_array(matrix: sp.Matrix) -> np.ndarray:
    array = np.array(matrix.tolist(), dtype=float)
    if any(entry != 0 and value == 0 for entry, value in zip(matrix, array.flat, strict=True)):
        raise FloatingPointError("an exact entry underflows in the numerical verifier")
    return array


def _same(matrix: sp.Matrix, oracle: np.ndarray, input_scale: float = 0.0) -> bool:
    actual = _float_array(matrix)
    if (
        actual.shape != oracle.shape
        or not np.isfinite(actual).all()
        or not np.isfinite(oracle).all()
    ):
        return False
    largest = max(np.max(np.abs(actual)), np.max(np.abs(oracle)), input_scale)
    return bool(np.max(np.abs(actual - oracle)) <= 5e-10 * largest)


def _verify_prediction(
    model: tuple[sp.Matrix, ...], mean: sp.Matrix, covariance: sp.Matrix
) -> bool:
    m, p, a, b, q = map(_float_array, model)
    root = linalg.cholesky(p, lower=True)
    eigenvalues, eigenvectors = linalg.eigh(q)
    # Exact PSD was established before conversion. Clip roundoff in its zero eigenvalues.
    noise_root = eigenvectors * np.sqrt(np.maximum(eigenvalues, 0))
    combined = np.column_stack((a @ root, noise_root))
    mean_scale = float(np.max(np.abs(a) @ np.abs(m) + np.abs(b)))
    return _same(mean, a @ m + b, mean_scale) and _same(covariance, combined @ combined.T)


def _verify_condition(
    model: tuple[sp.Matrix, ...], observed: sp.Matrix, exact: tuple[sp.Matrix, ...]
) -> bool:
    m, p, a, b, r = map(_float_array, model)
    y = _float_array(observed)
    # Whiten the prior and the observation separately. QR of the stacked least-squares
    # problem yields the covariance and mean without forming the innovation inverse.
    prior_root = linalg.cholesky(p, lower=True)
    noise_root = linalg.cholesky(r, lower=True)
    prior_whitener = linalg.solve_triangular(prior_root, np.eye(len(m)), lower=True)
    noise_whitener = linalg.solve_triangular(noise_root, np.eye(len(y)), lower=True)
    design = np.vstack((prior_whitener, noise_whitener @ a))
    rhs = np.vstack((prior_whitener @ m, noise_whitener @ (y - b)))
    orthogonal, upper = linalg.qr(design, mode="economic")
    mean = linalg.solve_triangular(upper, orthogonal.T @ rhs)
    covariance_root = linalg.solve_triangular(upper, np.eye(len(m)))
    covariance = covariance_root @ covariance_root.T
    innovation_root = np.column_stack((a @ prior_root, noise_root))
    gain = linalg.solve_triangular(upper, orthogonal[len(m) :].T @ noise_whitener)
    innovation = y - a @ m - b
    mean_scale = float(linalg.norm(covariance_root, np.inf) * linalg.norm(rhs, np.inf))
    innovation_scale = float(np.max(np.abs(y) + np.abs(a) @ np.abs(m) + np.abs(b)))
    oracle = (mean, covariance, innovation, innovation_root @ innovation_root.T, gain)
    scales = (mean_scale, 0.0, innovation_scale, 0.0, 0.0)
    return all(
        _same(matrix, value, scale)
        for matrix, value, scale in zip(exact, oracle, scales, strict=True)
    )


def _text(matrix: sp.Matrix) -> list[list[str]]:
    return [[to_text(value) for value in row] for row in matrix.tolist()]


def _result(
    data: LinearGaussianInput,
    model: tuple[sp.Matrix, ...],
    observed: sp.Matrix | None,
) -> LinearGaussianResult:
    m, p, a, b, noise = model
    mapped_mean = a * m + b
    mapped_covariance = a * p * a.T + noise
    square_checks: list[FieldToolCheck] = []
    if observed is None:
        mean, covariance = mapped_mean, mapped_covariance
        extras: list[tuple[str, sp.Matrix]] = []
        verified = _verify_prediction(model, mean, covariance)
    else:
        innovation = observed - mapped_mean
        gain = p * a.T * mapped_covariance.inv()
        mean = m + gain * innovation
        covariance = p - gain * a * p
        # Coefficients in twice the negative log of the prior times likelihood,
        # x.T J x - 2 h.T x + constant. They follow from expanding both quadratics.
        prior_precision = p.inv()
        noise_precision = noise.inv()
        posterior_precision = prior_precision + a.T * noise_precision * a
        information_vector = prior_precision * m + a.T * noise_precision * (observed - b)
        square_checks.append(
            FieldToolCheck(
                name="Completed square matches the posterior covariance and mean exactly",
                passed=(
                    posterior_precision * covariance == sp.eye(len(m))
                    and posterior_precision * mean == information_vector
                ),
            )
        )
        extras = [
            ("innovation", innovation),
            ("innovation covariance", mapped_covariance),
            ("gain", gain),
            ("quadratic coefficient (posterior precision)", posterior_precision),
            ("information vector in the prior times likelihood", information_vector),
        ]
        verified = _verify_condition(
            model, observed, (mean, covariance, innovation, mapped_covariance, gain)
        )
    check = FieldToolCheck(name=_CHECK, passed=verified)
    checks = [check, *square_checks]
    if not all(item.passed for item in checks):
        return LinearGaussianResult(
            action=data.action,
            status=Status.NOT_VERIFIED,
            reason="verification_failed",
            message="The independent numerical check did not confirm the requested result.",
            checks=checks,
        )
    return LinearGaussianResult(
        action=data.action,
        status=Status.OK,
        message="Numerically checked against an independent factorization.",
        conditions=[_PREMISE],
        checks=checks,
        rows=[
            FieldToolRow(label=label, latex=to_latex(value))
            for label, value in [*extras, ("mean", mean), ("covariance", covariance)]
        ],
        mean_text=[to_text(value) for value in mean],
        covariance_text=_text(covariance),
        innovation_text=[to_text(value) for value in extras[0][1]] if extras else [],
        innovation_covariance_text=_text(extras[1][1]) if extras else [],
        gain_text=_text(extras[2][1]) if extras else [],
    )


def linear_gaussian(data: LinearGaussianInput) -> LinearGaussianResult:
    try:
        if data.independent_noise is not True:
            raise _Refusal(
                Status.CONDITIONS_NOT_SATISFIED,
                "independence_not_declared",
                "State that the Gaussian noise is independent of the prior state.",
            )
        n, k = len(data.mean), len(data.matrix)
        if len(data.offset) != k or (
            data.action == "condition" and (data.observation is None or len(data.observation) != k)
        ):
            raise _Refusal(
                Status.PARSE_ERROR,
                "shape_mismatch",
                "Give one offset and, for conditioning, one observation per row of the map.",
            )
        if data.action == "predict" and data.observation is not None:
            raise _Refusal(
                Status.PARSE_ERROR, "parse_error", "Use condition when providing an observation."
            )
        prior = _matrix(data.covariance, n, n, "Prior covariance")
        noise = _matrix(data.noise_covariance, k, k, "Noise covariance")
        _validate_covariance(prior, "Prior covariance")
        _validate_covariance(noise, "Noise covariance", semidefinite=data.action == "predict")
        model = (
            _vector(data.mean),
            prior,
            _matrix(data.matrix, k, n, "Map"),
            _vector(data.offset),
            noise,
        )
        observed = _vector(data.observation) if data.observation is not None else None
        return _result(data, model, observed)
    except _Refusal as exc:
        return LinearGaussianResult(
            action=data.action,
            status=exc.status,
            reason=exc.reason,
            message=str(exc),
        )
    except (linalg.LinAlgError, ValueError, OverflowError, FloatingPointError):
        return LinearGaussianResult(
            action=data.action,
            status=Status.NOT_VERIFIED,
            reason="verification_failed",
            message="The requested values could not be verified by numerical factorization.",
        )
