"""Canonical and Euclidean Gaussian calculations for finite real bosonic modes.

This module handles a user-supplied quadratic mode system or one Fourier mode of a free
real scalar field. It does not infer a vacuum, a Fourier normalization, or positivity that
the input has not established. Formula parsing uses the engine's small plain-text parser.
"""

from __future__ import annotations

import re
import time
from typing import Annotated, Any, Literal

import sympy as sp
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from .errors import LimitError, ParseError
from .latexprint import to_latex
from .models import Limits
from .textparse import parse_text

Formula = Annotated[str, Field(min_length=1, max_length=400)]
Name = Annotated[str, Field(min_length=1, max_length=32, pattern=r"^[A-Za-z][A-Za-z0-9_]*$")]
Assumption = Literal["real", "positive", "nonnegative", "negative", "nonpositive", "nonzero"]
_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,31}$")
_RESERVED = frozenset({"E", "I", "pi", "oo"})
_MAX_DIM = 3
_INTERNAL_NAMES = frozenset(
    {
        "omega_E",
        "tau",
        "phi_k",
        "phidot_k",
        "phi",
        "phidot",
        "grad_x",
        "grad_y",
        "grad_z",
        "J",
        *(f"p_{i}" for i in range(_MAX_DIM)),
        *(f"Q_{i}" for i in range(_MAX_DIM)),
        *(f"P_{i}" for i in range(_MAX_DIM)),
        *(f"J_{i}" for i in range(_MAX_DIM)),
    }
)


class FieldQuantizationInput(BaseModel):
    """One stable quadratic bosonic mode system, written in text syntax.

    For ``system='oscillator'``, give symmetric positive-definite M and K, or a Lagrangian
    ``L(q, v)`` with explicitly named coordinates and velocities. The Lagrangian must be
    exactly ``v.T*M*v/2 - q.T*K*q/2 + f.T*q + c``. For ``scalar_field_mode``, give the
    positive kinetic coefficient, mass squared, gradient coefficient and momentum vector.
    """

    model_config = ConfigDict(extra="forbid")

    system: Literal["oscillator", "scalar_field_mode"] = "oscillator"
    action: Literal["canonical", "euclidean_kernel", "wick", "all"] = "all"
    coordinates: list[Name] = Field(default_factory=list, max_length=_MAX_DIM)
    velocities: list[Name] = Field(default_factory=list, max_length=_MAX_DIM)
    lagrangian: Formula | None = Field(
        default=None,
        description="Optional quadratic Lagrangian in plain-text syntax: an oscillator expression in declared coordinate/velocity names, or a scalar-field density in fixed placeholders phi, phidot, grad_x, grad_y, grad_z.",
    )
    mass_matrix: list[list[Formula]] | None = Field(default=None, max_length=_MAX_DIM)
    stiffness_matrix: list[list[Formula]] | None = Field(default=None, max_length=_MAX_DIM)
    force: list[Formula] | None = Field(default=None, max_length=_MAX_DIM)
    kinetic: Formula = "1"
    mass_squared: Formula = "1"
    gradient_coefficient: Formula = "1"
    momentum: list[Formula] = Field(default_factory=list, max_length=_MAX_DIM)
    spatial_dimension: int = Field(default=1, ge=1, le=_MAX_DIM)
    source: list[Formula] | None = Field(
        default=None,
        max_length=_MAX_DIM,
        description="Optional static source vector or Fourier source profile, according to source_kind.",
    )
    source_kind: Literal["static", "fourier"] = "fourier"
    hbar: Formula = "1"
    assumptions: dict[Name, list[Assumption]] = Field(default_factory=dict, max_length=16)

    @model_validator(mode="after")
    def _consistent_system(self) -> FieldQuantizationInput:
        if self.system == "oscillator":
            if self.lagrangian is None and (
                self.mass_matrix is None or self.stiffness_matrix is None
            ):
                raise ValueError("Give both mass_matrix and stiffness_matrix, or a Lagrangian.")
            if self.lagrangian is not None and (
                self.mass_matrix is not None or self.stiffness_matrix is not None
            ):
                raise ValueError("Give a Lagrangian or matrices, not both.")
            if not self.coordinates:
                raise ValueError("Declare at least one mode coordinate.")
            if len(set(self.coordinates)) != len(self.coordinates):
                raise ValueError("Mode coordinates must be distinct.")
            if any(f"{name}_dot" in self.coordinates for name in self.coordinates):
                raise ValueError("A mode name cannot collide with an internally named velocity.")
            if self.lagrangian is not None:
                if len(self.velocities) != len(self.coordinates):
                    raise ValueError("Declare one velocity name per coordinate.")
                if len(set(self.velocities)) != len(self.velocities) or set(self.velocities) & set(
                    self.coordinates
                ):
                    raise ValueError("Velocity names must be distinct from coordinates.")
                if self.force is not None:
                    raise ValueError("A Lagrangian supplies its own linear force term.")
            elif self.velocities:
                raise ValueError("Velocities are declared with a Lagrangian only.")
        else:
            if (
                self.mass_matrix is not None
                or self.stiffness_matrix is not None
                or self.force is not None
            ):
                raise ValueError(
                    "A scalar field mode uses its Lagrangian density or scalar coefficients, not matrices."
                )
            if self.lagrangian is not None:
                if self.coordinates or self.velocities:
                    raise ValueError(
                        "Scalar-field density uses fixed placeholders, not mode coordinate declarations."
                    )
                if {"kinetic", "mass_squared", "gradient_coefficient"} & self.model_fields_set:
                    raise ValueError("Give the scalar-field density or its coefficients, not both.")
            elif self.coordinates or self.velocities:
                raise ValueError(
                    "Scalar-field mode does not take oscillator coordinate declarations."
                )
        if (
            self.source is not None
            and self.system == "oscillator"
            and len(self.source) != len(self.coordinates)
        ):
            raise ValueError("The source vector must match the number of mode coordinates.")
        if (self.source is not None or self.source_kind != "fourier") and self.action not in (
            "wick",
            "all",
        ):
            raise ValueError("Source inputs are used by the wick or all action only.")
        if self.source is not None and self.system == "scalar_field_mode" and len(self.source) != 1:
            raise ValueError("A single scalar-field mode takes one static source value.")
        if self.system == "scalar_field_mode" and len(self.momentum) != self.spatial_dimension:
            raise ValueError("Give one momentum component for each spatial dimension.")
        names = [*self.coordinates, *self.velocities, *self.assumptions]
        if len(set(names)) != len(names):
            raise ValueError(
                "Declared coordinates, velocities and assumption names must be distinct."
            )
        if any(name in _RESERVED or name in _INTERNAL_NAMES for name in names):
            raise ValueError(
                "Reserved parser or internal names cannot be used for coordinates or parameters."
            )
        return self


class _UnsupportedFieldInput(Exception):
    """Readable input outside the operation's verified quadratic scope."""


def _result(
    status: str,
    message: str,
    *,
    rows: list[dict[str, str]] | None = None,
    checks: list[dict[str, Any] | str] | None = None,
    conditions: list[str] | None = None,
    duration_ms: int = 0,
) -> dict[str, Any]:
    return {
        "status": status,
        "message": message,
        "rows": rows or [],
        "checks": checks or [],
        "conditions": conditions or [],
        "duration_ms": duration_ms,
    }


def _row(label: str, expr: Any) -> dict[str, str]:
    return {"label": label, "latex": to_latex(expr)}


def _parse(text: str, assumptions: dict[str, list[str]], limits: Limits) -> sp.Expr:
    if len(text) > 400:
        raise ValueError("A formula exceeds the 400 character limit.")
    expr = parse_text(text, assumptions, limits, strict_calls=True)
    if expr.has(sp.Float):
        raise ValueError("Use exact integers or rational numbers, not decimal literals.")
    return expr


def _positive(expr: sp.Expr) -> bool:
    return bool(expr.is_real is True and expr.is_finite is True and expr.is_positive is True)


def _positive_definite(matrix: sp.Matrix) -> bool:
    if matrix.rows == 0 or matrix.rows != matrix.cols or matrix != matrix.T:
        return False
    return all(_positive(sp.factor(matrix[:i, :i].det())) for i in range(1, matrix.rows + 1))


def _exactly_zero(expr: sp.Expr) -> bool:
    return bool(sp.simplify(expr) == 0)


def _verify_wick_identity() -> bool:
    """Differentiate a shifted two-mode Gaussian through fourth order and compare Wick pairings."""
    hbar = sp.Symbol("hbar", positive=True)
    j = sp.Matrix(sp.symbols("j0:2", real=True))
    mean = sp.Matrix(sp.symbols("mu0:2", real=True))
    g00, g01, g11 = sp.symbols("g00 g01 g11", real=True)
    G = sp.Matrix([[g00, g01], [g01, g11]])
    log_z = (j.T * mean)[0] / hbar + (j.T * G * j)[0] / (2 * hbar)
    z = sp.exp(log_z)
    covariance = hbar * G
    hessian_ok = all(
        _exactly_zero(hbar**2 * sp.diff(log_z, j[i], j[k]) - covariance[i, k])
        for i in range(2)
        for k in range(2)
    )
    fourth_ok = True
    for i0 in range(2):
        for i1 in range(2):
            for i2 in range(2):
                for i3 in range(2):
                    moment = hbar**4 * sp.diff(z, j[i0], j[i1], j[i2], j[i3]).subs(
                        {j[0]: 0, j[1]: 0}
                    )
                    expected = mean[i0] * mean[i1] * mean[i2] * mean[i3]
                    expected += (
                        covariance[i0, i1] * mean[i2] * mean[i3]
                        + covariance[i0, i2] * mean[i1] * mean[i3]
                        + covariance[i0, i3] * mean[i1] * mean[i2]
                        + covariance[i1, i2] * mean[i0] * mean[i3]
                        + covariance[i1, i3] * mean[i0] * mean[i2]
                        + covariance[i2, i3] * mean[i0] * mean[i1]
                    )
                    expected += (
                        covariance[i0, i1] * covariance[i2, i3]
                        + covariance[i0, i2] * covariance[i1, i3]
                        + covariance[i0, i3] * covariance[i1, i2]
                    )
                    if not _exactly_zero(moment - expected):
                        fourth_ok = False
                        break
    return hessian_ok and fourth_ok


def _fourier_convention() -> dict[str, str]:
    return {
        "label": "Euclidean Fourier source convention",
        "latex": r"q(\tau)=\int\frac{d\omega_E}{2\pi}e^{i\omega_E\tau}q(\omega_E),\quad \log\frac{Z[J]}{Z[0]}=\int\frac{d\omega_E}{2\pi}\left(\frac{J(-\omega_E)^T G_E(\omega_E)J(\omega_E)}{2\hbar}+\frac{J(-\omega_E)2\pi\delta(\omega_E)\bar q}{\hbar}\right)",
    }


def _matrix(
    values: list[list[str]], assumptions: dict[str, list[str]], limits: Limits
) -> sp.Matrix:
    if not values or len(values) > _MAX_DIM or any(len(row) != len(values) for row in values):
        raise ValueError("Each matrix must be square with dimension 1 through 3.")
    return sp.Matrix([[_parse(value, assumptions, limits) for value in row] for row in values])


def _declared(expr: sp.Expr, allowed: set[str]) -> bool:
    return all(symbol.name in allowed for symbol in expr.free_symbols)


def _lagrangian_matrices(
    args: FieldQuantizationInput, assumptions: dict[str, list[str]], limits: Limits
) -> tuple[sp.Matrix, sp.Matrix, sp.Matrix, sp.Expr]:
    q = sp.Matrix([sp.Symbol(name, real=True) for name in args.coordinates])
    v = sp.Matrix([sp.Symbol(name, real=True) for name in args.velocities])
    L = _parse(args.lagrangian or "", assumptions, limits)
    allowed = set(args.coordinates) | set(args.velocities) | set(assumptions)
    if not _declared(L, allowed):
        raise ValueError("Declare every parameter and its sign or reality in assumptions.")
    M = sp.hessian(L, list(v))
    K = -sp.hessian(L, list(q))
    if M.rows != len(q) or not M.rows:
        raise ValueError("The Lagrangian must contain the declared quadratic kinetic term.")
    if any(
        not _exactly_zero(M[i, j].diff(x))
        for i in range(M.rows)
        for j in range(M.cols)
        for x in (*q, *v)
    ):
        raise _UnsupportedFieldInput(
            "The kinetic matrix must be constant in coordinates and velocities."
        )
    if any(
        not _exactly_zero(K[i, j].diff(x))
        for i in range(K.rows)
        for j in range(K.cols)
        for x in (*q, *v)
    ):
        raise _UnsupportedFieldInput(
            "The stiffness matrix must be constant in coordinates and velocities."
        )
    if any(not _exactly_zero(sp.diff(L, qi, vi)) for qi in q for vi in v):
        raise _UnsupportedFieldInput("Mixed coordinate-velocity terms are not supported.")
    zero = dict.fromkeys((*q, *v), sp.S.Zero)
    force = sp.Matrix([sp.diff(L, qi).subs(zero) for qi in q])
    constant = L.subs(zero)
    reconstructed = (v.T * M * v)[0] / 2 - (q.T * K * q)[0] / 2 + (force.T * q)[0] + constant
    if not _exactly_zero(L - reconstructed):
        raise _UnsupportedFieldInput(
            "The Lagrangian is not exactly quadratic with constant M and K."
        )
    return M, K, force, constant


def _modes(M: sp.Matrix, K: sp.Matrix) -> tuple[list[sp.Expr], sp.Matrix] | None:
    """Return M-orthonormal eigenmodes of M^-1 K, checking both identities exactly."""
    if not _positive_definite(M) or not _positive_definite(K):
        return None
    try:
        eigen = (M.inv() * K).eigenvects()
        values: list[sp.Expr] = []
        vectors: list[sp.Matrix] = []
        for value, _multiplicity, basis in eigen:
            if not _positive(value):
                return None
            for candidate in basis:
                vector = sp.Matrix(candidate)
                for previous_value, previous in zip(values, vectors, strict=True):
                    if _exactly_zero(value - previous_value):
                        vector -= previous * (previous.T * M * vector)[0]
                norm2 = sp.simplify((vector.T * M * vector)[0])
                if not _positive(norm2):
                    return None
                vectors.append(vector / sp.sqrt(norm2))
                values.append(sp.simplify(value))
                if len(vectors) > M.rows:
                    return None
        U = sp.Matrix.hstack(*vectors)
        diagonal = sp.diag(*values)
        if U.shape != (M.rows, M.cols):
            return None
        if any(not _exactly_zero(x) for x in U.T * M * U - sp.eye(M.rows)):
            return None
        if any(not _exactly_zero(x) for x in U.T * K * U - diagonal):
            return None
        return values, U
    except (ValueError, ZeroDivisionError, NotImplementedError, sp.SympifyError):
        return None


def _compute_oscillator(
    args: FieldQuantizationInput, assumptions: dict[str, list[str]], limits: Limits
) -> dict[str, Any]:
    n = len(args.coordinates)
    if args.lagrangian is not None:
        M, K, force, constant = _lagrangian_matrices(args, assumptions, limits)
    else:
        M = _matrix(args.mass_matrix or [], assumptions, limits)
        K = _matrix(args.stiffness_matrix or [], assumptions, limits)
        force = sp.Matrix([_parse(x, assumptions, limits) for x in (args.force or ["0"] * n)])
        constant = sp.S.Zero
        if M.rows != n or K.rows != n:
            raise ValueError("Matrix dimensions must match coordinates.")
        allowed = set(assumptions) - set(args.coordinates)
        if any(
            symbol.name in set(args.coordinates)
            for expr in (*M, *K, *force)
            for symbol in expr.free_symbols
        ):
            return _result(
                "unsupported",
                "Mass, stiffness and force entries cannot depend on mode coordinates.",
            )
        if not all(_declared(x, allowed) for x in (*M, *K, *force)):
            return _result(
                "conditions_not_satisfied",
                "Declare every free parameter and its reality or sign in assumptions.",
            )
    if M.rows != n or K.rows != n or force.rows != n:
        raise ValueError("The mode matrices and source vector must match coordinates.")
    if M != M.T or K != K.T:
        return _result("unsupported", "The real bosonic mode matrices must be symmetric.")
    modes = _modes(M, K)
    if modes is None:
        return _result(
            "conditions_not_satisfied",
            "Could not establish positive-definite mass and stiffness matrices and a real normal-mode basis.",
        )
    eigenvalues, U = modes
    p = sp.Matrix([sp.Symbol(f"p_{i}", real=True) for i in range(n)])
    q = sp.Matrix([sp.Symbol(name, real=True) for name in args.coordinates])
    omega = sp.Symbol("omega_E", real=True)
    tau = sp.Symbol("tau", real=True)
    hbar = _parse(args.hbar, assumptions, limits)
    if not _positive(hbar) or not _declared(hbar, set(assumptions)):
        return _result(
            "conditions_not_satisfied", "Declare hbar positive (or use a positive exact number)."
        )
    rows: list[dict[str, str]] = []
    checks: list[dict[str, Any] | str] = []
    if args.action in ("canonical", "all"):
        hamiltonian = (
            (p.T * M.inv() * p)[0] / 2 + (q.T * K * q)[0] / 2 - (force.T * q)[0] - constant
        )
        vnames = (
            args.velocities
            if args.lagrangian is not None
            else [f"{name}_dot" for name in args.coordinates]
        )
        velocities = sp.Matrix([sp.Symbol(name, real=True) for name in vnames])
        lag = (
            (velocities.T * M * velocities)[0] / 2
            - (q.T * K * q)[0] / 2
            + (force.T * q)[0]
            + constant
        )
        p_from_l = sp.Matrix([sp.diff(lag, velocity) for velocity in velocities])
        legendre = (p_from_l.T * velocities)[0] - lag
        legendre = sp.simplify(
            legendre.subs(dict(zip(velocities, M.inv() * p_from_l, strict=True)))
        )
        canonical_ok = all(_exactly_zero(x) for x in p_from_l - M * velocities) and _exactly_zero(
            legendre - hamiltonian.subs(dict(zip(p, p_from_l, strict=True)))
        )
        if not canonical_ok:
            return _result(
                "not_verified",
                "The canonical momentum and Legendre transform did not reconstruct the quadratic Lagrangian.",
            )
        rows += [_row("Mass matrix", M), _row("Stiffness matrix", K)]
        rows += [_row("Canonical momentum p = M qdot", p_from_l)]
        rows.append(_row("Hamiltonian", hamiltonian))
        qbar = sp.simplify(K.inv() * force)
        normal_q = sp.Matrix([sp.Symbol(f"Q_{i}", real=True) for i in range(n)])
        normal_p = sp.Matrix([sp.Symbol(f"P_{i}", real=True) for i in range(n)])
        shifted_h = (
            sum((normal_p[i] ** 2 + eigenvalues[i] * normal_q[i] ** 2) / 2 for i in range(n))
            - constant
            - (force.T * K.inv() * force)[0] / 2
        )
        substitutions = dict(zip(q, U * normal_q + qbar, strict=True))
        substitutions.update(dict(zip(p, M * U * normal_p, strict=True)))
        normal_ok = _exactly_zero(sp.simplify(hamiltonian.subs(substitutions) - shifted_h))
        if not normal_ok:
            return _result(
                "not_verified",
                "Normal-mode canonical transformation did not reconstruct the Hamiltonian.",
            )
        rows += [
            _row("Static force shifts the vacuum coordinate to", qbar),
            _row("Mass-normalized normal coordinates", U.T * M * (q - qbar)),
            _row("Normal-mode Hamiltonian", shifted_h),
        ]
        rows.append(
            {
                "label": "Canonical commutation and ladder brackets",
                "latex": r"[q_i,p_j]=i\hbar\delta_{ij},\quad [Q_i,P_j]=i\hbar\delta_{ij},\quad a_i=\frac{\sqrt{\Omega_i}Q_i+iP_i/\sqrt{\Omega_i}}{\sqrt{2\hbar}},\quad [a_i,a_j^\dagger]=\delta_{ij}",
            }
        )
        rows.append(
            {
                "label": "Ground-state pairing and Heisenberg evolution",
                "latex": r"\langle 0|a_i a_j^\dagger|0\rangle=\delta_{ij},\quad \langle 0|a_i^\dagger a_j|0\rangle=0,\quad [H,a_i]=-\hbar\Omega_i a_i,\quad \dot a_i=-i\Omega_i a_i",
            }
        )
        ladder_terms = [
            rf"\hbar {to_latex(sp.sqrt(eigenvalues[i]))}\left(a_{{{i}}}^\dagger a_{{{i}}}+\frac12\right)"
            for i in range(n)
        ]
        energy_shift = sp.simplify(constant + (force.T * K.inv() * force)[0] / 2)
        ladder_hamiltonian = r",\quad ".join(ladder_terms)
        if not _exactly_zero(energy_shift):
            ladder_hamiltonian += rf" - {to_latex(energy_shift)}"
        ladder_identity = all(
            _exactly_zero(
                hbar
                * sp.sqrt(eigenvalues[i])
                * (
                    (
                        sp.sqrt(eigenvalues[i]) * normal_q[i] ** 2
                        + normal_p[i] ** 2 / sp.sqrt(eigenvalues[i])
                        - hbar
                    )
                    / (2 * hbar)
                    + sp.Rational(1, 2)
                )
                - (normal_p[i] ** 2 + eigenvalues[i] * normal_q[i] ** 2) / 2
            )
            for i in range(n)
        )
        rows.append(
            {"label": "Normal-mode Hamiltonian in ladder operators", "latex": ladder_hamiltonian}
        )
        checks.append(
            {"name": "Legendre transform and positive-definite M,K", "passed": canonical_ok}
        )
        checks.append(
            {
                "name": "M-orthonormal normal-mode transform preserves canonical brackets and Hamiltonian",
                "passed": normal_ok
                and ladder_identity
                and all(_exactly_zero(x) for x in U.T * M * U - sp.eye(n)),
            }
        )
    if args.action in ("euclidean_kernel", "wick", "all"):
        kernel = K + omega**2 * M
        inverse = sp.simplify(kernel.inv())
        inverse_ok = all(_exactly_zero(x) for x in kernel * inverse - sp.eye(n))
        if not inverse_ok:
            return _result(
                "not_verified",
                "The Euclidean kernel inverse did not multiply back to the identity.",
            )
        roots = [sp.sqrt(value) for value in eigenvalues]
        tau_abs = sp.Abs(tau)
        time_kernel = sp.zeros(n)
        for i, root in enumerate(roots):
            col = U[:, i]
            time_kernel += hbar * col * col.T * sp.exp(-root * tau_abs) / (2 * root)
        jump = sp.simplify(-hbar * M.inv())
        if any(not _exactly_zero(x) for x in sp.simplify(U * U.T - M.inv())):
            return _result("not_verified", "Normal-mode completeness did not give M inverse.")
        tau_plus = sp.Symbol("tau", positive=True)
        tau_minus = sp.Symbol("tau", negative=True)
        time_plus = sp.zeros(n)
        time_minus = sp.zeros(n)
        for i, root in enumerate(roots):
            col = U[:, i]
            time_plus += hbar * col * col.T * sp.exp(-root * tau_plus) / (2 * root)
            time_minus += hbar * col * col.T * sp.exp(root * tau_minus) / (2 * root)
        right_derivative = sp.simplify(time_plus.diff(tau_plus).subs(tau_plus, 0))
        left_derivative = sp.simplify(time_minus.diff(tau_minus).subs(tau_minus, 0))
        computed_jump = right_derivative - left_derivative
        rows += [
            _row("Euclidean inverse kernel (hbar-free)", inverse),
            _row("Physical Euclidean two-point kernel", hbar * inverse),
            _row("Decaying time kernel", time_kernel),
            _row("Time kernel branch for tau > 0", time_plus),
            _row("Time kernel branch for tau < 0", time_minus),
            _row("Right derivative at coincidence (tau = 0+)", right_derivative),
            _row("Left derivative at coincidence (tau = 0-)", left_derivative),
            {
                **_row("Equal-time derivative jump", jump),
                "condition": "Right derivative minus left derivative.",
            },
        ]
        checks.append({"name": "(K + omega_E^2 M) G_E = I", "passed": inverse_ok})
        checks.append(
            {
                "name": "Independent tau branches give jump = -hbar M^{-1}",
                "passed": all(_exactly_zero(x) for x in computed_jump - jump),
            }
        )
    if args.action in ("wick", "all"):
        source = sp.Matrix([sp.Symbol(f"J_{i}", real=True) for i in range(n)])
        if args.source is not None:
            source_assumptions = (
                assumptions
                if args.source_kind == "static"
                else {**assumptions, "omega_E": ["real"]}
            )
            source = sp.Matrix([_parse(x, source_assumptions, limits) for x in args.source])
            allowed = set(source_assumptions) - set(args.coordinates)
            if not all(_declared(x, allowed) for x in source):
                return _result(
                    "unsupported", "Declare every source parameter with its reality or sign."
                )
        qbar = sp.simplify(K.inv() * force)
        if args.source_kind == "static":
            generic_source = sp.Matrix([sp.Symbol(f"J_{i}", real=True) for i in range(n)])
            generic_log = (
                (generic_source.T * K.inv() * generic_source)[0] / 2 + (generic_source.T * qbar)[0]
            ) / hbar
            source_for_functional = generic_source
            if args.source is not None:
                source_for_functional = sp.Matrix(
                    [_parse(x, assumptions, limits) for x in args.source]
                )
                allowed_source = set(assumptions) - set(args.coordinates)
                if not all(_declared(x, allowed_source) for x in source_for_functional):
                    return _result(
                        "unsupported",
                        "Declare static source parameters with their signs or reality; sources cannot depend on mode coordinates.",
                    )
            source_action = (
                (source_for_functional.T * K.inv() * source_for_functional)[0] / 2
                + (source_for_functional.T * qbar)[0]
            ) / hbar
            source_functional = sp.exp(source_action)
            rows.append(
                _row("Static normalized Gaussian source log per unit Euclidean time", source_action)
            )
            rows.append(
                _row(
                    "Static normalized Gaussian source functional per unit time", source_functional
                )
            )
            rows.append(
                _row("Static-source mean coordinate", qbar + K.inv() * source_for_functional)
            )
            rows.append(_row("Static-source connected response per unit time", K.inv() / hbar))
            static_check = sp.hessian(generic_log, list(generic_source))
            static_mean = sp.Matrix([hbar * sp.diff(generic_log, item) for item in generic_source])
            checks.append(
                {
                    "name": "Static source derivatives give K^{-1}/hbar and the shifted mean",
                    "passed": all(_exactly_zero(x) for x in static_check - K.inv() / hbar)
                    and all(
                        _exactly_zero(x) for x in static_mean - (qbar + K.inv() * generic_source)
                    ),
                }
            )
        else:
            Jm = sp.Matrix([sp.Function(f"J_{i}")(-omega) for i in range(n)])
            Jp = sp.Matrix([sp.Function(f"J_{i}")(omega) for i in range(n)])
            if args.source is not None:
                source_at_w = sp.Matrix(
                    [_parse(x, {**assumptions, "omega_E": ["real"]}, limits) for x in args.source]
                )
                allowed_source = (set(assumptions) - set(args.coordinates)) | {"omega_E"}
                if not all(_declared(x, allowed_source) for x in source_at_w):
                    return _result(
                        "unsupported",
                        "Declare Fourier-source parameters with their signs or reality; sources cannot depend on mode coordinates.",
                    )
                source_at_minus_w = source_at_w.subs(omega, -omega)
                Jm, Jp = source_at_minus_w, source_at_w
            exponent = (Jm.T * inverse * Jp)[0] / (2 * hbar)
            mean_source = (Jm.T * (2 * sp.pi * sp.DiracDelta(omega) * qbar))[0] / hbar
            rows.append(_fourier_convention())
            rows.append(
                _row("Fourier-source functional exponent integrand", exponent + mean_source)
            )
            rows.append(_row("Frequency-space connected covariance", hbar * inverse))
        rows.append(
            {
                "label": "Centered four-point Wick rule",
                "latex": r"\langle\delta q_i\delta q_j\delta q_k\delta q_l\rangle=C_{ij}C_{kl}+C_{ik}C_{jl}+C_{il}C_{jk},\quad \delta q=q-\langle q\rangle",
            }
        )
        checks.append(
            {
                "name": "Gaussian source derivatives yield the centered Wick four-point identity",
                "passed": _verify_wick_identity(),
            }
        )
    return _result(
        "ok",
        "Computed the supplied stable real quadratic bosonic mode system.",
        rows=rows,
        checks=checks,
        conditions=[
            "Finite oscillator-mode regulator; M and K are symmetric positive definite.",
            "Canonical brackets are the quantization convention; the displayed pairing assumes the stable ground-state vacuum.",
            "Euclidean weight exp(-S_E/hbar); the inverse kernel is hbar-free and physical covariances include hbar.",
        ],
    )


def _compute_scalar_field(
    args: FieldQuantizationInput, assumptions: dict[str, list[str]], limits: Limits
) -> dict[str, Any]:
    field_name = "phi_k"
    velocity_name = "phidot_k"
    local_assumptions = {
        **assumptions,
        **{name: ["real"] for name in ("phi", "phidot", "grad_x", "grad_y", "grad_z")},
    }
    if args.lagrangian is not None:
        coefficients = _scalar_density_coefficients(args, local_assumptions, limits)
        if isinstance(coefficients, dict):
            return coefficients
        zt, m2, zx = coefficients
    else:
        zt = _parse(args.kinetic, assumptions, limits)
        m2 = _parse(args.mass_squared, assumptions, limits)
        zx = _parse(args.gradient_coefficient, assumptions, limits)
    kvals = [_parse(k, local_assumptions, limits) for k in args.momentum]
    allowed = set(local_assumptions)
    if not all(_declared(x, allowed) for x in (zt, m2, zx, *kvals)):
        return _result(
            "conditions_not_satisfied",
            "Declare every scalar-field parameter with its sign or reality.",
        )
    if not _positive(zt) or not _positive(m2) or not _positive(zx):
        return _result(
            "conditions_not_satisfied",
            "The kinetic coefficient, mass squared, and gradient coefficient must each be established positive.",
        )
    if not all(value.is_real is True for value in kvals):
        return _result("conditions_not_satisfied", "Each momentum component must be real.")
    k_squared = sp.Add(*(value**2 for value in kvals))
    omega_sq = sp.simplify((m2 + zx * k_squared) / zt)
    omega = sp.sqrt(omega_sq)
    if not _positive(omega_sq):
        return _result(
            "conditions_not_satisfied", "Could not establish a positive squared mode frequency."
        )
    hbar = _parse(args.hbar, assumptions, limits)
    if not _positive(hbar) or not _declared(hbar, set(assumptions)):
        return _result(
            "conditions_not_satisfied", "Declare hbar positive (or use a positive exact number)."
        )
    nu = sp.Symbol("omega_E", real=True)
    tau = sp.Symbol("tau", real=True)
    q = sp.Symbol(field_name, real=True)
    velocity = sp.Symbol(velocity_name, real=True)
    rows: list[dict[str, str]] = []
    checks: list[dict[str, Any] | str] = []
    if args.action in ("canonical", "all"):
        momentum = zt * velocity
        hamiltonian = momentum**2 / (2 * zt) + (m2 + zx * k_squared) * q**2 / 2
        lagrangian = zt * velocity**2 / 2 - (m2 + zx * k_squared) * q**2 / 2
        legendre = sp.simplify((momentum * velocity - lagrangian).subs(velocity, momentum / zt))
        canonical_ok = _exactly_zero(sp.diff(lagrangian, velocity) - momentum) and _exactly_zero(
            legendre - hamiltonian
        )
        if not canonical_ok:
            return _result(
                "not_verified",
                "The scalar-mode canonical transform did not reconstruct the supplied coefficients.",
            )
        rows += [
            _row("Mode Lagrangian", lagrangian),
            _row("Mode frequency squared", omega_sq),
            _row("Canonical momentum", momentum),
            _row("Mode Hamiltonian", hamiltonian),
            {
                "label": "Canonical field-mode brackets and ladder pairing",
                "latex": r"[\phi_{\mathbf{k}},\pi_{\mathbf{k}'}]=i\hbar\delta_{\mathbf{k},\mathbf{k}'},\quad Q_{\mathbf{k}}=\sqrt{Z_t}\phi_{\mathbf{k}},\quad P_{\mathbf{k}}=\pi_{\mathbf{k}}/\sqrt{Z_t},\quad a_{\mathbf{k}}=\frac{\sqrt{\Omega_{\mathbf{k}}}Q_{\mathbf{k}}+iP_{\mathbf{k}}/\sqrt{\Omega_{\mathbf{k}}}}{\sqrt{2\hbar}},\quad [a_{\mathbf{k}},a_{\mathbf{k}'}^\dagger]=\delta_{\mathbf{k},\mathbf{k}'},\quad \langle0|a_{\mathbf{k}}a_{\mathbf{k}'}^\dagger|0\rangle=\delta_{\mathbf{k},\mathbf{k}'}",
            },
            {
                "label": "Field-mode Hamiltonian in ladder operators and Heisenberg evolution",
                "latex": r"H_{\mathbf{k}}=\hbar\Omega_{\mathbf{k}}\left(a_{\mathbf{k}}^\dagger a_{\mathbf{k}}+\frac12\right),\quad [H_{\mathbf{k}},a_{\mathbf{k}}]=-\hbar\Omega_{\mathbf{k}}a_{\mathbf{k}},\quad \dot a_{\mathbf{k}}=-i\Omega_{\mathbf{k}}a_{\mathbf{k}}",
            },
        ]
        checks.append({"name": "Canonical momentum and Legendre transform", "passed": canonical_ok})
    if args.action in ("euclidean_kernel", "wick", "all"):
        inverse = 1 / (zt * nu**2 + m2 + zx * k_squared)
        time_kernel = hbar * sp.exp(-omega * sp.Abs(tau)) / (2 * zt * omega)
        branch_plus = hbar * sp.exp(-omega * tau) / (2 * zt * omega)
        branch_minus = hbar * sp.exp(omega * tau) / (2 * zt * omega)
        right_derivative = sp.simplify(sp.diff(branch_plus, tau).subs(tau, 0))
        left_derivative = sp.simplify(sp.diff(branch_minus, tau).subs(tau, 0))
        rows += [
            _row("Euclidean inverse kernel (hbar-free)", inverse),
            _row("Physical Fourier two-point function", hbar * inverse),
            _row("Euclidean decaying time kernel", time_kernel),
            _row("Time kernel branch for tau > 0", branch_plus),
            _row("Time kernel branch for tau < 0", branch_minus),
            _row("Right derivative at coincidence (tau = 0+)", right_derivative),
            _row("Left derivative at coincidence (tau = 0-)", left_derivative),
            {
                **_row("Equal-time derivative jump", -hbar / zt),
                "condition": "Right derivative minus left derivative.",
            },
        ]
        checks.append(
            {
                "name": "Inverse kernel times Euclidean quadratic kernel equals one",
                "passed": _exactly_zero((zt * nu**2 + m2 + zx * k_squared) * inverse - 1),
            }
        )
        actual_jump = right_derivative - left_derivative
        checks.append(
            {
                "name": "The two tau branches give derivative jump -hbar/kinetic",
                "passed": _exactly_zero(actual_jump + hbar / zt),
            }
        )
    if args.action in ("wick", "all"):
        if args.source_kind == "static":
            J_symbol = sp.Symbol("J", real=True)
            J_value = _parse(args.source[0], assumptions, limits) if args.source else J_symbol
            if args.source and not _declared(J_value, set(assumptions)):
                return _result(
                    "unsupported", "Declare static source parameters with their signs or reality."
                )
            log_functional = J_value**2 / (2 * hbar * (m2 + zx * k_squared))
            source_functional = sp.exp(log_functional)
            rows.append(
                _row(
                    "Static-source normalized Gaussian log per unit Euclidean time", log_functional
                )
            )
            rows.append(
                _row(
                    "Static-source normalized Gaussian functional per unit time", source_functional
                )
            )
            rows.append(_row("Static-source mean field mode", J_value / (m2 + zx * k_squared)))
            rows.append(
                _row(
                    "Static-source connected response per unit time",
                    1 / (hbar * (m2 + zx * k_squared)),
                )
            )
            generic_functional = sp.exp(J_symbol**2 / (2 * hbar * (m2 + zx * k_squared)))
            static_check = sp.diff(sp.log(generic_functional), J_symbol, 2)
            static_mean = hbar * sp.diff(sp.log(generic_functional), J_symbol)
            checks.append(
                {
                    "name": "Static source derivatives give K^{-1}/hbar and the shifted mean",
                    "passed": _exactly_zero(static_check - 1 / (hbar * (m2 + zx * k_squared)))
                    and _exactly_zero(static_mean - J_symbol / (m2 + zx * k_squared)),
                }
            )
        else:
            rows.append(
                {
                    "label": "Continuum Fourier source convention",
                    "latex": r"\log\frac{Z[J]}{Z[0]}=\int\frac{d\omega_E}{2\pi}\frac{d^d k}{(2\pi)^d}\,\frac{J(-\omega_E,-\mathbf{k})G_E(\omega_E,\mathbf{k})J(\omega_E,\mathbf{k})}{2\hbar}",
                }
            )
            rows.append(
                {
                    "label": "Continuum Fourier convention",
                    "latex": r"\phi(\tau,\mathbf{x})=\int\frac{d^d k}{(2\pi)^d}\,\phi_{\mathbf{k}}(\tau)e^{i\mathbf{k}\cdot\mathbf{x}},\quad \phi_{-\mathbf{k}}=\phi_{\mathbf{k}}^*",
                }
            )
            Jm = sp.Function("J")(-nu, *[-value for value in kvals])
            Jp = sp.Function("J")(nu, *kvals)
            if args.source is not None:
                source_at_w = _parse(args.source[0], {**assumptions, "omega_E": ["real"]}, limits)
                if not _declared(source_at_w, set(assumptions) | {"omega_E"}):
                    return _result(
                        "unsupported",
                        "Declare Fourier-source parameters with their signs or reality.",
                    )
                Jp = source_at_w
                Jm = source_at_w.subs(nu, -nu)
            rows.append(
                _row("Fourier-source functional exponent integrand", Jm * inverse * Jp / (2 * hbar))
            )
            rows.append(
                {
                    "label": "Fourier delta normalization",
                    "latex": r"\langle\phi(\omega,\mathbf{k})\phi(\omega',\mathbf{k}')\rangle_c=(2\pi)^{d+1}\delta(\omega+\omega')\delta^{(d)}(\mathbf{k}+\mathbf{k}')\,\hbar G_E(\omega,\mathbf{k})",
                }
            )
        rows.append(
            {
                "label": "Centered four-point Wick rule",
                "latex": r"\langle\delta\phi_1\delta\phi_2\delta\phi_3\delta\phi_4\rangle=C_{12}C_{34}+C_{13}C_{24}+C_{14}C_{23},\quad \delta\phi=\phi-\langle\phi\rangle",
            }
        )
        checks.append(
            {
                "name": "Gaussian source derivatives yield the centered Wick four-point identity",
                "passed": _verify_wick_identity(),
            }
        )
    return _result(
        "ok",
        "Computed one free real scalar Fourier mode; the field uses the stated continuum Fourier normalization.",
        rows=rows,
        checks=checks,
        conditions=[
            "Free real scalar field; positive kinetic coefficient, mass squared and gradient coefficient.",
            "Canonical brackets are the quantization convention; the displayed pairing assumes the stable ground-state vacuum.",
            "Euclidean action weight exp(-S_E/hbar); inverse kernel is hbar-free, physical correlators carry hbar.",
            "Fourier convention: phi(tau,x)=integral d^d k/(2 pi)^d phi_k(tau) exp(i k.x), with phi_-k=phi_k conjugate; no volume normalization is inferred.",
        ],
    )


def _scalar_density_coefficients(
    args: FieldQuantizationInput, assumptions: dict[str, list[str]], limits: Limits
) -> tuple[sp.Expr, sp.Expr, sp.Expr] | dict[str, Any]:
    """Extract an isotropic free scalar density from named field/derivative placeholders."""
    placeholders = ["phi", "phidot", "grad_x", "grad_y", "grad_z"]
    unused_gradients = placeholders[2 + args.spatial_dimension :]
    expression = _parse(args.lagrangian or "", assumptions, limits)
    allowed = set(assumptions)
    if not _declared(expression, allowed):
        return _result(
            "conditions_not_satisfied",
            "Declare every scalar-density parameter with its sign or reality.",
        )
    symbols = [sp.Symbol(name, real=True) for name in placeholders]
    phi, phidot, *gradients = symbols
    if any(expression.has(sp.Symbol(name, real=True)) for name in unused_gradients):
        return _result(
            "unsupported",
            "The density uses a spatial-gradient placeholder outside spatial_dimension.",
        )
    zt = sp.diff(expression, phidot, 2)
    mass2 = -sp.diff(expression, phi, 2)
    gradient_coefficients = [
        -sp.diff(expression, grad, 2) for grad in gradients[: args.spatial_dimension]
    ]
    if not gradient_coefficients:
        return _result(
            "parse_error", "The spatial dimension must include at least one gradient component."
        )
    gradient = gradient_coefficients[0]
    if any(not _exactly_zero(item - gradient) for item in gradient_coefficients[1:]):
        return _result(
            "unsupported",
            "Anisotropic gradient coefficients are not supported by this scalar-mode action.",
        )
    coefficients = (zt, mass2, gradient)
    if any(
        symbol.name in placeholders
        for coefficient in coefficients
        for symbol in coefficient.free_symbols
    ):
        return _result(
            "unsupported",
            "Kinetic, mass and gradient coefficients must be constant in the fields and their derivatives.",
        )
    if any(
        not _exactly_zero(sp.diff(expression, left, right))
        for i, left in enumerate(symbols)
        for right in symbols[i + 1 :]
    ):
        return _result(
            "unsupported", "Mixed time/space derivatives or mixed scalar terms are not supported."
        )
    zero = dict.fromkeys(symbols, sp.S.Zero)
    if any(not _exactly_zero(sp.diff(expression, symbol).subs(zero)) for symbol in symbols):
        return _result(
            "unsupported", "Linear field or derivative terms require a separate source convention."
        )
    if not _exactly_zero(expression.subs(zero)):
        return _result("unsupported", "A nonzero vacuum-energy offset is not silently discarded.")
    reconstructed = (
        zt * phidot**2 / 2
        - mass2 * phi**2 / 2
        - gradient * sum(component**2 for component in gradients[: args.spatial_dimension]) / 2
    )
    if not _exactly_zero(expression - reconstructed):
        return _result(
            "unsupported", "The scalar density is not exactly the isotropic free quadratic form."
        )
    return zt, mass2, gradient


def op_field_quantization(payload: dict[str, Any]) -> dict[str, Any]:
    started = time.monotonic()
    try:
        args = FieldQuantizationInput.model_validate(payload.get("input", payload))
    except (ValidationError, AttributeError, TypeError):
        return _result(
            "parse_error",
            "Provide a bounded quadratic mode system with explicit coordinates, conventions and coefficients.",
        )
    assumptions: dict[str, list[str]] = {
        name: [str(kind) for kind in kinds] for name, kinds in args.assumptions.items()
    }
    if args.system == "oscillator":
        assumptions.update({name: ["real"] for name in (*args.coordinates, *args.velocities)})
    try:
        if args.system == "oscillator":
            result = _compute_oscillator(
                args,
                assumptions,
                Limits(
                    max_input_chars=400,
                    max_tree_nodes=300,
                    max_tree_depth=30,
                    max_pow_exponent=12,
                    max_int_digits=24,
                    timeout_seconds=2.0,
                ),
            )
        else:
            result = _compute_scalar_field(
                args,
                assumptions,
                Limits(
                    max_input_chars=400,
                    max_tree_nodes=300,
                    max_tree_depth=30,
                    max_pow_exponent=12,
                    max_int_digits=24,
                    timeout_seconds=2.0,
                ),
            )
    except LimitError:
        result = _result(
            "resource_limit", "The bounded symbolic calculation exceeded its resource limit."
        )
    except _UnsupportedFieldInput as exc:
        result = _result("unsupported", str(exc))
    except ParseError as exc:
        result = _result("parse_error", str(exc))
    except (ValueError, TypeError, RecursionError, ZeroDivisionError, sp.SympifyError) as exc:
        message = (
            str(exc) if isinstance(exc, ValueError) else "The expression could not be read safely."
        )
        result = _result("parse_error", message)
    except Exception:
        result = _result("not_verified", "The symbolic calculation did not complete verification.")
    if result.get("status") == "ok":
        checks = result.get("checks")
        if (
            not isinstance(checks, list)
            or not checks
            or any(isinstance(check, dict) and check.get("passed") is not True for check in checks)
        ):
            result = _result(
                "not_verified",
                "A required internal verification did not pass; formula rows are withheld.",
            )
    rows = result.get("rows")
    if isinstance(rows, list) and any(
        not isinstance(row, dict)
        or not isinstance(row.get("latex"), str)
        or len(row["latex"]) > 6000
        for row in rows
    ):
        result = _result("resource_limit", "A symbolic result exceeded the bounded output size.")
    result["duration_ms"] = int((time.monotonic() - started) * 1000)
    return result
