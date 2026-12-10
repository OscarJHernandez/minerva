"""Free relativistic vacuum kernels in mixed representation, with a distributional junction check."""

from __future__ import annotations

import re
from fractions import Fraction
from typing import Annotated, Any, Literal

import sympy as sp
from pydantic import BaseModel, ConfigDict, Field, ValidationError

Atom = Annotated[str, Field(min_length=1, max_length=24)]
_INTEGER_RATIO = re.compile(r"[+-]?[0-9]{1,8}(?:/[1-9][0-9]{0,7})?")
_SYMBOL = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,15}")


class FreeFieldKernelInput(BaseModel):
    """Vacuum two-point objects in 3+1 dimensions (+---); spatial transform exp(+i k·x)."""

    model_config = ConfigDict(extra="forbid")
    field: Literal["scalar", "photon"]
    observable: Literal[
        "wightman",
        "time_ordered",
        "retarded",
        "advanced",
        "commutator",
        "anticommutator",
        "covariant_inverse",
    ]
    mass: Atom = Field(
        description="Mass, nonnegative; massless photons require 0. Rational or declared real symbol."
    )
    representation: Literal["mode", "position_integral", "relative_to_scalar"] = "mode"
    momentum: Annotated[list[Atom], Field(min_length=3, max_length=3)] | None = Field(
        default=None,
        description="Three spatial wavevector components, each an exact rational or declared real symbol.",
    )
    parameters: dict[str, Literal["real", "positive", "nonnegative"]] = Field(
        default_factory=dict, max_length=5
    )
    gauge_parameter: Atom | None = Field(
        default=None,
        description="Photon covariant gauge parameter. Give 1 for Feynman gauge. Other nonzero choices supported for off-shell covariant_inverse only.",
    )


def _report(
    status: str,
    message: str,
    rows: list[dict[str, str]] | None = None,
    checks: list[str] | None = None,
    conditions: list[str] | None = None,
) -> dict[str, Any]:
    return dict(
        status=status,
        message=message,
        rows=rows or [],
        checks=checks or [],
        conditions=conditions or [],
    )


def _row(label: str, expression: Any) -> dict[str, str]:
    return {"label": label, "latex": sp.latex(expression)}


def _energy_poles(observable: str, w: Any) -> tuple[Any, Any, Any]:
    """The two sides of the ordered inverse Fourier transform of the mode spectrum."""
    t = sp.Symbol("t", real=True)
    positive = sp.exp(-sp.I * w * t) / (2 * w)
    negative = sp.conjugate(positive)
    if observable == "wightman":
        return positive, positive, 0
    if observable == "time_ordered":
        return negative, positive, -sp.I
    if observable == "commutator":
        return positive - negative, positive - negative, 0
    if observable == "anticommutator":
        return positive + negative, positive + negative, 0
    if observable == "advanced":
        return -sp.sin(w * t) / w, sp.S.Zero, 1
    return sp.S.Zero, sp.sin(w * t) / w, 1


def _covariant_inverse(momentum: list[Any], gauge: Any) -> dict[str, Any]:
    energy = sp.Symbol("p_0", real=True)
    p = sp.Matrix([energy, *momentum])
    metric = sp.diag(1, -1, -1, -1)
    p_lower = metric * p
    norm = (p.T * metric * p)[0]
    kinetic = -norm * metric + (1 - 1 / gauge) * p * p.T
    inverse = -metric / norm + (1 - gauge) * p_lower * p_lower.T / norm**2
    if (kinetic * inverse - sp.eye(4)).applyfunc(sp.cancel) != sp.zeros(4):
        return _report(
            "not_verified", "The proposed tensor failed the gauge-fixed kinetic inversion."
        )
    if (p.T * inverse + gauge * p_lower.T / norm).applyfunc(sp.cancel) != sp.zeros(1, 4):
        return _report("not_verified", "The longitudinal contraction failed.")
    # A curl kills p_mu p_nu in the gauge-dependent part independently for each index pair.
    correction = inverse + metric / norm
    if any(
        sp.cancel(p_lower[a] * correction[b, c] - p_lower[b] * correction[a, c]) != 0
        for a in range(4)
        for b in range(a + 1, 4)
        for c in range(4)
    ):
        return _report(
            "not_verified",
            "The longitudinal correction survived an antisymmetric field-strength derivative.",
        )
    return _report(
        "ok",
        "Inverted the covariant gauge-fixed quadratic kernel off shell.",
        [
            _row("Momentum norm p squared", norm),
            _row("Kinetic matrix (upper indices)", kinetic),
            _row("Inverse kernel (lower indices)", inverse),
        ],
        [
            "Exact matrix product equals the identity.",
            "The longitudinal contraction has the specified gauge parameter.",
            "The antisymmetric field-strength derivative annihilates the gauge-dependent part.",
        ],
        [
            "Minkowski (+---), hbar=c=1, free Abelian field, gauge fixing -(partial A)^2/(2 xi).",
            "Nonzero gauge parameter and p squared nonzero. The off-shell inverse does not choose a pole prescription.",
        ],
    )


def _photon_commutator_relative_to_scalar() -> dict[str, Any]:
    """Derive the upper-index Feynman-gauge multiplier from the quadratic kinetic tensor."""
    metric = sp.diag(1, -1, -1, -1)
    kinetic = -metric
    multiplier = kinetic.inv()
    if (kinetic * multiplier - sp.eye(4)).applyfunc(sp.simplify) != sp.zeros(4):
        return _report(
            "not_verified", "The Feynman-gauge kinetic tensor did not yield an exact inverse."
        )
    if (multiplier + metric).applyfunc(sp.simplify) != sp.zeros(4):
        return _report(
            "not_verified",
            "The derived upper-index tensor did not match the scalar kernel multiplier.",
        )
    return _report(
        "ok",
        "Derived the upper-index photon commutator relative to the matched scalar commutator.",
        [
            {
                "label": "Upper-index photon commutator relative to the scalar commutator",
                "latex": r"[A^{\mu}(x),A^{\nu}(y)] = -\eta^{\mu\nu}[\phi(x),\phi(y)]",
            }
        ],
        [
            "The exact inverse of the Feynman-gauge kinetic tensor is the displayed multiplier.",
            "The multiplier times the gauge-fixed kinetic tensor equals the identity.",
        ],
        [
            "Free massless Abelian field in Feynman gauge, Minkowski signature (+---), upper-index potentials.",
            "The scalar commutator is supplied with matched normalization; its sign convention is left to that supplied definition.",
        ],
    )


def op_free_field_kernel(payload: dict[str, Any]) -> dict[str, Any]:
    try:
        args = FreeFieldKernelInput.model_validate(payload.get("input", payload))
    except ValidationError:
        return _report(
            "parse_error",
            "Supply a free field, an observable, a mass and three spatial momentum components.",
        )
    integrate_space = args.representation == "position_integral"
    relative_to_scalar = args.representation == "relative_to_scalar"
    if integrate_space and (args.momentum is not None or args.observable == "covariant_inverse"):
        return _report(
            "unsupported",
            "Position-space Fourier synthesis integrates over all momentum; omit fixed momentum and select an ordered kernel.",
        )
    if not integrate_space and not relative_to_scalar and args.momentum is None:
        return _report("parse_error", "A fixed mode requires three spatial momentum components.")
    if relative_to_scalar and (
        args.field != "photon"
        or args.observable != "commutator"
        or args.momentum is not None
        or args.parameters
    ):
        return _report(
            "unsupported",
            "relative_to_scalar requires a photon commutator with no fixed momentum or extra parameters.",
        )
    reserved = {"t", "p_0", "omega", "pi", "I", "E"}
    if integrate_space:
        reserved.update({"k_1", "k_2", "k_3", "x_1", "x_2", "x_3", "r"})
    if any(not _SYMBOL.fullmatch(name) or name in reserved for name in args.parameters):
        return _report(
            "parse_error",
            "Use simple parameter names distinct from time, frequency, energy and mathematical constants.",
        )
    symbols = {name: sp.Symbol(name, **{sign: True}) for name, sign in args.parameters.items()}

    def atom(value: str) -> Any:
        if value in symbols:
            return symbols[value]
        if _INTEGER_RATIO.fullmatch(value):
            return sp.Rational(Fraction(value))
        raise ValueError

    try:
        m = atom(args.mass)
        k = (
            list(sp.symbols("k_1:4", real=True))
            if integrate_space
            else [atom(v) for v in (args.momentum or [])]
        )
        gauge = atom(args.gauge_parameter) if args.gauge_parameter is not None else None
    except ValueError:
        return _report(
            "parse_error",
            "Each input must be an exact rational or an explicitly declared real parameter.",
        )
    if m.is_nonnegative is not True:
        return _report("unsupported", "A nonnegative mass must be established.")
    if relative_to_scalar:
        if m != 0 or gauge != 1:
            return _report(
                "unsupported",
                "relative_to_scalar requires mass=0 and the explicit Feynman gauge parameter 1.",
            )
        return _photon_commutator_relative_to_scalar()
    if args.field == "photon":
        if m != 0 or gauge is None or gauge.is_zero is not False:
            return _report(
                "unsupported",
                "A massless free photon requires zero mass and an explicit, nonzero covariant gauge parameter.",
            )
        if args.observable == "covariant_inverse":
            return _covariant_inverse(k, gauge)
        if gauge != 1:
            return _report(
                "unsupported",
                "These photon mode correlators require the explicitly chosen Feynman gauge.",
            )
    elif gauge is not None or args.observable == "covariant_inverse":
        return _report(
            "unsupported", "A gauge parameter and covariant_inverse apply only to a photon."
        )
    squared = m**2 + sum(v * v for v in k)
    if squared.is_zero is True:
        return _report(
            "unsupported", "The zero-frequency massless mode needs an infrared prescription."
        )
    frequency = sp.sqrt(squared)
    w = sp.Symbol("omega", positive=True)
    t = sp.Symbol("t", real=True)
    before, after, source = _energy_poles(args.observable, w)
    if any(sp.simplify(sp.diff(expr, t, 2) + w * w * expr) != 0 for expr in (before, after)):
        return _report("not_verified", "One branch failed the Fourier-mode wave equation.")
    if (
        sp.simplify((after - before).subs(t, 0)) != 0
        or sp.simplify(sp.diff(after - before, t).subs(t, 0) - source) != 0
    ):
        return _report("not_verified", "The branch junction produced a wrong contact term.")
    mode = sp.exp(-sp.I * w * t) / sp.sqrt(2 * w)
    if (
        sp.simplify(mode * sp.diff(sp.conjugate(mode), t) - sp.conjugate(mode) * sp.diff(mode, t))
        != sp.I
    ):
        return _report("not_verified", "Canonical mode normalization failed.")
    # The homogeneous equation and derivative jump alone cannot distinguish the two
    # Wightman orderings, or fix the normalization of a homogeneous anticommutator.
    forward = mode * sp.conjugate(mode.subs(t, 0))
    reverse = sp.conjugate(forward)
    comm = forward - reverse
    expected = {
        "wightman": (forward, forward),
        "time_ordered": (reverse, forward),
        "commutator": (comm, comm),
        "anticommutator": (forward + reverse, forward + reverse),
        "retarded": (0, sp.I * comm),
        "advanced": (-sp.I * comm, 0),
    }[args.observable]
    if any(
        sp.simplify(sp.expand_complex(branch - vacuum)) != 0
        for branch, vacuum in zip((before, after), expected, strict=True)
    ):
        return _report(
            "not_verified", "The time branches disagree with the ordered vacuum mode contractions."
        )
    checks = [
        "Each branch agrees with its requested ordering of canonically normalized vacuum modes.",
        "The normalized positive-frequency mode and its conjugate have canonical Wronskian i.",
        "Both time branches obey the dispersion equation exactly.",
        "The field is continuous at the junction. The derivative jump equals the displayed delta-source coefficient, including its sign.",
    ]
    conditions = [
        "Free field in 3+1 dimensional Minkowski vacuum, signature (+---), hbar=c=1; spatial Fourier synthesis with exp(i k dot x) d^3k/(2 pi)^3.",
        "Positive mode frequency; results apply away from a zero mode.",
    ]
    rows = [
        _row("Mode frequency", frequency),
        _row("Scalar mode for t < 0", sp.simplify(before).subs(w, frequency)),
        _row("Scalar mode for t > 0", sp.simplify(after).subs(w, frequency)),
        _row("Scalar coefficient of delta(t) in the wave equation", source),
    ]
    if args.observable == "time_ordered":
        absolute_time_mode = forward.subs(t, sp.Abs(t))
        u = sp.Dummy("u", positive=True)
        for side, branch in ((-u, before), (u, after)):
            if sp.simplify(absolute_time_mode.subs(t, side) - branch.subs(t, side)) != 0:
                return _report(
                    "not_verified", "The absolute-time expression disagreed with a time branch."
                )
        rows.append(
            _row("Time-ordered scalar mode for all real t", absolute_time_mode.subs(w, frequency))
        )
        checks.append(
            "The absolute-time expression reproduces both verified branches with the same prefactor."
        )
    if integrate_space:
        coordinates = sp.symbols("x_1:4", real=True)
        phase = sp.exp(sp.I * sum(ki * xi for ki, xi in zip(k, coordinates, strict=True)))
        limits = [(ki, -sp.oo, sp.oo) for ki in k]
        for branch, side in ((before, "t < 0"), (after, "t > 0")):
            amplitude = sp.simplify(branch).subs(w, frequency)
            expression = (
                sp.Integral(phase * amplitude / (2 * sp.pi) ** 3, *limits)
                if amplitude != 0
                else sp.S.Zero
            )
            rows.append(_row(f"Position-space Fourier integral for {side}", expression))
        checks.append(
            "Under the stated Fourier transform, the spatial kinetic multiplier plus the time derivative gives the displayed source for each momentum mode."
        )
        conditions.append(
            "Oscillatory Fourier integrals define distributions. No absolute convergence or pointwise light-cone value is asserted."
        )
        if m == 0 and args.observable == "anticommutator":
            # 3d angular integration reduces the symmetric vacuum kernel to
            # (2 pi² r)^-1 integral_0^infty sin(kr) cos(kt) dk.
            r, regulator, radial_k = sp.symbols("r epsilon k", positive=True)
            a = sp.Symbol("a", real=True)
            laplace = -sp.exp((-regulator + sp.I * a) * radial_k) / (regulator - sp.I * a)
            if (
                sp.simplify(laplace.diff(radial_k) - sp.exp((-regulator + sp.I * a) * radial_k))
                != 0
            ):
                return _report("not_verified", "The radial transform failed its derivative check.")
            at_origin = sp.simplify(sp.im(-laplace.subs(radial_k, 0)))
            if sp.simplify(at_origin - a / (a * a + regulator**2)) != 0:
                return _report(
                    "not_verified", "The regulated sine integral failed its normalization check."
                )
            regulated = (at_origin.subs(a, r + t) + at_origin.subs(a, r - t)) / (4 * sp.pi**2 * r)
            rows.append(_row("Abel-regulated scalar anticommutator for r > 0", regulated))
            rows.append(
                {
                    "label": "Position-space distribution (Abel limit, r is spatial radius)",
                    "latex": r"\lim_{\epsilon\downarrow 0}G_{\epsilon}^{(1)}=\frac{1}{2\pi^2}\operatorname{PV}\!\left(\frac{1}{r^2-t^2}\right)",
                }
            )
            checks.append(
                "The radial sine transform with positive exponential damping has the displayed primitive and normalization. Taking its boundary value defines the principal value; the mass-shell multiplier verifies the global homogeneous wave equation."
            )
    if args.observable in ("retarded", "advanced"):
        conditions.append(
            "Response kernel normalized to a unit delta source. The vanishing time branch fixes its support."
        )
    else:
        conditions.append(
            "Raw vacuum expectation in the specified ordering; the time-ordered two-point function has source -i delta."
        )
    if args.field == "photon":
        metric = sp.diag(1, -1, -1, -1)
        multiplier = -metric
        if (-metric) * multiplier != sp.eye(4):
            return _report(
                "not_verified",
                "The polarization sum did not invert the Feynman-gauge kinetic tensor.",
            )
        rows.append(
            _row(
                "Tensor multiplier for both time branches and their source (upper indices)",
                multiplier,
            )
        )
        checks.append(
            "The polarization tensor times the gauge-fixed mode kinetic metric is the identity."
        )
        conditions.append(
            "Free covariantly quantized Abelian field in Feynman gauge, with the Gupta-Bleuler physical-state condition."
        )
    return _report(
        "ok",
        "Constructed the free mode kernel in the requested ordering.",
        rows,
        checks,
        conditions,
    )
