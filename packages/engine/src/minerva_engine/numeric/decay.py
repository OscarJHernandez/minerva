"""Two-body decay ranges in a lab frame, in natural units with c = 1."""

from fractions import Fraction

import mpmath as mp
import sympy as sp

from ..models import Status
from .compute import (
    DPS,
    NumericRefusal,
    _agreed_sign,
    _Comparison,
    _finish,
    _mpf,
    _rational,
    _value,
    read_number,
)
from .models import DECAY_VALUES, DecayDirection, NumericInput, NumericResult

_ROWS = (
    ("energy_min", "minimum lab energy"),
    ("energy_max", "maximum lab energy"),
    ("longitudinal_min", "minimum signed longitudinal lab momentum"),
    ("longitudinal_max", "maximum signed longitudinal lab momentum"),
    ("transverse_min", "minimum transverse lab momentum magnitude"),
    ("transverse_max", "maximum transverse lab momentum magnitude"),
    ("rest_energy", "daughter energy in the parent rest frame"),
    ("rest_momentum", "daughter momentum magnitude in the parent rest frame"),
    ("boost_beta", "lab boost beta"),
    ("boost_gamma", "lab boost gamma"),
)
_DIRECTIONS: dict[str, DecayDirection] = {
    "negative": "backward",
    "zero": "zero",
    "positive": "forward",
}
_ANGLE_NOTES = {
    "longitudinal_min": "The longitudinal minimum occurs at a rest-frame emission angle of 180 degrees.",
    "longitudinal_max": "The longitudinal maximum occurs at a rest-frame emission angle of 0 degrees.",
    "transverse_min": "The transverse minimum occurs at rest-frame emission angles of 0 and 180 degrees.",
    "transverse_max": "The transverse maximum occurs at a rest-frame emission angle of 90 degrees.",
    "energy_min": "The lab energy minimum occurs at a rest-frame emission angle of 180 degrees.",
    "energy_max": "The lab energy maximum occurs at a rest-frame emission angle of 0 degrees.",
}
_DERIVATION_LATEX = (
    r"E^*=\frac{M^2+m_1^2-m_2^2}{2M}",
    r"q=\sqrt{(E^*)^2-m_1^2}",
    r"p_\parallel=\gamma(q\cos\theta^*+\beta E^*)",
    r"p_\perp=q\sin\theta^*",
    r"E_{\rm lab}=\gamma(E^*+\beta q\cos\theta^*)",
)


def _boost(
    mass: Fraction, target: Fraction, other: Fraction, momentum: Fraction
) -> tuple[sp.Expr, ...]:
    """The exact route uses the rest-frame momenta and an active boost into the lab."""
    m, m1, m2, p = map(_rational, (mass, target, other, momentum))
    energy = (m**2 + m1**2 - m2**2) / (2 * m)
    q = sp.sqrt((m**2 - (m1 + m2) ** 2) * (m**2 - (m1 - m2) ** 2)) / (2 * m)
    boost = p / m  # gamma beta
    gamma = sp.sqrt(1 + boost**2)
    return (
        gamma * energy - boost * q,
        gamma * energy + boost * q,
        boost * energy - gamma * q,
        boost * energy + gamma * q,
        sp.S.Zero,
        q,
        energy,
        q,
        boost / gamma,
        gamma,
    )


def _lab_shell(
    mass: Fraction, target: Fraction, other: Fraction, momentum: Fraction
) -> tuple[tuple[mp.mpf, ...], tuple[int, int]]:
    """Independently solve the lab mass-shell equations and extremize transverse momentum."""
    # With E_parent E - P p_z = C, the zero-transverse endpoints solve
    # m² p_z² - 2PC p_z + E_parent² m1² - C² = 0.
    m_sq = mass**2
    invariant = (m_sq + target**2 - other**2) / 2
    lab_energy_sq = m_sq + momentum**2
    discriminant = invariant**2 - m_sq * target**2
    midpoint = momentum * invariant
    spread_sq = lab_energy_sq * discriminant
    # Both terms are nonnegative. Rational comparison remains exact at a zero endpoint.
    gap = midpoint**2 - spread_sq
    minimum_sign = int(gap > 0) - int(gap < 0)
    maximum_sign = int(midpoint > 0 or spread_sq > 0)
    with mp.workdps(DPS):
        spread = mp.sqrt(_mpf(spread_sq))
        # Rationalize the difference to avoid cancellation at a nearly stationary endpoint.
        total = _mpf(midpoint) + spread
        lower = _mpf(gap) / (total * _mpf(m_sq)) if total else mp.mpf(0)
        upper = total / _mpf(m_sq)
        e_parent = mp.sqrt(_mpf(lab_energy_sq))
        e_low = (_mpf(invariant) + _mpf(momentum) * lower) / e_parent
        e_high = (_mpf(invariant) + _mpf(momentum) * upper) / e_parent
        # The lab transverse momentum squared is a concave quadratic in p_z,
        # with maximum at the midpoint of the two collinear endpoints.
        peak = mp.sqrt(_mpf(discriminant / m_sq))
        rest_energy = _mpf(invariant / mass)
        beta = _mpf(momentum) / e_parent
        gamma = e_parent / _mpf(mass)
    return (
        e_low,
        e_high,
        lower,
        upper,
        mp.mpf(0),
        peak,
        rest_energy,
        peak,
        beta,
        gamma,
    ), (minimum_sign, maximum_sign)


def two_body_decay(data: NumericInput) -> NumericResult:
    if data.values.keys() != set(DECAY_VALUES):
        raise NumericRefusal(
            Status.PARSE_ERROR,
            "missing_value",
            f"give exactly these four values: {', '.join(DECAY_VALUES)}",
        )
    mass, target, other, momentum = (read_number(data.values[key], key) for key in DECAY_VALUES)
    if mass <= 0 or target < 0 or other < 0 or momentum < 0 or mass < target + other:
        raise NumericRefusal(
            Status.CONDITIONS_NOT_SATISFIED,
            "invalid_decay",
            "require a positive parent mass, nonnegative daughter masses, their sum at most the parent "
            "mass, and nonnegative parent momentum along the positive lab axis",
        )
    if mass == target + other and (not target or not other):
        raise NumericRefusal(
            Status.UNSUPPORTED,
            "invalid_decay",
            "at this threshold a massless daughter would have zero four-momentum",
        )
    values = _boost(mass, target, other, momentum)
    independent, signs = _lab_shell(mass, target, other, momentum)
    comparison = _Comparison(f"lab mass shell solved independently at {DPS} digits")
    # At either collinear endpoint the unobserved daughter must carry
    # the remaining four-momentum and lie on its own mass shell.
    m, m1, m2, p = map(_rational, (mass, target, other, momentum))
    parent_energy = sp.sqrt(m**2 + p**2)
    for energy, longitudinal in zip(values[:2], values[2:4], strict=True):
        comparison.same(sp.expand(energy**2 - longitudinal**2 - m1**2) == 0)
        recoil = (parent_energy - energy) ** 2 - (p - longitudinal) ** 2
        comparison.same(sp.expand(recoil - m2**2) == 0)
    selected = set(data.decay_outputs or _ANGLE_NOTES)
    rows = []
    for (key, label), exact, checked in zip(_ROWS, values, independent, strict=True):
        comparison.mp(exact, checked, allow_absolute_floor=False)
        if key in selected or key not in _ANGLE_NOTES:
            rows.append(_value(key, label, exact, data.digits))
    directions = {}
    for (key, _), exact, checked_sign in zip(_ROWS[2:4], values[2:4], signs, strict=True):
        sign = _agreed_sign(exact, mp.mpc(checked_sign))
        comparison.same(sign is not None)
        if sign is not None and key in selected:
            directions[key] = _DIRECTIONS[sign]

    notes = [
        "c=1. Rows refer to the daughter of mass daughter_mass.",
        "The positive longitudinal axis is the parent momentum direction when the parent moves. "
        "When it is at rest, the same ranges apply for any chosen lab axis.",
        "M is the parent mass, m₁ the selected daughter mass, and m₂ the other daughter mass. "
        "E* and q are the selected daughter's energy and momentum magnitude in the parent rest frame. "
        "The angle θ* is measured from the positive longitudinal axis in that frame.",
    ]
    if mass == target + other:
        notes.append(
            "At threshold both daughters are at rest in the parent rest frame; no emission angle is defined."
        )
    else:
        notes.extend(
            note
            for key, note in _ANGLE_NOTES.items()
            if key in selected and (momentum or not key.startswith("energy"))
        )
        if not momentum and {"energy_min", "energy_max"} & selected:
            notes.append("Lab energy is independent of emission angle when the parent is at rest.")
    report = _finish("two_body_decay", rows, comparison, data.digits, notes)
    if report.status is Status.OK:
        report.directions = directions
        report.derivation_latex = list(_DERIVATION_LATEX)
    return report
