"""Read and answer self-contained two-body lab kinematics requests."""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction

from minerva_engine.numeric.models import (
    DECAY_VALUES,
    MAX_NUMBER_CHARS,
    DecayOutput,
    NumericResult,
    NumericValue,
)
from pydantic import ValidationError

from .events import Card

_NUM = r"[+-]?(?:\d+/\d+|\d+(?:\.\d+)?|\.\d+)(?!\d|\.\d)"
_UNIT = r"(?:[kmgt]?ev)"


def _quantity(name: str) -> str:
    return rf"(?P<{name}>{_NUM})(?:\s+(?P<{name}_unit>{_UNIT})\b)?"


_PARENT = re.compile(
    r"\b(?:parent (?:has (?:a )?)?(?:rest )?mass(?: is| of|\s*=)?|parent of (?:rest )?mass)"
    rf"\s+{_quantity('mass')}"
)
_MOMENTUM = re.compile(
    r"\b(?:parent(?:'s)? )?lab(?:-frame)? momentum(?: magnitude)?(?: is| of|\s*=)?"
    rf"\s+{_quantity('momentum')}(?:\s+along\s+(?:the\s+)?(?:\+\s*|positive\s+)?[xyz](?:[- ]axis)?)?"
)
_EQUAL = re.compile(
    r"\b(?:both daughters (?:have |of )?mass|two daughters each (?:of |with )?mass)"
    rf"\s+{_quantity('first')}"
)
_UNEQUAL = re.compile(
    r"\b(?:daughter masses|(?:the )?daughters (?:have |with |of )?masses)"
    rf"(?: are|\s*=)?\s+{_quantity('first')}(?:\s+and\s+|\s*,\s*){_quantity('other')}"
)
_SELECTED = re.compile(rf"\b(?:the\s+)?{_quantity('target')}\s+daughter\b")
_ORDER = re.compile(r"\b(first|second) daughter\b")
_NATURAL = re.compile(r"\b(?:work in (?:natural )?units\s+)?c\s*=\s*1\b")
_DECAY = re.compile(r"\btwo[- ]body decay\b|\bdecays? (?:in flight )?(?:to|into)\b")
_BACKWARD_EMISSION = re.compile(
    r"\b(?:directly |exactly )?(?:opposite|against|antiparallel to) (?:the )?boost\b"
)
_AXIS = re.compile(r"\b(?:transverse|perpendicular|longitudinal|parallel|energy)\b")
_EXTREMUM = re.compile(
    r"\b(maximum|max|minimum|min)\s+(?:(?:lab(?:-frame)?|signed)\s+)*"
    r"(transverse|perpendicular|longitudinal|parallel|energy)\b"
)
_REQUEST = re.compile(r"\b(?:what|which|find|give|calculate|compute|determine|obtain|check|show)\b")
_REST_FRAME = re.compile(r"\brest[- ]frame\b")
_ANGLES = re.compile(r"\b(?:directions?|angles?)\b")
_UNITS = {"ev": "eV", "kev": "keV", "mev": "MeV", "gev": "GeV", "tev": "TeV", None: ""}
_POWERS = {"": 0, "meV": -3, "eV": 0, "keV": 3, "MeV": 6, "GeV": 9, "TeV": 12}
# Every way of naming the frame in which the parent is at rest, after `_normalize` has dropped possessives.
_PARENT_FRAME = re.compile(
    r"\brest[- ]frame of (?:the |its )?parent(?: particle)?\b|\bparent particle rest[- ]frame\b|"
    r"\b(?:parent )?(?:cent(?:er|re)[- ]of[- ](?:mass|momentum)|cms?) frame(?: of the (?:parent|decay))?\b"
)
_AXES = {"perpendicular": "transverse", "parallel": "longitudinal"}
_OUTPUTS: dict[str, tuple[DecayOutput, DecayOutput]] = {
    "transverse": ("transverse_min", "transverse_max"),
    "longitudinal": ("longitudinal_min", "longitudinal_max"),
    "energy": ("energy_min", "energy_max"),
}
_WORDS = frozenset(
    re.findall(
        r"[a-z]+",
        """
        a about achieved along am an and angle angles any are at attained axis backward backwards body both
        boost by can correspond corresponding
        calculate check component components compute decay decays daughter daughters determine directly direction
        directions does each emission emit emitted energy exactly extrema find flight for forward frame from
        give has have how i in into is it its lab laboratory longitudinal magnitude max maximum min minimum
        momenta momentum move moves natural obtain occur of opposite or against antiparallel parallel parent
        perpendicular please positive produces range ranges reached rest show sign signed study studying tell that
        the their these to transverse travel two units use using way what when where which will with work would
        want x y z
        """,
    )
)


@dataclass(frozen=True)
class DecayRequest:
    values: dict[str, str]
    outputs: list[DecayOutput]
    unit: str
    stated_units: frozenset[str] = frozenset()

    def arguments(self) -> dict[str, object]:
        return {
            "action": "two_body_decay",
            "values": self.values,
            "decay_outputs": self.outputs,
        }

    def equivalent_arguments(self) -> list[dict[str, object]]:
        """The same request with every value in one of the units the user typed."""
        return [
            {
                **self.arguments(),
                "values": {k: _rescale(v, self.unit, to) for k, v in self.values.items()},
            }
            for to in {self.unit, *self.stated_units}
        ]


def _rescale(value: str, unit: str, to: str) -> str:
    """`140` MeV in GeV is `0.14`; a value already in `to` keeps its spelling."""
    if unit == to:
        return value
    scaled = Fraction(value) * Fraction(10) ** (_POWERS[unit] - _POWERS[to])
    decimal = Decimal(scaled.numerator) / Decimal(scaled.denominator)
    return f"{decimal:f}" if Fraction(decimal) == scaled else str(scaled)


def _output_request(clause: str) -> list[DecayOutput]:
    axes = list(dict.fromkeys(_AXES.get(axis, axis) for axis in _AXIS.findall(clause)))
    if re.search(r"\branges?\b", clause):
        return [key for axis in axes for key in _OUTPUTS[axis]]
    if _BACKWARD_EMISSION.search(clause) and re.search(
        r"\b(?:direction|sign|longitudinal|way)\b", clause
    ):
        return ["longitudinal_min"]
    terms = _EXTREMUM.findall(clause)
    if not terms:
        return []
    if len(terms) == 1 and len(axes) > 1:
        if not re.search(
            r"\b(?:transverse|perpendicular|longitudinal|parallel) and "
            r"(?:transverse|perpendicular|longitudinal|parallel)\b",
            clause,
        ):
            return []
        terms = [(terms[0][0], axis) for axis in axes]
    return [_OUTPUTS[_AXES.get(axis, axis)][int(limit.startswith("max"))] for limit, axis in terms]


def _normalize(source: str) -> str:
    text = " ".join(source.casefold().replace("\u2019", "'").replace("\u2212", "-").split())
    text = re.sub(r"\b(parent|daughter|particle|decay)'s\b", r"\1", text)
    return _PARENT_FRAME.sub("parent rest frame", text)


def _ambiguous_units(source: str) -> bool:
    """Only m has two readings (milli, mega): its capitals decide, and meV beside a larger unit is likely a slip."""
    units = set(re.findall(r"(?i)\b[kmgt]?ev\b", source))
    return any(u.casefold() == "mev" and u not in ("meV", "MeV") for u in units) or (
        "meV" in units and len(units) > 1
    )


def decay_clarification(source: str) -> str:
    """A range calculation cannot decide a missing frame or reinterpret SI prefixes."""
    if len(source) > 1200:
        return ""
    text = _normalize(source)
    if not (_DECAY.search(text) and _PARENT.search(text) and _MOMENTUM.search(text)):
        return ""
    if _ambiguous_units(source):
        return "Which unit do you mean for the masses and momentum? SI prefixes are case-sensitive (meV and MeV differ by a factor of one billion)."
    if _BACKWARD_EMISSION.search(text) and not re.search(
        r"\b(?:in|from) (?:the |its )?(?:parent rest[- ]frame|lab(?:oratory)? frame)\b", text
    ):
        return "Is the emission opposite the boost in the parent rest frame or in the lab? The lab energy depends on that choice."
    return ""


def read_decay_request(source: str) -> DecayRequest | None:
    """Require explicit inputs in energy units (or none) and a closed lab-extrema request."""
    if len(source) > 1200 or decay_clarification(source):
        return None
    text = _normalize(source)
    if not _DECAY.search(text) or not _NATURAL.search(text):
        return None
    if re.search(r"\balong\s+(?:the\s+)?(?:negative\s+|-\s*)[xyz]\b", text):
        return None

    parent = list(_PARENT.finditer(text))
    momentum = list(_MOMENTUM.finditer(text))
    daughters = [*_EQUAL.finditer(text), *_UNEQUAL.finditer(text)]
    if not (len(parent) == len(momentum) == len(daughters) == 1):
        return None
    a, p, d = parent[0], momentum[0], daughters[0]
    unit = a["mass_unit"]
    other = d.groupdict().get("other") or d["first"]
    units = [p["momentum_unit"], d["first_unit"], d.groupdict().get("other_unit", unit)]
    if None in (unit, *units) and set(units) != {unit}:
        return None  # a bare number beside a number with a unit

    def common(value: str, stated: str | None) -> str:
        """`value` in the parent's mass unit; a zero denominator is left for the checks below."""
        if "/" in value and int(value.split("/")[1]) == 0:
            return value
        return _rescale(value, _UNITS[stated], _UNITS[unit])

    boost = common(p["momentum"], units[0])
    target = common(d["first"], units[1])
    other = common(other, units[2] if d.groupdict().get("other") else units[1])
    # Remove declarations before looking for a selector, so only a stated choice can select an unequal daughter.
    for pattern in (_PARENT, _MOMENTUM, _EQUAL, _UNEQUAL, _NATURAL):
        text = pattern.sub(" ", text)
    by_mass = list(_SELECTED.finditer(text))
    by_order = list(_ORDER.finditer(text))
    if len(by_mass) + len(by_order) > 1:
        return None
    try:
        if by_mass:
            selected = by_mass[0]
            if (selected["target_unit"] is None) != (unit is None):
                return None
            chosen = Fraction(common(selected["target"], selected["target_unit"]))
            if chosen == Fraction(other):
                target, other = other, target
            elif chosen != Fraction(target):
                return None
        elif by_order and by_order[0][1] == "second":
            target, other = other, target
        elif not by_order and Fraction(target) != Fraction(other):
            return None
    except (ValueError, ZeroDivisionError):
        return None
    text = _SELECTED.sub("daughter", _ORDER.sub("daughter", text))
    # No extra mathematical input, assumptions, or out-of-scope requests may vanish into a route.
    if re.search(r"[^a-z\s.,?;!-]", text) or set(re.findall(r"[a-z]+", text)) - _WORDS:
        return None
    # The backend computes unrestricted extrema. Only the backward collinear
    # endpoint has a supported constrained reading, in the parent rest frame.
    backward = bool(_BACKWARD_EMISSION.search(text))
    if backward and not re.search(r"\bin the parent rest[- ]frame\b", text):
        return None
    if (
        re.search(
            r"\b(?:emitted|emission|opposite|against|antiparallel|forward|backwards?)\b", text
        )
        and not backward
    ):
        return None
    outputs: list[DecayOutput] = []
    for clause, punctuation in re.findall(r"([^.?!;]+)([.?!;]?)", text):
        if punctuation != "?" and not _REQUEST.search(clause):
            continue
        if re.search(r"\b(?:longitudinal|parallel)\b", clause) and "magnitude" in clause:
            return None
        if re.search(r"\bor\b", clause) and not re.search(
            r"\b(?:forward or backwards?|backwards? or forward)\b", clause
        ):
            return None
        if backward and _BACKWARD_EMISSION.search(clause):
            if _AXIS.findall(clause) == ["energy"] and not re.search(r"\branges?\b", clause):
                outputs.append("energy_min")
                continue
            if re.search(r"\b(?:energy|transverse|perpendicular|maximum|max|ranges?)\b", clause):
                return None
        if not (wanted := _output_request(clause)) and not (
            _REST_FRAME.search(clause) and _ANGLES.search(clause)
        ):
            return None
        outputs.extend(wanted)
    if not outputs or not re.search(r"\b(?:lab|laboratory)\b", text):
        return None
    if backward and (len(outputs) != 1 or outputs[0] not in ("energy_min", "longitudinal_min")):
        return None
    values = dict(zip(DECAY_VALUES, (a["mass"], target, other, boost), strict=True))
    if any(
        len(value) > MAX_NUMBER_CHARS or ("/" in value and int(value.split("/")[1]) == 0)
        for value in values.values()
    ):
        return None
    if backward:
        try:
            if Fraction(boost) <= 0 or Fraction(a["mass"]) <= Fraction(target) + Fraction(other):
                return None  # no boost direction or no emission angle
        except (ValueError, ZeroDivisionError):
            return None
    return DecayRequest(
        values,
        list(dict.fromkeys(outputs)),
        "meV" if re.search(r"\bmeV\b", source) else _UNITS[unit],
        frozenset(_UNITS[u] for u in units if u and re.search(r"\bmeV\b", source) is None),
    )


_DIRECTIONS = {
    "backward": "The component is negative, so the daughter moves opposite the positive longitudinal axis in the lab.",
    "zero": "The component is zero and the daughter is at rest in the lab at this collinear endpoint.",
    "forward": "The component is positive, so the daughter moves along the positive longitudinal axis in the lab.",
}


def _quantity_text(row: NumericValue, unit: str) -> str:
    exact = f"${row.exact_latex}$"
    if row.exact_latex != row.decimal:
        exact += f" (approximately {row.decimal})"
    return exact + (f" {unit}" if unit else "")


def decay_close(card: Card, user_text: str) -> str:
    """Render a verified routed answer without reopening a scope-complete result to model prose."""
    request = read_decay_request(user_text)
    if request is None or card.tool != "evaluate_numeric":
        return ""
    card_request = card.data.get("request")
    if not isinstance(card_request, dict) or any(
        card_request.get(key) != value for key, value in request.arguments().items()
    ):
        return ""
    try:
        report = NumericResult.model_validate(card.data.get("result"))
    except ValidationError:
        return ""
    if (
        report.action != "two_body_decay"
        or report.status != "ok"
        or report.check is None
        or not report.check.passed
        or not report.derivation_latex
    ):
        return ""
    rows = {row.key: row for row in report.values if row.exact_latex is not None}
    if (
        not {*request.outputs, "rest_energy", "rest_momentum", "boost_beta", "boost_gamma"}
        <= rows.keys()
    ):
        return ""
    if any(
        key.startswith("longitudinal") and key not in report.directions for key in request.outputs
    ):
        return ""

    unit = request.unit
    axis = (
        "Take the parent's direction of motion as the positive longitudinal lab axis."
        if rows["boost_beta"].exact_text != "0"
        else "The parent is at rest in the lab, so any longitudinal axis gives the same ranges."
    )
    setup = (
        f"{axis} In the parent rest frame, the selected daughter has energy "
        f"{_quantity_text(rows['rest_energy'], unit)} and momentum magnitude "
        f"{_quantity_text(rows['rest_momentum'], unit)}. The boost has "
        f"beta ${rows['boost_beta'].exact_latex}$ and gamma ${rows['boost_gamma'].exact_latex}$."
    )
    boost = "The Lorentz boost uses the rest-frame emission angle θ*.\n\n"
    formulas = "\n\n".join(f"$${formula}$$" for formula in report.derivation_latex)
    answers = []
    for key in request.outputs:
        row = rows[key]
        direction = report.directions.get(key)
        detail = f" {_DIRECTIONS[direction]}" if direction else ""
        label = row.label.capitalize()
        if key == "energy_min" and _BACKWARD_EMISSION.search(
            " ".join(user_text.casefold().split())
        ):
            label = "Lab energy for backward emission in the parent rest frame"
        answers.append(f"- **{label}** is {_quantity_text(row, unit)}.{detail}")
    angles = " ".join(
        note
        for note in report.notes
        if note.startswith(
            (
                "The longitudinal",
                "The transverse",
                "The lab energy",
                "Lab energy is",
                "At threshold",
            )
        )
    )
    checked = "The values agree with a separate lab-frame calculation using the daughter mass-shell conditions."
    if request.stated_units - {unit}:
        setup = f"All masses and momenta are in {unit} below. {setup}"
    return "\n\n".join(
        (setup, boost + formulas, "\n".join(answers), " ".join(filter(None, (angles, checked))))
    )
