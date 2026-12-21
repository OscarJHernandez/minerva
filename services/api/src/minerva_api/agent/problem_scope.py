"""Check explicit, self-contained requests against proposed tool inputs."""

import re
from fractions import Fraction
from typing import Any

from minerva_engine.unit_conversion import affine_name, same_unit

from .decay_route import decay_clarification, read_decay_request
from .statmech_route import read_bounded_levels

# Leave compound questions,
# natural-unit conventions and references to prior calculations to the researcher.
_CONVERSION = re.compile(
    r"(?i:(?:please )?convert) (?P<value>[+-]?[0-9.,]+(?:/[0-9]+)?) "
    r"(?P<from_unit>[A-Za-z°]+) (?i:to|into) (?P<to_unit>[A-Za-z°]+)[.?!]?"
)


def explicit_conversion(source: str) -> dict[str, str] | None:
    match = _CONVERSION.fullmatch(" ".join(source.split())) if len(source) <= 256 else None
    return match.groupdict() if match else None


def read_typed_number(text: str) -> Fraction | None:
    """The one value a typed number can have, or None. `1,5` and `1.000,5` use a decimal comma and `1,000,000` groups
    by thousands; `1,000` could be one or one thousand."""
    if "," in text:
        whole, _, digits = text.rpartition(",")
        if re.fullmatch(r"[+-]?\d{1,3}(?:,\d{3})+\.\d+|[+-]?\d{1,3}(?:,\d{3}){2,}", text):
            text = text.replace(",", "")
        elif re.fullmatch(r"[+-]?(?:\d*|\d{1,3}(?:\.\d{3})+)", whole) and (
            re.fullmatch(r"\d+", digits) and (len(digits) != 3 or "." in whole)
        ):
            text = whole.replace(".", "") + "." + digits
        else:
            return None
    try:
        return Fraction(text)
    except (ValueError, ZeroDivisionError):
        return None


def _same(sent: Any, stated: Any) -> bool:
    """Equal arguments; numbers written differently (`0.5` and `1/2`) are equal."""
    if isinstance(stated, dict) and isinstance(sent, dict):
        return sent.keys() == stated.keys() and all(_same(sent[k], v) for k, v in stated.items())
    if isinstance(stated, list) and isinstance(sent, list):
        return len(sent) == len(stated) and all(
            _same(x, y) for x, y in zip(sent, stated, strict=True)
        )
    if sent == stated:
        return True
    try:
        return Fraction(str(sent)) == Fraction(str(stated))
    except (ValueError, ZeroDivisionError):
        return False


def _keeps(arguments: dict[str, Any], stated: dict[str, object]) -> bool:
    """True if every stated argument was sent; a call may carry further arguments."""
    return all(_same(arguments.get(k), v) for k, v in stated.items())


def _conversion_issue(typed: dict[str, str], arguments: dict[str, Any]) -> str:
    if arguments.get("natural_constants"):
        return "Keep the conversion the user asked for. Ask before introducing natural units."
    for key in ("from_unit", "to_unit"):
        sent = str(arguments.get(key, ""))
        if sent != typed[key] and not same_unit(sent, typed[key]):
            return (
                f"`{key}` must be the unit the user typed, `{typed[key]}`, or another name of that same unit. "
                "Capital letters matter in unit symbols: meV and MeV differ by a factor of one billion."
            )
    value = read_typed_number(typed["value"])
    if value is None:
        return f"`{typed['value']}` can be read in more than one way. Ask the user for the number with a decimal point and no grouping separators."
    if not _same(arguments.get("value"), str(value)):
        return f"`value` must be the original value the user typed, {typed['value']}, written with a decimal point."
    if arguments.get("temperature_kind") == "difference" and (
        affine_name(typed["from_unit"]) or affine_name(typed["to_unit"])
    ):
        return "The user typed a plain temperature: use `temperature_kind` = absolute, or ask whether they mean a difference."
    return ""


def formulation_issue(source: str, tool: str, arguments: dict[str, Any]) -> str:
    if tool == "convert_units" and (units := explicit_conversion(source)):
        return _conversion_issue(units, arguments)
    if tool == "evaluate_numeric" and arguments.get("action") == "two_body_decay":
        if clarification := decay_clarification(source):
            return clarification
        if (decay := read_decay_request(source)) and not any(
            _keeps(arguments, stated) for stated in decay.equivalent_arguments()
        ):
            return "The masses, selected daughter, momentum or requested endpoints differ from the question. Check the frame and emission direction."
    if (
        tool == "statistical_mechanics"
        and (levels := read_bounded_levels(source))
        and not _keeps(arguments, levels.arguments())
    ):
        return "Use the specified ensemble, inverse temperature, energies and degeneracies in their original order."
    return ""
