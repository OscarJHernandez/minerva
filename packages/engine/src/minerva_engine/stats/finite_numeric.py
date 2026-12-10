"""Bounded grids of exact finite numeric entries shared by regression operations."""

import re
from decimal import Decimal
from fractions import Fraction
from typing import Annotated

from pydantic import BeforeValidator, Field

_NUMBER = re.compile(r"[+-]?(?:[0-9]+/[0-9]+|[0-9]+(?:\.[0-9]*)?|\.[0-9]+)")


def _number_text(value: object) -> object:
    """Canonical decimal spelling of a finite JSON number; text stays exact as written."""
    if type(value) is int:
        return str(value)
    if type(value) is float:
        return format(Decimal(str(value)), "f")
    return value


Entry = Annotated[
    str,
    Field(min_length=1, max_length=64),
    BeforeValidator(_number_text, json_schema_input_type=str | int | float),
]
Vector = Annotated[list[Entry], Field(min_length=1, max_length=8)]
Grid = Annotated[list[Vector], Field(min_length=1, max_length=8)]


def exact_number(text: str) -> Fraction:
    source = text.strip()
    if not _NUMBER.fullmatch(source):
        raise ValueError("Use an integer, decimal or fraction in each entry.")
    try:
        return Fraction(source)
    except ZeroDivisionError as exc:
        raise ValueError("A fraction has a zero denominator.") from exc
