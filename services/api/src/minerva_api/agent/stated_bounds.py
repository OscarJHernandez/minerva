"""Did the user state this bound on a parameter (`a > 1`, `s >= 4`)? Only then may a call use it as a premise.

`integrate` takes numeric bounds on parameters among its assumptions. They come from the model's call, and the
value then holds only given them, so a bound the user never wrote would be the model's own premise. This module
reads the USER's messages with one closed rule: the parameter's name, a relation (a sign or one of a few words)
and a number, in either order. A stated bound that is stronger than the one in the call covers it. Anything else
is "not stated", which costs a question; nothing here is logged.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

import sympy as sp
from minerva_engine.parameter_bounds import read_bound

from .unit_statements import _name_forms

_NUMBER = r"[-+]?\d+(?:\.\d+)?(?:\s*/\s*\d+)?"
_WORDS = {
    ">": r"(?:greater|larger|bigger|more|higher)\s+than|above|exceed(?:s|ing)?",
    ">=": r"at\s+least|no\s+less\s+than|not\s+less\s+than",
    "<": r"(?:less|smaller|lower)\s+than|below",
    "<=": r"at\s+most|no\s+more\s+than|not\s+more\s+than",
}
_SIGNS = {
    ">=": r"\\geqslant|\\geq|\\ge(?![a-z])|\u2265|>=",
    "<=": r"\\leqslant|\\leq|\\le(?![a-z])|\u2264|<=",
    ">": r"\\gt(?![a-z])|>(?!=)",
    "<": r"\\lt(?![a-z])|<(?!=)",
}
_FLIPPED = {">": "<", "<": ">", ">=": "<=", "<=": ">="}


def stated_bounds(name: str, messages: Iterable[str]) -> list[tuple[str, sp.Rational]]:
    """Every (relation, number) the messages tie directly to `name`."""
    written = rf"(?<![\w\\])\$?{_name_forms(name)}\$?(?![\w])"
    found: list[tuple[str, sp.Rational]] = []
    for text in messages:
        for relation, sign in _SIGNS.items():
            after = rf"{written}\s*(?:{sign})\s*\$?(?P<number>{_NUMBER})(?![\w.]*\w)"
            before = rf"(?<![\w.])(?P<number>{_NUMBER})\s*(?:{sign})\s*{written}"
            found += _numbers(after, text, relation) + _numbers(before, text, _FLIPPED[relation])
        for relation, words in _WORDS.items():
            spoken = (
                rf"{written}\s+(?:is\s+|be\s+|are\s+)?(?:strictly\s+)?(?:{words})\s+\$?"
                rf"(?P<number>{_NUMBER})(?![\w.]*\w)"
            )
            found += _numbers(spoken, text, relation)
    return found


def _numbers(pattern: str, text: str, relation: str) -> list[tuple[str, sp.Rational]]:
    read = (read_bound(f"{relation}{m['number']}") for m in re.finditer(pattern, text))
    return [r for r in read if r is not None]


def _covers(stated: tuple[str, sp.Rational], wanted: tuple[str, sp.Rational]) -> bool:
    (relation, value), (asked, limit) = stated, wanted
    if relation[0] != asked[0]:
        return False
    if value == limit:
        return relation == asked or asked.endswith("=")
    return bool(value > limit) if asked[0] == ">" else bool(value < limit)


def unstated(bounds: dict[str, list[str]], messages: Iterable[str]) -> list[str]:
    """The bounds of a call (`a >1`) that no user message states or implies."""
    texts = list(messages)
    missing: list[str] = []
    for name, entries in bounds.items():
        said = stated_bounds(name, texts)
        for entry in entries:
            wanted = read_bound(entry)
            if wanted is None or not any(_covers(s, wanted) for s in said):
                missing.append(f"{name} {entry.strip()}")
    return missing
