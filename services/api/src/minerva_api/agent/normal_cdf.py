r"""`\Phi(x)` as the standard normal distribution function, only when the USER's messages say so.

An undeclared `\Phi(x)` is the letter Phi times x for the parser, so a tool called with a power function such as
`1 - \Phi(c) + \Phi(-c)` answered about another expression, or refused it for want of a value of Phi (QA 2026-12-22).
Minerva does not guess what a letter means: Phi is also a potential, a flux and an angle. It is read as the normal
distribution function in one closed case, all of it checked here:

* the user's own messages speak of a normal distribution (`_NORMAL`, never "normal to the surface" or "normal mode"), and
* no message of theirs defines `\Phi` as something else (`\Phi = ...`, `\Phi(r) = ...`), unless they name it as the
  standard normal distribution function, and
* in the call every `\Phi` is applied to one bracket and the name is given no value and no assumption.

Then `\Phi(x)` is written as `1/2 + erf(x/\sqrt{2})/2`, its definition, and the change is shown on the card and to the
model like every other normalization. In every other case the call is left as it is and the tool text says how Phi was read.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from minerva_engine.notation.models import Normalization, NormalizationKind

from .mathinput import MATH_FIELDS

TOOLS_READING_PHI = frozenset(
    {
        "simplify",
        "differentiate",
        "integrate",
        "series",
        "limit",
        "check_identity",
        "check_inequality",
        "evaluate_numeric",
    }
)
_FIELDS = (*MATH_FIELDS, "target")
_NAMES = ("Phi", r"\Phi", "\u03a6")
_NAMED = re.compile(
    r"\bstandard[\s-]+normal\b|\bnormal\s+(?:cdf|c\.d\.f|cumulative|distribution\s+function)\b",
    re.IGNORECASE,
)
_NORMAL = re.compile(
    _NAMED.pattern
    + r"|\bnormal(?:ly)?[\s-]+(?:samples?|distribut\w+|populations?|data|random|variables?|variates?|observations?|"
    r"quantiles?|approximation|model|errors?|means?|table)\b"
    r"|\bgaussian\s+(?:samples?|distribut\w+|populations?|data|random|variables?|cdf|errors?|noise)\b"
    r"|(?<![A-Za-z])N\s*\(\s*(?:0\s*,\s*1|\\mu\b)",
    re.IGNORECASE,
)
# `\Phi = ...` or `\Phi(r) = ...` at the start of a formula: the user's own definition of the letter.
_DEFINED = re.compile(
    r"(?:^|\$|\\\(|\\\[)\s*(?:\\Phi|\u03a6)(?:_\w|_\{[^{}]*\})?\s*(?:(?:\\left)?\([^()$]*\))?\s*(?::=|=|\\equiv)"
)
_PHI = re.compile(r"\\Phi(?![A-Za-z])")
_OPEN = re.compile(r"\\Phi\s*(?:\\[!,]\s*)?(?:\\left|\\[bB]igg?l?)?\s*([(\[])")
_CLOSE = {"(": ")", "[": "]"}
_SIZE = re.compile(r"\\(?:right|[bB]igg?r?)\s*$")

HINT = (
    r"note: \Phi(...) was read as the letter \Phi times the bracket. If the user means the standard normal "
    r"distribution function, write it out: \frac{1}{2}\left(1+\operatorname{erf}\left(\frac{x}{\sqrt{2}}\right)\right)."
)


def user_means_normal(messages: Sequence[str] | None) -> bool:
    """Do the user's messages say that `\\Phi` belongs to a normal distribution?"""
    if not messages:
        return False
    text = "\n".join(messages)
    if _NAMED.search(text):
        return True
    return _NORMAL.search(text) is not None and _DEFINED.search(text) is None


def _written_out(source: str) -> str | None:
    """`source` with every `\\Phi(argument)` written with erf, or None when some `\\Phi` is not applied to one bracket."""
    out: list[str] = []
    position = 0
    while (found := _PHI.search(source, position)) is not None:
        opened = _OPEN.match(source, found.start())
        if opened is None:
            return None
        end = _matching(source, opened.end(), opened[1])
        if end is None:
            return None
        inner = _written_out(_SIZE.sub("", source[opened.end() : end]))
        if inner is None or not inner.strip() or _top_level_comma(inner):
            return None
        if re.match(r"\s*[\^!']", source[end + 1 :]):
            return None  # `\Phi(x)^2` and `\Phi(x)'`: whose power or derivative it is stays the writer's to say
        out.append(source[position : found.start()])
        out.append(
            rf"\left(\frac{{1}}{{2}}+\frac{{1}}{{2}}\operatorname{{erf}}\left(\frac{{{inner.strip()}}}{{\sqrt{{2}}}}\right)\right)"
        )
        position = end + 1
    out.append(source[position:])
    return "".join(out)


def _matching(source: str, start: int, opening: str) -> int | None:
    """The position of the bracket that closes the one before `start`."""
    depth, closing = 1, _CLOSE[opening]
    for k in range(start, len(source)):
        if source[k] == opening:
            depth += 1
        elif source[k] == closing:
            depth -= 1
            if depth == 0:
                return k
    return None


def _top_level_comma(text: str) -> bool:
    depth = 0
    for k, char in enumerate(text):
        if char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
        elif char == "," and depth == 0 and text[k - 1 : k] != "\\":
            return True
    return False


def _applied(arguments: dict[str, Any]) -> list[str]:
    if arguments.get("format") == "text":
        return []
    return [
        key
        for key in _FIELDS
        if isinstance(arguments.get(key), str) and _PHI.search(arguments[key]) is not None
    ]


def _declared(arguments: dict[str, Any]) -> bool:
    return any(
        name in given
        for key in ("values", "assumptions", "functions")
        if isinstance(given := arguments.get(key), dict)
        for name in _NAMES
    )


def read_normal_cdf(
    tool: str, arguments: dict[str, Any], messages: Sequence[str] | None
) -> tuple[dict[str, Any], tuple[Normalization, ...]]:
    """The call with `\\Phi(x)` written out, and what changed; the call as it is in every case but the closed one."""
    fields = _applied(arguments) if tool in TOOLS_READING_PHI else []
    if not fields or _declared(arguments) or not user_means_normal(messages):
        return arguments, ()
    out, notes = dict(arguments), []
    for key in fields:
        written = _written_out(arguments[key])
        if written is None:
            return arguments, ()
        out[key] = written
        notes.append(
            Normalization(
                kind=NormalizationKind.NORMAL_CDF,
                source=arguments[key],
                target=written,
                note=r"\Phi is the standard normal distribution function, because the user speaks of a normal distribution",
            )
        )
    return out, tuple(notes)


def phi_hint(tool: str, arguments: dict[str, Any]) -> str | None:
    """How `\\Phi(...)` was read, when a call that applies it was run without writing it out."""
    if tool not in TOOLS_READING_PHI or _declared(arguments):
        return None
    if any(_OPEN.search(arguments[key]) for key in _applied(arguments)):
        return HINT
    return None
