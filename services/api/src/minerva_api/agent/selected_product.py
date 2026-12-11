"""One bounded edit to a numbered product. The engine reads and rewrites the selected formula."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from .equations import Equation, find_references
from .routing import Route
from .tracing import RouteReason

_SELECTION = r"(?:eq(?:uation|n)?\.?\s*\(?\d+\)?|\(\d+\))"
_BARE = re.compile(
    rf"(?:yes[, ]+)?(?:(?:let'?s\s+|please\s+)?(?:take|use|select)\s+)?{_SELECTION}[.!]?"
)
_SIMPLIFY = re.compile(
    rf"(?:(?:can|could) (?:we|you) |please )?simplify (?:this )?(?:expression )?{_SELECTION}"
    r"(?:[.? ]+i (?:did not|didn't) ask for [^.!?]+)?[.?!]?"
)
# Require a complete one-operation request. In particular "then differentiate" must not
# be swallowed by a shortcut that finishes after the first operation.
_OPENER = r"(?:(?:can|could|would) (?:we|you) (?:please )?|please )?(?:just |only )?"
_TARGET = rf"(?: (?:in|of|from) {_SELECTION})?"
_PRODUCT = re.compile(
    rf"(?:for\s+{_SELECTION}[, ]+)?{_OPENER}"
    rf"(?:simplify (?:this )?(?:expression )?{_SELECTION} by )?"
    rf"(?:(?:turn(?:ing)?|convert(?:ing)?|rewrit(?:e|ing)|combin(?:e|ing)|collaps(?:e|ing)) "
    rf"(?:the |this |its )?(?:product(?: of exponentials)?{_TARGET}|(?:[a-z]+ )?exponentials{_TARGET}|{_SELECTION}) "
    r"(?:into|to|as) (?:one |a single |an? )?(?:exponential (?:with|of) a sum|sum)"
    rf"|(?:sum|combine|collect) (?:the |its )?exponents{_TARGET})"
    rf"(?: over (?P<index>[a-z]))?(?: in {_SELECTION})?(?: (?:in|using) (?:my notation|the (?:same notation|notation shown)))?"
    r"(?:[., ]+(?:keep (?:my|the same) notation(?: and stop(?: there)?)?|stop(?: there)?))?[.!?]?"
)


@dataclass(frozen=True)
class SelectedProduct:
    number: int
    route: Route | None = None
    reply: str = ""


def selected_product(
    messages: Sequence[str], equations: Mapping[int, Equation]
) -> SelectedProduct | None:
    if not messages:
        return None
    text = messages[-1]
    plain = " ".join(text.lower().split())
    refs = find_references(text)
    if not refs and len(messages) > 1 and _PRODUCT.fullmatch(plain):
        previous = " ".join(messages[-2].lower().split())
        if _BARE.fullmatch(previous):
            refs = find_references(previous)
    if len(refs) != 1:
        return None
    number = refs[0].number
    bare = _BARE.fullmatch(plain)
    explicit = _PRODUCT.fullmatch(plain)
    simplify = _SIMPLIFY.fullmatch(plain)
    if not (bare or explicit or simplify):
        return None
    eq = equations.get(number)
    if eq is None:
        return SelectedProduct(
            number,
            reply=f"I cannot find equation ({number}). Please select or paste the equation you mean.",
        )
    if bare:
        return SelectedProduct(number, reply=f"What would you like to do with equation ({number})?")
    if r"\prod" not in eq.latex or not re.search(r"\\exp\b|(?:\\mathrm\{e\}|\be)\s*\^", eq.latex):
        if simplify and not explicit:
            if "ask for" not in plain:
                return None  # ordinary simplification outside this operation
            return SelectedProduct(
                number, reply=f"Which part of equation ({number}) would you like to simplify?"
            )
        return SelectedProduct(
            number,
            reply=f"I cannot identify a product of exponentials in equation ({number}). Please select the product you mean.",
        )
    if explicit and (requested_index := explicit.group("index")):
        selected_bound = re.search(r"\\prod\s*_\{\s*([a-zA-Z])\s*=", eq.latex)
        if not selected_bound or selected_bound[1] != requested_index:
            return SelectedProduct(
                number,
                reply=f"Should I keep the index in equation ({number}) or rename it to {requested_index}?",
            )
    return SelectedProduct(
        number,
        Route(
            "sums",
            {"latex": f"@e{number}", "action": "combine_exponentials"},
            RouteReason.SELECTED_PRODUCT,
            frozenset(
                {
                    "ok",
                    "unsupported",
                    "parse_error",
                    "conditions_not_satisfied",
                    "resource_limit",
                    "not_verified",
                }
            ),
        ),
    )
