"""A statement of the form `d/dx(E) = R` or `\\int E\\,dx = F` is linked to the call that verified it.

A tool that differentiates or integrates verifies "the derivative (the antiderivative, the value) of THIS expression
with respect to THIS variable is R". The model then often restates that in the notation of a textbook:
`\\frac{d}{dT}\\left(\\frac{nRT}{P}\\right) = \\frac{nR}{P}`, `\\int_{-\\infty}^{\\infty} e^{-y^2/2}\\,dy = \\sqrt{2\\pi}`. The
claim checker cannot read the left side (derivative notation is never a fraction of letters, an integral is read
only by the tools that take one), so the statement stayed "unchecked" although a verified result says exactly it.

This is the sixth kind of link (`rule: "operation"`) and the one place where claim text may read derivative or integral
notation, and only against a verified call (never for a tool, never by sampling):

* the operator is read by a closed grammar: `\\frac{d}{dx}`, `\\frac{d^{n}}{dx^{n}}`, `\\frac{\\partial}{\\partial x}`
  (and the `\\mathrm{d}` / `\\operatorname{d}` spellings) followed by ONE operand (a bracketed group, or the rest of the
  side if it has no top-level `+`, `-` or `=`), and `\\int E\\,dx` / `\\int_a^b E\\,dx`. `\\frac{dx}{dy}`, `dy/dx`,
  primes, subscript partials (`u_{xx}`), mixed partials, `|_{x=a}` bars, a symbol that was declared `d` and an operand
  that holds another integral or differential are not read: the claim stays as unchecked as before;
* the call must be for exactly that operation: the same variable and order (or the same bounds), and the operand must be
  the call's own expression up to an exact symbolic zero of the difference (never a sampled agreement);
* every other side must be equivalent to the verified result (the check of rule 1: a symbolic zero where SymPy finds
  one, otherwise sampled points). For an antiderivative one arbitrary constant is allowed (`F + C`: a symbol the
  integrand and the result do not contain); no constant is allowed for a definite integral, and a numeric offset is a
  different function: unchecked;
* the call's own restrictions (and the ones it inherited, and an integral's convergence conditions) travel with the match;
  it is `symbolic` only if the tool's check was a symbolic zero AND the link was one, otherwise numerical, worded as
  everywhere else;
* a chain `\\int f = \\int g = V` is linked only if each operator is its own verified result with the value V; operators
  without a value (`\\int f = \\int g`) stay unchecked;
* a wrong claim is never contradicted here: it stays unchecked.

`differentiate` is a partial derivative (the other symbols are constants): `\\frac{d}{dx}` is linked to it as that
statement and the match says so. A total derivative along a motion is `time_derivative`, which has no record here, and a
derivative of an expression that depends on `x` through a velocity is `unsupported` by `differentiate`: nothing is linked.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

import sympy as sp
from pydantic import BaseModel

from .claim_evidence import EvidenceMatch, _agree, _parse, _plain, _same
from .models import Limits

OperationKind = Literal["derivative", "integral"]

_MAX_OPERAND = 400


class OperationEvidence(BaseModel):
    """A derivative or integral a tool verified, typed: of what, with respect to what, with which result. Built by the
    tool from its own result (`ToolOutput.operation`), never from the model's prose or the card."""

    source: str = ""
    kind: OperationKind
    expression_latex: (
        str  # the call's input as the engine printed it (the integrand for an integral)
    )
    variable: str
    order: int = 1  # derivatives only
    definite: bool = False
    lower_latex: str | None = None
    upper_latex: str | None = None
    result_latex: str
    assumptions: dict[str, list[str]] = {}
    basis: Literal["symbolic", "numeric"] = "numeric"  # how the tool established it
    restrictions: list[
        str
    ] = []  # where it is valid: the result's own, inherited ones, convergence conditions


@dataclass(frozen=True)
class Notation:
    """What a claim side says: an operator applied to one operand."""

    kind: OperationKind
    variable: str  # LaTeX of the variable, as written
    order: int
    operand: str
    lower: str | None = None
    upper: str | None = None


# --- reading ------------------------------------------------------------------------------------------------

_VARIABLE = r"(?:\\[A-Za-z]+|[A-Za-z])(?:_(?:\{[A-Za-z0-9,\\ ]+\}|[A-Za-z0-9]))?"
_D = r"(?:\\mathrm\{d\}|\\operatorname\{d\}|d)"
_ORDER = r"(?:\s*\^\s*(?:\{(\d+)\}|(\d)))?"
_NUMERATOR = re.compile(rf"\s*({_D}|\\partial){_ORDER}\s*")
_DENOMINATOR = re.compile(rf"\s*({_D}|\\partial)\s*({_VARIABLE}){_ORDER}\s*")
_HEAD = re.compile(r"\\[dt]?frac\s*")
_SPACE = re.compile(r"\\[,;:! ]|\\quad|\\qquad")
_DELIMITER = re.compile(r"\\(?:left|right)\b\s*")
_BAR = re.compile(r"\\(?:left|right)\s*[.|]|\|\s*_|\\[bB]ig+[lr]?\s*[|.]")
_FINAL_DIFFERENTIAL = re.compile(
    rf"(?:\\[,;:!]|\\ |\s)*(?<![A-Za-z\\])(?:\\mathrm\{{d\}}|\\operatorname\{{d\}}|d)\s*({_VARIABLE})\s*$"
)
_ANY_DIFFERENTIAL = re.compile(
    r"(?<![A-Za-z\\])d(?:\\[A-Za-z]+|[A-Za-z])(?![A-Za-z])|\\(?:mathrm|operatorname)\{d\}"
)
_SCRIPT_TOKEN = re.compile(r"\\[A-Za-z]+|[A-Za-z0-9]")


def _group(text: str, at: int) -> tuple[str, int] | None:
    """The braced group starting at `text[at]`: (its inside, the position after it)."""
    if at >= len(text) or text[at] != "{":
        return None
    depth = 0
    for i in range(at, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[at + 1 : i], i + 1
    return None


def _order(braced: str | None, bare: str | None) -> int:
    found = braced or bare
    return int(found) if found else 1


def _top_level_sign(text: str) -> bool:
    """A `+`, `-` or `=` outside every bracket: the operand would be a sum, whose scope is ambiguous."""
    depth = 0
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == "\\":
            i += 2
            continue
        if ch in "{([":
            depth += 1
        elif ch in "})]":
            depth -= 1
        elif depth == 0 and ch in "+-=<>":
            return True
        i += 1
    return False


def _unwrap(operand: str) -> str | None:
    """`(E)` or `[E]` covering the whole operand is `E`; otherwise the operand must have no top-level sign."""
    text = operand.strip()
    while True:
        stripped = _SPACE.sub(" ", text).strip()
        if stripped == text:
            break
        text = stripped
    if not text or len(text) > _MAX_OPERAND:
        return None
    if text[0] in "([":
        close = {"(": ")", "[": "]"}[text[0]]
        depth = 0
        for i, ch in enumerate(text):
            if ch == "\\":
                continue
            if ch in "{([":
                depth += 1
            elif ch in "})]":
                depth -= 1
                if depth == 0:
                    if i == len(text) - 1 and ch == close:
                        return text[1:-1].strip() or None
                    break
    if text[0] in "+-" or _top_level_sign(text):
        return None
    return text


def read_derivative(side: str) -> Notation | None:
    """`\\frac{d}{dx} E`, `\\frac{d^{n}}{dx^{n}} E`, `\\frac{\\partial}{\\partial x} E`: one variable, one operand."""
    text = side.strip()
    if _BAR.search(text):
        return None
    text = _DELIMITER.sub("", text)
    head = _HEAD.match(text)
    if head is None:
        return None
    numerator = _group(text, head.end())
    if numerator is None:
        return None
    denominator = _group(text, numerator[1])
    if denominator is None:
        return None
    top = _NUMERATOR.fullmatch(numerator[0])
    bottom = _DENOMINATOR.fullmatch(denominator[0])
    if top is None or bottom is None:
        return None
    if (top.group(1) == "\\partial") != (bottom.group(1) == "\\partial"):
        return None
    n, m = _order(top.group(2), top.group(3)), _order(bottom.group(3), bottom.group(4))
    if n != m or n > 10:
        return None
    operand = _unwrap(text[denominator[1] :])
    if operand is None or _ANY_DIFFERENTIAL.search(operand) or "\\int" in operand:
        return None
    return Notation("derivative", bottom.group(2), n, operand)


def _script(text: str, at: int) -> tuple[str, int] | None:
    """The subscript or superscript argument at `at` (after the `_` or `^`): a braced group or one token."""
    while at < len(text) and text[at].isspace():
        at += 1
    grouped = _group(text, at)
    if grouped is not None:
        return grouped[0].strip(), grouped[1]
    token = _SCRIPT_TOKEN.match(text, at)
    return (token.group(0), token.end()) if token else None


def read_integral(side: str) -> Notation | None:
    """`\\int E\\,dx` or `\\int_a^b E\\,dx`: both bounds or none, ending in the differential of the variable."""
    text = _DELIMITER.sub("", side.strip())
    if not text.startswith("\\int") or text.startswith("\\iint") or text.startswith("\\oint"):
        return None
    at = len("\\int")
    if text[at : at + 1].isalpha():
        return None  # \integral...
    bounds: dict[str, str] = {}
    while at < len(text):
        while at < len(text) and text[at].isspace():
            at += 1
        if at < len(text) and text[at] in "_^" and text[at] not in bounds:
            mark = text[at]
            found = _script(text, at + 1)
            if found is None:
                return None
            bounds[mark], at = found
            continue
        break
    if len(bounds) == 1:
        return None
    ending = _FINAL_DIFFERENTIAL.search(text, at)
    if ending is None:
        return None
    operand = text[at : ending.start()].strip()
    if not operand or len(operand) > _MAX_OPERAND:
        return None
    if re.search(r"\\(?:int|iint|oint|sum|prod)\b", operand) or _ANY_DIFFERENTIAL.search(operand):
        return None
    if re.search(r"\|\s*_", operand):
        return None
    return Notation("integral", ending.group(1), 1, operand, bounds.get("_"), bounds.get("^"))


def read_notation(side: str) -> Notation | None:
    return read_derivative(side) or read_integral(side)


def _bound_key(text: str) -> str:
    return re.sub(r"\\left|\\right|\\mathrm|\\,|[\s{}]", "", text)


# --- matching -----------------------------------------------------------------------------------------------


class OperationIndex:
    """The verified derivatives and integrals of a conversation, parsed once per check."""

    def __init__(self, records: list[OperationEvidence], limits: Limits) -> None:
        self.limits = limits
        self.items: list[tuple[OperationEvidence, sp.Expr, sp.Expr]] = []
        for record in records:
            expression = _parse(record.expression_latex, record.assumptions, limits)
            result = _parse(record.result_latex, record.assumptions, limits)
            if expression is None or result is None:
                continue
            if any(s.name == "d" for s in expression.free_symbols):
                continue  # a symbol d is a name here: `\frac{d}{dx}` would be a product
            self.items.append((record, expression, result))

    def reads(self, sides: list[str]) -> bool:
        """Whether some side is operator notation at all (a cheap test before anything is parsed)."""
        return bool(self.items) and any(read_notation(s) is not None for s in sides)

    def match(self, sides: list[str]) -> EvidenceMatch | None:
        if len(sides) < 2 or not self.items:
            return None
        notations = [read_notation(s) for s in sides]
        read = [n for n in notations if n is not None]
        others = [s for s, n in zip(sides, notations, strict=True) if n is None]
        if not read or not others:
            return None  # none, or operators alone: not a restatement of results
        links = [self._match_one(note, others) for note in read]
        first = links[0]
        if first is None or len(links) == 1:
            return first
        # `\\int f = \\int g = V`: each operator restates its own verified result, and every one has the value V.
        rest = [link for link in links if link is not None]
        if len(rest) != len(links):
            return None
        return EvidenceMatch(
            source=", ".join(dict.fromkeys(link.source for link in rest if link.source)),
            rule="operation",
            basis="symbolic" if all(link.basis == "symbolic" for link in rest) else "numeric",
            restrictions=list(dict.fromkeys(r for link in rest for r in link.restrictions)),
            detail="each side written as an operation is a result the tool computed, and all have the "
            "value stated (same expressions, same variables, equivalent results)",
        )

    def _match_one(self, note: Notation, others: list[str]) -> EvidenceMatch | None:
        """The latest verified result that `note` restates with every one of `others` as its value."""
        for item, expression, result in reversed(self.items):
            linked = self._link(item, expression, result, note, others)
            if linked is not None:
                return linked
        return None

    def _link(
        self,
        item: OperationEvidence,
        expression: sp.Expr,
        result: sp.Expr,
        note: Notation,
        others: list[str],
    ) -> EvidenceMatch | None:
        if item.kind != note.kind or not self._same_variable(item, note):
            return None
        if note.kind == "derivative":
            if note.order != item.order:
                return None
        elif not self._same_bounds(item, note):
            return None
        operand = _parse(note.operand, item.assumptions, self.limits)
        if operand is None or not _same(operand, expression):
            return None
        symbolic = item.basis == "symbolic"
        for text in others:
            value = _parse(text, item.assumptions, self.limits)
            if value is None:
                return None
            ok, exact = self._equivalent(item, value, expression, result)
            if not ok:
                return None
            symbolic = symbolic and exact
        what = (
            "the partial derivative the tool computed (the other symbols are held constant)"
            if note.kind == "derivative"
            else "the definite integral the tool computed"
            if item.definite
            else "an antiderivative the tool computed (a constant of integration aside)"
        )
        return EvidenceMatch(
            source=item.source,
            rule="operation",
            basis="symbolic" if symbolic else "numeric",
            restrictions=item.restrictions,
            detail=f"the same statement as {what}, written in the notation of the operation "
            "(same expression, same variable, equivalent result)",
        )

    def _same_variable(self, item: OperationEvidence, note: Notation) -> bool:
        written = _parse(note.variable, item.assumptions, self.limits)
        return isinstance(written, sp.Symbol) and _plain(written.name) == _plain(item.variable)

    def _same_bounds(self, item: OperationEvidence, note: Notation) -> bool:
        if item.definite != (note.lower is not None and note.upper is not None):
            return False
        if not item.definite:
            return True
        for written, called in ((note.lower, item.lower_latex), (note.upper, item.upper_latex)):
            if written is None or called is None:
                return False
            if _bound_key(written) == _bound_key(called):
                continue
            a = _parse(written, item.assumptions, self.limits)
            b = _parse(called, item.assumptions, self.limits)
            if a is None or b is None or not _same(a, b):
                return False
        return True

    @staticmethod
    def _equivalent(
        item: OperationEvidence, value: sp.Expr, expression: sp.Expr, result: sp.Expr
    ) -> tuple[bool, bool]:
        """(equivalent to the verified result, by a symbolic zero). An antiderivative may carry one arbitrary
        constant: a symbol that neither the integrand, the result nor the variable contains."""
        ok, exact = _agree(value, result, item.basis == "symbolic")
        if ok:
            return True, exact
        if item.kind != "integral" or item.definite:
            return False, False
        taken = expression.free_symbols | result.free_symbols
        for constant in sorted(value.free_symbols - taken, key=lambda s: s.name):
            rest = sp.expand(value - constant)
            if constant in rest.free_symbols:
                continue
            ok, exact = _agree(rest, result, item.basis == "symbolic")
            if ok:
                return True, exact
        return False, False
