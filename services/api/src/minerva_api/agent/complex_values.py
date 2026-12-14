"""Reading the complex numbers a user wrote, by value and not by spelling (issue #306).

`2+2i`, `2 + 2*I` and `(2)+(2)*j` are one number, and `|z - i| = 1` says the centre is `i` and the radius 1. The
provenance label of the `complex_plane` card ("assumed by the assistant") compares what the tool was called with against
the values found here, so a number the user gave in another spelling is not called the assistant's. This is a small
closed reader (numbers, the unit `i`/`I`/`j`, `pi`, `+ - * / ^ **`, brackets, `sqrt`): nothing is evaluated by Python,
and a text it cannot read is not a value.
"""

from __future__ import annotations

import cmath
import math
import re
from collections.abc import Sequence

_TOKEN = re.compile(
    r"""\s*(?:
        (?P<num>\d+\.?\d*(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?)
      | (?P<pi>(?<![A-Za-z_])pi(?![A-Za-z0-9_]))
      | (?P<sqrt>(?<![A-Za-z_])sqrt(?![A-Za-z0-9_]))
      | (?P<unit>(?<![A-Za-z_])[iIj](?![A-Za-z0-9_]))
      | (?P<pow>\*\*|\^)
      | (?P<op>[-+*/()|])
      | (?P<word>[A-Za-z_][A-Za-z0-9_]*)
      | (?P<other>.)
    )""",
    re.X,
)
_MAX_TOKENS = 1500
_WINDOW = 24
_NOT_A_UNIT = re.compile(
    r"\bI(?:'|\u2019|\s+(?:am|will|want|need|have|would|think|should|can|could|was|do|did|like|wish|mean|see|"
    r"know|guess|assume|meant|get|take|got|had|ll|ve)\b)"
)


def normalise(text: str) -> str:
    """LaTeX and spacing noise removed, so `\\left|z-\\mathrm{i}\\right| = 1` reads as `|z-i| = 1`."""
    for noise in ("\\left", "\\right", "\\,", "\\;", "\\!", "\\quad", "$"):
        text = text.replace(noise, " ")
    text = re.sub(r"\\(?:lvert|rvert|vert)\b", "|", text)
    text = re.sub(r"\\(?:mathrm|operatorname|text)\s*\{\s*([A-Za-z]+)\s*\}", r"\1", text)
    text = text.replace("\\cdot", "*").replace("\\times", "*").replace("\\pi", "pi ")
    text = text.replace("\u03c0", "pi ").replace("\u2212", "-").replace("\u00d7", "*")
    for _ in range(3):
        text = re.sub(r"\\frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}", r"((\1)/(\2))", text)
        text = re.sub(r"\\sqrt\s*\{([^{}]*)\}", r"sqrt(\1)", text)
    return text.replace("{", "(").replace("}", ")")


def _tokens(text: str) -> list[tuple[str, str, int]]:
    """(kind, text, position); a number glued to a unit or `pi` (`2i`, `3pi`) gets the product sign between."""
    out: list[tuple[str, str, int]] = []
    for m in _TOKEN.finditer(text):
        kind = m.lastgroup or "other"
        if kind == "other" and not m.group(kind).strip():
            continue
        tok = m.group(kind)
        if (
            out
            and out[-1][0] == "num"
            and kind in ("unit", "pi", "sqrt")
            and m.start(kind) == out[-1][2] + len(out[-1][1])
        ):
            out.append(("op", "*", m.start(kind)))
        out.append((kind, tok, m.start(kind)))
        if len(out) >= _MAX_TOKENS:
            break
    return out


class _Parser:
    def __init__(self, tokens: Sequence[tuple[str, str, int]]) -> None:
        self.t = tokens
        self.i = 0

    def peek(self) -> tuple[str, str, int] | None:
        return self.t[self.i] if self.i < len(self.t) else None

    def take(self, kind: str, text: str | None = None) -> bool:
        p = self.peek()
        if p and p[0] == kind and (text is None or p[1] == text):
            self.i += 1
            return True
        return False

    def expr(self) -> complex:
        value = self.term()
        while (p := self.peek()) and p[0] == "op" and p[1] in "+-":
            self.i += 1
            rhs = self.term()
            value = value + rhs if p[1] == "+" else value - rhs
        return value

    def term(self) -> complex:
        value = self.unary()
        while (p := self.peek()) and p[0] == "op" and p[1] in "*/":
            self.i += 1
            rhs = self.unary()
            if p[1] == "/":
                if rhs == 0:
                    raise ValueError("division by zero")
                value = value / rhs
            else:
                value = value * rhs
        return value

    def unary(self) -> complex:
        if self.take("op", "-"):
            return -self.unary()
        if self.take("op", "+"):
            return self.unary()
        base = self.atom()
        if self.take("pow"):
            exponent = self.unary()
            if abs(exponent) > 64 or abs(base) > 1e12:
                raise ValueError("too large")
            return complex(base**exponent)
        return base

    def atom(self) -> complex:
        p = self.peek()
        if p is None:
            raise ValueError("end")
        kind, text, _ = p
        self.i += 1
        if kind == "num":
            return complex(float(text))
        if kind == "unit":
            return 1j
        if kind == "pi":
            return complex(math.pi)
        if kind == "sqrt":
            if not self.take("op", "("):
                raise ValueError("sqrt needs brackets")
            inner = self.expr()
            if not self.take("op", ")"):
                raise ValueError("bracket")
            return cmath.sqrt(inner)
        if kind == "op" and text == "(":
            inner = self.expr()
            if not self.take("op", ")"):
                raise ValueError("bracket")
            return inner
        raise ValueError("unexpected")


def _evaluate(tokens: Sequence[tuple[str, str, int]]) -> complex | None:
    if not tokens:
        return None
    parser = _Parser(tokens)
    try:
        value = parser.expr()
    except (ValueError, OverflowError, ZeroDivisionError):
        return None
    if parser.i != len(tokens) or not (cmath.isfinite(value)):
        return None
    return value


def parse_complex(text: str) -> complex | None:
    """The value of `text` if the whole of it is one complex number in the closed grammar above, else None."""
    return _evaluate(_tokens(normalise(text)))


def _centre_forms(text: str) -> list[complex]:
    """`|z - a|` is a circle about `a` (`|z|` about 0), whatever the letter, and `a` is a number the user gave."""
    out: list[complex] = []
    for m in re.finditer(r"\|\s*[A-Za-z]\w*\s*([^|]*)\|", text):
        rest = m.group(1).strip()
        if not rest:
            out.append(0j)
            continue
        if rest[0] not in "+-":
            continue
        value = parse_complex(rest[1:])
        if value is not None:
            out.append(-value if rest[0] == "+" else value)
    return out


def values_in(messages: Sequence[str]) -> list[complex]:
    """Every complex value a user wrote in these messages: each run of numbers, units and operators that reads
    as one, and the centres of `|z - a| = r`. A lone `I` that is a pronoun ("I want") is not the unit."""
    found: list[complex] = []
    for message in messages:
        # a range `-3..3.5` is two numbers: without the spaces `..3.5` would read as `.3` and `.5`
        text = normalise(message).replace("..", " .. ")
        for m in _NOT_A_UNIT.finditer(text):
            text = (
                text[: m.start()] + "w" + text[m.start() + 1 :]
            )  # the pronoun becomes a plain word
        if re.search(r"\borigin\b", text, re.I):
            found.append(0j)
        if re.search(r"\bunit\s+(?:circle|disc|disk)\b", text, re.I):
            found.extend([0j, 1 + 0j])
        found.extend(_centre_forms(text))
        toks = _tokens(text)
        for start in range(len(toks)):
            kind, tok, _ = toks[start]
            if kind in ("word", "other", "pow") or (kind == "op" and tok in "*/)|"):
                continue
            if start > 0 and toks[start - 1][0] == "pow":
                continue  # an exponent, not a value the user gave
            if kind == "op" and tok in "+-" and start > 0:
                prev = toks[start - 1]
                if (
                    prev[0] in ("num", "unit", "pi")
                    or (prev[0] == "word" and len(prev[1]) == 1)
                    or (prev[0] == "op" and prev[1] == ")")
                ):
                    continue  # a binary sign (`z - 3`), not the sign of a number
            for end in range(start + 1, min(len(toks), start + _WINDOW) + 1):
                last = toks[end - 1]
                if last[0] in ("word", "other"):
                    break
                if last[0] in ("pow",) or (last[0] == "op" and last[1] in "+-*/(|"):
                    continue
                value = _evaluate(toks[start:end])
                if value is not None:
                    found.append(value)
    return found


def same_value(a: complex, b: complex) -> bool:
    return abs(a - b) <= 1e-12 * max(1.0, abs(a), abs(b))
