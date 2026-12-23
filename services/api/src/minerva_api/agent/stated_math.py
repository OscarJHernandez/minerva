"""Whether a user's message states a formula: the reading behind the "assumed by the assistant" labels.

A label only: nothing here is computed, shown as a result or sent to the engine, and no expression is evaluated
(SymPy is not used; this runs in the API process, so a text such as `9^{9^9}` must stay a text). Both sides are
read by one small grammar into a normal form in which the spellings of one formula agree (`exp(-t)` and `e^{-t}`,
`t²` and `t^{2}`, `v0` and `v_0`, `\\frac{\\pi t}{2}` and `\\pi t/2`, `cos(ω t)` and `\\cos(\\omega t)`), and a formula counts as
stated only if it is one whole formula of a message: `t^2` is not stated by `2 t^2`, `t^3` or `5 \\sin t^2`.
What the grammar does not read (cases, Piecewise) is compared as text with the same whole-formula rule.
Two closed readings go further: the user's own curve with another parameter (`reads_user_curve`, compared by floats at
points of the curve) and uniform gravity where the user speaks of it (`uniform_gravity`).
"""

from __future__ import annotations

import contextlib
import math
import operator
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from typing import Any

from .choice import numbers_in

MAX_TEXT = 400  # characters of one formula
MAX_MESSAGE = 6000  # characters read of one message
MAX_MESSAGES = 30  # the latest ones
MAX_DEPTH = 24
MAX_POWER = 12  # a power of numbers up to this exponent is a number, any other stays a power


def _words(text: str) -> list[str]:
    return text.split()


_FUNCTIONS = {
    **{
        f: f for f in _words("sin cos tan cot sec csc sinh cosh tanh exp ln sqrt abs min max floor")
    },
    **{f"arc{f}": f"a{f}" for f in ("sin", "cos", "tan")},
    **{f"a{f}": f"a{f}" for f in ("sin", "cos", "tan")},
    **{"log": "ln", "Abs": "abs", "Min": "min", "Max": "max"},
}
_LETTERS = _words(
    "alpha beta gamma delta epsilon zeta eta theta kappa lambda mu nu xi pi rho sigma tau phi chi psi omega "
    "Gamma Delta Theta Lambda Sigma Phi Psi Omega"
)
_KNOWN = {
    *_FUNCTIONS,
    *_LETTERS,
    *_words("varepsilon iota upsilon varphi Xi Pi hbar ell sgn sign"),
}
_UNICODE = {
    **dict(zip("αβγδεζηθκλμνξπρστφχψωΓΔΘΛΣΦΨΩ", _LETTERS, strict=True)),
    "ϕ": "phi",
    "√": "sqrt",
    "ħ": "hbar",
}
_SUPERSCRIPT = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789-")
_WORD = re.compile(r"[A-Za-z]{2,}")


class _Unread(Exception):
    pass


def _spelled(text: str) -> str:
    """Unicode, spacing and sizing commands brought to one spelling; a known word becomes its command."""
    text = re.sub(r"[⁰¹²³⁴⁵⁶⁷⁸⁹⁻]+", lambda m: "^{" + m.group().translate(_SUPERSCRIPT) + "}", text)
    for a, b in _UNICODE.items():
        text = re.sub(rf"{a}(?=\d)", rf"\\{b}", text).replace(a, f"\\{b} ")
    for a, b in (("−", "-"), ("·", "*"), ("×", "*"), ("**", "^"), ("½", "(1/2)")):  # noqa: RUF001
        text = text.replace(a, b)
    text = re.sub(r"\\(?:left|right|displaystyle|[bB]igg?[lr]?)(?![A-Za-z])\.?", " ", text)
    text = re.sub(r"\\[,;:! ]|~", " ", text)
    text = re.sub(r"\\(?:cdot|times)(?![A-Za-z])", "*", text)
    text = re.sub(r"\\(?:[lr]?vert)(?![A-Za-z])", "|", text)
    text = re.sub(r"\\(?:operatorname|mathrm)\s*\{\s*([A-Za-z]+)\s*\}", r" \1", text)
    text = re.sub(r"\\exponentialE(?![A-Za-z])", " e ", text)
    return re.sub(r"\\[dt]frac", r"\\frac", text)


# --- a normal form, without evaluating anything ---------------------------------------------------
_TOKEN = re.compile(
    r"\s*(?:(?P<num>\d+(?:\.\d+)?(?:[eE][+-]?\d+(?![\d.A-Za-z]))?|\.\d+)|\\?(?P<word>[A-Za-z]+)|(?P<op>[-+*/^_(){}\[\],|]))"
)


def _number(value: Fraction) -> Any:
    return ("*", value, ())


def _parts(node: Any) -> tuple[Fraction, dict[Any, Any]]:
    if node[0] == "*":
        return node[1], dict(node[2])
    if node[0] == "^":
        return Fraction(1), {node[1]: node[2]}
    return Fraction(1), {node: _number(Fraction(1))}


def _sum(nodes: Sequence[Any]) -> Any:
    terms: dict[Any, Fraction] = {}
    for node in nodes:
        for item in node[1] if node[0] == "+" else (node,):
            coefficient, factors = _parts(item)
            key = tuple(sorted(factors.items(), key=repr))
            terms[key] = terms.get(key, Fraction(0)) + coefficient
    kept = [_product_of(c, dict(k)) for k, c in terms.items() if c]
    if not kept:
        return _number(Fraction(0))
    return kept[0] if len(kept) == 1 else ("+", tuple(sorted(kept, key=repr)))


def _product_of(coefficient: Fraction, factors: dict[Any, Any]) -> Any:
    if not coefficient:
        return _number(coefficient)
    if len(factors) == 1:
        ((base, power),) = factors.items()
        if power == _number(Fraction(1)):
            if base[0] == "+" and coefficient != 1:  # -(1 - u) is u - 1
                return _sum([_product([_number(coefficient), item]) for item in base[1]])
            if coefficient == 1:
                return base
    return ("*", coefficient, tuple(sorted(factors.items(), key=repr)))


def _product(nodes: Sequence[Any]) -> Any:
    coefficient, factors = Fraction(1), dict[Any, Any]()
    for node in nodes:
        c, more = _parts(node)
        coefficient *= c
        for base, power in more.items():
            total = _sum([factors[base], power]) if base in factors else power
            factors[base] = total
    zero = _number(Fraction(0))
    return _product_of(coefficient, {b: p for b, p in factors.items() if p != zero})


def _constant(node: Any) -> Fraction | None:
    return node[1] if node[0] == "*" and not node[2] else None


def _power(base: Any, power: Any) -> Any:
    b, p = _constant(base), _constant(power)
    if p == 1:
        return base
    if p is not None and p.denominator == 1:
        if b is not None and abs(p) <= MAX_POWER and (b or p > 0) and len(str(b)) <= 20:
            return _number(b ** int(p))
        c, factors = _parts(base)
        if abs(p) <= MAX_POWER and (c or p > 0) and len(str(c)) <= 20 and base[0] == "*":
            raised = {k: _product([v, power]) for k, v in factors.items()}
            return _product_of(c ** int(p), raised)
    if base[0] == "*" and base[1] == 1 and len(base[2]) == 1 and p is None:
        ((inner, first),) = base[2]
        if inner == ("s", "e"):
            return _product_of(Fraction(1), {inner: _product([first, power])})
    return ("*", Fraction(1), ((base, power),))


class _Reader:
    def __init__(self, text: str) -> None:
        self.tokens: list[tuple[str, str]] = []
        text = _spelled(text).strip()
        at = 0
        while at < len(text):
            match = _TOKEN.match(text, at)
            if match is None:
                raise _Unread
            kind = str(match.lastgroup)
            token = match.group(kind)
            command = kind == "word" and match.group().lstrip().startswith("\\")
            if kind == "word" and token not in _KNOWN | {"frac", "sqrt"}:
                if command:
                    raise _Unread
                previous = self.tokens[-1][1] if self.tokens else ""
                if previous == "_":
                    self.tokens.append(("word", token))
                else:
                    self.tokens.extend(("word", letter) for letter in token)
            else:
                if self._is_index(token, text[max(at - 1, 0) : at]):
                    self.tokens.append(("op", "_"))
                self.tokens.append((kind, token))
            at = match.end()
        self.at = 0
        self.depth = 0

    def _is_index(self, token: str, before: str) -> bool:
        """Digits written directly after a name are its index: `v0` is `v_0` (nobody writes 2v as `v2`)."""
        if not (token.isdigit() and before.isalpha()) or self.tokens[-1][0] != "word":
            return False
        plain = self.tokens[-1][1] not in {*_FUNCTIONS, "frac", "e", "pi"}
        return plain and self.tokens[-2:-1] != [("op", "_")]

    def peek(self) -> str:
        return self.tokens[self.at][1] if self.at < len(self.tokens) else ""

    def kind(self) -> str:
        return self.tokens[self.at][0] if self.at < len(self.tokens) else ""

    def take(self, wanted: str | None = None) -> str:
        token = self.peek()
        if not token or (wanted is not None and token != wanted):
            raise _Unread
        self.at += 1
        return token

    def whole(self) -> Any:
        node = self.sum()
        if self.at != len(self.tokens):
            raise _Unread
        return node

    def sum(self) -> Any:
        self.depth += 1
        if self.depth > MAX_DEPTH:
            raise _Unread
        sign = 1
        if self.peek() in ("+", "-"):
            sign = -1 if self.take() == "-" else 1
        terms = [_product([_number(Fraction(sign)), self.product()])]
        while self.peek() in ("+", "-"):
            sign = -1 if self.take() == "-" else 1
            terms.append(_product([_number(Fraction(sign)), self.product()]))
        self.depth -= 1
        return _sum(terms)

    def starts(self) -> bool:
        return self.kind() in ("num", "word") or self.peek() in ("(", "{", "[")

    def product(self) -> Any:
        node = self.factor()
        while True:
            if self.peek() == "*":
                self.take()
                node = _product([node, self.signed()])
            elif self.peek() == "/":
                self.take()
                divisor = self.signed()
                if _constant(divisor) == 0:
                    raise _Unread
                node = _product([node, _power(divisor, _number(Fraction(-1)))])
            elif self.starts():
                node = _product([node, self.factor()])
            else:
                return node

    def signed(self) -> Any:
        if self.peek() == "-":
            self.take()
            return _product([_number(Fraction(-1)), self.factor()])
        return self.factor()

    def exponent(self) -> Any:
        if self.peek() == "-":
            self.take()
            return _product([_number(Fraction(-1)), self.atom()])
        return self.atom()

    def factor(self) -> Any:
        node = self.atom()
        while self.peek() == "^":
            self.take()
            node = _power(node, self.exponent())
        return node

    def group(self) -> Any:
        opening = self.take()
        closing = {"(": ")", "{": "}", "[": "]", "|": "|"}.get(opening)
        if closing is None:
            raise _Unread
        node = self.sum()
        self.take(closing)
        return node

    def argument(self) -> list[Any]:
        """`(a, b)`, `{a}` or, without brackets, the letters and numbers that follow (`\\sin \\pi t`)."""
        if self.peek() in ("(", "{", "["):
            opening = self.take()
            args = [self.sum()]
            while self.peek() == ",":
                self.take()
                args.append(self.sum())
            self.take({"(": ")", "{": "}", "[": "]"}[opening])
            return args
        if self.peek() == "|" or self.peek() in _FUNCTIONS:
            return [self.factor()]
        factors = []
        while self.kind() in ("num", "word") and self.peek() not in {*_FUNCTIONS, "frac"}:
            factors.append(self.factor())
        if not factors:
            if self.peek() != "frac":
                raise _Unread
            factors.append(self.atom())
        return [_product(factors)]

    def atom(self) -> Any:
        kind, word = self.kind(), self.peek()
        if kind == "num":
            self.take()
            if len(word) > 40 or abs(int((re.findall(r"[eE]([+-]?\d+)", word) or ["0"])[0])) > 60:
                raise _Unread
            return _number(Fraction(word))
        if kind != "word":
            if word == "|":
                return ("f", "abs", (self.group(),))
            return self.group()
        self.take()
        if word == "frac":
            top, bottom = self.piece(), self.piece()
            if _constant(bottom) == 0:
                raise _Unread
            return _product([top, _power(bottom, _number(Fraction(-1)))])
        if word == "sqrt":
            index: Any = _number(Fraction(2))
            if self.peek() == "[":
                index = self.group()
            degree = _constant(index)
            if not degree:
                raise _Unread
            inside = self.group() if self.peek() in ("(", "{") else self.atom()
            return _power(inside, _number(1 / degree))
        if word in _FUNCTIONS:
            power = None
            if self.peek() == "^":
                self.take()
                power = self.exponent()
            args = self.argument()
            if word == "exp" and len(args) == 1:
                node = _power(("s", "e"), args[0])
            else:
                node = ("f", _FUNCTIONS[word], tuple(sorted(args, key=repr)))
            return node if power is None else _power(node, power)
        return ("s", word + self.subscript())

    def piece(self) -> Any:
        """An argument of `\\frac`: braces, or one digit or letter (`\\frac12`)."""
        kind, word = self.kind(), self.peek()
        if kind == "num" and len(word) > 1 and word.isdigit():
            self.tokens[self.at] = (kind, word[1:])
            return _number(Fraction(word[0]))
        return self.group() if word == "{" else self.atom()

    def subscript(self) -> str:
        if self.peek() == "_":
            self.take()
            if self.peek() != "{":
                return "_" + self.take()
            self.take()
            text = ""
            while self.peek() != "}":
                text += self.take()
            self.take()
            return "_" + text
        return ""


@lru_cache(maxsize=2048)
def normal_form(text: str) -> Any | None:
    """The formula in normal form, or None when this grammar does not read it."""
    if len(text) > MAX_TEXT:
        return None
    try:
        return _Reader(text).whole()
    except (_Unread, RecursionError, ZeroDivisionError, OverflowError, ValueError):
        return None


# --- the formulas of a message --------------------------------------------------------------------
_MATH = re.compile(r"\$\$(.+?)\$\$|\$([^$]+)\$|\\\((.+?)\\\)|\\\[(.+?)\\\]|`([^`]+)`", re.DOTALL)
_BREAK = re.compile(
    r"\\q?quad|\\(?:text|mathrm)\s*\{[^{}]*\}|\\\\|\\(?:leq?|geq?|neq?|to|in|approx)(?![A-Za-z])"
    r"|[=;:<>≤≥≠→∈≈&?\n]|\.(?=\s|$)"
)
# What may stand before a bare letter for the letter to be a path of its own ("compare t and t^3"), and not just
# a mention of the variable ("the action over t").
_INTRODUCES = frozenset(
    {
        "=",
        ",",
        ":",
        "and",
        "or",
        "vs",
        "versus",
        "path",
        "paths",
        "along",
        "curve",
        "curves",
        "line",
    }
    | {"candidate", "candidates", "compare"}
)


def _pieces(text: str, prose: bool) -> Iterator[tuple[str, bool]]:
    """(text, is it a break) of one stretch of a message, in order."""
    start = at = 0
    commands: list[bool] = []  # for each open bracket: does it hold the arguments of a function?
    while at < len(text):
        end = None
        match = _BREAK.match(text, at)
        word = _WORD.match(text, at) if not (at and text[at - 1].isalpha()) else None
        if match is not None:
            end = match.end()
        elif word is not None:
            known = word.group() in _KNOWN or (at > 0 and text[at - 1] in "\\_{")
            after_equals = len(word.group()) <= 4 and text[:at].rstrip().endswith("=")
            if prose and not known and not after_equals:
                end = word.end()
            else:
                at = word.end()
                continue
        elif text[at] in "([{":
            commands.append(bool(re.search(r"(?:min|max|Min|Max|\\left)\s*$", text[:at])))
        elif text[at] in ")]}" and commands:
            commands.pop()
        elif text[at] == "," and not any(commands) and text[at - 1 : at] != "\\":
            end = at + 1
        if end is None:
            at += 1
            continue
        yield text[start:at], False
        yield text[at:end], True
        start = at = end
    yield text[start:], False


def _trimmed(text: str) -> str:
    """Without a full stop and without a bracket that the sentence, not the formula, opened."""
    text = text.strip().rstrip(".!").strip()
    for opening, closing in ("()", "[]"):
        while text.startswith(opening) and text.count(opening) > text.count(closing):
            text = text[1:].strip()
        while text.endswith(closing) and text.count(closing) > text.count(opening):
            text = text[:-1].strip()
    return text


@lru_cache(maxsize=256)
def _formulas(message: str) -> tuple[tuple[str, str], ...]:
    """(formula, what stands before it) for every whole formula of a message."""
    stream: list[tuple[str, bool]] = []
    at = 0
    for match in _MATH.finditer(message):
        stream += _pieces(message[at : match.start()], True)
        stream += _pieces(next(g for g in match.groups() if g is not None), False)
        at = match.end()
    stream += _pieces(message[at:], True)
    out: list[tuple[str, str]] = []
    before = ""
    for text, is_break in stream:
        if is_break:
            before = text.strip().lower()
        elif trimmed := _trimmed(text):
            out.append((trimmed, before))
    return tuple(out)


def _squeezed(text: str) -> str:
    text = _spelled(text).replace("$", " ").replace("*", " ")
    return re.sub(r"\s+", "", text.replace("\\", "").replace("{", "(").replace("}", ")"))


def _stated_as_text(entry: str, message: str) -> bool:
    """For a formula the grammar does not read: the same text, not continued by more of a formula."""
    needle = _squeezed(entry)
    words = re.split(r"\s+(?=[A-Za-z]{2,})|(?<=[A-Za-z]{2})\s+|\$", message)
    text = "\x00".join(_squeezed(w) for w in words)
    pattern = "\x00?".join(re.escape(c) for c in needle)
    for match in re.finditer(pattern, text):
        before, after = text[: match.start()], text[match.end() :]
        if before[-1:] in {"", "\x00", "=", ",", ":", ";"} and after[:1] in {
            *("", "\x00", ",", ".", ";", ":", "?"),
        }:
            return True
    return False


def states_formula(entry: str, messages: Sequence[str]) -> bool:
    """`entry` is one whole formula of a message, in any spelling this module reads."""
    if not entry.strip():
        return True
    recent = [m[:MAX_MESSAGE] for m in list(messages)[-MAX_MESSAGES:]]
    form = normal_form(entry)
    if form is None:
        return len(entry) <= 4 * MAX_TEXT and any(_stated_as_text(entry, m) for m in recent)
    bare = form[0] == "s" and form[1] != "pi"
    for message in recent:
        for text, before in _formulas(message):
            if bare and before not in _INTRODUCES:
                continue
            if normal_form(text) == form:
                return True
    return False


_SI = {"km": 1e3, "m": 1.0, "dm": 0.1, "cm": 1e-2, "mm": 1e-3, "kg": 1.0, "gram": 1e-3}
_SI |= {"s": 1.0, "ms": 1e-3, "rad": 1.0, "J": 1.0}
_IN_WORDS = {"meter": "m", "metre": "m", "centimeter": "cm", "centimetre": "cm", "millimeter": "mm"}
_IN_WORDS |= {
    "millimetre": "mm",
    "kilometer": "km",
    "kilometre": "km",
    "kilogram": "kg",
    "grams": "gram",
}
_IN_WORDS |= {"second": "s", "radian": "rad"}
_QUANTITY = re.compile(
    r"(?:\\?(?P<name>[A-Za-z]+(?:_\w)?)\s*\$?\s*=\s*\$?\s*)?(?<![\w.^])(?P<number>[-+]?(?:\d+(?:\.\d+)?|\.\d+))"
    r"\s*\$?(?:\\[,;: ]|~|\s)*(?:\\(?:text|mathrm)\s*\{\s*)?(?:(?P<degrees>°|\^\s*\{?\s*\\circ|\\degree|deg(?:rees?)?\b)|(?P<unit>"
    + "|".join(sorted((*_SI, *(f"{w}s?" for w in _IN_WORDS)), key=len, reverse=True))
    + r")(?![\w/²^*]|\s*[/^]))"
)


def _quantities(message: str) -> Iterator[tuple[str | None, float]]:
    """(name or None, value in SI units or radians) of every number with a unit: `R = 50 cm`, `30°`, `from 45 degrees`."""
    for match in _QUANTITY.finditer(message[:MAX_MESSAGE]):
        unit = match["unit"] or ""
        word = unit if unit in _SI or unit in _IN_WORDS else unit.removesuffix("s")
        scale = math.pi / 180 if match["degrees"] else _SI[_IN_WORDS.get(word, word)]
        yield match["name"], float(match["number"]) * scale


def _states_quantity(text: str, messages: Sequence[str]) -> bool:
    """The number in SI units (or radians) of a quantity the user wrote with a unit, to the digits `text` has."""
    form = normal_form(text)
    if form is None or _symbols(form):
        return False
    try:
        value = _at(form, {})
    except _Unread:
        return False
    rounding = 0.0
    if (plain := re.fullmatch(r"\s*[-+]?\d*\.(\d{3,})\s*", text)) is not None:
        rounding = 0.5 * 10.0 ** -len(plain[1])  # 0.5236 for 30 degrees
    known = (q for m in list(messages)[-MAX_MESSAGES:] for _, q in _quantities(m))
    return any(abs(value - q) <= max(rounding, 1e-12 * max(abs(q), abs(value))) for q in known)


def states_number(text: str, messages: Sequence[str]) -> bool:
    """A plain number the user wrote in any decimal or fraction form, one of theirs with a unit in SI units or
    radians, or an expression they stated."""
    found = numbers_in(text)
    if len(found) == 1 and re.fullmatch(r"\s*[-+]?[\d./eE+-]+\s*", text):
        known = (n for m in messages for n in numbers_in(m))
        if any(abs(found[0] - n) <= 1e-12 * max(1.0, abs(n)) for n in known):
            return True
    return states_formula(text, messages) or _states_quantity(text, messages)


# --- the user's own curve and potential in another form -------------------------------------------
# Numbers are put into the normal form (floats, no SymPy) only to compare two formulas at sample points.
_SAMPLES = 41
_CLOSE = 1e-9
_SPARE = (0.7312, 1.3177, 0.4159, 1.7721, 0.9043, 1.1373)  # for a symbol nobody gave a value
_CALLS: dict[str, Any] = {
    **{f: getattr(math, f) for f in _words("sin cos tan sinh cosh tanh asin acos atan floor")},
    **{"ln": math.log, "abs": abs, "min": min, "max": max},
}


def _at(node: Any, env: Mapping[str, float]) -> float:
    kind = node[0]
    try:
        if kind == "s":
            if node[1] in env:
                return env[node[1]]
            return {"e": math.e, "pi": math.pi}[node[1]]
        if kind == "+":
            return math.fsum(_at(item, env) for item in node[1])
        if kind == "f":
            return float(_CALLS[node[1]](*(_at(a, env) for a in node[2])))
        value = float(node[1])
        for base, power in node[2]:
            raised = _at(base, env) ** _at(power, env)
            if isinstance(raised, complex):
                raise _Unread
            value *= raised
        return value
    except (KeyError, TypeError, ValueError, ArithmeticError, RecursionError) as exc:
        raise _Unread from exc


def _symbols(node: Any) -> set[str]:
    if not isinstance(node, tuple):
        return set()
    if len(node) == 2 and node[0] == "s" and isinstance(node[1], str):
        return {node[1]} - {"e", "pi"}
    return {name for part in node for name in _symbols(part)}


def _environment(names: set[str], values: Mapping[str, float]) -> dict[str, float]:
    spare = {n: _SPARE[i % len(_SPARE)] + i // len(_SPARE) for i, n in enumerate(sorted(names))}
    return {**spare, **values}


def _near(a: float, b: float, tolerance: float = _CLOSE) -> bool:
    return abs(a - b) <= tolerance * max(1.0, abs(a), abs(b))


def same_formula(a: str, b: str, values: Mapping[str, float] | None = None) -> bool:
    """Two formulas with the same value at sample points, with the call's numbers put in. For a note or a label only."""
    left, right = normal_form(a), normal_form(b)
    if left is None or right is None:
        return False
    if left == right:
        return True
    names = _symbols(left) | _symbols(right)
    try:
        for shift in (1.0, 1.61, 0.37):
            env = {n: v * shift for n, v in _environment(names, {}).items()} | dict(values or {})
            if not _near(_at(left, env), _at(right, env), 1e-12):
                return False
    except _Unread:
        return False
    return True


def numeric_values(values: Mapping[str, Any]) -> dict[str, float]:
    """The plain numbers among the `values` of a call, by the name the grammar gives the symbol."""
    out: dict[str, float] = {}
    for name, text in values.items():
        form, number = normal_form(str(name)), normal_form(str(text))
        if form is not None and form[0] == "s" and number is not None:
            with contextlib.suppress(_Unread):
                out[form[1]] = _at(number, {})
    return out


_DEFINED = re.compile(r"\\?([A-Za-z]+)\s*(?:\(\s*\\?[A-Za-z]+\s*\))?")


def definitions(messages: Sequence[str]) -> list[tuple[str, str]]:
    """(name, formula) for every `y = f`, `x(t) = f` of the messages, oldest first."""
    out: list[tuple[str, str]] = []
    for message in list(messages)[-MAX_MESSAGES:]:
        previous = ""
        for text, before in _formulas(message[:MAX_MESSAGE]):
            name = _DEFINED.fullmatch(previous)
            if before == "=" and name is not None:
                out.append((name[1], text))
            previous = text
    return out


_CASE = re.compile(r"(<=|>=|<|>)")


def _split_top(text: str) -> list[str]:
    parts, depth, last = [], 0, 0
    for i, c in enumerate(text):
        depth += (c in "([{") - (c in ")]}")
        if c == "," and depth == 0:
            parts.append(text[last:i])
            last = i + 1
    return [*parts, text[last:]]


def _pieces_of(text: str) -> list[tuple[Any, list[tuple[Any, str, Any]]]]:
    """[(formula, conditions)] of a curve entry: one piece without a condition, or `Piecewise` / LaTeX cases."""
    text = text.strip()
    pairs: list[tuple[str, str]] = []
    if (match := re.fullmatch(r"Piecewise\s*\((.*)\)", text, re.DOTALL)) is not None:
        for part in _split_top(match[1]):
            inner = _split_top(part.strip().removeprefix("(").removesuffix(")"))
            if len(inner) != 2:
                raise _Unread
            pairs.append((inner[0], inner[1]))
    elif (
        match := re.fullmatch(r"\\begin\{cases\}(.*)\\end\{cases\}", text, re.DOTALL)
    ) is not None:
        for row in re.split(r"\\\\", match[1]):
            if row.strip():
                formula, _, condition = row.partition("&")
                pairs.append((formula, condition))
    else:
        pairs.append((text, "True"))
    out = []
    for formula, condition in pairs:
        condition = re.sub(r"\\(?:text|mathrm)\s*\{([^{}]*)\}", r"\1", condition)
        condition = re.sub(r"\\leq?(?![A-Za-z])|≤", "<=", condition)
        condition = re.sub(r"\\geq?(?![A-Za-z])|≥", ">=", condition).strip(" ,.")
        tests: list[tuple[Any, str, Any]] = []
        if condition.lower() not in ("true", "otherwise", "else"):
            for one in re.split(r"&|\band\b", condition):
                one = re.sub(r"^\s*(?:if|for|when)\b", "", one).strip()
                if one.startswith("(") and one.endswith(")"):
                    one = one[1:-1]
                sides = _CASE.split(one)
                if len(sides) < 3:
                    raise _Unread
                forms = [normal_form(s) for s in sides[::2]]
                tests += [(forms[i], sides[2 * i + 1], forms[i + 1]) for i in range(len(forms) - 1)]
        out.append((normal_form(formula), tests))
    if any(f is None or any(None in t for t in tests) for f, tests in out):
        raise _Unread
    return out


def _curve_value(pieces: list[tuple[Any, list[tuple[Any, str, Any]]]], env: Any) -> float:
    holds = {"<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge}
    for formula, tests in pieces:
        if all(holds[sign](_at(a, env), _at(b, env)) for a, sign, b in tests):
            return _at(formula, env)
    raise _Unread


_POINT = re.compile(r"\(\s*([^(),;$]{1,24}?)\s*,\s*([^(),;$]{1,24}?)\s*\)")
_STRAIGHT = re.compile(r"\b(?:straight|line|chord|incline|inclined|ramp)\b", re.IGNORECASE)


def _listed_points(message: str) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for match in _POINT.finditer(message[:MAX_MESSAGE]):
        numbers = [
            _constant(f) if (f := normal_form(t)) is not None else None for t in match.groups()
        ]
        if numbers[0] is not None and numbers[1] is not None:
            if max(abs(numbers[0]), abs(numbers[1])) > 10**60:
                continue
            point = (float(numbers[0]), float(numbers[1]))
            if point not in out:
                out.append(point)
    return out[:8]


_ORIGIN = re.compile(
    r"\b(?:from|at|through|to|joins?|joining|connect\w*|and)\s+the\s+origin\b", re.IGNORECASE
)


def _written_points(message: str) -> list[tuple[float, float]]:
    """The points a message lists, and the origin when it is one of the ends in words ("from the origin to (1, -1)")."""
    points = _listed_points(message)
    if _ORIGIN.search(message[:MAX_MESSAGE]) and (0.0, 0.0) not in points:
        points.append((0.0, 0.0))
    return points


def _polyline(path: Sequence[tuple[float, float]], message: str) -> bool:
    """The path runs straight from one listed point to the next, through all the points of the message (or, where the
    message speaks of a straight line, along one segment between two of them)."""
    points = _written_points(message)

    def match(p: tuple[float, float], q: tuple[float, float]) -> bool:
        return _near(p[0], q[0]) and _near(p[1], q[1])

    def walk(at: int, here: tuple[float, float], seen: tuple[tuple[float, float], ...]) -> bool:
        if at == len(path):
            return match(path[-1], here) and (
                (len(seen) == len(points) and len(seen) > 2)
                or (len(seen) == 2 and _STRAIGHT.search(message) is not None)
            )
        for there in points:
            if there in seen:
                continue
            step = (there[0] - here[0], there[1] - here[1])
            size = step[0] ** 2 + step[1] ** 2
            k, along = at, 0.0
            while k < len(path):
                off = (path[k][0] - here[0], path[k][1] - here[1])
                share = (off[0] * step[0] + off[1] * step[1]) / size
                foot = (here[0] + share * step[0], here[1] + share * step[1])
                if not (along - _CLOSE <= share <= 1 + _CLOSE and match(path[k], foot)):
                    break
                k, along = k + 1, share
            if k > at and walk(k, there, (*seen, there)):
                return True
        return False

    return any(match(path[0], p) and walk(1, p, (p,)) for p in points) if len(points) > 1 else False


@dataclass(frozen=True)
class CurveReading:
    """Whether a curve of a call is a curve the user described, and which of its ends are points they wrote."""

    theirs: bool = False
    ends: tuple[bool, bool] = (False, False)


def reads_user_curve(
    curve: Mapping[str, str],
    parameter: str | None,
    ends: tuple[str | None, str | None],
    coordinates: Sequence[str],
    values: Mapping[str, Any],
    messages: Sequence[str],
) -> CurveReading:
    """The user's own curve with another parameter: the graph they wrote (`y = -sqrt(x)` sent as x = u, y = -sqrt(u)
    or x = u^2, y = -u), their parametric form with the parameter renamed, or straight pieces through the points they
    listed. Decided by values along the whole interval, so another curve is never taken for theirs."""
    try:
        pieces = {n: _pieces_of(t) for n, t in curve.items()}
        found = {s for p in pieces.values() for f, tests in p for s in _symbols((f, *tests))}
        given = numeric_values(values)
        if parameter is None:
            free = sorted((found | (set(coordinates) - set(curve))) - set(given) - set(curve))
            parameter = free[0] if len(free) == 1 else None
        form = normal_form(parameter or "")
        if form is None or form[0] != "s":
            return CurveReading()
        name = form[1]
        for coordinate in coordinates:
            pieces.setdefault(coordinate, [(form, [])])
        said = definitions(messages)
        words = {}  # R = 0.5 in words, unless the call gives the value
        for left, right in said:
            if (number := normal_form(right)) is not None and _constant(number) is not None:
                words[left] = _at(number, {})
        for m in list(messages)[-MAX_MESSAGES:]:  # R = 50 cm
            words.update({n: q for n, q in _quantities(m) if n is not None})
        given = {k: v for k, v in {**words, **given}.items() if k not in coordinates and k != name}
        env = _environment(found - {name}, given)
        bounds = [normal_form(e or "") for e in ends]
        if bounds[0] is None or bounds[1] is None:
            return CurveReading()
        start, end = (_at(b, env) for b in bounds)
        if start == end:
            return CurveReading()
        along = [start + (end - start) * k / (_SAMPLES - 1) for k in range(_SAMPLES)]
        track = [{c: _curve_value(pieces[c], {**env, name: u}) for c in coordinates} for u in along]
    except (_Unread, RecursionError):
        return CurveReading()
    inner = list(zip(along, track, strict=True))[1:-1]  # an end may be a singular point of a graph

    def follows(coordinate: str, text: str, base: str | None) -> bool:
        """`coordinate = text` holds along the curve, as a graph over `base` or in a renamed parameter."""
        node = normal_form(text)
        if node is None or _constant(node) is not None:
            return False
        names = _symbols(node)
        if (names & set(coordinates)) - {base}:
            return False
        fixed = _environment(names, env)

        def agrees(moving: str) -> bool:
            try:
                return all(
                    _near(q[coordinate], _at(node, {**fixed, moving: q.get(moving, u)}))
                    for u, q in inner
                )
            except _Unread:
                return False

        return base in names and agrees(base) if base else any(agrees(n) for n in sorted(names))

    def all_follow(base: str | None) -> bool:
        return all(
            any(left == c and follows(c, text, base) for left, text in said)
            for c in coordinates
            if c != base
        )

    theirs = len(coordinates) > 1 and (
        any(all_follow(base) for base in coordinates) or all_follow(None)
    )
    if not theirs and len(coordinates) == 2:
        path = [(q[coordinates[0]], q[coordinates[1]]) for q in track]
        theirs = any(_polyline(path, m) for m in list(messages)[-MAX_MESSAGES:])
    written = [p for m in list(messages)[-MAX_MESSAGES:] for p in _written_points(m)]
    here = [tuple(q[c] for c in coordinates) for q in (track[0], track[-1])]
    marked = [
        len(p) == 2 and any(_near(p[0], w[0]) and _near(p[1], w[1]) for w in written) for p in here
    ]
    return CurveReading(theirs, (marked[0], marked[1]))


# --- uniform gravity ------------------------------------------------------------------------------
_GRAVITY = re.compile(
    r"\b(?:bead|wire|gravit\w+|descents?|descend\w*|slid(?:e|es|ing)|fall(?:s|ing)?)\b",
    re.IGNORECASE,
)
_OTHER_FORCE = re.compile(
    r"\b(?:no|without|zero|ignor\w+|neglect\w*)\s+(?:any\s+)?gravit|\b(?:spring|electr\w+|magnet\w+|charge[ds]?|"
    r"harmonic|cent(?:ral|re|er)|inverse[- ]square|attract\w*|rotat\w+|planet|orbit\w*)\b",
    re.IGNORECASE,
)
_G_VALUE = re.compile(
    r"(?<![A-Za-z\\_])g\s*\$?\s*(?:=|≈|\\approx|\bis\b|\bof\b)\s*\$?\s*(\d+(?:\.\d+)?)(?!\d|[.,]\d)"
)
_OWN_POTENTIAL = re.compile(
    r"(?<![A-Za-z\\])[VU]\s*(?:\([^()]*\))?\s*\$?\s*(?:=|\bis\b)|\b[Pp]otential(?:\s+energy)?\s*(?:is|of|:)?\s*[$\d(]"
)


def uniform_gravity(
    potential: str,
    mass: str | None,
    coordinates: Sequence[str],
    values: Mapping[str, Any],
    messages: Sequence[str],
) -> str | None:
    """The vertical coordinate when the potential is the ordinary reading of the gravity the user speaks of: (their
    mass) x g x that coordinate, with g the letter or the value they gave. None for another g, power, sign or axis,
    for another force, and when the user wrote a potential that is not this one."""
    recent = [m[:MAX_MESSAGE] for m in list(messages)[-MAX_MESSAGES:]]
    said = "\n".join(recent)
    stated = [Fraction(v) for v in _G_VALUE.findall(said)]
    if not (stated or _GRAVITY.search(said)) or _OTHER_FORCE.search(said):
        return None
    up = next((c for c in ("z", "y", "h") if c in coordinates), None)
    if up is None or re.search(
        rf"(?<![A-Za-z\\]){up}\$?(?:[\s,-]|\b(?:axis|is|points?|pointing|measured|positive|increas\w+|taken|being|"
        r"directed|runs?|coordinate)\b)*\b(?:down(?:wards?)?|horizontal\w*)\b|\bdownwards?\s+\$?"
        rf"{up}(?![A-Za-z])",
        said,
        re.IGNORECASE,
    ):
        return None
    if _OWN_POTENTIAL.search(said):
        forms = [
            f"g*{up}",
            f"m*g*{up}",
            f"M*g*{up}",
            *(f"{v}*{up}" for v in _G_VALUE.findall(said)[-1:]),
        ]
        if not any(states_formula(f, recent) for f in forms):
            return None
    form, weight = normal_form(potential), normal_form(mass) if mass else _number(Fraction(1))
    if form is None or weight is None or _constant(weight) == 0:
        return None
    coefficient, factors = _parts(_product([form, _power(weight, _number(Fraction(-1)))]))
    one = _number(Fraction(1))
    if factors.pop(("s", up), None) != one:
        return None
    if factors == {("s", "g"): one} and coefficient == 1:
        used = numeric_values(values).get("g")
        return up if not stated or used is None or _near(used, float(stated[-1])) else None
    if not factors and stated and coefficient == stated[-1]:
        return up
    return None
