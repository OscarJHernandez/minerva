"""Whether a user's message states a formula: the reading behind the "assumed by the assistant" labels.

A label only: nothing here is computed, shown as a result or sent to the engine, and no expression is evaluated
(SymPy is not used; this runs in the API process, so a text such as `9^{9^9}` must stay a text). Both sides are
read by one small grammar into a normal form in which the spellings of one formula agree (`exp(-t)` and `e^{-t}`,
`t²` and `t^{2}`, `\\frac{\\pi t}{2}` and `\\pi t/2`, `cos(ω t)` and `\\cos(\\omega t)`), and a formula counts as
stated only if it is one whole formula of a message: `t^2` is not stated by `2 t^2`, `t^3` or `5 \\sin t^2`.
What the grammar does not read (cases, Piecewise) is compared as text with the same whole-formula rule.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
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
        text = text.replace(a, f"\\{b} ")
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
                self.tokens.append((kind, token))
            at = match.end()
        self.at = 0
        self.depth = 0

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


def states_number(text: str, messages: Sequence[str]) -> bool:
    """A plain number the user wrote in any decimal or fraction form, or an expression they stated."""
    found = numbers_in(text)
    if len(found) == 1 and re.fullmatch(r"\s*[-+]?[\d./eE+-]+\s*", text):
        known = (n for m in messages for n in numbers_in(m))
        if any(abs(found[0] - n) <= 1e-12 * max(1.0, abs(n)) for n in known):
            return True
    return states_formula(text, messages)
