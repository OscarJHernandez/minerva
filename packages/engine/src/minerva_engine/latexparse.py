"""Strict LaTeX expression parser (the subset MathLive produces for ordinary formulas).

SymPy's built-in LaTeX parser returned ambiguous or wrong trees for common inputs while
this was written (for example `\\sin^2 x + \\cos^2 x`), so Minerva parses LaTeX itself with a
small recursive-descent grammar that builds SymPy objects through `Builder`. Anything
outside the grammar is rejected with a `ParseError`; the parser never guesses.

Conventions (documented in docs/architecture.md):
* Lowercase `e` is Euler's number. Lowercase `i` is a symbol. Use `\\exponentialE` / `\\mathrm{e}` and
  `\\imaginaryI` / `\\mathrm{i}` for the constants. `\\pi` is pi.
* `\\sin x` takes a single factor (with an optional power) as its argument; a bare numeric
  argument such as `\\sin 2x` is rejected as ambiguous, use parentheses. So is any argument without brackets that a
  symbol, a number or one symbol in brackets follows (`\\cos\\omega t`, `\\cos\\omega (t)`, `\\sin k x`, also with
  `\\,` between): cos(\\omega t) and
  cos(\\omega) t are both written so. A function name, a letter with an accent (`\\dot`, `\\hat`), a power of e, a
  differential, a bracket, a fraction, a root, `\\cdot` or `\\times` ends the argument (`\\cos\\theta\\sin\\phi`, `\\sin^2\\theta\\dot\\phi^2`).
* `1e-3` as the whole input is the number 0.001. Inside a formula a digit, `e` or `E` and a digit written together
  are refused (`2e3`, `0.5e-3 x`): never a product with Euler's number. `2e`, `2e^{x}` and `2 e - 3` keep it.
* `\\sin^{-1}` is rejected as ambiguous; use `\\arcsin`.
* Unbraced exponents and subscripts are a single token. TeX reads `x^23` as `x^2 \\cdot 3` and `x^10` as
  `x^1 \\cdot 0`, so two or more digits there are refused (write `x^{23}`); only `\\frac12` splits digits.
  `\\sqrt2` is the root of that one digit; `\\sqrt12` is refused.
* `\\Re(z)`, `\\Im(z)`, `\\operatorname{Re}(z)` and `\\operatorname{Im}(z)` are the real and imaginary parts
  (`complex_parts.resolve` writes them out when the symbols inside are declared real). The complex conjugate is
  not read in LaTeX: `\\bar{x}` and `\\overline{x}` also mean a mean (or a closure), and a mean read as the
  conjugate of a real `x` would silently be `x`; text syntax has `conjugate(z)`.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import sympy as sp

from .build import (
    BESSEL_LETTERS,
    FUNCTIONS,
    FUNCTIONS_2,
    MAX_NUMERIC_RANGE,
    PIECEWISE_REFUSAL,
    SPECIAL_LATEX_WORDS,
    Builder,
    JetBinding,
    NotationLog,
    RangedDenominator,
    special_function_not_read_here,
)
from .complex_parts import resolve
from .errors import LimitError, ParseError
from .models import Limits
from .notation.models import InputCode, Normalization
from .notation.names import GREEK_COMMAND_NAME, GREEK_COMMANDS

_GREEK = GREEK_COMMANDS
_GREEK_NAME = GREEK_COMMAND_NAME

_FUNCTION_COMMANDS = {
    "sin", "cos", "tan", "cot", "sec", "csc", "sinh", "cosh", "tanh", "coth",
    "arcsin", "arccos", "arctan", "arcsinh", "arccosh", "arctanh", "exp", "ln", "log",
}  # fmt: skip
_SYMBOL_COMMANDS = _GREEK | {"pi", "ell", "hbar"}
_SPACING = {",", ";", ":", "!", " ", "quad", "qquad", "thinspace", "medspace", "thickspace"}
_IGNORED_SIZERS = {
    "left", "right", "big", "Big", "bigg", "Bigg",
    "bigl", "bigr", "Bigl", "Bigr", "biggl", "biggr", "Biggl", "Biggr",
}  # fmt: skip

_OPENING_SIZERS = {"left", "bigl", "Bigl", "biggl", "Biggl"}

_TOKEN_RE = re.compile(
    r"""
    (?P<num>\d+(?:\.\d+)?|\.\d+)
  | (?P<cmd>\\(?:[A-Za-z]+|.))
  | (?P<letter>[A-Za-z])
  | (?P<op>[-+*/^_(){}\[\]|=,<>!])
  | (?P<space>\s+)
    """,
    re.VERBOSE,
)

# Scientific notation as calculators and programs write it.
_SCIENTIFIC = re.compile(r"(?P<head>\d+\.?\d*|\.\d+)(?P<e>[eE])(?P<sign>[+-]?)(?P<power>\d+)")


@dataclass(frozen=True)
class Token:
    kind: str  # num | cmd | letter | op | end
    text: str
    sized: bool = (
        False  # a bracket written `\\left[` or `\\bigl[`: a group, never an index (sums only)
    )


_PRIMED = re.compile(
    r"(?P<base>\\[A-Za-z]+|[A-Za-z])(?P<sub>_\{[^{}]*\}|_[A-Za-z0-9])?(?P<marks>'+)"
)


def _primed_names(source: str) -> tuple[list[str], list[str]]:
    """Each primed symbol as written (`x'`, `\\rho'`, `x_1'`) and a name that is read: the prime becomes `_{p}`."""
    written: list[str] = []
    fixed: list[str] = []
    for match in _PRIMED.finditer(source):
        text = match.group(0)
        if text in written:
            continue
        written.append(text)
        sub = match.group("sub")
        inner = sub[1:].strip("{}") if sub else ""
        marks = match.group("marks")
        tag = "p" if len(marks) == 1 else f"p{len(marks)}"
        fixed.append(f"{match.group('base')}_{{{inner}{tag}}}")
    return written, fixed


def _unreadable(source: str, pos: int) -> ParseError:
    """Why a character cannot be read, naming the notation it belongs to when that is clear."""
    char = source[pos]
    if char == "'":
        written, fixed = _primed_names(source)
        return ParseError(
            "a prime (as in x') is not read here: it is derivative notation for an unknown function, which "
            "only the tools for functionals (variation) and for differential equations read, and Minerva "
            "does not guess that a primed letter is a new symbol. For a new symbol, write a name without "
            "the prime ("
            + ", ".join(f"`{w}` as `{f}`" for w, f in zip(written, fixed, strict=True))
            + ")"
            if written
            else "a prime is not read here: it is derivative notation for an unknown function, which only "
            "the tools for functionals (variation) and for differential equations read",
            code=InputCode.PRIME_NOTATION,
            symbols=written,
            suggestions=fixed,
            recoverable=True,
        )
    if char == "." and source[:pos].rstrip().endswith("\\left"):
        return ParseError(
            "an evaluation bar (\\left. ... \\right|_{...}) is not read; substitute the value instead"
        )
    return ParseError(f"unexpected character {char!r}")


def _scientific_error(match: re.Match[str]) -> ParseError:
    head, power = match["head"], match["sign"].strip("+") + match["power"]
    decimal = f"{head} \\cdot 10^{{{power}}}"
    letter = r"\mathrm{e}" if match["e"] == "e" else "E"
    product = f"{head} {letter} {match['sign'] or chr(92) + 'cdot'} {match['power']}"
    return ParseError(
        f"{match.group()} inside a formula is ambiguous: scientific notation, or a product with the letter "
        f"{match['e']}? Write {decimal} for the number, or {product}",
        code=InputCode.AMBIGUOUS_NOTATION,
        symbols=[match.group()],
        suggestions=[decimal, product],
        recoverable=True,
    )


def _tokenize(source: str) -> list[Token]:
    tokens: list[Token] = []
    pos = 0
    if number := _SCIENTIFIC.fullmatch(source.strip().lstrip("+-").lstrip()):
        sign = source.strip()[: -len(number.group())].strip()
        if len(sign) <= 1:
            signs = [Token("op", sign)] if sign else []
            return [*signs, Token("num", number.group()), Token("end", "")]
    sizer = False
    while pos < len(source):
        m = _TOKEN_RE.match(source, pos)
        if not m:
            raise _unreadable(source, pos)
        if m.lastgroup == "num" and (number := _SCIENTIFIC.match(source, pos)):
            # `x^2e-3`: the script is the one digit, and what follows is e - 3.
            script = bool(tokens) and tokens[-1].kind == "op" and tokens[-1].text in "^_"
            if not (script and number["sign"]):
                raise _scientific_error(number)
        pos = m.end()
        kind = m.lastgroup or ""
        text = m.group()
        if kind == "space":
            continue
        if kind == "cmd":
            name = text[1:]
            if name in _SPACING:
                continue
            if name in _IGNORED_SIZERS:
                sizer = name in _OPENING_SIZERS
                continue
            if name in {"lvert", "rvert", "vert"}:
                tokens.append(Token("op", "|"))  # `\\lvert x \\rvert` is `|x|`
                continue
            name = {"{": "lbrace", "}": "rbrace"}.get(name, name)
            tokens.append(Token("cmd", name))
        else:
            tokens.append(Token(kind, text, sized=sizer and text == "["))
        sizer = False
    tokens.append(Token("end", ""))
    return tokens


# `\\tilde{X}` and friends: a decoration is part of the symbol's name (`X_tilde`). `\\dot` is a velocity and `\\bar` is
# deliberately refused as ambiguous, so neither is here.
_DECORATIONS = {
    "tilde": "tilde",
    "widetilde": "tilde",
    "hat": "hat",
    "widehat": "hat",
    "check": "check",
}

# Commands whose braced letters are a NAME inside a subscript (`p_{\\text{emp}}`, sums only).
_NAME_COMMANDS = frozenset(
    {"text", "textrm", "textit", "mathrm", "mathit", "mathbf", "operatorname"}
)

# Spellings of the standard deviation read by `check_units` (`moment_notation`).
_STANDARD_DEVIATION = frozenset({"SD", "sd", "std", "Std", "stdev"})


# Operators that make a subscript compute an index (`a_{m+n}`, `x_{i-1}`, `a_{2*m}`, `a_{n/2}`).
_INDEX_OPERATORS = frozenset({"+", "-", "*", "/"})


def _index_expression_error() -> ParseError:
    return ParseError(
        "a subscript that computes an index (such as a_{m+n} or a_{n-1}) is a term of a sequence, not a symbol: "
        "read as one name it would be unrelated to a_{m}, so it is not read. A linear recurrence in one index "
        "is the job of `solve_recurrence`; an equation between terms of an unknown sequence at several computed "
        "indices (a functional equation) cannot be checked by sampling numbers",
        code=InputCode.INDEX_EXPRESSION_SUBSCRIPT,
        suggestions=["solve_recurrence"],
    )


def _unbraced_digits(mark: str, digits: str) -> ParseError:
    mark = mark if mark in ("^", "_") else "^"
    return ParseError(
        f"{mark}{digits} is not read: LaTeX takes only the first character there ({mark}{digits[0]} times "
        f"{digits[1:]}). Write {mark}{{{digits}}}, or {mark}{{{digits[0]}}} {digits[1:]} if that is meant",
        code=InputCode.UNBRACED_DIGITS,
        suggestions=[f"{mark}{{{digits}}}"],
        recoverable=True,
    )


def _argument_list_error() -> ParseError:
    return ParseError(
        "a comma inside parentheses is not read: a letter before `(` is a product, not a function call, and "
        "Minerva never guesses which function is meant. Write the Beta function as \\operatorname{B}(a, b) and "
        "the binomial coefficient as \\binom{n}{k}; any other function of several arguments must be one the tool "
        "lets you declare, or written out",
        code=InputCode.ARGUMENT_LIST_NOT_READ,
        suggestions=["\\operatorname{B}(a, b)", "\\binom{n}{k}"],
        recoverable=True,
    )


def _density_form_error() -> ParseError:
    return ParseError(
        "a density applied to arguments is read only as the Gaussian N(x | \\mu, \\sigma^2) "
        "(or \\mathcal{N}(x | \\mu, \\sigma^2)), mean then VARIANCE after one bar; any other form is "
        "not read as a product. Write the density out, for example "
        "\\frac{1}{\\sqrt{2\\pi\\sigma^2}}\\exp\\left(-\\frac{(x-\\mu)^2}{2\\sigma^2}\\right)",
        code=InputCode.NAMED_DENSITY_FORM,
        suggestions=[r"N(x | \mu, \sigma^2)"],
        recoverable=True,
    )


class _Parser:
    def __init__(
        self, tokens: list[Token], builder: Builder, *, reject_bare_symbol_calls: bool = False
    ) -> None:
        self.t = tokens
        self.i = 0
        self.b = builder
        self.reject_bare_symbol_calls = reject_bare_symbol_calls
        self.abs_depth = 0
        self.depth = 0
        # Token index just after the last compound command (`\\frac{1}{2}`, `\\sqrt{x}`...): a bracket
        # group may follow it by juxtaposition, whereas after a bare letter or number it may not.
        self._compound_end = -1
        # Bases that are subscripted by a summation index somewhere in the text: `x_1` is then `x[1]`
        # everywhere, not the symbol "x_1" (see _prescan_indexed).
        self._indexed_bases = self._prescan_indexed() if builder.allow_sums else frozenset()

    # -- indexed data ------------------------------------------------------------------
    @staticmethod
    def _name_of(tok: Token) -> str | None:
        if tok.kind == "letter":
            return tok.text
        if tok.kind == "cmd" and tok.text in _GREEK:
            return _GREEK_NAME.get(tok.text, tok.text)
        return None

    def _prescan_indexed(self) -> frozenset[str]:
        """Names of bases subscripted by a summation index, found before parsing."""
        toks = self.t
        indices: set[str] = set()
        for k, tok in enumerate(toks):
            if tok.kind == "cmd" and tok.text in ("sum", "prod"):
                j = k + 1
                if toks[j].kind == "op" and toks[j].text == "_":
                    j += 1
                    if toks[j].kind == "op" and toks[j].text == "{":
                        j += 1
                    name = self._name_of(toks[j])
                    if name:
                        indices.add(name)
        bases: set[str] = set()
        for k, tok in enumerate(toks[:-2]):
            base = self._name_of(tok)
            nxt = toks[k + 1]
            if base and nxt.kind == "op" and nxt.text == "_":
                j, content = k + 2, []
                if toks[j].kind == "op" and toks[j].text == "{":
                    j += 1
                    while j < len(toks) and not (toks[j].kind == "op" and toks[j].text == "}"):
                        content.append(self._name_of(toks[j]))
                        j += 1
                else:
                    content.append(self._name_of(toks[j]))
                if indices & {c for c in content if c}:
                    bases.add(base)
        return frozenset(bases)

    def _index_script(self) -> sp.Expr:
        """The subscript of an indexed variable: one integer expression, `i`, `i+1`, `2i`, `n-i`."""
        if self.accept_op("{"):
            index = self.expr()
            if not self.accept_op("}"):
                raise ParseError("an index must be a single expression (x_{i,j} is not supported)")
            bound = self.b.bound_names
            bound_factors = [
                f for f in sp.Mul.make_args(index) if isinstance(f, sp.Symbol) and f.name in bound
            ]
            if len(bound_factors) >= 2:
                raise ParseError("x_{ij} is ambiguous and x_{i,j} is not supported: use one index")
            return index
        return self.script()

    # -- token helpers -----------------------------------------------------------------
    @property
    def cur(self) -> Token:
        return self.t[self.i]

    def advance(self) -> Token:
        tok = self.t[self.i]
        self.i += 1
        return tok

    def accept_op(self, text: str) -> bool:
        if self.cur.kind == "op" and self.cur.text == text:
            self.i += 1
            return True
        return False

    def expect_op(self, text: str) -> None:
        if not self.accept_op(text):
            raise ParseError(f"expected {text!r}")

    def enter(self) -> None:
        self.depth += 1
        if self.depth > self.b.limits.max_tree_depth:
            raise LimitError("expression is nested too deeply")

    def leave(self) -> None:
        self.depth -= 1

    # -- grammar -----------------------------------------------------------------------
    def parse(self) -> sp.Expr:
        expr = self.expr()
        if self.cur.kind != "end":
            raise ParseError(self._unexpected())
        return expr

    def _unexpected(self) -> str:
        tok = self.cur
        shown = f"\\{tok.text}" if tok.kind == "cmd" else tok.text
        return f"unexpected {shown!r}"

    def expr(self) -> sp.Expr:
        self.enter()
        sign = 1
        if self.cur.kind == "op" and self.cur.text in "+-":
            sign = -1 if self.advance().text == "-" else 1
        total = sign * self.term()
        while self.cur.kind == "op" and self.cur.text in "+-":
            op = self.advance().text
            rhs = self.term()
            total = total + rhs if op == "+" else total - rhs
        self.leave()
        return total

    def _starts_factor(self) -> bool:
        tok = self.cur
        if tok.kind in ("num", "letter"):
            return True
        if tok.kind == "op":
            if tok.text == "|":
                return self.abs_depth == 0
            if tok.text == "[":
                # `x[2]` would silently be x*2: a bracket group follows a letter, or a number that
                # belongs to a name (`x_1[2]`, `x2[3]`), only through an explicit \\cdot. After a plain number
                # (`2[a+b]`), a compound command (`\\frac12 [a+b]`), a closing parenthesis or an operator it groups.
                prev = self.t[self.i - 1] if self.i > 0 else None
                before = self.t[self.i - 2] if self.i > 1 else None
                named = before is not None and (  # `x2[3]`, `x_1[2]`: the number belongs to a name
                    before.kind == "letter" or (before.kind == "op" and before.text in "_^")
                )
                return (
                    (
                        self.b.allow_sums and tok.sized
                    )  # `x_i\\left[...\\right]`: a sized bracket is a group
                    or prev is None
                    or prev.kind not in ("letter", "num")
                    or (prev.kind == "num" and not named)
                    or self._compound_end == self.i
                )
            return tok.text in "({"
        if tok.kind == "cmd":
            return tok.text not in {
                "cdot", "times", "div", "right", "rbrace", "le", "ge", "neq", "to",
                "rfloor", "rceil",
            }  # fmt: skip
        return False

    def term(self) -> sp.Expr:
        value = self.factor()
        while True:
            if self.cur.kind == "cmd" and self.cur.text in {"cdot", "times"}:
                self.advance()
                value = value * self.factor()
            elif self.accept_op("*"):
                value = value * self.factor()
            elif self.accept_op("/"):
                value = self.b.divide(value, self.factor())
            elif self.cur.kind == "cmd" and self.cur.text == "div":
                self.advance()
                value = self.b.divide(value, self.factor())
            elif self._starts_factor():
                value = value * self.power()
            else:
                return value

    def factor(self) -> sp.Expr:
        if self.cur.kind == "op" and self.cur.text in "+-":
            neg = self.advance().text == "-"
            inner = self.factor()
            return -inner if neg else inner
        return self.power()

    def _derivative_order(self) -> int | None:
        """`^{(k)}` after a dependent function: the order k (consumed), else None (nothing consumed)."""
        t, i = self.t, self.i
        shape = ("^", "{", "(", None, ")", "}")
        if i + len(shape) > len(t):
            return None
        for offset, want in enumerate(shape):
            tok = t[i + offset]
            if want is None:
                if tok.kind != "num" or not tok.text.isdigit():
                    return None
            elif tok.kind != "op" or tok.text != want:
                return None
        order = int(t[i + 3].text)
        self.i = i + len(shape)
        return order

    def _postfix_factorial(self, base: sp.Expr) -> sp.Expr:
        """`n!` is the factorial and `n!!` the double factorial of the one factor just read (`k!(5-k)!` is
        two factorials multiplied). A third `!` is refused: `(n!)!` is written with brackets."""
        while self.cur.kind == "op" and self.cur.text == "!":
            self.advance()
            if self.cur.kind == "op" and self.cur.text == "!":
                self.advance()
                name = "factorial2"
            else:
                name = "factorial"
            if self.cur.kind == "op" and self.cur.text == "!":
                raise ParseError(
                    "a repeated factorial is ambiguous: n!! is the double factorial; write (n!)! "
                    "with brackets for the factorial of a factorial"
                )
            base = self.b.function(name, [base])
        return base

    def power(self) -> sp.Expr:
        base = self._postfix_factorial(self.atom())
        jets = self.b.jets
        if jets is not None and isinstance(base, sp.Symbol) and base.name in jets.dependent:
            order = self._derivative_order()
            if order is not None:
                if self.cur.kind == "op" and self.cur.text == "(":
                    self._variable_call(base.name)  # x^{(k)}(t): the derivative at t
                return jets.derivative(base.name, order)
        if self.accept_op("^"):
            exponent = self.script()
            if self.cur.kind == "op" and self.cur.text == "^":
                raise ParseError("ambiguous double exponent, use braces")
            return self.b.power(base, exponent)
        return base

    def script(self, *, fraction: bool = False) -> sp.Expr:
        """Exponent/subscript argument: a braced expression or one TeX token."""
        if self.accept_op("{"):
            value = self.expr()
            self.expect_op("}")
            return value
        tok = self.cur
        if tok.kind == "num":
            self.advance()
            if not tok.text[0].isdigit():
                raise ParseError("invalid exponent, use braces")
            # TeX takes only the first digit: `\\frac12` means that, `x^10` almost never does.
            if len(tok.text) > 1:
                if not fraction:
                    raise _unbraced_digits(self.t[self.i - 2].text, tok.text)
                self.t[self.i : self.i] = [Token("num", tok.text[1:])]
            return self.b.integer(tok.text[0])
        if tok.kind == "letter":
            self.advance()
            return sp.E if tok.text == "e" else self.b.symbol(tok.text)
        if tok.kind == "cmd":
            return self.atom()
        raise ParseError("expected an exponent")

    def atom(self) -> sp.Expr:
        self.enter()
        try:
            return self._atom()
        finally:
            self.leave()

    def _atom(self) -> sp.Expr:
        tok = self.cur
        if tok.kind == "num":
            self.advance()
            whole = tok.text.isdigit()
            return self.b.integer(tok.text) if whole else self.b.decimal(tok.text)
        if tok.kind == "letter":
            self.advance()
            if (
                tok.text == "E"
                and self.b.moment_notation
                and self.b.random
                and self.cur.kind == "op"
                and self.cur.text == "["
            ):
                return self._moment("E")  # E[X]: a bare E is reserved, so this is its one reading
            if tok.text == "N" and self.b.allow_sums and self._named_density_call():
                return self._gaussian_density()
            return self._symbol_with_subscript(tok.text)
        if tok.kind == "op":
            if tok.text == "(":
                self.advance()
                value = self.expr()
                if self.cur.kind == "op" and self.cur.text == ",":
                    raise _argument_list_error()
                self.expect_op(")")
                return value
            if tok.text == "{":
                self.advance()
                value = self.expr()
                self.expect_op("}")
                return value
            if tok.text == "[":
                self.advance()
                value = self.expr()
                if self.cur.kind == "op" and self.cur.text == ",":
                    raise ParseError(
                        "a comma inside square brackets is ambiguous (a commutator or an interval): "
                        "write the expression alone"
                    )
                self.expect_op("]")
                return value
            if tok.text == "|":
                self.advance()
                self.abs_depth += 1
                value = self.expr()
                self.abs_depth -= 1
                self.expect_op("|")
                return sp.Abs(value)
            raise ParseError(self._unexpected())
        if tok.kind == "cmd":
            value = self._command(tok.text)
            if not isinstance(value, sp.Symbol):
                self._compound_end = self.i
            return value
        raise ParseError("unexpected end of input")

    def _symbol_with_subscript(self, name: str, *, greek: bool = False) -> sp.Expr:
        if (
            name == "zeta"
            and greek
            and self.b.special_functions is True
            and self.cur.kind == "op"
            and self.cur.text == "("
            and not self._zeta_is_plain()
        ):
            # `\\zeta(s)` is the Riemann zeta function only where the formula never uses `\\zeta` as a plain letter
            # (the rule of `\\delta(` and `\\theta(`: an applied name that is also used plainly is a product).
            return self._apply_special("zeta")
        if (
            name == "zeta"
            and greek
            and self.b.special_functions is not True
            and self.cur.kind == "op"
            and self.cur.text == "("
            and not self._zeta_is_plain()
        ):
            # Only applied, so it is meant as the function: here it would be zeta times its argument.
            raise special_function_not_read_here("\\zeta")
        if self.accept_op("_"):
            if name in self._indexed_bases:
                return self.b.indexed(name, self._index_script())
            name = f"{name}_{self._subscript_text(name)}"
        if name in self.b.functions:
            return self._declared_call(name)
        jets = self.b.jets
        if (
            jets is not None
            and name in jets.dependent
            and self.cur.kind == "op"
            and self.cur.text == "("
        ):
            self._variable_call(name)  # x(t) is the function x itself
            return jets.symbols[name]
        if self.cur.kind == "op" and self.cur.text == "(":
            reading = self.b.distribution_reading(name)
            if reading in ("dirac_delta", "heaviside"):
                self.advance()
                argument = self.expr()
                self.expect_op(")")
                return self.b.distribution_function(reading, argument)
        if self.b.allow_sums and self._lone_argument_group():
            raise ParseError(
                f"{name}(…) with one bare argument is ambiguous: a function value or a product? A function of "
                f"the data (a density or a model {name}(x_i)) is not read by the sums tool, and Minerva does not "
                f"read it as the product {name}\\cdot(…). Write the product with \\cdot, or write the function "
                "out (for a Gaussian, N(x | \\mu, \\sigma^2))",
                code=InputCode.AMBIGUOUS_NOTATION,
                symbols=[name],
                recoverable=True,
            )
        if self.reject_bare_symbol_calls and self._lone_argument_group():
            raise ParseError(
                f"{name}(…) is ambiguous: an unspecified function or a product. "
                f"Write {name}\\cdot(…) if you mean a product. For a function, provide its formula "
                "in the declared coordinates, or check any structural identities separately.",
                code=InputCode.AMBIGUOUS_NOTATION,
                symbols=[name],
                suggestions=[f"{name}\\cdot(…)", "write the function in the declared coordinates"],
                recoverable=True,
            )
        self._refuse_multi_argument_call(name)
        if self.b.strict_calls and self.cur.kind == "op" and self.cur.text == "(":
            raise ParseError(
                f"{name}(…) is ambiguous: declare {name} as a function, "
                f"or write {name}\\cdot(…) for a product"
            )
        return sp.E if name == "e" else self.b.symbol(name, greek=greek)

    def _group_source(self, start: int, stop: int) -> str:
        """The tokens `start..stop` written back as LaTeX (for a suggestion, never parsed again)."""
        parts: list[str] = []
        for tok in self.t[start:stop]:
            if tok.kind == "cmd":
                parts.append("\\" + tok.text + (" " if tok.text.isalpha() else ""))
            elif tok.kind == "op" and tok.text == ",":
                parts.append(", ")
            else:
                parts.append(tok.text)
        text = "".join(parts)
        for old, new in (
            ("  ", " "),
            (" ,", ","),
            (" )", ")"),
            (" }", "}"),
            (" _", "_"),
            (" ^", "^"),
        ):
            text = text.replace(old, new)
        return text.strip()

    def _refuse_multi_argument_call(self, name: str) -> None:
        """`name(a, b)` for an undeclared name: a typed refusal, never a guess that it is a named function."""
        if not (self.cur.kind == "op" and self.cur.text == "("):
            return
        depth = 0
        k = self.i
        comma = False
        while self.t[k].kind != "end":
            tok = self.t[k]
            if tok.kind == "op" and tok.text in "([{":
                depth += 1
            elif tok.kind == "op" and tok.text in ")]}":
                depth -= 1
                if depth == 0:
                    break
            elif tok.kind == "op" and tok.text == "," and depth == 1:
                comma = True
            k += 1
        if not comma or self.t[k].kind == "end":
            return
        arguments = self._group_source(self.i, k + 1)
        suggestions = []
        if name == "B":
            suggestions.append(f"\\operatorname{{B}}{arguments}")
        for spelling in ("\\operatorname{B}(a, b)", "\\binom{n}{k}"):
            if spelling not in suggestions:
                suggestions.append(spelling)
        raise ParseError(
            f"{name}{arguments} is a name applied to several arguments, and Minerva does not guess what it "
            "is: a function of two or more arguments is read only in its named forms, "
            "\\operatorname{B}(a, b) for the Beta function, \\operatorname{polygamma}(k, x) and "
            "\\operatorname{besselk}(\\nu, z) (also besselj, bessely, besseli), and \\min / \\max. "
            "For a product write it with \\cdot; for another function, declare it or write its formula out"
            + (f" (for the Beta function: \\operatorname{{B}}{arguments})" if name == "B" else ""),
            code=InputCode.ARGUMENT_LIST_NOT_READ,
            symbols=[name],
            suggestions=suggestions,
            recoverable=True,
        )

    def _lone_argument_group(self) -> bool:
        """Is a bracket group next whose whole content is one letter with an optional subscript, as in `(x)`,
        `(x_i)`, `(\\theta_{k})`? Written after a symbol that reads as `q(x_i)`, a function value. Nothing is
        consumed."""
        if not (self.cur.kind == "op" and self.cur.text == "("):
            return False
        toks = self.t
        k = self.i + 1
        if self._name_of(toks[k]) is None:
            return False
        k += 1
        if toks[k].kind == "op" and toks[k].text == "_":
            k += 1
            if toks[k].kind == "op" and toks[k].text == "{":
                while toks[k].kind != "end" and not (toks[k].kind == "op" and toks[k].text == "}"):
                    k += 1
            if toks[k].kind == "end":
                return False
            k += 1
        return toks[k].kind == "op" and toks[k].text == ")"

    def _variable_call(self, name: str) -> None:
        """Consume `(t)` after a dependent function: it must be exactly the independent variable."""
        jets = self.b.jets
        if jets is None:
            raise ParseError("unexpected '('")
        self.expect_op("(")
        argument = self.expr()
        self.expect_op(")")
        if argument != jets.symbols[jets.variable]:
            raise ParseError(
                f"{name} is a function of {jets.variable}: write {name}({jets.variable})"
            )

    def _declared_call(self, name: str) -> sp.Expr:
        if not self.accept_op("("):
            args = ", ".join(self.b.functions[name])
            raise ParseError(f"{name!r} is a declared function; write {name}({args})")
        values = [self.expr()]
        while self.accept_op(","):
            values.append(self.expr())
        self.expect_op(")")
        return self.b.declared_call(name, values)

    def _named_subscript_word(self) -> str | None:
        """`\\text{emp}` (or \\mathrm, \\operatorname...) inside a subscript is the word (`x_{\\mathrm{new}}` is `x_{new}`);
        with sums, `\\hat\\theta` / `\\hat{\\theta}` is the base name with `_hat` (a name, never a computation)."""
        tok = self.cur
        if tok.kind != "cmd":
            return None
        if tok.text in _NAME_COMMANDS:
            self.advance()
            self.expect_op("{")
            letters: list[str] = []
            while not self.accept_op("}"):
                part = self.advance()
                if part.kind not in ("num", "letter"):
                    raise ParseError(
                        f"only letters and digits are read inside \\{tok.text} in a subscript"
                    )
                letters.append(part.text)
            if not letters:
                raise ParseError("empty subscript")
            return "".join(letters)
        if self.b.allow_sums and tok.text in _DECORATIONS:
            self.advance()
            braced = self.accept_op("{")
            inner = self._name_of(self.advance())
            if braced:
                self.expect_op("}")
            if inner is None:
                raise ParseError(f"\\{tok.text} in a subscript applies to one letter")
            return f"{inner}_{_DECORATIONS[tok.text]}"
        return None

    def _subscript_expression_error(self, base: str, start: int) -> ParseError:
        """A braced subscript that holds an operator (`a_{n+1}`): a sequence term, not a symbol name.

        No renamed spelling is suggested: `a_{mpn}` would be a symbol unrelated to `a_{m}` and `a_{n}`, so an identity
        between such terms would be judged as if they were independent numbers (QA after PR 308). The refusal is not
        recoverable by respelling: it is either a recurrence (`solve_recurrence`) or a question for the user."""
        depth = 1
        k = start
        while self.t[k].kind != "end":
            tok = self.t[k]
            if tok.kind == "op" and tok.text == "{":
                depth += 1
            elif tok.kind == "op" and tok.text == "}":
                depth -= 1
                if depth == 0:
                    break
            k += 1
        shown = self._group_source(start, k)
        stem = base.split("_")[0]
        return ParseError(
            f"a subscript that is an expression ({stem}_{{{shown}}}) is a term of a sequence, not a symbol name, "
            f"and is not read as an index. Renaming it would make it a symbol unrelated to the other terms of "
            f"{stem}, so do not rename it. For a linear recurrence in one index use the `solve_recurrence` tool; an "
            "equation between terms of an unknown sequence at several computed indices cannot be checked by "
            "sampling numbers: say so to the user",
            code=InputCode.INDEX_EXPRESSION_SUBSCRIPT,
            symbols=[f"{stem}_{{{shown}}}"],
            suggestions=["solve_recurrence"],
            recoverable=False,
        )

    def _subscript_text(self, base: str = "") -> str:
        if self.accept_op("{"):
            opened = self.i
            parts: list[str] = []
            while not self.accept_op("}"):
                named = self._named_subscript_word()
                if named is not None:
                    parts.append(named)
                    continue
                tok = self.advance()
                if tok.kind in ("num", "letter"):
                    parts.append(tok.text)
                elif tok.kind == "cmd" and tok.text in _GREEK:
                    parts.append(_GREEK_NAME.get(tok.text, tok.text))
                elif tok.kind == "cmd" and tok.text == "pi":
                    parts.append("pi")  # `m_{\pi}` is the one symbol m_pi, as `m_{\mu}` is m_mu
                elif tok.kind == "op" and tok.text in _INDEX_OPERATORS:
                    if base:
                        raise self._subscript_expression_error(base, opened)
                    raise _index_expression_error()
                else:
                    raise ParseError("unsupported subscript")
            if not parts:
                raise ParseError("empty subscript")
            return "".join(parts)
        tok = self.advance()
        if tok.kind in ("num", "letter") and len(tok.text) >= 1:
            if tok.kind == "num" and len(tok.text) > 1:
                raise _unbraced_digits("_", tok.text)
            return tok.text
        if tok.kind == "cmd" and tok.text in _GREEK:
            return _GREEK_NAME.get(tok.text, tok.text)
        if tok.kind == "cmd" and tok.text == "pi":
            return "pi"
        raise ParseError("unsupported subscript")

    # -- Leibniz derivative notation ----------------------------------------------------
    @staticmethod
    def _is_op(tok: Token, text: str) -> bool:
        return tok.kind == "op" and tok.text == text

    @staticmethod
    def _is_d(tok: Token) -> bool:
        return tok.kind == "letter" and tok.text == "d"

    @staticmethod
    def _name_of_token(tok: Token) -> str | None:
        if tok.kind == "letter":
            return tok.text
        if tok.kind == "cmd" and tok.text in _GREEK:
            return _GREEK_NAME.get(tok.text, tok.text)
        return None

    def _group_end(self, start: int) -> int | None:
        """Index of the `}` that closes the `{` at `start`."""
        depth = 0
        for k in range(start, len(self.t)):
            if self._is_op(self.t[k], "{"):
                depth += 1
            elif self._is_op(self.t[k], "}"):
                depth -= 1
                if depth == 0:
                    return k
        return None

    def _script_order(self, toks: list[Token]) -> tuple[int, list[Token]] | None:
        """`^k` or `^{k}` at the start of `toks`: (k, the tokens after it); none: (1, toks)."""
        if not toks or not self._is_op(toks[0], "^"):
            return 1, toks
        if len(toks) >= 2 and toks[1].kind == "num" and toks[1].text.isdigit():
            return int(toks[1].text), toks[2:]
        if (
            len(toks) >= 4
            and self._is_op(toks[1], "{")
            and toks[2].kind == "num"
            and toks[2].text.isdigit()
            and self._is_op(toks[3], "}")
        ):
            return int(toks[2].text), toks[4:]
        return None

    def _leibniz_text(self, start: int, end: int) -> str:
        """The derivative as the user wrote it (`\\frac{dn}{dy}`), for the diagnostic."""
        parts = [t.text if t.kind != "cmd" else f"\\{t.text}" for t in self.t[start : end + 1]]
        return "\\frac" + "".join(parts)

    def _leibniz(self) -> sp.Expr | None:
        """`\\frac{dX}{dV}`, `\\frac{d^kX}{dV^k}` and the operator form `\\frac{d}{dV}`.

        Read as plain fractions the d's cancel (`\\frac{dx}{dy}` would be x/y), a wrong answer that
        verifies perfectly. Outside a functional (jets off) the notation is refused; with jets the
        derivative of a declared unknown function with respect to the independent variable is that
        derivative's jet, and every other shape is refused. A caller that declared a symbol `d`
        (assumptions) gets ordinary fractions. None: not this notation, nothing consumed.
        """
        if self.b.declares("d"):
            return None
        t, i = self.t, self.i
        if not self._is_op(t[i], "{"):
            return None
        n_end = self._group_end(i)
        if n_end is None or not self._is_op(t[n_end + 1], "{"):
            return None
        d_end = self._group_end(n_end + 1)
        if d_end is None:
            return None
        num, den = t[i + 1 : n_end], t[n_end + 2 : d_end]
        if not num or not den or not self._is_d(num[0]) or not self._is_d(den[0]):
            return None
        if len(den) < 2 or self._name_of_token(den[1]) is None:
            return None  # `\\frac{d}{d+1}`: an ordinary fraction
        rest = num[1:]
        ordered = self._script_order(rest)
        if ordered is None:
            return None
        n_order, rest = ordered
        if rest and self._name_of_token(rest[0]) is None:
            return None
        den_ordered = self._script_order(den[2:])
        den_order, den_rest = den_ordered if den_ordered is not None else (0, den[2:])
        jets = self.b.jets
        unknown = self._name_of_token(rest[0]) if len(rest) == 1 else None
        variable = self._name_of_token(den[1])
        if (
            jets is not None
            and unknown is not None
            and unknown in jets.dependent
            and variable == jets.variable
            and not den_rest
            and den_order == n_order
        ):
            self.i = d_end + 1
            return jets.derivative(unknown, n_order)
        if jets is not None:
            raise ParseError(
                "derivative notation: write the derivative of an unknown function with respect to "
                f"the independent variable as \\frac{{dx}}{{d{jets.variable}}} (or "
                "\\dot{x}, \\ddot{x}, x^{(k)}) with the same order above and below; other uses of "
                "d are not read"
            )
        raise ParseError(
            "derivative notation (\\frac{dx}{dy}, \\frac{d}{dx}) is not read here: as letters the d's "
            "would cancel and give a different expression. A derivative of an expression is the job of "
            "`differentiate` (give the variable), of an unknown function in an equation the differential "
            "equation tools, in a functional `variation`, along a motion `time_derivative`; to use d as "
            "an ordinary symbol, declare it",
            code=InputCode.DERIVATIVE_NOTATION_NOT_READ,
            symbols=[self._leibniz_text(i, d_end)],
            suggestions=["differentiate", "ode_analyze", "variation", "time_derivative"],
            recoverable=False,
        )

    def _frac_argument(self) -> sp.Expr:
        """A braced group, or one token as in TeX (`\\frac12` is one half)."""
        if self.cur.kind == "op" and self.cur.text == "{":
            return self._braced()
        return self.script(fraction=True)

    def _braced(self) -> sp.Expr:
        self.expect_op("{")
        value = self.expr()
        self.expect_op("}")
        return value

    def _command(self, name: str) -> sp.Expr:
        self.advance()
        if name == "pi":
            if self.cur.kind == "op" and self.cur.text == "_":
                # `\pi_c` is an indexed symbol (a class prior), never the constant: pi has no subscript
                return self._symbol_with_subscript("pi", greek=True)
            return sp.pi
        if name == "lbrace":  # \\{ ... \\} (also \\lbrace, \\rbrace) groups like parentheses
            value = self.expr()
            if not (self.cur.kind == "cmd" and self.cur.text == "rbrace"):
                raise ParseError("expected '\\}'")
            self.advance()
            return value
        if name in {"exponentialE"}:
            return sp.E
        if name in {"imaginaryI"}:
            return sp.I
        if name in {"mathrm", "operatorname"}:
            return self._mathrm(name)
        if name == "hypergeometric":
            return self._hypergeometric()
        if name in {"Re", "Im"}:
            return self._complex_part(name)
        if name in {"lVert", "rVert", "Vert", "|"}:
            raise ParseError(
                f"a norm (\\{name}) is not read: it may be a vector, matrix or function norm, which this "
                "operation does not compute; for the absolute value of a scalar write |x| or \\lvert x \\rvert"
            )
        if name == "abs":
            if self.cur.kind == "op" and self.cur.text == "{":
                return sp.Abs(self._braced())
            return sp.Abs(self._function_argument("abs"))
        if name in {"min", "max"}:
            return self._apply_variadic(name)
        if name in _DECORATIONS:
            return self._decorated(name)
        if name in {"bar", "overline"} and self.b.allow_sums:
            return self._bar_symbol(name)
        if name in {"bar", "overline"}:
            raise ParseError(
                f"\\{name}{{…}} is ambiguous (a complex conjugate, a mean or a closure) and is not read; for "
                "the complex conjugate use text syntax conjugate(z), for a mean a plain symbol such as x_{m}"
            )
        if name in {"dot", "ddot"} or (name in {"dddot", "ddddot"} and self.b.jets is not None):
            return self._time_derivative(name)
        if name in _GREEK:
            return self._symbol_with_subscript_name(_GREEK_NAME.get(name, name))
        if name == "Gamma":
            return self._apply("gamma", None)
        if name in {
            "ell",
            "hbar",
        }:  # letters: the semi-latus rectum l = h^2 / (G M), the reduced Planck constant
            return self._symbol_with_subscript_name(name)
        if name in {"binom", "dbinom", "tbinom"}:
            top = self._frac_argument()
            bottom = self._frac_argument()
            return self.b.function("binomial", [top, bottom])
        if name in {"lfloor", "lceil"}:
            inner = self.expr()
            closer = "rfloor" if name == "lfloor" else "rceil"
            if not (self.cur.kind == "cmd" and self.cur.text == closer):
                raise ParseError(f"expected '\\{closer}' to close \\{name}")
            self.advance()
            return self.b.function("floor" if name == "lfloor" else "ceiling", [inner])
        if name == "frac" or name in {"dfrac", "tfrac"}:
            leibniz = self._leibniz()
            if leibniz is not None:
                return leibniz
            num = self._frac_argument()
            den = self._frac_argument()
            return self.b.divide(num, den)
        if name == "sqrt":
            index: sp.Expr | None = None
            if self.accept_op("["):
                index = self.expr()
                self.expect_op("]")
                if index == 0:
                    raise ParseError("root index cannot be zero")
            digit = self.cur.kind == "num" and len(self.cur.text) == 1  # `\\sqrt2`, as in TeX
            return self.b.root(self.script() if digit else self._braced(), index)
        if name in self.b.cases:
            return self.b.cases[name]
        if name in _FUNCTION_COMMANDS:
            return self._apply(name, None)
        if name in {"sum", "prod"} and self.b.allow_sums:
            return self._big_operator(name)
        if name == "mathcal" and self.b.allow_sums:
            self.expect_op("{")
            letter = self.advance()
            self.expect_op("}")
            if letter.kind != "letter" or letter.text != "N":
                raise ParseError(
                    "\\mathcal is read only as \\mathcal{N}(x | \\mu, \\sigma^2), the Gaussian density"
                )
            if not self._named_density_call(force=True):
                raise _density_form_error()
            return self._gaussian_density()
        if name == "mathbb" and self.b.random:
            return self._moment("E")
        if name == "int":
            raise ParseError(
                "an integral sign (\\int) is not read inside a formula. To integrate, call `integrate` with the "
                "integrand alone in `latex` (no \\int and no dx; a constant factor in front may stay in the "
                "integrand) and the variable and the bounds as its `variable`, `lower` and `upper` arguments; a "
                "functional of an unknown function is the job of `variation`",
                code=InputCode.INTEGRAL_SIGN_NOT_READ_HERE,
                symbols=["\\int"],
                suggestions=["integrate(latex=<integrand>, variable, lower, upper)"],
                recoverable=True,
            )
        if name in {"sum", "prod"}:
            raise ParseError(
                f"\\{name} is not read in this operation: a pointwise check would give every term of the "
                "sum the same value. A finite sum or product is the job of the `sums` tool (its "
                "`evaluate_constant` action for one with numeric bounds and a number in place of every other symbol, `expand` or `check` for "
                "symbolic ones); to use it here, write the terms out",
                code=InputCode.SUM_NOT_READ_HERE,
                symbols=[f"\\{name}"],
                suggestions=["sums"],
                recoverable=False,
            )
        if name in {"lim", "partial", "nabla", "infty", "frac"}:
            raise ParseError(f"\\{name} is not supported in this operation")
        raise ParseError(f"unsupported LaTeX command \\{name}")

    def _named_density_call(self, *, force: bool = False) -> bool:
        """After a letter `N`: does a bracket follow whose top level holds a `|` or a `,`? That is an applied
        density, never a product (a product has neither). Nothing is consumed."""
        if not (self.cur.kind == "op" and self.cur.text == "("):
            return False
        depth = 0
        for tok in self.t[self.i :]:
            if tok.kind == "op" and tok.text in "([{":
                depth += 1
            elif tok.kind == "op" and tok.text in ")]}":
                depth -= 1
                if depth == 0:
                    return force
            elif depth == 1 and tok.kind == "op" and tok.text in "|,":
                return True
        return force

    def _gaussian_density(self) -> sp.Expr:
        """`N(x | \\mu, v)` and `\\mathcal{N}(x | \\mu, v)`: the Gaussian density with mean `mu` and VARIANCE `v` (the
        usual `\\sigma^2`), `exp(-(x-mu)^2 / (2 v)) / sqrt(2 pi v)`. One closed rule: any other argument
        layout is refused, and `v` must be provably non-negative (a square, or declared positive)."""
        self.expect_op("(")
        self.abs_depth += 1  # the first `|` ends the point, it does not open an absolute value
        try:
            point = self.expr()
        finally:
            self.abs_depth -= 1
        if not self.accept_op("|"):
            raise _density_form_error()
        mean = self.expr()
        if not self.accept_op(","):
            raise _density_form_error()
        variance = self.expr()
        if not self.accept_op(")"):
            raise _density_form_error()
        if variance.is_nonnegative is not True or variance == 0:
            raise ParseError(
                "the second parameter of N(x | mu, v) is the variance: write it as a square such as \\sigma^2, "
                "or declare it positive",
                code=InputCode.NAMED_DENSITY_FORM,
                recoverable=True,
            )
        return sp.exp(-((point - mean) ** 2) / (2 * variance)) / sp.sqrt(2 * sp.pi * variance)

    def _moment(self, word: str) -> sp.Expr:
        """`\\mathbb{E}[...]`, `\\operatorname{Var}(...)`, `\\operatorname{Cov}(..., ...)`."""
        if word == "E" and self.cur.kind == "op" and self.cur.text == "{":  # after \\mathbb
            self.advance()
            tok = self.advance()
            self.expect_op("}")
            if tok.kind != "letter" or tok.text != "E":
                raise ParseError("only \\mathbb{E} (expectation) is supported")
        if not (self.cur.kind == "op" and self.cur.text in "(["):
            raise ParseError(f"{word} needs its argument in brackets, as in {word}[X]")
        closer = ")" if self.advance().text == "(" else "]"
        first = self.expr()
        second = None
        if word == "Cov":
            self.expect_op(",")
            second = self.expr()
        self.expect_op(closer)
        if word == "E":
            return self.b.expectation(first)
        if word == "Var":
            return self.b.variance(first)
        if word == "SD":
            return self.b.standard_deviation(first)
        if second is None:
            raise ParseError("Cov needs two arguments")
        return self.b.covariance(first, second)

    def _big_operator(self, name: str) -> sp.Expr:
        """`\\sum_{i=a}^{b} term` and `\\prod`; the term is one product (up to the next + or -)."""
        if not (self.accept_op("_") and self.accept_op("{")):
            raise ParseError(f"write the bounds as \\{name}_{{i=a}}^{{b}}")
        if not self._has_equals_before_close():
            raise ParseError(
                f"a \\{name} without bounds (over a set, a sample space or all values of a variable) is not a "
                f"finite sum with a first and a last index: write it as \\{name}_{{i=1}}^{{n}} over an indexed "
                "sample, or write the terms out",
                code=InputCode.SUM_RANGE_MISSING,
                suggestions=[f"\\{name}_{{i=1}}^{{n}}"],
                recoverable=True,
            )
        index_name = self._name_of(self.advance())
        if index_name is None:
            raise ParseError("the index must be a single letter")
        self.expect_op("=")
        lower = self.expr()
        self.expect_op("}")
        if not self.accept_op("^"):
            raise ParseError(f"write the bounds as \\{name}_{{i=a}}^{{b}}")
        upper = sp.oo if self.b.allow_infinite_sums and self._infinity() else self.script()
        index = self.b.open_sum(index_name, lower)
        try:
            body = self.term()
        finally:
            self.b.close_sum(index_name)
        return self.b.summation("sum" if name == "sum" else "product", body, index, lower, upper)

    def _infinity(self) -> bool:
        """Reads an upper limit that is `\\infty`, with or without braces and a plus sign."""
        for shape in (["infty"], ["{", "infty", "}"], ["{", "+", "infty", "}"]):
            tokens = self.t[self.i : self.i + len(shape)]
            if [t.text for t in tokens] == shape:
                self.i += len(shape)
                return True
        return False

    def _has_equals_before_close(self) -> bool:
        """Does the braced group just opened contain a top-level `=` (the `i=a` of a sum's lower limit)?"""
        depth = 0
        for tok in self.t[self.i :]:
            if tok.kind == "op" and tok.text == "{":
                depth += 1
            elif tok.kind == "op" and tok.text == "}":
                if depth == 0:
                    return False
                depth -= 1
            elif tok.kind == "op" and tok.text == "=" and depth == 0:
                return True
        return False

    def _time_derivative(self, name: str) -> sp.Expr:
        """`\\dot{q}` and `\\ddot{q}` are the symbols `q_dot` and `q_ddot` (velocity, acceleration)."""
        if self.accept_op("{"):
            inner = self.expr()
            self.expect_op("}")
        else:
            inner = self.atom()
        if not isinstance(inner, sp.Symbol):
            raise ParseError(f"\\{name} applies to a single symbol")
        base = inner.name
        if self.accept_op("_"):  # \\dot{\\theta}_1 is the velocity of theta_1
            base = f"{base}_{self._subscript_text()}"
        jets = self.b.jets
        if jets is not None:
            if base not in jets.dependent:
                raise ParseError(f"\\{name} applies to a declared dependent function, not {base!r}")
            return jets.derivative(base, {"dot": 1, "ddot": 2, "dddot": 3, "ddddot": 4}[name])
        return self.b.symbol(f"{base}_{'dot' if name == 'dot' else 'ddot'}")

    def _decorated(self, name: str) -> sp.Expr:
        """`\\tilde{X}`, `\\hat{\\theta}_1`, `\\check{x}` are the symbols `X_tilde`, `theta_1_hat`, `x_check`
        (printed back with the decoration). Only a single symbol can be decorated."""
        if self.accept_op("{"):
            inner = self.expr()
            self.expect_op("}")
        else:
            inner = self.atom()
        if not isinstance(inner, sp.Symbol):
            raise ParseError(f"\\{name} applies to a single symbol")
        base = inner.name
        if self.accept_op("_"):
            base = f"{base}_{self._subscript_text()}"
        return self.b.symbol(f"{base}_{_DECORATIONS[name]}")

    def _bar_symbol(self, name: str) -> sp.Expr:
        """`\\bar{x}` / `\\bar x` with sums: the plain symbol `x_bar`, never a guessed mean. The caller that was
        told `x` is a sample mean replaces it by the mean over the sum's range (`indexed.means`)."""
        if self.accept_op("{"):
            inner = self.advance()
            self.expect_op("}")
        else:
            inner = self.advance()
        base = self._name_of(inner)
        if base is None:
            raise ParseError(
                f"\\{name} applies to one letter (\\bar{{x}}, \\bar x); a longer expression under a bar is "
                "not read"
            )
        return self.b.symbol(f"{base}_bar")

    def _apply_variadic(self, name: str) -> sp.Expr:
        """`\\min(a, b)` and `\\max(a, b, c)`: the smallest or largest of two to four bracketed arguments."""
        if self.cur.kind == "op" and self.cur.text in "_^":
            raise ParseError(
                f"\\{name} with a subscript or power (an optimisation over a set) is not read; "
                f"write the values as \\{name}(a, b)"
            )
        self.expect_op("(")
        values = [self.expr()]
        while self.accept_op(","):
            values.append(self.expr())
        self.expect_op(")")
        return self.b.function("Min" if name == "min" else "Max", values)

    def _symbol_with_subscript_name(self, name: str) -> sp.Expr:
        return self._symbol_with_subscript(name, greek=True)

    def _mathrm(self, cmd: str) -> sp.Expr:
        self.expect_op("{")
        parts: list[str] = []
        while not self.accept_op("}"):
            tok = self.advance()
            if tok.kind in ("letter", "num"):
                parts.append(tok.text)
            else:
                raise ParseError(f"unsupported content in \\{cmd}")
        word = "".join(parts)
        if cmd == "mathrm" and word == "e":
            return sp.E
        if cmd == "mathrm" and word == "i":
            return sp.I
        if self.b.random and word in ("E", "Var", "Cov"):
            return self._moment(word)
        if word in ("Re", "Im"):
            if cmd != "operatorname":
                raise ParseError(
                    f"\\{cmd}{{{word}}} is not read (it may be a name, such as the Reynolds number): write "
                    f"\\operatorname{{{word}}}(…) for the {'real' if word == 'Re' else 'imaginary'} part"
                )
            return self._complex_part(word)
        if self.b.random and self.b.moment_notation and word in _STANDARD_DEVIATION:
            return self._moment("SD")
        if cmd == "operatorname" and word == "ceil":
            word = "ceiling"
        if word in {"sgn", "sign"}:
            word = "sign"
        if word in {"min", "max", "Min", "Max"}:
            return self._apply_variadic(word.lower())
        if word in FUNCTIONS:
            return self._apply(word, None)
        if word in BESSEL_LETTERS or word in _BESSEL_WORDS:  # Bessel block (see _bessel)
            return self._bessel(cmd, word)
        if word in SPECIAL_LATEX_WORDS and self.b.reads_special(SPECIAL_LATEX_WORDS[word]):
            return self._apply_special(SPECIAL_LATEX_WORDS[word])
        if word in SPECIAL_LATEX_WORDS and word not in {"W"}:
            raise special_function_not_read_here(f"\\{cmd}{{{word}}}")
        if word in {
            "B",
            "Beta",
        }:  # `\\mathrm{B}(a, b)` too: exactly two bracketed arguments, else refused
            return self._apply_two("Beta")
        if cmd == "operatorname" and word in FUNCTIONS_2:
            return self._apply_two(word)
        raise ParseError(
            f"unsupported \\{cmd}{{{word}}}: it is no function that is read here, and a name of several letters is "
            "not read as one symbol: write a single letter, with a subscript if needed (such as x_{new}), or a product letter by letter"
        )

    def _bessel(self, cmd: str, word: str) -> sp.Expr:
        """`\\operatorname{K}_{\\nu}(z)` and `\\mathrm{K}_{\\nu}(z)` (letters J, Y, I, K: the order is the subscript,
        which is required, and the argument is in brackets), and `\\operatorname{besselk}(\\nu, z)` / `\\mathrm{besselk}`.
        A bare `K_{1/2}(z)` is not read (an undeclared applied function)."""
        if word in BESSEL_LETTERS:
            if not self.accept_op("_"):
                raise ParseError(
                    f"\\{cmd}{{{word}}} needs its order as a subscript: \\operatorname{{{word}}}_{{\\nu}}(z)"
                )
            order = self.script()
            if self.cur.kind == "op" and self.cur.text == "^":
                raise ParseError(
                    f"write a power of a Bessel function with brackets, as in "
                    f"\\left(\\operatorname{{{word}}}_{{\\nu}}(z)\\right)^{{2}}"
                )
            if not self.accept_op("("):
                raise ParseError(
                    f"\\operatorname{{{word}}}_{{\\nu}} needs its argument in brackets: (z)"
                )
            argument = self.expr()
            self.expect_op(")")
            return self.b.function(BESSEL_LETTERS[word], [order, argument])
        return self._apply_two(word)

    def _complex_part(self, word: str) -> sp.Expr:
        """`\\Re`/`\\operatorname{Re}` and `\\Im`/`\\operatorname{Im}` with one argument, as for `\\sin`."""
        name = "re" if word == "Re" else "im"
        if self.cur.kind == "op" and self.cur.text in "_^":
            raise ParseError(
                f"write a power of the {'real' if name == 're' else 'imaginary'} part with "
                f"brackets, as in \\left(\\operatorname{{{word}}}(z)\\right)^{{2}}"
            )
        return self.b.complex_part(name, self._function_argument(word))

    def _apply(self, name: str, _unused: None) -> sp.Expr:
        """Parse `<fn>[_base][^power] argument`."""
        base: sp.Expr | None = None
        power: sp.Expr | None = None
        if self.cur.kind == "op" and self.cur.text == "_":
            if name not in {"log"}:
                raise ParseError(f"\\{name} does not take a subscript")
            self.advance()
            base = self.script()
        if self.accept_op("^"):
            power = self.script()
            if power == -1 and name not in {"exp", "ln", "log"}:
                raise ParseError(f"\\{name}^{{-1}} is ambiguous; use the arc-function or 1/")
        argument = self._function_argument(name)
        if base is not None:
            result = self.b.log_base(argument, base)
        else:
            result = self.b.function(name, [argument])
        return self.b.power(result, power) if power is not None else result

    def _apply_special(self, name: str) -> sp.Expr:
        """`\\operatorname{zeta}(s)`, `\\operatorname{zeta}(s, a)`, `\\operatorname{polylog}(s, z)`: brackets and a
        comma-separated list (`Builder.special` checks the count)."""
        wrapped = self.accept_op("{")
        if not self.accept_op("("):
            raise ParseError(f"{name} needs its arguments in brackets: {name}(…)")
        args = [self.expr()]
        while self.accept_op(","):
            args.append(self.expr())
        self.expect_op(")")
        if wrapped:
            self.expect_op("}")
        return self.b.special(name, args)

    def _zeta_is_plain(self) -> bool:
        """Is `\\zeta` written anywhere in this formula without an argument list (`\\zeta z`, `\\zeta^2`)?"""
        toks = self.t
        for k, tok in enumerate(toks):
            if tok.kind == "cmd" and tok.text == "zeta":
                nxt = toks[k + 1] if k + 1 < len(toks) else None
                if nxt is None or not (nxt.kind == "op" and nxt.text == "("):
                    return True
        return False

    def _apply_two(self, name: str) -> sp.Expr:
        """`\\operatorname{B}(a, b)`, `\\operatorname{polygamma}(k, x)`: a function of two arguments, always
        written with brackets (a bare list of arguments is not a grammar here)."""
        wrapped = self.accept_op(
            "{"
        )  # SymPy prints `\\operatorname{polygamma}{\\left(2, x \\right)}`
        if not self.accept_op("("):
            raise ParseError(f"{name} needs its two arguments in brackets: {name}(a, b)")
        first = self.expr()
        if not self.accept_op(","):
            raise ParseError(f"{name} takes exactly two arguments")
        second = self.expr()
        self.expect_op(")")
        if wrapped:
            self.expect_op("}")
        return self.b.function(name, [first, second])

    def _hypergeometric(self) -> sp.Expr:
        """`\\hypergeometric{a, b}{c}{z}`: the generalised hypergeometric function pFq, the form
        `_hypergeometric_source` makes of what SymPy prints (`{}_{2}F_{1}\\left(\\begin{matrix} a, b \\\\ c
        \\end{matrix}\\middle| {z} \\right)`) and of `{}_2F_1(a, b; c; z)`, so Minerva reads its own output back."""
        rows: list[list[sp.Expr]] = []
        for _ in range(2):
            self.expect_op("{")
            row: list[sp.Expr] = []
            if not (self.cur.kind == "op" and self.cur.text == "}"):
                row.append(self.expr())
                while self.accept_op(","):
                    row.append(self.expr())
            self.expect_op("}")
            rows.append(row)
        self.expect_op("{")
        argument = self.expr()
        self.expect_op("}")
        return self.b.hypergeometric(rows[0], rows[1], argument)

    def _function_argument(self, name: str) -> sp.Expr:
        tok = self.cur
        if tok.kind == "op" and tok.text == "(":
            self.advance()
            value = self.expr()
            self.expect_op(")")
            return value
        if tok.kind == "num":
            value = self.power()
            if self._starts_factor():
                raise ParseError(f"ambiguous argument of \\{name}: use parentheses")
            return value
        if tok.kind == "end" or (tok.kind == "op" and tok.text in "+-*/^=)}]|,"):
            raise ParseError(f"missing argument of \\{name}")
        start = self.i
        value = self.power()
        if tok.kind != "op" and (self._symbol_next() or self._lone_argument_group()):
            raise self._open_argument_error(name, start)
        return value

    def _symbol_next(self) -> bool:
        """Does a symbol or a number follow, which an argument without brackets may or may not include?"""
        tok, after = self.cur, self.t[min(self.i + 1, len(self.t) - 1)]
        if (
            tok.kind == "letter"
        ):  # `\\sin x e^{-x}`, `\\sin x\\,dx`: a power of e and a differential are not in it
            return not (
                (tok.text == "e" and self._is_op(after, "^"))
                or (tok.text == "d" and self._name_of(after) is not None)
            )
        return tok.kind == "num" or (tok.kind == "cmd" and tok.text in _SYMBOL_COMMANDS)

    def _open_argument_error(self, name: str, start: int) -> ParseError:
        first = self.i
        if self._lone_argument_group():  # `\cos\omega (t)`: suggested without the brackets
            self.power()
            inside, rest = (
                self._group_source(start, first),
                self._group_source(first + 1, self.i - 1),
            )
            whole = f"{inside} {rest}"
        else:
            while self._symbol_next():
                self.power()
            whole = self._group_source(start, self.i)
            inside, rest = self._group_source(start, first), self._group_source(first, self.i)
        together, apart = f"\\{name}({whole})", f"\\{name}({inside}) {rest}"
        return ParseError(
            f"ambiguous argument of \\{name}: `\\{name} {whole}` may mean {together} or {apart}. Write the "
            "one that is meant, with parentheses",
            code=InputCode.AMBIGUOUS_NOTATION,
            symbols=[f"\\{name} {whole}"],
            suggestions=[together, apart],
            recoverable=True,
        )


_BESSEL_WORDS = frozenset({"besselj", "bessely", "besseli", "besselk"})


# `{}_{2}F_{1}` / `{}_2F_1` / `{}_{p}F_{q}`: the prefix of a generalised hypergeometric function.
_HYPER_PREFIX = re.compile(
    r"\{\s*\}\s*_\s*(?:\{\s*(\d)\s*\}|(\d))\s*F\s*_\s*(?:\{\s*(\d)\s*\}|(\d))\s*"
    # spacing commands a writer puts before the bracket (`\!\left(`, `\,(`) are part of the prefix
    r"(?:(?:\\[,;:!]|\\(?:quad|qquad|thinspace|medspace|thickspace|negthinspace)(?![A-Za-z]))\s*)*"
)
_HYPER_MATRIX = re.compile(
    r"\\left\s*\(\s*\\begin\{matrix\}(.*?)\\\\(.*?)\\end\{matrix\}\s*\\middle\s*\|",
    re.DOTALL,
)


def _split_top(text: str, sep: str) -> list[str]:
    """`text` cut at `sep` outside brackets and braces."""
    parts: list[str] = []
    depth = 0
    start = 0
    for k, ch in enumerate(text):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch == sep and depth == 0:
            parts.append(text[start:k])
            start = k + 1
    parts.append(text[start:])
    return parts


def _closing_right(text: str, start: int) -> int:
    """The index just past the `\\right)` that closes an open `\\left(` whose body starts at `start`, or -1."""
    depth = 1
    k = start
    while k < len(text):
        if text.startswith("\\left", k):
            depth += 1
            k += len("\\left")
        elif text.startswith("\\right", k):
            depth -= 1
            k += len("\\right")
            if depth == 0:
                tail = text[k:].lstrip()
                return len(text) - len(tail) + 1 if tail.startswith(")") else -1
        else:
            k += 1
    return -1


def _closing_paren(text: str, start: int) -> int:
    """The index of the `)` that closes the `(` at `start`, or -1."""
    depth = 0
    for k in range(start, len(text)):
        if text[k] == "(":
            depth += 1
        elif text[k] == ")":
            depth -= 1
            if depth == 0:
                return k
    return -1


def _hypergeometric_source(source: str) -> str:
    """Rewrite a generalised hypergeometric function into `\\hypergeometric{top}{bottom}{z}`, which the parser reads.

    Two spellings, each with exactly p upper and q lower parameters: SymPy's own print (`{}_{2}F_{1}\\left(
    \\begin{matrix} a, b \\\\ c \\end{matrix}\\middle| {z} \\right)`) and the textbook `{}_2F_1(a, b; c; z)`.
    A count that does not match the parameters is refused; anything else is left for the parser."""
    if "F" not in source or "{}" not in source.replace(" ", ""):
        return source
    out: list[str] = []
    pos = 0
    while True:
        m = _HYPER_PREFIX.search(source, pos)
        if m is None:
            out.append(source[pos:])
            return "".join(out)
        p = int(m.group(1) or m.group(2))
        q = int(m.group(3) or m.group(4))
        rest = m.end()
        matrix = _HYPER_MATRIX.match(source, rest)
        if matrix is not None:
            end = _closing_right(source, matrix.end())
            if end < 0:
                raise ParseError("unbalanced \\left( \\right) around a hypergeometric function")
            top, bottom = matrix.group(1), matrix.group(2)
            argument = source[matrix.end() : end].rstrip()[:-1].rstrip()
            argument = argument[: -len("\\right")] if argument.endswith("\\right") else argument
        elif source.startswith("(", rest) or source.startswith("\\left(", rest):
            opening = rest if source.startswith("(", rest) else rest + len("\\left")
            closing = _closing_paren(source, opening)
            if closing < 0:
                raise ParseError("unbalanced brackets after a hypergeometric function")
            inner = source[opening + 1 : closing]
            if inner.rstrip().endswith("\\right"):
                inner = inner.rstrip()[: -len("\\right")]
            parts = _split_top(inner, ";")
            if len(parts) != 3:
                raise ParseError(
                    f"write the hypergeometric function as {{}}_{p}F_{q}(a_1, ..., a_p; b_1, ..., b_q; z): "
                    "upper parameters, lower parameters and the argument separated by semicolons"
                )
            top, bottom, argument = parts
            end = closing + 1
        else:
            out.append(source[pos:rest])
            pos = rest
            continue
        counts = [len([t for t in _split_top(row, ",") if t.strip()]) for row in (top, bottom)]
        if counts != [p, q]:
            raise ParseError(
                f"{{}}_{p}F_{q} needs {p} upper and {q} lower parameters; {counts[0]} and {counts[1]} were given"
            )
        out.append(source[pos : m.start()])
        out.append(f"\\hypergeometric{{{top.strip()}}}{{{bottom.strip()}}}{{{argument.strip()}}}")
        pos = end


def _primes_to_dots(source: str, jets: JetBinding) -> str:
    """In a functional, `x'` and `x''` after a declared unknown function are `\\dot{x}` and `\\ddot{x}`
    (higher orders `x^{(k)}`). Anywhere else a prime is still an unexpected character."""
    names = "|".join(sorted((re.escape(n) for n in jets.dependent if len(n) == 1), reverse=True))
    if not names:
        return source

    def spell(match: re.Match[str]) -> str:
        name, primes = match.group(1), len(match.group(2))
        if primes == 1:
            return f"\\dot{{{name}}}"
        if primes == 2:
            return f"\\ddot{{{name}}}"
        return f"{name}^{{({primes})}}"

    return re.sub(rf"(?<![A-Za-z\\])({names})('{{1,4}})", spell, source)


_PLAIN_FUNCTIONS = (
    "arcsinh|arccosh|arctanh|arcsin|arccos|arctan|sinh|cosh|tanh|coth|sin|cos|tan|cot|sec|csc|"
    "exp|ln|log|sqrt|sign|min|max"
)
_GREEK_WORDS = (
    "alpha|beta|gamma|delta|epsilon|zeta|eta|theta|iota|kappa|lambda|mu|nu|xi|rho|sigma|tau|"
    "upsilon|phi|chi|psi|omega"
)
_TEXT_COMMANDS = re.compile(
    r"\\(?:text|textrm|textit|mathrm|mathit|mathbf|mathbb|mathcal|mathsf|operatorname)\s*\{[^{}]*\}"
)
_SUBSCRIPT_GROUPS = re.compile(r"_\s*\{[^{}]*\}")
_LETTER_SUBSCRIPT = re.compile(r"(?<!\\)_\s*([A-Za-z]{2,})")
_BOLTZMANN = re.compile(r"(?<![A-Za-z\\_^])k$")
_BARE_FUNCTION = re.compile(rf"(?<![\\A-Za-z])({_PLAIN_FUNCTIONS})\s*\(")
_BARE_ROUNDING = re.compile(r"(?<![\\A-Za-z{])(floor|ceil|ceiling)\s*\(")
_BARE_PART = re.compile(r"(?<![\\A-Za-z{])(Re|Im)\s*\(")
_SPELLED_OTHERWISE = {  # functions of the text syntax whose LaTeX is not the same word after a backslash
    "abs": r"\left|…\right|",
    "Abs": r"\left|…\right|",
    "Min": r"\min(…)",
    "Max": r"\max(…)",
    "sgn": r"\operatorname{sgn}(…)",
    "erf": r"\operatorname{erf}(…)",
    "erfc": r"\operatorname{erfc}(…)",
    "Heaviside": r"\operatorname{Heaviside}(…)",
    "Piecewise": r"\begin{cases}…\end{cases}",
}
_BARE_OTHERWISE = re.compile(rf"(?<![\\A-Za-z{{])({'|'.join(_SPELLED_OTHERWISE)})\s*\(")
_BARE_GREEK = re.compile(rf"(?<![\\A-Za-z])({_GREEK_WORDS})(?![A-Za-z])")


@dataclass(frozen=True)
class TextSyntaxProblem:
    """One piece of plain-text syntax found in LaTeX input: the text as written and the way to write it."""

    message: str
    symbol: str
    suggestion: str


def text_syntax_problems(source: str) -> list[TextSyntaxProblem]:
    """Every piece of plain-text syntax in `source`, in the order of the checks, each reported once.

    The LaTeX grammar reads a run of letters as a product of one-letter symbols, so `theta_dot` becomes
    `t*h*e*t*a_d*o*t` and `sin(x)` becomes `s*i*n*x`: a verified answer about another expression. These
    forms are almost never meant as products, so they are refused with the way to write them.
    """
    text = _SUBSCRIPT_GROUPS.sub("_{}", _TEXT_COMMANDS.sub("{}", source))
    found: list[TextSyntaxProblem] = []
    seen: set[str] = set()

    def add(problem: TextSyntaxProblem) -> None:
        if problem.symbol not in seen:
            seen.add(problem.symbol)
            found.append(problem)

    for match in _LETTER_SUBSCRIPT.finditer(text):
        word = match.group(1)
        if word == "BT" and _BOLTZMANN.search(text[: match.start()]):
            continue  # `k_BT` is printed as k_B T and means it: Boltzmann's constant times the temperature
        add(
            TextSyntaxProblem(
                f"a subscript of several letters is ambiguous in LaTeX (`_{word}` reads as the subscript "
                f"`{word[0]}` times `{word[1:]}`): write `_{{{word}}}`, `\\dot{{x}}` for a time derivative, "
                "or use format text for names such as theta_dot",
                f"_{word}",
                f"_{{{word}}}",
            )
        )
    for match in _BARE_FUNCTION.finditer(text):
        name = match.group(1)
        add(
            TextSyntaxProblem(
                f"`{name}(` without a backslash is read as a product of letters in LaTeX: write "
                f"`\\{name}(…)`, or use format text",
                f"{name}(",
                f"\\{name}(…)",
            )
        )
    for match in _BARE_ROUNDING.finditer(text):
        name = match.group(1)
        closing = r"\lfloor … \rfloor" if name == "floor" else r"\lceil … \rceil"
        add(
            TextSyntaxProblem(
                f"`{name}(` without a backslash is read as a product of letters in LaTeX: write "
                f"`{closing}` (or `\\operatorname{{{name}}}(…)`), or use format text ({name}(…))",
                f"{name}(",
                closing,
            )
        )
    for match in _BARE_OTHERWISE.finditer(text):
        name = match.group(1)
        add(
            TextSyntaxProblem(
                f"`{name}(` is read as a product of letters in LaTeX: write `{_SPELLED_OTHERWISE[name]}`, "
                "or use format text",
                f"{name}(",
                _SPELLED_OTHERWISE[name],
            )
        )
    for match in _BARE_PART.finditer(text):
        name = match.group(1)
        add(
            TextSyntaxProblem(
                f"`{name}(` without a backslash is read as a product of letters in LaTeX: write "
                f"`\\operatorname{{{name}}}(…)` (or `\\{name}(…)`), or use format text ({name.lower()}(…))",
                f"{name}(",
                f"\\operatorname{{{name}}}(…)",
            )
        )
    for match in _BARE_GREEK.finditer(text):
        name = match.group(1)
        add(
            TextSyntaxProblem(
                f"the letters `{name}` without a backslash are read as a product of one-letter symbols: "
                f"write `\\{name}`, or use format text",
                name,
                f"\\{name}",
            )
        )
    return found


def reject_text_syntax(source: str) -> None:
    """Refuse input that is plain-text syntax written where LaTeX is expected (see `text_syntax_problems`).

    One source: the first problem found, worded as before. Use `reject_text_syntax_in` for several entries.
    """
    problems = text_syntax_problems(source)
    if problems:
        first = problems[0]
        raise ParseError(
            first.message,
            code=InputCode.TEXT_SYNTAX_IN_LATEX,
            symbols=[first.symbol],
            suggestions=[first.suggestion, "format text"],
            recoverable=True,
        )


def reject_text_syntax_in(sources: Iterable[str]) -> None:
    """Refuse plain-text syntax in any of several LaTeX entries, naming every problem in one error.

    A model that is told one problem at a time fixes `sin(` and is then told about `theta`: each round trip
    costs a tool call. With one entry and one problem the error is the same as `reject_text_syntax`.
    """
    problems: list[TextSyntaxProblem] = []
    seen: set[str] = set()
    for source in sources:
        for problem in text_syntax_problems(source):
            if problem.symbol not in seen:
                seen.add(problem.symbol)
                problems.append(problem)
    if not problems:
        return
    if len(problems) == 1:
        message = problems[0].message
    else:
        fixes = "; ".join(f"`{p.symbol}` → `{p.suggestion}`" for p in problems)
        message = (
            "plain-text syntax in LaTeX is read as a product of letters; write each of these the LaTeX way "
            f"({fixes}), or use format text"
        )
    raise ParseError(
        message,
        code=InputCode.TEXT_SYNTAX_IN_LATEX,
        symbols=[p.symbol for p in problems],
        suggestions=[*(p.suggestion for p in problems), "format text"],
        recoverable=True,
    )


_CASES = re.compile(r"\\begin\s*\{[dr]?cases\}(.*?)\\end\s*\{[dr]?cases\}", re.DOTALL)
_ROW = re.compile(r"\\\\(?:\s*\[[^\]]*\])?")
_CONDITION_WORD = re.compile(r"\\(?:text|textrm|mathrm|mbox)\s*\{\s*([A-Za-z ,]*?)\s*\}")
_COMPARISON = re.compile(r"\\(leqslant|geqslant|leq|geq|le|ge|lt|gt)(?![A-Za-z])|(<=|>=|<|>)")
_COMPARISON_OP = {
    "leqslant": "<=", "leq": "<=", "le": "<=", "geqslant": ">=", "geq": ">=", "ge": ">=", "lt": "<", "gt": ">",
}  # fmt: skip
_CASES_COMMAND = "minervacases"  # followed by a letter


def _read_cases(source: str, builder: Builder) -> str:
    """Every `\\begin{cases}` of a path read into a piecewise expression, left in the text as one private command.

    Only for a path (`allow_piecewise`). A row is `value & condition`; the condition is a comparison
    (`u < 1`, `0 \\le u < 1`, two joined by `\\text{and}`) or `\\text{otherwise}`.
    """
    if not builder.allow_piecewise:
        raise ParseError(PIECEWISE_REFUSAL)

    def side(text: str) -> sp.Expr:
        return _Parser(_tokenize(text), builder).parse()

    def condition(text: str) -> Any:
        words: list[str] = []

        def word(m: re.Match[str]) -> str:
            words.append(m.group(1).strip(" ,").lower())
            return " \x00 " if words[-1] == "and" else " "

        text = _CONDITION_WORD.sub(word, text)
        if any(w not in ("", "if", "for", "when", "and", "otherwise", "else") for w in words):
            raise ParseError(
                "the condition of a piece is a comparison (u < 1) or \\text{otherwise}"
            )
        text = text.replace("\\land", "\x00").strip().strip(",.").strip()
        if not text:
            if not {"otherwise", "else"} & set(words):
                raise ParseError("a piece needs a condition: u < 1, or \\text{otherwise}")
            return sp.true
        parts = []
        for clause in text.split("\x00"):
            pieces = _COMPARISON.split(clause)
            if len(pieces) < 4:
                raise ParseError("the condition of a piece is a comparison, as in u < 1")
            sides = [side(p) for p in pieces[0::3]]
            ops = [
                _COMPARISON_OP[c] if c else o
                for c, o in zip(pieces[1::3], pieces[2::3], strict=True)
            ]
            parts += [builder.comparison(sides[k], op, sides[k + 1]) for k, op in enumerate(ops)]
        return sp.And(*parts)

    def read(match: re.Match[str]) -> str:
        rows = [r for r in _ROW.split(match.group(1)) if r.strip()]
        pieces = []
        for row in rows:
            cells = row.split("&")
            if len(cells) != 2:
                raise ParseError(
                    "each row of cases is `value & condition`, rows separated by \\\\ : "
                    "\\begin{cases} u & u < 1 \\\\ 2 - u & \\text{otherwise} \\end{cases}"
                )
            pieces.append((side(cells[0].strip().rstrip(",")), condition(cells[1])))
        name = _CASES_COMMAND + chr(ord("a") + len(builder.cases))
        if len(builder.cases) >= 26:
            raise LimitError("too many piecewise expressions")
        builder.cases[name] = builder.piecewise(pieces)
        return "\\" + name + " "

    return _CASES.sub(read, source)


def parse_latex(
    source: str,
    assumptions: dict[str, list[str]] | None = None,
    limits: Limits | None = None,
    denominators: list[sp.Expr] | None = None,
    noncommutative: Iterable[str] = (),
    functions: dict[str, tuple[str, ...]] | None = None,
    strict_calls: bool = False,
    notation: NotationLog | None = None,
    *,
    allow_noncommutative: bool = False,
    jets: JetBinding | None = None,
    allow_sums: bool = False,
    random_variables: Iterable[str] = (),
    normalizations: list[Normalization] | None = None,
    indexed_bases: Iterable[str] = (),
    moment_notation: bool = False,
    reject_bare_symbol_calls: bool = False,
    special_functions: bool | frozenset[str] = False,
    max_numeric_range: int = MAX_NUMERIC_RANGE,
    allow_infinite_sums: bool = False,
    allow_piecewise: bool = False,
    ranged_denominators: list[RangedDenominator] | None = None,
) -> sp.Expr:
    """Read LaTeX into a SymPy tree through `Builder`.

    A real or imaginary part is written out and checked (`complex_parts.resolve`), the change appended to
    `normalizations` when the caller reports it. `indexed_bases` (with `allow_sums`) names sequences whose
    subscript is always an index expression, `P_{m+1}` being the element `P[m + 1]` whether or not a sum binds
    the index (the recurrence reader, `recurrence.py`).
    With `reject_bare_symbol_calls`, an undeclared `f(x)` requires explicit multiplication
    or a supported function. Grouped products such as `m(x+y)` are still accepted.
    """
    limits = limits or Limits()
    if len(source) > limits.max_input_chars:
        raise LimitError("input is too long")
    reject_text_syntax_in([source])
    builder = Builder(
        assumptions,
        limits,
        noncommutative,
        functions,
        strict_calls,
        notation,
        allow_noncommutative=allow_noncommutative,
        jets=jets,
        allow_sums=allow_sums,
        random_variables=random_variables,
        moment_notation=moment_notation,
        special_functions=special_functions,
        max_numeric_range=max_numeric_range,
        allow_infinite_sums=allow_infinite_sums,
        allow_piecewise=allow_piecewise,
    )
    if denominators is not None:
        builder.denominators = denominators
    if ranged_denominators is not None:
        builder.ranged_denominators = ranged_denominators
    if jets is not None:
        source = _primes_to_dots(source, jets)
    source = _hypergeometric_source(source)
    if "\\begin" in source and _CASES.search(source):
        source = _read_cases(source, builder)
    try:
        tokens = _tokenize(source)
    except ParseError as exc:
        if allow_sums and exc.code is InputCode.PRIME_NOTATION:
            raise ParseError(
                "a primed letter (j') is not read with sums: it is not a new symbol and not a derivative here. "
                "Rename it to an unused single letter, in the sum's bounds and wherever it is used (for a "
                "second index over the same range as j, use another letter such as u)",
                code=InputCode.PRIME_NOTATION,
                symbols=exc.symbols,
                suggestions=["rename the primed index to an unused letter"],
                recoverable=True,
            ) from exc
        raise
    parser = _Parser(tokens, builder, reject_bare_symbol_calls=reject_bare_symbol_calls)
    if indexed_bases:
        builder.require_sums()
        parser._indexed_bases = parser._indexed_bases | frozenset(indexed_bases)
    try:
        expr = parser.parse()
    except RecursionError as exc:
        raise LimitError("expression is nested too deeply") from exc
    builder.check_tree(expr)
    if builder.complex_parts:
        expr, change = resolve(expr)
        builder.check_tree(expr)
        if change is not None and normalizations is not None:
            normalizations.append(change)
    return expr
