"""Shared helpers for the quantum tools: refusals, an operator-expression reader and a small noncommutative algebra.

User text is read by the closed grammar below and never executed (no ``eval``, ``sympify`` or ``parse_expr``).
An expression is a polynomial in named operators with scalar coefficients; it is stored as a dictionary from a
word of generator names (leftmost operator first) to a commutative SymPy coefficient. Normal ordering rewrites
adjacent pairs with the commutation relations the user chose.

Notation (plain text; LaTeX spellings of the same atoms are also read):
    x, p, x_1, p_2        position and momentum (a bare x or p is index 1)
    a, a^dagger, a_2      bosonic lowering and raising operators (a bare a is mode 1)
    J_x J_y J_z J_+ J_-   angular momentum (also S_..., L_...; ``J^2`` is the Casimir J_x^2 + J_y^2 + J_z^2)
    sigma_x sigma_y sigma_z   Pauli operators
    hbar                  a positive symbol; ``i`` or ``I`` is the imaginary unit; ``pi`` and ``sqrt(...)``
    names listed in ``scalars`` are positive real scalars (a mass ``m``, a frequency ``omega``)
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cache
from typing import Any

import sympy as sp

from ..errors import ParseError
from ..field_report import FieldToolCheck, FieldToolRow
from ..latexprint import to_latex
from ..models import Status
from ..notation.models import InputDiagnostic
from ..notation.names import read_command_name
from ..notation.refusals import refusal_diagnostic
from ..notation.transport import GREEK

HBAR = sp.Symbol("hbar", positive=True)
I = sp.I  # noqa: E741

Word = tuple[str, ...]
Poly = dict[Word, sp.Expr]

MAX_TERMS = 3000
MAX_INDEX = 3
RESERVED = frozenset(
    {"x", "p", "a", "J", "S", "L", "sigma", "i", "I", "pi", "e", "sqrt", "hbar", "dagger", "cdot"}
)
ANGULAR_LETTERS = ("J", "S", "L")


class Refusal(Exception):
    """A typed refusal: a status, a short closed reason and a message that is safe to show."""

    def __init__(
        self,
        status: Status,
        reason: str,
        message: str,
        diagnostic: InputDiagnostic | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.reason = reason
        self.message = message
        self.diagnostic = diagnostic


# Refusals that are not `parse_error` but say what to respell (a name that is neither an operator nor declared).
_TYPED_REASONS = frozenset({"unknown_operator"})


def refuse(
    reason: str,
    message: str,
    status: Status = Status.UNSUPPORTED,
    *,
    field: str = "",
    parse_error: ParseError | None = None,
    symbols: list[str] | None = None,
) -> Refusal:
    """A typed refusal. A refused input (`parse_error`) carries a diagnostic: the parser's own code when it gave
    one, else a code of the reason with the names the message puts in backticks (or `symbols`, the user's names
    the refusal is about, when the message has other words in backticks)."""
    full = f"{message} (reason: {reason})"
    diagnostic = (
        refusal_diagnostic(reason, message, field=field, parse_error=parse_error, symbols=symbols)
        if status is Status.PARSE_ERROR or reason in _TYPED_REASONS
        else None
    )
    return Refusal(status, reason, full, diagnostic)


# ---------------------------------------------------------------------------------------------- scalars


def scalar_symbols(names: list[str], free: frozenset[str] = frozenset()) -> dict[str, sp.Symbol]:
    """The user's scalars as positive symbols; `free` are operator letters that mean nothing in this input."""
    out: dict[str, sp.Symbol] = {}
    for name in names:
        if name in RESERVED - free:
            raise refuse(
                "reserved_name",
                f"`{name}` is an operator or constant name; choose another scalar name",
                Status.PARSE_ERROR,
            )
        out[name] = sp.Symbol(name, positive=True)
    return out


# ---------------------------------------------------------------------------------------------- polynomials


def clean(poly: Poly) -> Poly:
    out: Poly = {}
    for word, coef in poly.items():
        value = sp.expand(coef)
        if value != 0:
            out[word] = value
    return out


def constant(value: sp.Expr) -> Poly:
    return clean({(): sp.sympify(value)})


def padd(p: Poly, q: Poly) -> Poly:
    out = dict(p)
    for word, coef in q.items():
        out[word] = out.get(word, sp.S.Zero) + coef
    return clean(out)


def pscale(p: Poly, factor: sp.Expr) -> Poly:
    return clean({word: coef * factor for word, coef in p.items()})


def pmul(p: Poly, q: Poly) -> Poly:
    if len(p) * len(q) > 40 * MAX_TERMS:
        raise refuse("too_many_terms", "the product has too many terms", Status.RESOURCE_LIMIT)
    out: Poly = {}
    for w1, c1 in p.items():
        for w2, c2 in q.items():
            key = w1 + w2
            out[key] = out.get(key, sp.S.Zero) + c1 * c2
    if len(out) > MAX_TERMS:
        raise refuse("too_many_terms", "the product has too many terms", Status.RESOURCE_LIMIT)
    return clean(out)


def ppow(p: Poly, k: int) -> Poly:
    out = constant(sp.S.One)
    for _ in range(k):
        out = pmul(out, p)
    return out


def is_scalar(p: Poly) -> bool:
    return all(word == () for word in p)


def scalar_part(p: Poly) -> sp.Expr:
    return p.get((), sp.S.Zero)


def degree(p: Poly) -> int:
    return max((len(w) for w in p), default=0)


def poly_equal(p: Poly, q: Poly) -> bool:
    return padd(p, pscale(q, sp.S.NegativeOne)) == {}


# ---------------------------------------------------------------------------------------------- reader

_ATOM = re.compile(r"[A-Za-z]+(?:_(?:\d+|[xyz+\-]))?(?:\^dagger)?(?:_\d+)?")
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_ALLOWED = re.compile(r"[A-Za-z0-9_^+\-*/().\s]*")


_DAGGER = r"(?:\\dagger|\\dag|†|dagger|dag)(?![A-Za-z])"
_ADJOINT = re.compile(
    rf"\s*\^\s*(?:\{{\s*{_DAGGER}\s*\}}|\(\s*{_DAGGER}\s*\)|{_DAGGER})|\s*†|\s*\^\s*†"
)
_HAT = re.compile(
    r"\\(?:wide)?hat\s*(?:\{\s*(\\sigma|[xpaJSL])\s*\}|(\\sigma(?![A-Za-z])|[xpaJSL]))"
)
_COMMAND = re.compile(r"\\([A-Za-z]+)")
_POWER = re.compile(r"\^\{([^{}]*)\}")
_FRACTION = re.compile(r"\\[dt]?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}")


def _apart(word: str, match: re.Match[str]) -> str:
    """`word` in the place of the match, with a space wherever it would run into a neighbouring letter or digit."""
    before = match.string[match.start() - 1 : match.start()]
    after = match.string[match.end() : match.end() + 1]
    return (" " if before.isalnum() else "") + word + (" " if after.isalnum() else "")


def plain_letters(text: str) -> str:
    """Greek letters written as a character or a LaTeX command (`ω`, `\\omega`, `\\hbar`) as the plain name."""
    text = re.sub("[" + "".join(GREEK) + "]", lambda m: _apart(GREEK[m[0]], m), text)
    text = re.sub("[ħℏ]", lambda m: _apart("hbar", m), text)
    return _COMMAND.sub(
        lambda m: _apart(name, m) if (name := read_command_name(m[0])) else m[0], text
    )


def _power(match: re.Match[str]) -> str:
    inner = match[1].strip()
    simple = re.fullmatch(r"[+-]?\d+|[A-Za-z]+", inner)
    return f"^{inner}" if simple else f"^({inner})"


def _normalise(text: str) -> str:
    out = text.strip()
    for old, new in (
        ("\\cdot", "*"),
        ("\\left", ""),
        ("\\right", ""),
        ("\\,", " "),
        (r"\;", " "),
        ("\\!", ""),
    ):
        out = out.replace(old, new)
    out = _HAT.sub(lambda m: _apart(m[1] or m[2], m), out)
    out = _ADJOINT.sub("^dagger", out)
    out = re.sub(r"\^\(\s*([+-]?\d+)\s*\)", r"^\1", out)
    out = plain_letters(out)
    out = re.sub(r"_\{([^{}]*)\}", r"_\1", out)
    # Innermost braces first, so that a fraction may hold powers and other fractions.
    previous = ""
    while out != previous:
        previous = out
        out = _FRACTION.sub(r"((\1)/(\2))", _POWER.sub(_power, out))
        out = re.sub(r"\\sqrt\s*\{([^{}]*)\}", r"sqrt(\1)", out)
    if re.search(r"\\[dt]?frac", out):
        raise refuse(
            "frac_not_read",
            "write a quotient with / (for example (1/2) or hbar/2), or as \\frac{1}{2} with both braces",
            Status.PARSE_ERROR,
        )
    out = _COMMAND.sub(lambda m: _apart(m[1], m), out)
    out = out.replace("{", "(").replace("}", ")")
    if not _ALLOWED.fullmatch(out):
        raise refuse(
            "unreadable_character",
            "the expression has a character outside the supported operator notation",
            Status.PARSE_ERROR,
        )
    return out


# Common spellings that are refused with the form that is read.
_RESPELL = {
    "N": "write the number operator as a^dagger a (N^2 is (a^dagger a)^2)",
    "adag": "write the raising operator as a^dagger",
    "adagger": "write the raising operator as a^dagger",
    "hat": "a hat is read over the operator letters x, p, a, J, S, L and sigma only (the number operator is a^dagger a)",
}


@dataclass
class Reading:
    poly: Poly
    families: set[str] = field(default_factory=set)  # "x", "p", "a", "ad", "J", "S", "L", "sigma"
    indices: set[str] = field(default_factory=set)
    explicit_index: bool = False


class _Reader:
    def __init__(
        self,
        text: str,
        relation: str,
        scalars: dict[str, sp.Symbol],
        xp: tuple[Poly, Poly] | None = None,
    ) -> None:
        self.xp = xp
        self.src = _normalise(text)
        self.relation = relation
        self.scalars = scalars
        self.tokens = self._tokenize(self.src)
        self.pos = 0
        self.reading = Reading(poly={})

    @staticmethod
    def _tokenize(src: str) -> list[tuple[str, str]]:
        tokens: list[tuple[str, str]] = []
        i = 0
        while i < len(src):
            ch = src[i]
            if ch.isspace():
                i += 1
                continue
            if ch.isdigit() or (ch == "." and src[i + 1 : i + 2].isdigit()):
                m = _NUMBER.match(src, i)
                if m is None:
                    raise refuse("unreadable_number", "unreadable number", Status.PARSE_ERROR)
                tokens.append(("num", m.group()))
                i = m.end()
                continue
            if ch.isalpha():
                m = _ATOM.match(src, i)
                if not (m is not None):
                    raise refuse(
                        "missing_argument", "a required argument is missing", Status.PARSE_ERROR
                    )
                tokens.append(("atom", m.group()))
                i = m.end()
                continue
            if ch in "+-*/()^":
                tokens.append(("op", ch))
                i += 1
                continue
            raise refuse("unreadable_character", f"unreadable character {ch!r}", Status.PARSE_ERROR)
        return tokens

    def peek(self) -> tuple[str, str] | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def take(self) -> tuple[str, str]:
        tok = self.peek()
        if tok is None:
            raise refuse("unexpected_end", "the expression ends unexpectedly", Status.PARSE_ERROR)
        self.pos += 1
        return tok

    def expect(self, value: str) -> None:
        tok = self.take()
        if tok != ("op", value):
            raise refuse("syntax", f"expected {value!r} in the expression", Status.PARSE_ERROR)

    def parse(self) -> Reading:
        if not self.tokens:
            raise refuse("empty_expression", "the expression is empty", Status.PARSE_ERROR)
        poly = self.expr()
        if self.peek() is not None:
            raise refuse(
                "syntax",
                "unexpected text after the expression (write products with * or a space)",
                Status.PARSE_ERROR,
            )
        self.reading.poly = poly
        return self.reading

    def expr(self) -> Poly:
        sign = 1
        tok = self.peek()
        while tok in (("op", "+"), ("op", "-")):
            self.pos += 1
            if tok == ("op", "-"):
                sign = -sign
            tok = self.peek()
        out = pscale(self.term(), sp.Integer(sign))
        while (tok := self.peek()) in (("op", "+"), ("op", "-")):
            self.pos += 1
            rhs = self.term()
            out = padd(out, rhs if tok == ("op", "+") else pscale(rhs, sp.S.NegativeOne))
        return out

    def term(self) -> Poly:
        out = self.unary()
        while True:
            tok = self.peek()
            if tok == ("op", "*"):
                self.pos += 1
                out = pmul(out, self.unary())
            elif tok == ("op", "/"):
                self.pos += 1
                divisor = self.unary()
                if not is_scalar(divisor) or scalar_part(divisor) == 0:
                    raise refuse(
                        "division_by_operator",
                        "division is allowed only by a nonzero scalar",
                        Status.UNSUPPORTED,
                    )
                out = pscale(out, 1 / scalar_part(divisor))
            elif tok is not None and (tok[0] == "atom" or tok == ("op", "(")):
                out = pmul(out, self.unary())  # implicit product
            else:
                return out

    def unary(self) -> Poly:
        tok = self.peek()
        if tok == ("op", "-"):
            self.pos += 1
            return pscale(self.unary(), sp.S.NegativeOne)
        if tok == ("op", "+"):
            self.pos += 1
            return self.unary()
        return self.power()

    def power(self) -> Poly:
        base = self.atom()
        if self.peek() == ("op", "^"):
            self.pos += 1
            if is_scalar(base) and scalar_part(base) == sp.E:
                exponent = self.unary()
                if not is_scalar(exponent):
                    raise refuse(
                        "non_polynomial",
                        "an exponential of an operator is not a polynomial in the operators",
                        Status.UNSUPPORTED,
                    )
                return constant(sp.exp(scalar_part(exponent)))
            sign = 1
            if self.peek() == ("op", "-"):
                self.pos += 1
                sign = -1
            tok = self.take()
            if tok[0] != "num" or not tok[1].isdigit():
                raise refuse(
                    "non_integer_power",
                    "only non-negative integer powers of operators are read (the adjoint of a is a^dagger)",
                    Status.UNSUPPORTED,
                )
            k = int(tok[1])
            if sign < 0:
                if not is_scalar(base):
                    raise refuse(
                        "non_polynomial",
                        "negative powers of operators are not polynomials in the operators",
                        Status.UNSUPPORTED,
                    )
                return constant(scalar_part(base) ** (-k))
            if k > 8:
                raise refuse(
                    "power_too_large", "powers above 8 are not read", Status.RESOURCE_LIMIT
                )
            return ppow(base, k)
        return base

    def atom(self) -> Poly:
        kind, value = self.take()
        if kind == "num":
            return constant(sp.Rational(value) if "." not in value else sp.nsimplify(value))
        if value == "(" and kind == "op":
            inner = self.expr()
            self.expect(")")
            return inner
        if kind != "atom":
            raise refuse("syntax", f"unexpected {value!r}", Status.PARSE_ERROR)
        return self.name(value)

    # -- names
    def name(self, token: str) -> Poly:
        m = re.fullmatch(r"([A-Za-z]+)(?:_(\d+|[xyz+\-]))?(\^dagger)?(?:_(\d+))?", token)
        if m is None:
            raise refuse(
                "unknown_operator", f"`{token}` is not a supported name", Status.PARSE_ERROR
            )
        base, sub1, dag, sub2 = m.groups()
        sub = sub1 if sub1 is not None else sub2
        if sub1 is not None and sub2 is not None:
            raise refuse("syntax", f"`{token}` has two subscripts", Status.PARSE_ERROR)
        if base in ("i", "I") and sub is None and dag is None:
            return constant(I)
        if base == "pi" and sub is None and dag is None:
            return constant(sp.pi)
        if base == "e" and sub is None and dag is None:
            return constant(sp.E)
        if base == "hbar" and sub is None and dag is None:
            return constant(HBAR)
        if base == "sqrt" and sub is None and dag is None:
            self.expect("(")
            inner = self.expr()
            self.expect(")")
            if not is_scalar(inner):
                raise refuse(
                    "non_polynomial",
                    "a square root of an operator is not a polynomial in the operators",
                    Status.UNSUPPORTED,
                )
            return constant(sp.sqrt(scalar_part(inner)))
        if base in self.scalars and sub is None and dag is None:
            return constant(self.scalars[base])
        if base in ("x", "p"):
            return self._xp(base, sub, dag)
        if base == "a":
            return self._boson(sub, dag)
        if base in ANGULAR_LETTERS:
            return self._angular(base, sub, dag)
        if base == "sigma":
            return self._pauli(sub, dag)
        hint = _RESPELL.get(token, "list scalar names in `scalars`")
        raise refuse(
            "unknown_operator",
            f"`{token}` is not a supported operator or a declared scalar; {hint}",
            Status.UNSUPPORTED,
        )

    def _index(self, sub: str | None) -> str:
        if sub is None:
            return "1"
        if not sub.isdigit() or not 1 <= int(sub) <= MAX_INDEX:
            raise refuse("index_range", f"indices run from 1 to {MAX_INDEX}", Status.RESOURCE_LIMIT)
        self.reading.explicit_index = True
        return sub

    def _need(self, allowed: str, what: str) -> None:
        if self.relation != allowed:
            raise refuse(
                "operator_not_in_relation",
                f"{what} does not belong to the chosen relation `{self.relation}`",
                Status.UNSUPPORTED,
            )

    def _xp(self, base: str, sub: str | None, dag: str | None) -> Poly:
        if self.xp is not None and self.relation == "boson":
            if sub is not None or dag is not None:
                raise refuse(
                    "oscillator_xp",
                    "x and p of the oscillator carry no index or dagger",
                    Status.PARSE_ERROR,
                )
            self.reading.families.add(base)
            return dict(self.xp[0] if base == "x" else self.xp[1])
        self._need("canonical", f"`{base}`")
        if dag is not None:
            raise refuse(
                "dagger_on_hermitian", f"`{base}` is Hermitian; drop the dagger", Status.PARSE_ERROR
            )
        idx = self._index(sub)
        self.reading.families.add(base)
        self.reading.indices.add(idx)
        return {(f"{base}:{idx}",): sp.S.One}

    def _boson(self, sub: str | None, dag: str | None) -> Poly:
        self._need("boson", "`a`")
        idx = self._index(sub)
        gen = f"ad:{idx}" if dag else f"a:{idx}"
        self.reading.families.add("ad" if dag else "a")
        self.reading.indices.add(idx)
        return {(gen,): sp.S.One}

    def _angular(self, base: str, sub: str | None, dag: str | None) -> Poly:
        self._need("angular_momentum", f"`{base}`")
        if dag is not None:
            raise refuse(
                "dagger_not_read", "write J_+ and J_- instead of a dagger", Status.PARSE_ERROR
            )
        if self.reading.families & (set(ANGULAR_LETTERS) - {base}):
            raise refuse(
                "mixed_angular_momenta",
                "one angular momentum letter per expression (J, S or L)",
                Status.UNSUPPORTED,
            )
        self.reading.families.add(base)
        if sub is None:
            if self.peek() == ("op", "^") and self.tokens[self.pos + 1 : self.pos + 2] == [
                ("num", "2")
            ]:
                self.pos += 2
                return pcasimir(base)
            raise refuse(
                "angular_component_missing",
                f"`{base}` needs a component (x, y, z, + or -) or the form `{base}^2`",
                Status.PARSE_ERROR,
            )
        if sub.isdigit():
            raise refuse(
                "angular_component_missing", "components are x, y, z, + or -", Status.PARSE_ERROR
            )
        x: Poly = {(f"{base}:x",): sp.S.One}
        y: Poly = {(f"{base}:y",): sp.S.One}
        if sub in "xyz":
            return {(f"{base}:{sub}",): sp.S.One}
        sign = 1 if sub == "+" else -1
        return padd(x, pscale(y, sign * I))

    def _pauli(self, sub: str | None, dag: str | None) -> Poly:
        self._need("pauli", "`sigma`")
        if dag is not None or sub is None or sub not in ("x", "y", "z", "1", "2", "3"):
            raise refuse("pauli_component", "use sigma_x, sigma_y or sigma_z", Status.PARSE_ERROR)
        comp = {"1": "x", "2": "y", "3": "z"}.get(sub, sub)
        self.reading.families.add("sigma")
        return {(f"sig:{comp}",): sp.S.One}


def pcasimir(letter: str) -> Poly:
    out: Poly = {}
    for c in "xyz":
        out[(f"{letter}:{c}", f"{letter}:{c}")] = sp.S.One
    return out


def read_operator(
    text: str,
    relation: str,
    scalars: dict[str, sp.Symbol],
    xp: tuple[Poly, Poly] | None = None,
) -> Reading:
    return _Reader(text, relation, scalars, xp).parse()


# ---------------------------------------------------------------------------------------------- relations

Rewrite = Callable[[str, str], Poly | None]


def _split(gen: str) -> tuple[str, str]:
    head, _, tail = gen.partition(":")
    return head, tail


_EPS = {("x", "y"): ("z", 1), ("y", "z"): ("x", 1), ("z", "x"): ("y", 1)}


def _eps(i: str, j: str) -> tuple[str, int] | None:
    if (i, j) in _EPS:
        return _EPS[(i, j)]
    if (j, i) in _EPS:
        k, s = _EPS[(j, i)]
        return k, -s
    return None


def make_rewrite(relation: str) -> Rewrite:
    """Return ``rewrite(left, right)``: ``None`` if the adjacent pair is in normal order, else what replaces it."""
    if relation == "canonical":

        def key(g: str) -> tuple[int, int]:
            h, t = _split(g)
            return (0 if h == "x" else 1, int(t))

        def comm(g: str, h: str) -> sp.Expr:
            (hg, tg), (hh, th) = _split(g), _split(h)
            if tg != th or hg == hh:
                return sp.S.Zero
            return I * HBAR if hg == "x" else -I * HBAR

    elif relation == "boson":

        def key(g: str) -> tuple[int, int]:
            h, t = _split(g)
            return (0 if h == "ad" else 1, int(t))

        def comm(g: str, h: str) -> sp.Expr:
            (hg, tg), (hh, th) = _split(g), _split(h)
            if tg != th or hg == hh:
                return sp.S.Zero
            return sp.S.One if hg == "a" else sp.S.NegativeOne

    elif relation == "angular_momentum":

        def key(g: str) -> tuple[int, int]:
            return ("xyz".index(_split(g)[1]), 0)

        def comm_poly(g: str, h: str) -> Poly:
            (lg, cg), (_, ch) = _split(g), _split(h)
            e = _eps(cg, ch)
            if e is None:
                return {}
            k, s = e
            return {(f"{lg}:{k}",): I * HBAR * s}

        def rewrite_am(g: str, h: str) -> Poly | None:
            if key(g) <= key(h):
                return None
            return padd({(h, g): sp.S.One}, comm_poly(g, h))

        return rewrite_am
    elif relation == "pauli":

        def rewrite_pauli(g: str, h: str) -> Poly | None:
            cg, ch = _split(g)[1], _split(h)[1]
            if cg == ch:
                return {(): sp.S.One}
            e = _eps(cg, ch)
            if not (e is not None):
                raise refuse(
                    "missing_argument", "a required argument is missing", Status.PARSE_ERROR
                )
            k, s = e
            return {(f"sig:{k}",): I * s}

        return rewrite_pauli
    else:
        raise refuse("unknown_relation", f"unknown relation {relation!r}", Status.PARSE_ERROR)

    def rewrite_central(g: str, h: str) -> Poly | None:
        if key(g) <= key(h):
            return None
        return clean({(h, g): sp.S.One, (): comm(g, h)})

    return rewrite_central


def normal_order(poly: Poly, relation: str) -> Poly:
    rewrite = make_rewrite(relation)

    @cache
    def nf(word: Word) -> tuple[tuple[Word, sp.Expr], ...]:
        for i in range(len(word) - 1):
            repl = rewrite(word[i], word[i + 1])
            if repl is not None:
                out: Poly = {}
                for w, c in repl.items():
                    for w2, c2 in nf(word[:i] + w + word[i + 2 :]):
                        out[w2] = out.get(w2, sp.S.Zero) + c * c2
                return tuple(clean(out).items())
        return ((word, sp.S.One),)

    total: Poly = {}
    for word, coef in poly.items():
        for w2, c2 in nf(word):
            total[w2] = total.get(w2, sp.S.Zero) + coef * c2
    return clean(total)


# ---------------------------------------------------------------------------------------------- printing


def _gen_latex(gen: str, show_index: bool) -> str:
    head, tail = _split(gen)
    sub = f"_{{{tail}}}" if show_index else ""
    if head in ("x", "p", "a"):
        return f"{head}{sub}"
    if head == "ad":
        return f"a{sub}^{{\\dagger}}"
    if head == "sig":
        return f"\\sigma_{{{tail}}}"
    return f"{head}_{{{tail}}}"


def word_latex(word: Word, show_index: bool) -> str:
    parts: list[str] = []
    i = 0
    while i < len(word):
        j = i
        while j < len(word) and word[j] == word[i]:
            j += 1
        g = _gen_latex(word[i], show_index)
        n = j - i
        if n == 1:
            parts.append(g)
        elif word[i].startswith("ad"):
            parts.append(f"\\left({g}\\right)^{{{n}}}")
        else:
            parts.append(f"{g}^{{{n}}}" if "^" not in g else f"\\left({g}\\right)^{{{n}}}")
        i = j
    return " ".join(parts)


def render(poly: Poly, show_index: bool = True) -> str:
    if not poly:
        return "0"
    pieces: list[str] = []
    for word, coef in sorted(poly.items(), key=lambda kv: (-len(kv[0]), kv[0])):
        negative = bool(coef.could_extract_minus_sign())
        mag = -coef if negative else coef
        w = word_latex(word, show_index)
        if w == "":
            body = to_latex(mag)
        elif mag == 1:
            body = w
        else:
            c = to_latex(mag)
            if isinstance(mag, sp.Add):
                c = f"\\left({c}\\right)"
            body = f"{c}\\, {w}"
        if not pieces:
            pieces.append(("-" if negative else "") + body)
        else:
            pieces.append((" - " if negative else " + ") + body)
    return "".join(pieces)


def relation_notes(relation: str) -> list[str]:
    return {
        "canonical": [
            "Canonical relations: [x_j, p_k] = i hbar delta_jk, [x_j, x_k] = [p_j, p_k] = 0, with p = -i hbar d/dx.",
            "Normal order: all x before all p.",
        ],
        "boson": [
            "Bosonic relations: [a_j, a_k^dagger] = delta_jk, [a_j, a_k] = 0, with a^dagger the adjoint of a.",
            "Normal order: all a^dagger to the left of all a.",
        ],
        "angular_momentum": [
            "Angular momentum: [J_x, J_y] = i hbar J_z and cyclic, J_+/- = J_x +/- i J_y; results are in Cartesian components with J_x, J_y, J_z in that order.",
        ],
        "pauli": [
            "Pauli operators: sigma_j sigma_k = delta_jk + i eps_jkl sigma_l, so every product reduces to a + b.sigma.",
        ],
    }[relation]


# ---------------------------------------------------------------------------------------------- outcomes


@dataclass
class Outcome:
    """What an action produced: rows to show, the checks that decided it, and the stated conditions."""

    rows: list[FieldToolRow] = field(default_factory=list)
    checks: list[FieldToolCheck] = field(default_factory=list)
    conditions: list[str] = field(default_factory=list)
    exact: bool = False
    message: str = ""
    reference: Any = None  # what the user's own coefficients are compared with (`claims.py`)
    detail: dict[str, Any] = field(
        default_factory=dict
    )  # intermediate results another action lays out


def read_scalar(text: str, scalars: dict[str, sp.Symbol]) -> sp.Expr:
    reading = _Reader(text, "__scalar__", scalars).parse()
    if not is_scalar(reading.poly):
        raise refuse(
            "scalar_expected", "a number or scalar expression is expected here", Status.PARSE_ERROR
        )
    return scalar_part(reading.poly)
