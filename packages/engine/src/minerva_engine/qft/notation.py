"""Reader for gamma-matrix expressions: a closed list of spellings, anything else is refused with the spelling to use.

An expression is a sum of terms; a term is a product of numbers, declared scalar symbols, the imaginary unit and
gamma-matrix factors, with parentheses. Factors:

* ``\\gamma^{\\mu}`` (also ``gamma^mu``, ``\\gamma^\\mu``): the matrix with the Lorentz index ``mu``. A Lorentz
  index is one of a closed list of Greek names. An index used once is a free index and must be written upper; an
  index used twice is summed and must be written once upper and once lower (``\\gamma^\\mu ... \\gamma_\\mu``).
* ``\\slashed{p}`` (also ``\\not{p}``, ``pslash``, ``p\\!\\!\\!/``): ``gamma^mu p_mu`` for a momentum ``p`` the call declared.
* ``\\gamma^5`` (also ``gamma5``, ``\\gamma_5``).

A word is a tuple of items ``("i", label)``, ``("p", name)`` or ``("5",)``; a polynomial maps words to SymPy
coefficients. Nothing here knows a dimension, a metric or a representation.
"""

from __future__ import annotations

import re
from collections import Counter
from fractions import Fraction

import sympy as sp

from ..models import Status
from ..notation.models import InputCode
from .conventions import refuse_q

Item = tuple[str, ...]
Word = tuple[Item, ...]
WPoly = dict[Word, sp.Expr]

GREEK = [
    "alpha",
    "beta",
    "delta",
    "kappa",
    "lambda",
    "mu",
    "nu",
    "rho",
    "sigma",
    "tau",
    "xi",
    "chi",
    "eta",
    "zeta",
    "theta",
    "phi",
    "psi",
    "omega",
]
GREEK_RE = "|".join(sorted(GREEK, key=len, reverse=True))
MAX_TERMS = 2000
MAX_LETTERS = 12

SPELLINGS = [
    r"\gamma^{\mu}",
    r"\slashed{p}",
    r"\gamma^5",
]

_NAME = r"[A-Za-z](?:_\{[A-Za-z0-9]+\}|_[A-Za-z0-9]|[0-9]*)'{0,2}"
_IDX = rf"\\?(?:{GREEK_RE})"

_TOKEN = re.compile(
    "|".join(
        [
            r"(?P<ws>(?:\s|\\,|\;|\\!|\\ |\\quad)+)",
            r"(?P<left>\\left\s*\()",
            r"(?P<right>\\right\s*\))",
            r"(?P<g5a>\\?gamma\s*[\^_]\s*(?:\{\s*5\s*\}|5))",
            r"(?P<g5b>\\?gamma5)",
            r"(?P<gamn>\\?gamma\s*(?P<npos>[\^_])\s*(?:\{\s*(?P<nx1>[0-3])\s*\}|(?P<nx2>[0-3])))",
            rf"(?P<gam>\\?gamma\s*(?P<pos>[\^_])\s*(?:\{{\s*(?P<ix1>{_IDX})\s*\}}|(?P<ix2>{_IDX})))",
            rf"(?P<sl1>\\(?:slashed|not)\s*\{{\s*(?P<n1>{_NAME})\s*\}})",
            r"(?P<sl2>\\(?:slashed|not)\s+(?P<n2>[A-Za-z]))",
            rf"(?P<sl3>(?P<n3>{_NAME})\\!\\!\\!\s*/)",
            rf"(?P<sl4>(?P<n4>{_NAME})slash)",
            r"(?P<frac>\\frac\s*\{(?P<fa>\d+)\}\s*\{(?P<fb>\d+)\})",
            rf"(?P<dot>(?P<da>{_NAME})\s*\\cdot\s*(?P<db>{_NAME}))",
            r"(?P<num>\d+(?:/\d+)?)",
            r"(?P<imag>\\mathrm\{i\}|\bi\b)",
            r"(?P<mul>\\cdot|\*)",
            r"(?P<plus>\+)",
            r"(?P<minus>-)",
            r"(?P<lp>\()",
            r"(?P<rp>\))",
            r"(?P<name>[A-Za-z][A-Za-z0-9]{0,15})",
        ]
    )
)


def canon_momentum(raw: str) -> str:
    """The internal name of a momentum: ``p_{f}`` and ``p_f`` are ``p_f``; a trailing prime is ``_prime``
    (``p'`` is ``p_prime``, ``p''`` is ``p_prime_prime``), the names the bilinear reader uses."""
    base = raw.rstrip("'")
    primes = "_prime" * (len(raw) - len(base))
    m = re.fullmatch(r"([A-Za-z])(?:_\{([A-Za-z0-9]+)\}|_([A-Za-z0-9])|([0-9]*))", base)
    if not m:
        return base + primes
    sub = m.group(2) or m.group(3) or m.group(4)
    return m.group(1) + (f"_{sub}" if sub else "") + primes


def momentum_tex(name: str) -> str:
    """A momentum's internal name as it is written: ``p_prime`` is ``p'``."""
    return name.replace("_prime", "'")


_PLAIN_NAME = re.compile(r"[A-Za-z][A-Za-z0-9]{0,15}")
_DOTS: dict[sp.Symbol, tuple[str, str]] = {}


def dot_symbol(a: str, b: str) -> sp.Symbol:
    """The scalar product ``a . b`` of two declared momenta (the user's metric), as an opaque real symbol whose
    value the numerical route computes from the momenta (`dot_values`)."""
    x, y = sorted((a, b))
    sym = sp.Symbol(f"{momentum_tex(x)} \\cdot {momentum_tex(y)}", real=True)
    _DOTS[sym] = (x, y)
    return sym


def dot_pairs(poly: WPoly) -> dict[sp.Symbol, tuple[str, str]]:
    """The scalar-product symbols ``dot_symbol`` made that occur in the coefficients of ``poly``."""
    out: dict[sp.Symbol, tuple[str, str]] = {}
    for coef in poly.values():
        for sym in coef.free_symbols:
            if isinstance(sym, sp.Symbol) and sym in _DOTS:
                out[sym] = _DOTS[sym]
    return out


def canon_index(raw: str) -> str:
    return raw.lstrip("\\")


def _unread(text: str, what: str) -> Exception:
    return refuse_q(
        "gamma_notation_unread",
        f"cannot read '{what}' in the Dirac expression; the spellings that are read are "
        r"\gamma^{\mu}, \slashed{p} (also pslash, p\!\!\!/), \gamma^5, numbers, declared scalar names, i, "
        r"+, -, products by space or *, and parentheses; momenta must be declared in `momenta`",
        Status.PARSE_ERROR,
        code=InputCode.GAMMA_NOTATION_UNREAD,
        field="expression",
        symbols=[what[:40]],
        suggestions=SPELLINGS,
        recoverable=True,
    )


class _Parser:
    def __init__(
        self,
        text: str,
        momenta: set[str],
        scalars: dict[str, sp.Symbol],
        numeric_indices: bool = False,
        dot_products: bool = False,
    ) -> None:
        self.numeric_indices = numeric_indices
        self.dot_products = dot_products
        self.momenta = momenta
        self.scalars = scalars
        self.tokens: list[tuple[str, str, dict[str, str | None]]] = []
        pos = 0
        while pos < len(text):
            m = _TOKEN.match(text, pos)
            if not m or m.end() == pos:
                raise _unread(text, text[pos : pos + 12])
            kind = m.lastgroup
            groups = {k: v for k, v in m.groupdict().items() if v is not None}
            # `lastgroup` is the last matched named group; resolve the outer token
            for outer in (
                "ws",
                "left",
                "right",
                "g5a",
                "g5b",
                "gamn",
                "gam",
                "sl1",
                "sl2",
                "sl3",
                "sl4",
                "frac",
                "num",
                "imag",
                "mul",
                "plus",
                "minus",
                "lp",
                "rp",
                "dot",
                "name",
            ):
                if outer in groups:
                    kind = outer
                    break
            if not (kind is not None):
                raise TypeError("internal: an input that was validated earlier is missing")
            if kind == "dot" and not (
                dot_products
                and canon_momentum(groups.get("da") or "") in momenta
                and canon_momentum(groups.get("db") or "") in momenta
            ):
                # Not a product of two declared momenta: read the first name alone; `\cdot` is then a product.
                m = _PLAIN_NAME.match(text, pos)
                if m is None:  # pragma: no cover - the dot token starts with a name
                    raise _unread(text, text[pos : pos + 12])
                kind, groups = "name", {"name": m.group(0)}
            if kind != "ws":
                self.tokens.append((kind, m.group(0), dict(groups)))
            pos = m.end()
        self.i = 0

    def peek(self) -> str | None:
        return self.tokens[self.i][0] if self.i < len(self.tokens) else None

    def parse(self) -> WPoly:
        poly = self.expr()
        if self.i != len(self.tokens):
            raise _unread("", self.tokens[self.i][1])
        return poly

    def expr(self) -> WPoly:
        sign = 1
        if self.peek() == "minus":
            self.i += 1
            sign = -1
        elif self.peek() == "plus":
            self.i += 1
        out = _scale(self.term(), sign)
        while self.peek() in ("plus", "minus"):
            s = 1 if self.peek() == "plus" else -1
            self.i += 1
            out = _add(out, _scale(self.term(), s))
        return out

    def term(self) -> WPoly:
        out: WPoly | None = None
        while True:
            kind = self.peek()
            if kind in (None, "plus", "minus", "rp", "right"):
                break
            if kind == "mul":
                self.i += 1
                continue
            f = self.factor()
            out = f if out is None else _mul(out, f)
        if out is None:
            raise _unread("", "empty term")
        return out

    def factor(self) -> WPoly:
        kind, raw, g = self.tokens[self.i]
        self.i += 1
        one = sp.Integer(1)
        if kind in ("lp", "left"):
            inner = self.expr()
            if self.peek() not in ("rp", "right"):
                raise _unread("", "unbalanced parenthesis")
            self.i += 1
            return inner
        if kind in ("g5a", "g5b"):
            return {(("5",),): one}
        if kind == "gamn":
            if not self.numeric_indices:
                raise _unread("", raw)
            if g.get("npos") != "^":
                raise refuse_q(
                    "numeric_index_lower",
                    "a numeric index is written upper (\\gamma^1 is the matrix gamma^1; "
                    "gamma_1 = g_11 gamma^1 depends on the metric, so it is not read)",
                    Status.PARSE_ERROR,
                    code=InputCode.GAMMA_NOTATION_UNREAD,
                    field="expression",
                    symbols=[raw[:40]],
                    suggestions=[r"\gamma^{1}"],
                    recoverable=True,
                )
            return {(("i", "#" + (g.get("nx1") or g.get("nx2") or "0"), "u"),): one}
        if kind == "gam":
            idx = canon_index(g.get("ix1") or g.get("ix2") or "")
            pos = "u" if g.get("pos") == "^" else "d"
            return {(("i", idx, pos),): one}
        if kind.startswith("sl"):
            raw_name = g.get("n1") or g.get("n2") or g.get("n3") or g.get("n4") or ""
            name = canon_momentum(raw_name)
            if name not in self.momenta:
                raise refuse_q(
                    "undeclared_momentum",
                    f"the momentum '{name}' of a slashed symbol is not declared; list every momentum in `momenta`",
                    Status.PARSE_ERROR,
                    code=InputCode.UNDECLARED_DEPENDENT,
                    field="momenta",
                    symbols=[name],
                    suggestions=sorted(self.momenta),
                    recoverable=True,
                )
            return {(("p", name),): one}
        if kind == "dot":
            a = canon_momentum(g.get("da") or "")
            b = canon_momentum(g.get("db") or "")
            return {(): dot_symbol(a, b)}
        if kind == "frac":
            return {(): sp.Rational(int(g["fa"] or 0), int(g["fb"] or 1))}
        if kind == "num":
            fr = Fraction(raw)
            return {(): sp.Rational(fr.numerator, fr.denominator)}
        if kind == "imag":
            return {(): sp.I}
        if kind == "name":
            if raw in self.scalars:
                return {(): self.scalars[raw]}
            raise _unread("", raw)
        raise _unread("", raw)


def _scale(p: WPoly, s: sp.Expr | int) -> WPoly:
    return {w: c * s for w, c in p.items()}


def _add(p: WPoly, q: WPoly) -> WPoly:
    out = dict(p)
    for w, c in q.items():
        out[w] = out.get(w, sp.S.Zero) + c
    return {w: c for w, c in out.items() if c != 0}


def _mul(p: WPoly, q: WPoly) -> WPoly:
    out: WPoly = {}
    for w1, c1 in p.items():
        for w2, c2 in q.items():
            w = w1 + w2
            out[w] = out.get(w, sp.S.Zero) + c1 * c2
            if len(out) > MAX_TERMS:
                raise refuse_q(
                    "too_many_terms",
                    f"the expression expands to more than {MAX_TERMS} terms",
                    Status.RESOURCE_LIMIT,
                )
    return {w: sp.expand(c) for w, c in out.items() if sp.expand(c) != 0}


def read_dirac(
    text: str,
    momenta: list[str],
    scalars: dict[str, sp.Symbol],
    numeric_indices: bool = False,
    dot_products: bool = False,
) -> WPoly:
    """Parse and validate index use. Returns words of items ``("i", label)``, ``("p", name)``, ``("5",)``.

    With ``numeric_indices`` the upper spellings ``\\gamma^0`` ... ``\\gamma^3`` are read as the fixed matrices
    (label ``#k``): never free and never summed. With ``dot_products`` ``p \\cdot q`` of two declared momenta is
    their scalar product, a coefficient (`dot_symbol`) the caller must evaluate in the user's metric."""
    mom = {canon_momentum(m) for m in momenta}
    raw = _Parser(text, mom, scalars, numeric_indices, dot_products).parse()
    free_sets: set[frozenset[str]] = set()
    out: WPoly = {}
    for word, coef in raw.items():
        if len(word) > MAX_LETTERS:
            raise refuse_q(
                "too_many_gamma_matrices",
                f"a term has more than {MAX_LETTERS} gamma-matrix factors",
                Status.RESOURCE_LIMIT,
            )
        uses: dict[str, list[str]] = {}
        for it in word:
            if it[0] == "i" and not it[1].startswith("#"):
                uses.setdefault(it[1], []).append(it[2])
        free: set[str] = set()
        for label, poss in uses.items():
            if len(poss) == 1:
                if poss[0] != "u":
                    raise refuse_q(
                        "free_index_lower",
                        f"the free index '{label}' is written lower; write free indices upper "
                        "(the result is then a contravariant tensor), or contract it",
                        Status.PARSE_ERROR,
                        code=InputCode.INDEX_POSITION,
                        field="expression",
                        symbols=[label],
                        recoverable=True,
                    )
                free.add(label)
            elif len(poss) == 2:
                if sorted(poss) != ["d", "u"]:
                    raise refuse_q(
                        "contracted_index_positions",
                        f"the summed index '{label}' must be written once upper and once lower",
                        Status.PARSE_ERROR,
                        code=InputCode.INDEX_POSITION,
                        field="expression",
                        symbols=[label],
                        recoverable=True,
                    )
            else:
                raise refuse_q(
                    "index_used_three_times",
                    f"the index '{label}' appears {len(poss)} times; an index is free (once) or summed (twice)",
                    Status.PARSE_ERROR,
                    code=InputCode.INDEX_POSITION,
                    field="expression",
                    symbols=[label],
                )
        free_sets.add(frozenset(free))
        stripped: Word = tuple(("i", it[1]) if it[0] == "i" else it for it in word)
        out[stripped] = out.get(stripped, sp.S.Zero) + coef
    if len(free_sets) > 1:
        raise refuse_q(
            "free_indices_differ",
            "the terms of the sum do not have the same free indices",
            Status.PARSE_ERROR,
            code=InputCode.INDEX_POSITION,
            field="expression",
        )
    return {w: c for w, c in out.items() if c != 0}


def free_labels(word: Word) -> list[str]:
    counts = Counter(it[1] for it in word if it[0] == "i" and not it[1].startswith("#"))
    return sorted(k for k, v in counts.items() if v == 1)


def contracted_labels(word: Word) -> list[str]:
    counts = Counter(it[1] for it in word if it[0] == "i" and not it[1].startswith("#"))
    return sorted(k for k, v in counts.items() if v == 2)
