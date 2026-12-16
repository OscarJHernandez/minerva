"""``dirac_algebra`` action ``bilinear``: an identity between spinor bilinears (the Gordon identities and the like).

The user states ``expression = other``, each a sum of terms ``\\bar{u}(p_f) [ Gamma ] u(p_i)`` (or ``v``), with
``Gamma`` built from gamma matrices, ``\\sigma^{\\mu\\nu} = (i/2)[\\gamma^\\mu, \\gamma^\\nu]``, slashed momenta,
components ``p^\\mu`` and contractions ``q_\\nu`` of declared momenta and of the user's own linear combinations
(``q = p_f - p_i``), and numbers and declared scalars. Nothing here proposes an answer: the stated identity is checked
with explicit on-shell spinors (exact rational momenta, the spanning set of columns of ``c p-slash + sign m``), every
spin pair and every value of each free index, at 40 digits with a confirmation at 80.
"""

from __future__ import annotations

import itertools
import random
import re
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

import mpmath as mp
import numpy as np
import sympy as sp

from ..field_report import FieldToolCheck, FieldToolRow
from ..models import Status
from ..notation.models import InputCode
from ..quantum.common import Outcome
from . import exactmat
from .conventions import Convention, need_conventions, refuse_missing, refuse_q
from .notation import GREEK_RE

Mat = Any
EQUAL_TOL = mp.mpf("1e-30")
FAIL_TOL = mp.mpf("1e-12")
POINTS = 3

_IDX = rf"\\?(?:{GREEK_RE})|[0-3]"
_NAME = r"[A-Za-z][A-Za-z0-9]*(?:_\{[A-Za-z0-9]+\}|_[A-Za-z0-9]+)?'?"
_TOKEN = re.compile(
    "|".join(
        [
            r"(?P<ws>(?:\s|\\,|\;|\\!|\\ |\\quad)+)",
            r"(?P<open>\\left\s*[\(\[]|[\(\[])",
            r"(?P<close>\\right\s*[\)\]]|[\)\]])",
            rf"(?P<barspin>\\(?:bar|overline)\s*\{{?\s*(?P<bk>[uv])\s*\}}?\s*\(\s*(?P<bn>{_NAME})\s*\))",
            rf"(?P<spin>(?P<sk>[uv])\s*\(\s*(?P<sn>{_NAME})\s*\))",
            r"(?P<g5>\\?gamma\s*[\^_]\s*(?:\{\s*5\s*\}|5)|\\?gamma5)",
            rf"(?P<gam>\\?gamma\s*(?P<gpos>[\^_])\s*(?:\{{\s*(?P<gi1>{_IDX})\s*\}}|(?P<gi2>{_IDX})))",
            rf"(?P<sigma>\\sigma\s*\^\s*\{{\s*(?P<s1>{_IDX})\s*(?P<s2>{_IDX})\s*\}})",
            rf"(?P<slash>\\(?:slashed|not)\s*\{{\s*(?P<sn1>{_NAME})\s*\}}|\\slashed\s+(?P<sn2>[A-Za-z]))",
            r"(?P<frac>\\frac)",
            r"(?P<lbr>\{)",
            r"(?P<rbr>\})",
            rf"(?P<vec>(?P<vn>{_NAME})\s*(?P<vpos>[\^_])\s*(?:\{{\s*(?P<vi1>{_IDX})\s*\}}|(?P<vi2>{_IDX})))",
            rf"(?P<post>(?P<ppos>[\^_])\s*(?:\{{\s*(?P<pi1>{_IDX})\s*\}}|(?P<pi2>{_IDX})))",
            r"(?P<num>\d+(?:\.\d+)?)",
            r"(?P<mul>\\cdot|\*)",
            r"(?P<plus>\+)",
            r"(?P<minus>-)",
            rf"(?P<name>{_NAME})",
        ]
    )
)
_KINDS = [
    "ws",
    "open",
    "close",
    "barspin",
    "spin",
    "g5",
    "gam",
    "sigma",
    "slash",
    "frac",
    "lbr",
    "rbr",
    "vec",
    "post",
    "num",
    "mul",
    "plus",
    "minus",
    "name",
]


def _unread(what: str) -> Exception:
    return refuse_q(
        "bilinear_notation_unread",
        f"cannot read '{what}' in the bilinear; read are \\bar{{u}}(p_f) [ ... ] u(p_i) (or v), \\gamma^\\mu, "
        r"\gamma^0..\gamma^3, \gamma^5, \sigma^{\mu\nu}, \slashed{q}, q^\mu, q_\nu, \frac{a}{b}, numbers, declared "
        "scalars, i, + - and parentheses or brackets; a primed name is written p_f or p_prime",
        Status.PARSE_ERROR,
        code=InputCode.GAMMA_NOTATION_UNREAD,
        field="expression",
        symbols=[what[:40]],
        recoverable=True,
    )


def canon(raw: str) -> str:
    raw = raw.strip()
    prime = raw.endswith("'")
    raw = raw.rstrip("'")
    m = re.fullmatch(r"([A-Za-z][A-Za-z0-9]*)(?:_\{([A-Za-z0-9]+)\}|_([A-Za-z0-9]+))?", raw)
    out = raw
    if m:
        sub = m.group(2) or m.group(3)
        out = m.group(1) + (f"_{sub}" if sub else "")
    return out + ("_prime" if prime else "")


# ------------------------------------------------------------------------------------------ evaluation context


@dataclass
class Ctx:
    gam: list[Mat]
    g5: Mat
    eta: list[int]
    mom: dict[str, list[mp.mpf]]
    scal: dict[sp.Symbol, Fraction]
    assign: dict[str, int] = field(default_factory=dict)

    def lower(self, idx: int, pos: str) -> int:
        return self.eta[idx] if pos == "d" else 1


def _scalar_mat(z: Any) -> Mat:
    return z * exactmat.eye()


def _idx_of(label: str, ctx: Ctx) -> int:
    return int(label) if label.isdigit() else ctx.assign[label]


Occ = tuple[str, str]  # (label, position) of an index that is not a fixed number


class Node:
    def occ(self) -> list[Occ]:
        return []

    def ev(self, ctx: Ctx) -> Mat:
        raise NotImplementedError

    def is_scalar(self) -> bool:
        return False


def _lab(raw: str) -> str:
    return raw.lstrip("\\")


@dataclass
class Num(Node):
    value: sp.Expr

    def is_scalar(self) -> bool:
        return True

    def ev(self, ctx: Ctx) -> Mat:
        v = sp.N(
            self.value.subs(
                {k: sp.Rational(x.numerator, x.denominator) for k, x in ctx.scal.items()}
            ),
            mp.mp.dps + 5,
        )
        re_, im_ = v.as_real_imag()
        return _scalar_mat(mp.mpc(mp.mpf(str(re_)), mp.mpf(str(im_))))


@dataclass
class Gam(Node):
    label: str
    pos: str

    def occ(self) -> list[Occ]:
        return [] if self.label.isdigit() else [(self.label, self.pos)]

    def ev(self, ctx: Ctx) -> Mat:
        i = _idx_of(self.label, ctx)
        return ctx.lower(i, self.pos) * ctx.gam[i]


@dataclass
class G5(Node):
    def ev(self, ctx: Ctx) -> Mat:
        return ctx.g5


@dataclass
class Sigma(Node):
    a: str
    b: str

    def occ(self) -> list[Occ]:
        return [(x, "u") for x in (self.a, self.b) if not x.isdigit()]

    def ev(self, ctx: Ctx) -> Mat:
        ga, gb = ctx.gam[_idx_of(self.a, ctx)], ctx.gam[_idx_of(self.b, ctx)]
        return mp.mpc(0, mp.mpf(1) / 2) * (ga @ gb - gb @ ga)


@dataclass
class Slash(Node):
    name: str

    def ev(self, ctx: Ctx) -> Mat:
        return exactmat.slash(ctx.gam, ctx.eta, ctx.mom[self.name])


@dataclass
class Comp(Node):
    """A component of a momentum (name) or of a vector-valued group."""

    source: Any  # str or Group
    label: str
    pos: str

    def occ(self) -> list[Occ]:
        return [] if self.label.isdigit() else [(self.label, self.pos)]

    def is_scalar(self) -> bool:
        return True

    def ev(self, ctx: Ctx) -> Mat:
        i = _idx_of(self.label, ctx)
        val = ctx.mom[self.source][i] if isinstance(self.source, str) else self.source.vec(ctx)[i]
        return _scalar_mat(ctx.lower(i, self.pos) * val)


@dataclass
class VecAtom(Node):
    name: str

    def ev(self, ctx: Ctx) -> Mat:
        raise refuse_q(
            "momentum_without_index",
            f"the momentum '{self.name}' is used with no index: write \\slashed{{{self.name}}} or "
            f"{self.name}^\\mu (a vector is only read with an index)",
            Status.PARSE_ERROR,
            code=InputCode.GAMMA_NOTATION_UNREAD,
            field="expression",
            symbols=[self.name],
            recoverable=True,
        )


@dataclass
class Frac(Node):
    num: Group
    den: Group

    def occ(self) -> list[Occ]:
        return self.num.occ()

    def is_scalar(self) -> bool:
        return self.num.is_scalar()

    def ev(self, ctx: Ctx) -> Mat:
        d = self.den.ev(ctx)
        d0 = d[0, 0]
        for i in range(4):
            for j in range(4):
                if (i == j and abs(d[i, j] - d0) > 0) or (i != j and abs(d[i, j]) > 0):
                    raise refuse_q(
                        "fraction_denominator_not_scalar",
                        "the denominator of a fraction must be a number or a scalar",
                        Status.PARSE_ERROR,
                    )
        return self.num.ev(ctx) * (1 / d0)


@dataclass
class Term(Node):
    factors: list[Node]
    summed: list[str] = field(default_factory=list)
    free: list[Occ] = field(default_factory=list)

    def build(self) -> None:
        occs: list[Occ] = []
        for f in self.factors:
            occs += f.occ()
        by: dict[str, list[str]] = {}
        for lab, pos in occs:
            by.setdefault(lab, []).append(pos)
        for lab, poss in by.items():
            if len(poss) == 1:
                self.free.append((lab, poss[0]))
            elif len(poss) == 2 and sorted(poss) == ["d", "u"]:
                self.summed.append(lab)
            else:
                raise refuse_q(
                    "index_structure",
                    f"the index '{lab}' must be free (once) or summed (once upper, once lower)",
                    Status.PARSE_ERROR,
                    code=InputCode.INDEX_POSITION,
                    field="expression",
                    symbols=[lab],
                )
        self.free.sort()
        self.summed.sort()

    def occ(self) -> list[Occ]:
        return list(self.free)

    def vector_atoms(self) -> list[VecAtom]:
        return [f for f in self.factors if isinstance(f, VecAtom)]

    def is_scalar(self) -> bool:
        return all(f.is_scalar() for f in self.factors)

    def vec(self, ctx: Ctx) -> list[mp.mpc]:
        atoms = self.vector_atoms()
        coef = exactmat.eye()
        for f in self.factors:
            if not isinstance(f, VecAtom):
                coef = coef @ f.ev(ctx)
        base = ctx.mom[atoms[0].name]
        return [coef[0, 0] * x for x in base]

    def ev(self, ctx: Ctx) -> Mat:
        total = exactmat.zeros()
        for vals in itertools.product(range(4), repeat=len(self.summed)):
            saved = dict(ctx.assign)
            ctx.assign.update(dict(zip(self.summed, vals, strict=True)))
            m = exactmat.eye()
            for f in self.factors:
                m = m @ f.ev(ctx)
            ctx.assign.clear()
            ctx.assign.update(saved)
            total = total + m
        return total


@dataclass
class Group(Node):
    terms: list[Term]
    free: list[Occ] = field(default_factory=list)

    def build(self) -> None:
        sets = {tuple(t.free) for t in self.terms}
        if len(sets) > 1:
            raise refuse_q(
                "free_indices_differ",
                "the terms of a sum do not have the same free indices",
                Status.PARSE_ERROR,
                code=InputCode.INDEX_POSITION,
                field="expression",
            )
        self.free = list(next(iter(sets))) if sets else []

    def occ(self) -> list[Occ]:
        return list(self.free)

    def is_scalar(self) -> bool:
        return all(t.is_scalar() for t in self.terms)

    def is_vector(self) -> bool:
        return all(
            len(t.vector_atoms()) == 1
            and all(f.is_scalar() for f in t.factors if not isinstance(f, VecAtom))
            for t in self.terms
        )

    def vec(self, ctx: Ctx) -> list[mp.mpc]:
        out = [mp.mpc(0)] * 4
        for t in self.terms:
            out = [a + b for a, b in zip(out, t.vec(ctx), strict=True)]
        return out

    def ev(self, ctx: Ctx) -> Mat:
        total = exactmat.zeros()
        for t in self.terms:
            total = total + t.ev(ctx)
        return total


# ------------------------------------------------------------------------------------------ parser


@dataclass
class Marker(Node):
    kind: str  # "bar" or "spin"
    spinor: str  # u or v
    name: str


class _Parser:
    def __init__(self, text: str, names: set[str], scalars: dict[str, sp.Symbol]) -> None:
        self.names = names
        self.scalars = scalars
        self.toks: list[tuple[str, str, dict[str, str | None]]] = []
        pos = 0
        while pos < len(text):
            m = _TOKEN.match(text, pos)
            if not m or m.end() == pos:
                raise _unread(text[pos : pos + 12])
            kind = next(k for k in _KINDS if m.group(k) is not None)
            if kind != "ws":
                self.toks.append((kind, m.group(0), m.groupdict()))
            pos = m.end()
        self.i = 0

    def peek(self) -> str | None:
        return self.toks[self.i][0] if self.i < len(self.toks) else None

    def group(self, top: bool = False) -> Group:
        terms = []
        sign = 1
        if self.peek() == "minus":
            self.i += 1
            sign = -1
        elif self.peek() == "plus":
            self.i += 1
        terms.append(self.term(sign, top))
        while self.peek() in ("plus", "minus"):
            s = 1 if self.peek() == "plus" else -1
            self.i += 1
            terms.append(self.term(s, top))
        g = Group(terms)
        g.build()
        return g

    def term(self, sign: int, top: bool) -> Term:
        factors: list[Node] = [Num(sp.Integer(sign))] if sign < 0 else []
        while self.peek() not in (None, "plus", "minus", "close", "rbr"):
            if self.peek() == "mul":
                self.i += 1
                continue
            factors.append(self.factor())
        if not factors:
            raise _unread("empty term")
        if not top and any(isinstance(f, Marker) for f in factors):
            raise refuse_q(
                "bilinear_marker_inside",
                r"\bar{u}(...) and u(...) go outside the bracket of each term: \bar{u}(p_f) [ ... ] u(p_i)",
                Status.PARSE_ERROR,
                code=InputCode.GAMMA_NOTATION_UNREAD,
                field="expression",
            )
        t = Term(factors)
        if top:
            return t  # markers are stripped by the caller, which then builds the term
        t.build()
        return t

    def factor(self) -> Node:
        kind, raw, g = self.toks[self.i]
        self.i += 1
        if kind == "open":
            inner = self.group()
            if self.peek() != "close":
                raise _unread("unbalanced bracket")
            self.i += 1
            if self.peek() == "post":
                _, _praw, pg = self.toks[self.i]
                self.i += 1
                if not inner.is_vector():
                    raise _unread("an index after a bracket that is not a momentum")
                return Comp(
                    inner,
                    _lab(pg.get("pi1") or pg.get("pi2") or ""),
                    "u" if pg["ppos"] == "^" else "d",
                )
            return inner
        if kind == "frac":
            if self.peek() != "lbr":
                raise _unread(r"\frac")
            self.i += 1
            num = self.group()
            if self.peek() != "rbr":
                raise _unread(r"\frac numerator")
            self.i += 1
            if self.peek() != "lbr":
                raise _unread(r"\frac")
            self.i += 1
            den = self.group()
            if self.peek() != "rbr":
                raise _unread(r"\frac denominator")
            self.i += 1
            if den.free:
                raise _unread("an index in a denominator")
            return Frac(num, den)
        if kind == "barspin":
            return Marker("bar", g["bk"] or "u", canon(g["bn"] or ""))
        if kind == "spin":
            return Marker("spin", g["sk"] or "u", canon(g["sn"] or ""))
        if kind == "g5":
            return G5()
        if kind == "gam":
            return Gam(_lab(g.get("gi1") or g.get("gi2") or ""), "u" if g["gpos"] == "^" else "d")
        if kind == "sigma":
            return Sigma(_lab(g["s1"] or ""), _lab(g["s2"] or ""))
        if kind == "slash":
            name = canon(g.get("sn1") or g.get("sn2") or "")
            if name not in self.names:
                raise self._undeclared(name)
            return Slash(name)
        if kind == "vec":
            name = canon(g["vn"] or "")
            if name not in self.names:
                raise self._undeclared(name)
            return Comp(
                name, _lab(g.get("vi1") or g.get("vi2") or ""), "u" if g["vpos"] == "^" else "d"
            )
        if kind == "num":
            return Num(sp.Rational(raw))
        if kind == "name":
            n = canon(raw)
            if n == "i":
                return Num(sp.I)
            if n in self.scalars:
                return Num(self.scalars[n])
            if n in self.names:
                return VecAtom(n)
            if re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", n):
                raise refuse_q(
                    "undeclared_scalar",
                    f"'{n}' is not declared: a mass or coupling goes in `scalars` (and the mass of the "
                    f"spinors is named in `electron_mass`, for example scalars ['{n}'] and "
                    f"electron_mass '{n}'); a momentum goes in `momenta`",
                    Status.PARSE_ERROR,
                    code=InputCode.UNDECLARED_SYMBOL,
                    field="scalars",
                    symbols=[n],
                    recoverable=True,
                )
            raise _unread(raw)
        raise _unread(raw)

    def _undeclared(self, name: str) -> Exception:
        return refuse_q(
            "undeclared_momentum",
            f"the momentum '{name}' is not declared; list it in `momenta` or define it in `definitions`",
            Status.PARSE_ERROR,
            code=InputCode.UNDECLARED_DEPENDENT,
            field="momenta",
            symbols=[name],
            suggestions=sorted(self.names),
            recoverable=True,
        )


@dataclass
class Side:
    group: Group
    bar: tuple[str, str]  # (spinor kind, momentum name)
    spin: tuple[str, str]


def parse_side(text: str, names: set[str], scalars: dict[str, sp.Symbol], field_name: str) -> Side:
    p = _Parser(text, names, scalars)
    top = p.group(top=True)
    if p.i != len(p.toks):
        raise _unread(p.toks[p.i][1])
    bars: set[tuple[str, str]] = set()
    spins: set[tuple[str, str]] = set()
    for t in top.terms:
        f = t.factors
        if len(f) < 3 or not (
            isinstance(f[0], Marker)
            and f[0].kind == "bar"
            and isinstance(f[-1], Marker)
            and f[-1].kind == "spin"
        ):
            raise refuse_q(
                "bilinear_not_wrapped",
                f"every term of `{field_name}` must be a bilinear \\bar{{u}}(p_f) [ Gamma ] u(p_i) (or with v): "
                "the two spinors name the momenta and the kind",
                Status.PARSE_ERROR,
                code=InputCode.GAMMA_NOTATION_UNREAD,
                field=field_name,
                recoverable=True,
            )
        bars.add((f[0].spinor, f[0].name))
        spins.add((f[-1].spinor, f[-1].name))
        t.factors = f[1:-1]
        if any(isinstance(x, Marker) for x in t.factors):
            raise _unread("spinor in the middle of a term")
        t.build()
    top.build()
    if len(bars) != 1 or len(spins) != 1:
        raise refuse_q(
            "bilinear_spinors_differ",
            "every term must use the same spinors \\bar{u}(p_f) ... u(p_i)",
            Status.PARSE_ERROR,
            field=field_name,
        )
    return Side(top, next(iter(bars)), next(iter(spins)))


# ------------------------------------------------------------------------------------------ definitions


def parse_definitions(defs: list[str], base: set[str]) -> dict[str, dict[str, Fraction]]:
    """``q = p_f - p_i`` -> {"q": {"p_f": 1, "p_i": -1}}; later definitions may use earlier ones."""
    out: dict[str, dict[str, Fraction]] = {}
    known = {n: {n: Fraction(1)} for n in base}
    for d in defs:
        if d.count("=") != 1:
            raise refuse_q(
                "definition_unreadable", f"'{d}' is not name = combination", Status.PARSE_ERROR
            )
        lhs, rhs = (x.strip() for x in d.split("="))
        name = canon(lhs)
        if name in known or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name):
            raise refuse_q(
                "definition_name",
                f"'{lhs}' is already a declared name or not a plain name",
                Status.PARSE_ERROR,
            )
        combo: dict[str, Fraction] = {}
        pos = 0
        rhs = rhs.replace(" ", "")
        pat = re.compile(rf"([+-]?)(\d+(?:/\d+)?)?\*?({_NAME})?")
        while pos < len(rhs):
            m = pat.match(rhs, pos)
            if not m or m.end() == pos or (m.group(2) is None and m.group(3) is None):
                raise refuse_q(
                    "definition_unreadable",
                    f"cannot read the combination '{rhs}' (sums of declared momenta with rational coefficients)",
                    Status.PARSE_ERROR,
                )
            sign = -1 if m.group(1) == "-" else 1
            coef = Fraction(m.group(2)) if m.group(2) else Fraction(1)
            if m.group(3) is None:
                raise refuse_q(
                    "definition_unreadable",
                    f"'{rhs}': a number without a momentum",
                    Status.PARSE_ERROR,
                )
            ref = canon(m.group(3))
            if ref not in known:
                raise refuse_q(
                    "definition_unreadable",
                    f"'{ref}' in a definition is not a declared momentum",
                    Status.PARSE_ERROR,
                    code=InputCode.UNDECLARED_DEPENDENT,
                    field="definitions",
                    symbols=[ref],
                    recoverable=True,
                )
            for k, v in known[ref].items():
                combo[k] = combo.get(k, Fraction(0)) + sign * coef * v
            pos = m.end()
        known[name] = combo
        out[name] = combo
    return out


# ------------------------------------------------------------------------------------------ the action


def _projectors(
    gam: list[Mat], eta: list[int], c: int, p: list[mp.mpf], m: mp.mpf, sign: int
) -> tuple[Mat, Mat]:
    """Spanning sets: columns of U = c p-slash + sign m (solutions of (c p-slash - sign m) w = 0) and the bars."""
    ps = exactmat.slash(gam, eta, p)
    u = c * ps + sign * m * exactmat.eye()
    ubar = u.conj().T @ gam[0]
    return u, ubar


def _bilinear_diff(
    left: Side,
    right: Side,
    ctx: Ctx,
    names: tuple[str, str],
    masses: tuple[mp.mpf, mp.mpf],
    sign: int,
    c: int,
    free: dict[str, int],
) -> tuple[mp.mpf, mp.mpf, int, int]:
    ctx.assign.clear()
    ctx.assign.update(free)
    ml = left.group.ev(ctx)
    mr = right.group.ev(ctx)
    u, _ = _projectors(ctx.gam, ctx.eta, c, ctx.mom[names[1]], masses[1], sign)
    _, ub = _projectors(ctx.gam, ctx.eta, c, ctx.mom[names[0]], masses[0], sign)
    bl, br = ub @ ml @ u, ub @ mr @ u
    n = exactmat.max_abs(ub) * exactmat.max_abs(u)
    diff = bl - br
    worst = max(((abs(diff[a, b]), a, b) for a in range(4) for b in range(4)), key=lambda t: t[0])
    return worst[0], max(n, mp.mpf("1e-300")), worst[1], worst[2]


def bilinear(args: Any) -> Outcome:
    missing = [
        n
        for n, v in (
            ("signature", args.signature),
            ("clifford", args.clifford),
            ("expression", args.expression),
            ("other", args.other),
            ("electron_mass", args.electron_mass),
        )
        if v is None
    ]
    if not args.momenta:
        missing.append("momenta")
    if missing:
        raise refuse_missing(
            "bilinear",
            missing,
            detail="the stated identity expression = other with spinors \\bar{u}(p_f)...u(p_i), the declared momenta "
            "and the mass of the initial spinor (`electron_mass`; `muon_mass` for a different final mass)",
            suggestions={"signature": ["+---", "-+++"], "clifford": ["+", "-"]},
        )
    conv: Convention = need_conventions(args.signature, args.clifford)
    if conv.kappa != 1:
        raise refuse_q(
            "clifford_signature_combination",
            "spinor bilinears are implemented where p-slash squared is +m^2 on shell, i.e. +--- with "
            "{gamma,gamma}=+2g or -+++ with {gamma,gamma}=-2g",
            Status.UNSUPPORTED,
        )
    from .dirac_algebra import _scalars  # the same reserved-name rule as the other actions

    sc = _scalars(args.scalars)
    declared = {canon(m) for m in args.momenta}
    defs = parse_definitions(list(args.definitions), declared)
    names = declared | set(defs)
    left = parse_side(args.expression, names, sc, "expression")
    right = parse_side(args.other, names, sc, "other")
    if left.bar != right.bar or left.spin != right.spin:
        raise refuse_q(
            "bilinear_spinors_differ",
            "both sides must use the same spinors \\bar{u}(p_f) ... u(p_i)",
            Status.PARSE_ERROR,
        )
    kind_b, pf = left.bar
    kind_s, pi = left.spin
    if kind_b != kind_s:
        raise refuse_q(
            "bilinear_spinor_kind",
            "\\bar{u} goes with u and \\bar{v} with v (mixed bilinears are not read)",
            Status.UNSUPPORTED,
        )
    for nm in (pf, pi):
        if nm not in declared:
            raise refuse_q(
                "undeclared_momentum",
                f"the spinor momentum '{nm}' must be a declared momentum, not a combination",
                Status.PARSE_ERROR,
                code=InputCode.UNDECLARED_DEPENDENT,
                field="momenta",
                symbols=[nm],
                recoverable=True,
            )
    if pf == pi:
        raise refuse_q(
            "bilinear_same_momentum",
            "the two spinors need different momenta (a forward matrix element has no q)",
            Status.UNSUPPORTED,
        )
    mass_names = [args.electron_mass] + ([args.muon_mass] if args.muon_mass else [])
    for mn in mass_names:
        if mn not in sc:
            raise refuse_q(
                "undeclared_scalar",
                f"the mass '{mn}' is not in scalars; declare it",
                Status.PARSE_ERROR,
                code=InputCode.UNDECLARED_SYMBOL,
                field="electron_mass",
                symbols=[mn],
                recoverable=True,
            )
    fl = {x[0] for x in left.group.free}
    fr = {x[0] for x in right.group.free}
    if fl != fr:
        raise refuse_q(
            "free_indices_differ",
            "the two sides have different free indices",
            Status.PARSE_ERROR,
            code=InputCode.INDEX_POSITION,
            field="other",
            symbols=sorted(fl ^ fr),
        )
    if any(pos != "u" for _, pos in left.group.free):
        raise refuse_q(
            "free_index_lower",
            "write free indices upper",
            Status.PARSE_ERROR,
            code=InputCode.INDEX_POSITION,
        )
    free_names = sorted(fl)
    sign = 1 if kind_s == "u" else -1
    mi_name, mf_name = args.electron_mass, args.muon_mass or args.electron_mass
    out = Outcome(exact=False)
    seen = 0
    witness: dict[str, Any] | None = None
    first: dict[str, Any] | None = None
    eta = [conv.sigma * (1 if mu == 0 else -1) for mu in range(4)]
    for rep in exactmat.REPS:
        gam = exactmat.gamma_mats(conv, rep)
        g5 = exactmat.gamma5_mat(gam)
        for k in range(POINTS):
            rng = random.Random(500 * k + (11 if rep == "weyl" else 5))  # noqa: S311
            vals = {s: exactmat.rational_value(rng) for s in sc.values()}
            mi, mf = vals[sc[mi_name]], vals[sc[mf_name]]
            pvec = {pi: exactmat.onshell_momentum(rng, mi), pf: exactmat.onshell_momentum(rng, mf)}
            for free_vals in itertools.product(range(4), repeat=len(free_names)):
                free = dict(zip(free_names, free_vals, strict=True))
                d40, n40, a, b = _eval_point(
                    left,
                    right,
                    gam,
                    g5,
                    eta,
                    conv.c,
                    sign,
                    pvec,
                    defs,
                    vals,
                    sc,
                    (pf, pi),
                    (mf, mi),
                    free,
                    40,
                )
                seen += 1
                ctxinfo = {
                    "rep": rep,
                    "free": free,
                    "p": pvec,
                    "vals": vals,
                    "spins": (a, b),
                    "m": (mf, mi),
                }
                if first is None:
                    first = ctxinfo
                if d40 > EQUAL_TOL * n40:
                    witness = {**ctxinfo, "d": d40, "n": n40}
                    break
            if witness:
                break
        if witness:
            break
    if witness is None:
        if first is None:  # pragma: no cover
            raise RuntimeError("no first point")
        gam = exactmat.gamma_mats(conv, "dirac")
        d80, n80, _, _ = _eval_point(
            left,
            right,
            gam,
            exactmat.gamma5_mat(gam),
            eta,
            conv.c,
            sign,
            first["p"],
            defs,
            first["vals"],
            sc,
            (pf, pi),
            first["m"],
            {n: 0 for n in free_names},
            80,
        )
        out.rows.append(
            FieldToolRow(
                label="Verdict",
                latex=r"\text{the identity holds for every spin pair at the points checked}",
                condition="explicit on-shell spinors; evidence at these points, not a proof for all momenta",
            )
        )
        out.checks.append(
            FieldToolCheck(
                name=(
                    f"numerical: both sides as explicit spinor bilinears, {seen} (representation, momenta, free-index) "
                    "points with exact rational on-shell momenta, all 16 pairs of spinors from the spanning set "
                    "(columns of c p-slash + m); the sides agree to 40 digits and the first point at 80"
                ),
                passed=d80 <= mp.mpf("1e-70") * n80,
            )
        )
        out.message = (
            "holds: the stated bilinear identity agrees on every spin pair at every point checked."
        )
    else:
        gam = exactmat.gamma_mats(conv, witness["rep"])
        d80, n80, _, _ = _eval_point(
            left,
            right,
            gam,
            exactmat.gamma5_mat(gam),
            eta,
            conv.c,
            sign,
            witness["p"],
            defs,
            witness["vals"],
            sc,
            (pf, pi),
            witness["m"],
            witness["free"],
            80,
        )
        confirmed = witness["d"] > FAIL_TOL * witness["n"] and d80 > FAIL_TOL * n80
        fv = ", ".join(f"{k} = {v}" for k, v in witness["free"].items()) or "no free index"
        mom_tex = r",\quad ".join(
            f"{canon_tex(n)} = {exactmat.vec_latex(v)}" for n, v in witness["p"].items()
        )
        out.rows.append(
            FieldToolRow(
                label="Verdict",
                latex=r"\text{the identity does not hold}",
                condition="a witness is below",
            )
        )
        out.rows.append(
            FieldToolRow(
                label="Witness",
                latex=r"\text{"
                + f"{witness['rep']} representation, {fv}, spinor columns {witness['spins'][0]} and {witness['spins'][1]}"
                + r"},\quad "
                + mom_tex,
                condition=f"the two sides differ by {float(d80 / n80):.2e} of the size of the spinors",
            )
        )
        out.checks.append(
            FieldToolCheck(
                name="numerical: the sides differ by a large amount at 40 and again at 80 digits (a confirmed disagreement, not rounding)",
                passed=confirmed,
            )
        )
        out.message = "fails: the stated identity is false at the witness shown."
    out.conditions.append(
        f"Spinors satisfy (c p-slash - {'' if sign == 1 else '-'}m) w = 0 with c = {'+1' if conv.c == 1 else '-1'}; "
        "sigma^{mu nu} = (i/2)[gamma^mu, gamma^nu]; gamma5 = i gamma^0 gamma^1 gamma^2 gamma^3; "
        f"metric {conv.signature}; a bilinear is \\bar{{w}}(p_f) Gamma w(p_i) with \\bar{{w}} = w^dagger gamma^0."
    )
    return out


def canon_tex(name: str) -> str:
    return name.replace("_prime", "'").replace("_", "_")


def _eval_point(
    left: Side,
    right: Side,
    gam: list[Mat],
    g5: Mat,
    eta: list[int],
    c: int,
    sign: int,
    pvec: dict[str, list[Fraction]],
    defs: dict[str, dict[str, Fraction]],
    vals: dict[sp.Symbol, Fraction],
    sc: dict[str, sp.Symbol],
    names: tuple[str, str],
    masses: tuple[Fraction, Fraction],
    free: dict[str, int],
    dps: int,
) -> tuple[mp.mpf, mp.mpf, int, int]:
    with mp.workdps(dps):
        mom = {n: [exactmat.frac_mp(x) for x in v] for n, v in pvec.items()}
        for name, combo in defs.items():
            mom[name] = [
                sum(
                    (exactmat.frac_mp(coef) * mom[ref][mu] for ref, coef in combo.items()),
                    mp.mpf(0),
                )
                for mu in range(4)
            ]
        ctx = Ctx(gam, g5, eta, mom, dict(vals))
        mf, mi = (exactmat.frac_mp(x) for x in masses)
        return _bilinear_diff(left, right, ctx, names, (mf, mi), sign, c, free)


__all__ = ["bilinear", "np"]
