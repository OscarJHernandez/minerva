"""Spin and isospin of two nucleons: explicit 16 x 16 operators, an operator-identity reader and partial-wave values.

The two-nucleon space is (spin 1 x spin 2) x (isospin 1 x isospin 2), 16 dimensional. An identity between operators
built from sigma_1, sigma_2, tau_1, tau_2 and momentum vectors is decided by exact matrix algebra over symbolic vector
components (a proof: every entry of the difference is an exact zero) and, independently, by floating-point matrices in a
randomly rotated Pauli representation at random vectors. The partial-wave values of sigma.sigma, tau.tau, L.S and S_12 come
from their closed formulas and, independently, from explicit states built with Clebsch-Gordan coefficients, explicit
angular-momentum matrices and an angular quadrature of S_12(r).
"""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from typing import Any

import numpy as np
import sympy as sp
from scipy.special import roots_legendre, sph_harm_y
from sympy.physics.quantum.cg import CG

from ...field_report import FieldToolCheck, FieldToolRow
from ...latexprint import to_latex
from ...models import Status
from ...notation.models import InputCode
from ...quantum.common import Outcome
from ..conventions import refuse_q
from .report import gap_label

NP = np.ndarray

# ---------------------------------------------------------------------------------------------------------------- basis
_PAULI = (
    sp.Matrix([[1, 0], [0, 1]]),
    sp.Matrix([[0, 1], [1, 0]]),
    sp.Matrix([[0, -sp.I], [sp.I, 0]]),
    sp.Matrix([[1, 0], [0, -1]]),
)


def kron(*ms: sp.Matrix) -> sp.Matrix:
    out = ms[0]
    for m in ms[1:]:
        out = sp.kronecker_product(out, m)
    return out


@cache
def single(kind: str, i: int) -> sp.Matrix:
    """A one-nucleon operator on spin (x) isospin (4 x 4): kind 'sigma' or 'tau', component i in 0..3 (0: unit)."""
    if kind == "sigma":
        return kron(_PAULI[i], _PAULI[0])
    return kron(_PAULI[0], _PAULI[i])


@cache
def two(kind: str, nucleon: int, i: int) -> sp.Matrix:
    """A two-nucleon operator (16 x 16): sigma or tau of nucleon 1 or 2, component 1..3."""
    one = single(kind, i)
    eye = sp.eye(4)
    return kron(one, eye) if nucleon == 1 else kron(eye, one)


def _numeric_reps(seed: int) -> dict[tuple[str, int], list[NP]]:
    """Pauli matrices of each of the four spaces in a random unitary frame: U sigma_i U^dagger (the algebra is the
    same, so an identity must hold in it; nothing is shared with the exact route but the reading of the input)."""
    rng = np.random.default_rng(seed)
    base = [
        np.array([[0, 1], [1, 0]], complex),
        np.array([[0, -1j], [1j, 0]]),
        np.array([[1, 0], [0, -1]], complex),
    ]
    out: dict[tuple[str, int], list[NP]] = {}
    eye2 = np.eye(2)
    for pos, key in enumerate((("sigma", 1), ("sigma", 2), ("tau", 1), ("tau", 2))):
        z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
        u, _ = np.linalg.qr(z)
        mats = []
        for p in base:
            local = u @ p @ u.conj().T
            factors = [eye2, eye2, eye2, eye2]
            # space order: spin1, spin2, iso1, iso2 (a different tensor order from the exact route on purpose)
            factors[pos] = local
            full: Any = factors[0]
            for f in factors[1:]:
                full = np.kron(full, f)
            mats.append(full)
        out[key] = mats
    return out


# ------------------------------------------------------------------------------------------------------- the reader
@dataclass(frozen=True)
class Node:
    op: str  # 'sigma','tau','vec','num','sym','dot','cross','mul','add','neg','pow','s12','frac','unit'
    args: tuple[Any, ...] = ()


_TOK = re.compile(
    r"\s+|(?P<num>\d+(?:\.\d+)?)|(?P<cmd>\\[A-Za-z]+)|(?P<name>[A-Za-z](?:')?)|(?P<sym>[_^{}()+\-*/,\[\]|'])"
)
_WRAPPERS = ("boldsymbol", "vec", "mathbf", "bm", "mathbold", "pmb")
_DROP = {
    "left",
    "right",
    "big",
    "Big",
    "bigl",
    "bigr",
    "Bigl",
    "Bigr",
    ",",
    ";",
    "!",
    "quad",
    "qquad",
}


def _clean(text: str) -> str:
    t = text.replace("\\,", " ").replace("\\;", " ").replace("\\!", "").replace("\\ ", " ")
    for w in _WRAPPERS:
        t = re.sub(r"\\" + w + r"\s*\{\s*(\\?[A-Za-z]+'?)\s*\}", r"\1", t)
        t = re.sub(r"\\" + w + r"\s*(\\[A-Za-z]+)", r"\1", t)
    t = re.sub(r"\\(left|right|bigl|bigr|Bigl|Bigr|big|Big)\b", "", t)
    t = t.replace("\\{", "(").replace("\\}", ")")
    return t


class _Reader:
    """Recursive descent over a small closed grammar; an unknown command or name is refused, never guessed."""

    def __init__(self, text: str, vectors: set[str], scalars: set[str]) -> None:
        self.src = _clean(text)
        self.vectors = vectors
        self.scalars = scalars
        self.toks = self._tokenize(self.src)
        self.i = 0

    def _tokenize(self, s: str) -> list[str]:
        out: list[str] = []
        pos = 0
        while pos < len(s):
            m = _TOK.match(s, pos)
            if m is None:
                raise self._bad(f"the character '{s[pos]}' is not read here")
            pos = m.end()
            tok = m.group(0)
            if not tok.strip():
                continue
            if m.group("cmd") and tok[1:] in _DROP:
                continue
            out.append(tok)
        return out

    def _bad(self, why: str) -> Exception:
        return refuse_q(
            "operator_unreadable",
            f"{why}. Write operators with \\sigma_1, \\sigma_2, \\tau_1, \\tau_2, the declared vectors, \\cdot, \\times, "
            "parentheses, ^2, numbers, \\frac{}{}, declared scalars and S_{12}(\\hat{q})",
            Status.PARSE_ERROR,
            code=InputCode.SYNTAX,
            field="identity",
            recoverable=True,
        )

    def peek(self) -> str | None:
        return self.toks[self.i] if self.i < len(self.toks) else None

    def take(self, want: str | None = None) -> str:
        tok = self.peek()
        if tok is None or (want is not None and tok != want):
            raise self._bad(f"expected '{want}'" if want else "the expression ends too early")
        self.i += 1
        return tok

    def parse(self) -> Node:
        node = self.expr()
        if self.peek() is not None:
            raise self._bad(f"'{self.peek()}' is not read here")
        return node

    def expr(self) -> Node:
        terms: list[Node] = []
        sign = 1
        if self.peek() in ("+", "-"):
            sign = -1 if self.take() == "-" else 1
        t = self.term()
        terms.append(t if sign > 0 else Node("neg", (t,)))
        while self.peek() in ("+", "-"):
            sign = -1 if self.take() == "-" else 1
            t = self.term()
            terms.append(t if sign > 0 else Node("neg", (t,)))
        return terms[0] if len(terms) == 1 else Node("add", tuple(terms))

    def term(self) -> Node:
        factors = [self.binary()]
        while True:
            tok = self.peek()
            if tok in ("\\cdot", "\\times", "*", "/"):
                break
            if tok is None or tok in ("+", "-", ")", "}", "]", "|"):
                return factors[0] if len(factors) == 1 else Node("mul", tuple(factors))
            factors.append(self.binary())
        while True:
            tok = self.peek()
            if tok == "/":
                self.take()
                den = self.binary()
                factors = [
                    Node(
                        "frac",
                        (Node("mul", tuple(factors)) if len(factors) > 1 else factors[0], den),
                    )
                ]
                continue
            if tok == "*":
                self.take()
                factors.append(self.binary())
                continue
            if tok in ("\\cdot", "\\times"):
                # a dot or a cross binds its two neighbouring factors
                left = factors.pop()
                self.take()
                right = self.binary()
                factors.append(Node("dot" if tok == "\\cdot" else "cross", (left, right)))
                continue
            if tok is None or tok in ("+", "-", ")", "}", "]", "|"):
                return factors[0] if len(factors) == 1 else Node("mul", tuple(factors))
            factors.append(self.binary())

    def binary(self) -> Node:
        node = self.atom()
        while self.peek() == "^":
            self.take()
            if self.peek() == "{":
                self.take()
                exp = self.take()
                self.take("}")
            else:
                exp = self.take()
            if not exp.isdigit():
                raise self._bad("only whole-number powers are read")
            node = Node("pow", (node, int(exp)))
        return node

    def atom(self) -> Node:
        tok = self.take()
        if tok in ("(", "{", "["):
            close = {"(": ")", "{": "}", "[": "]"}[tok]
            node = self.expr()
            self.take(close)
            return node
        if tok == "|":
            node = self.expr()
            self.take("|")
            return Node("pow", (Node("abs2", (node,)), 1))
        if re.fullmatch(r"\d+(?:\.\d+)?", tok):
            return Node("num", (sp.Rational(tok),))
        if tok == "\\frac":
            self.take("{")
            num = self.expr()
            self.take("}")
            self.take("{")
            den = self.expr()
            self.take("}")
            return Node("frac", (num, den))
        if tok in ("\\sigma", "\\tau"):
            idx = self._subscript()
            if idx not in ("1", "2"):
                raise self._bad(f"{tok} needs the nucleon label _1 or _2")
            return Node(tok[1:], (int(idx),))
        if tok in ("\\mathbb", "\\mathbf", "\\mathrm"):
            self.take("{")
            inner = self.take()
            self.take("}")
            if inner == "1":
                return Node("unit")
            if inner == "i":
                return Node("num", (sp.I,))
            raise self._bad(f"{tok}{{{inner}}} is not read here")
        if tok == "\\hat":
            raise self._bad("a unit vector is read only inside S_{12}(\\hat{q})")
        if tok == "S":
            idx = self._subscript()
            if idx != "12":
                raise self._bad("S is read only as the tensor operator S_{12}")
            self.take("(")
            if self.peek() == "\\hat":
                self.take()
                if self.peek() == "{":
                    self.take()
                    name = self.take()
                    self.take("}")
                else:
                    name = self.take()
            else:
                name = self.take()
            self.take(")")
            if name not in self.vectors:
                raise self._undeclared(name)
            return Node("s12", (name,))
        if tok in self.vectors:
            return Node("vec", (tok,))
        if tok in self.scalars or tok.lstrip("\\") in self.scalars:
            return Node("sym", (tok.lstrip("\\"),))
        if tok.startswith("\\") and tok[1:] in _GREEK_SCALARS and tok[1:] in self.scalars:
            return Node("sym", (tok[1:],))
        if re.fullmatch(r"[A-Za-z]'?", tok) or (tok.startswith("\\") and tok[1:] in _GREEK_SCALARS):
            raise self._undeclared(tok)
        raise self._bad(f"'{tok}' is not read here")

    def _subscript(self) -> str:
        if self.peek() != "_":
            return ""
        self.take()
        if self.peek() == "{":
            self.take()
            parts = []
            while self.peek() != "}":
                parts.append(self.take())
            self.take("}")
            return "".join(parts)
        return self.take()

    def _undeclared(self, name: str) -> Exception:
        return refuse_q(
            "undeclared_symbol",
            f"'{name}' is neither a declared vector (`vectors`) nor a declared scalar (`scalars`)",
            Status.PARSE_ERROR,
            code=InputCode.UNDECLARED_SYMBOL,
            field="identity",
            symbols=[name],
            suggestions=["vectors", "scalars"],
            recoverable=True,
        )


_GREEK_SCALARS = {
    "alpha",
    "beta",
    "gamma",
    "lambda",
    "mu",
    "nu",
    "omega",
    "kappa",
    "xi",
    "eta",
    "zeta",
    "rho",
}


def read_operator(text: str, vectors: list[str], scalars: list[str]) -> Node:
    return _Reader(text, set(vectors), set(scalars)).parse()


def split_identity(text: str) -> tuple[str, str]:
    parts = [p for p in re.split(r"(?<![<>!\\])=", text)]
    if len(parts) != 2 or not parts[0].strip() or not parts[1].strip():
        raise refuse_q(
            "identity_not_equation",
            "the identity must be one equation 'left = right' between operators",
            Status.PARSE_ERROR,
            code=InputCode.SYNTAX,
            field="identity",
            recoverable=True,
        )
    return parts[0], parts[1]


# ------------------------------------------------------------------------------------------------------ evaluation
@dataclass
class Val:
    """A value: an operator (one matrix) or a vector of three operators; space 'spin', 'iso' or None (a c-number)."""

    comps: list[Any]  # one matrix (scalar) or three (vector)
    space: str | None

    @property
    def is_vector(self) -> bool:
        return len(self.comps) == 3


class _Backend:
    def __init__(self, exact: bool, vectors: list[str], scalars: list[str], seed: int = 0) -> None:
        self.exact = exact
        self.n = 16
        if exact:
            self.vec = {
                v: [sp.Symbol(f"{v.replace(chr(39), 'p')}_{ax}", real=True) for ax in "xyz"]
                for v in vectors
            }
            self.sca = {s: sp.Symbol(s) for s in scalars}
            self.eye: Any = sp.eye(16)
        else:
            rng = np.random.default_rng(seed + 11)
            self.vec = {v: list(rng.normal(size=3)) for v in vectors}
            self.sca = {s: complex(rng.normal(), rng.normal()) for s in scalars}
            self.eye = np.eye(16, dtype=complex)
            self.reps = _numeric_reps(seed)

    def zero(self) -> Any:
        return sp.zeros(16) if self.exact else np.zeros((16, 16), complex)

    def pauli(self, kind: str, nucleon: int) -> list[Any]:
        if self.exact:
            return [two(kind, nucleon, i) for i in (1, 2, 3)]
        return list(self.reps[(kind, nucleon)])

    def scal(self, x: Any) -> Any:
        return x * self.eye

    def matmul(self, a: Any, b: Any) -> Any:
        return a * b if self.exact else a @ b


def _bad_types(why: str) -> Exception:
    return refuse_q(
        "operator_types",
        why,
        Status.PARSE_ERROR,
        code=InputCode.SYNTAX,
        field="identity",
        recoverable=True,
    )


def evaluate(node: Node, be: _Backend) -> Val:
    op, args = node.op, node.args
    if op == "num":
        return Val([be.scal(args[0] if be.exact else complex(args[0]))], None)
    if op == "unit":
        return Val([be.eye], None)
    if op == "sym":
        return Val([be.scal(be.sca[str(args[0])])], None)
    if op == "vec":
        comps = be.vec[str(args[0])]
        return Val([be.scal(c) for c in comps], None)
    if op in ("sigma", "tau"):
        return Val(be.pauli(op, int(args[0])), "spin" if op == "sigma" else "iso")
    if op == "neg":
        v = evaluate(args[0], be)
        return Val([-c for c in v.comps], v.space)
    if op == "add":
        vals = [evaluate(a, be) for a in args]
        if len({v.is_vector for v in vals}) != 1:
            raise _bad_types("a sum adds an operator and a vector")
        out = vals[0]
        for v in vals[1:]:
            if out.is_vector and v.space != out.space and None not in (v.space, out.space):
                raise _bad_types("a sum adds a spin vector and an isospin vector")
            out = Val(
                [a + b for a, b in zip(out.comps, v.comps, strict=True)], out.space or v.space
            )
        return out
    if op == "mul":
        vals = [evaluate(a, be) for a in args]
        vecs = [v for v in vals if v.is_vector]
        if len(vecs) > 1:
            raise _bad_types("a product of two vectors needs \\cdot or \\times")
        acc: Any = be.eye
        if not vecs:
            for v in vals:
                acc = be.matmul(acc, v.comps[0])
            return Val([acc], None)
        # scalar operators times one vector: keep the order of the factors in each component
        comps = []
        for ax in range(3):
            acc = be.eye
            for v in vals:
                acc = be.matmul(acc, v.comps[ax] if v.is_vector else v.comps[0])
            comps.append(acc)
        return Val(comps, vecs[0].space)
    if op == "frac":
        num, den = (evaluate(a, be) for a in args)
        if den.is_vector or den.space is not None:
            raise _bad_types("a denominator must be a c-number")
        d = den.comps[0]
        if be.exact:
            scalar = d[0, 0]
            if sp.simplify(d - scalar * sp.eye(16)) != sp.zeros(16):
                raise _bad_types("a denominator must be a c-number (no sigma or tau)")
            return Val([c / scalar for c in num.comps], num.space)
        scalar_n = d[0, 0]
        return Val([c / scalar_n for c in num.comps], num.space)
    if op in ("dot", "cross"):
        a, b = (evaluate(x, be) for x in args)
        if not (a.is_vector and b.is_vector):
            raise _bad_types(f"\\{'cdot' if op == 'dot' else 'times'} needs a vector on both sides")
        if a.space and b.space and a.space != b.space:
            raise _bad_types("a spin vector cannot be dotted or crossed with an isospin vector")
        space = a.space or b.space
        if op == "dot":
            tot = be.zero()
            for ax in range(3):
                tot = tot + be.matmul(a.comps[ax], b.comps[ax])
            return Val([tot], None)
        comps = []
        for j, k in ((1, 2), (2, 0), (0, 1)):
            comps.append(be.matmul(a.comps[j], b.comps[k]) - be.matmul(a.comps[k], b.comps[j]))
        return Val(comps, space)
    if op == "pow":
        base, k = args
        if isinstance(base, Node) and base.op == "abs2":
            inner = evaluate(base.args[0], be)
            if not inner.is_vector:
                raise _bad_types("|...| is read only around a vector")
            v = evaluate(Node("dot", (base.args[0], base.args[0])), be)
            if be.exact:
                return Val([sp.sqrt(v.comps[0][0, 0]) * sp.eye(16)], None)
            return Val([np.sqrt(v.comps[0][0, 0]) * be.eye], None)
        v = evaluate(base, be)
        if v.is_vector:
            if k != 2:
                raise _bad_types("a vector is raised only to the power 2 (its square)")
            return evaluate(Node("dot", (base, base)), be)
        acc = be.eye
        for _ in range(int(k)):
            acc = be.matmul(acc, v.comps[0])
        return Val([acc], None)
    if op == "s12":
        name = str(args[0])
        vn = Node("vec", (name,))
        s1 = Node("dot", (Node("sigma", (1,)), vn))
        s2 = Node("dot", (Node("sigma", (2,)), vn))
        three = Node("num", (sp.Integer(3),))
        tensor = Node("frac", (Node("mul", (three, s1, s2)), Node("dot", (vn, vn))))
        ss = Node("dot", (Node("sigma", (1,)), Node("sigma", (2,))))
        return evaluate(Node("add", (tensor, Node("neg", (ss,)))), be)
    raise _bad_types(f"internal: unknown node {op}")


# ------------------------------------------------------------------------------------------------- identity action
def identity_check(identity: str, vectors: list[str], scalars: list[str]) -> Outcome:
    left_t, right_t = split_identity(identity)
    left = read_operator(left_t, vectors, scalars)
    right = read_operator(right_t, vectors, scalars)
    exact = _Backend(True, vectors, scalars)
    lv, rv = evaluate(left, exact), evaluate(right, exact)
    if lv.is_vector != rv.is_vector:
        raise _bad_types("one side is a vector and the other an operator")
    diff = [sp.simplify(a - b) for a, b in zip(lv.comps, rv.comps, strict=True)]
    exact_zero = all(d == sp.zeros(16) for d in diff)
    worst = 0.0
    for seed in range(3):
        be = _Backend(False, vectors, scalars, seed=seed)
        nl, nr = evaluate(left, be), evaluate(right, be)
        scale = max(float(np.abs(np.asarray(c)).max()) for c in [*nl.comps, *nr.comps]) or 1.0
        gap = max(
            float(np.abs(np.asarray(a) - np.asarray(b)).max())
            for a, b in zip(nl.comps, nr.comps, strict=True)
        )
        worst = max(worst, gap / scale)
    numeric_zero = worst < 1e-12
    checks = [
        FieldToolCheck(
            name="exact 16 x 16 matrix algebra over symbolic vector components: difference is zero",
            passed=exact_zero,
        ),
        FieldToolCheck(
            name=f"floating-point matrices in random Pauli frames at 3 random vector sets agree with the exact verdict ({gap_label(worst)})",
            passed=numeric_zero == exact_zero,
        ),
    ]
    statement = f"{left_t.strip()} = {right_t.strip()}"
    if exact_zero:
        rows = [
            FieldToolRow(
                label="holds as an operator identity (proved: exact matrix algebra)",
                latex=statement,
            )
        ]
        msg = "The identity holds for all vectors and on the whole two-nucleon spin-isospin space."
    else:
        rows = [
            FieldToolRow(
                label="does NOT hold as an operator identity",
                latex=statement,
                condition="the two sides differ as 16 x 16 matrices; the floating-point check confirms it",
            ),
        ]
        msg = "The two sides differ: this is not an operator identity."
    return Outcome(
        rows=rows,
        checks=checks,
        conditions=["sigma_i, tau_i: Pauli matrices of nucleon i; vectors are c-numbers"],
        exact=exact_zero,
        message=msg,
    )


# ------------------------------------------------------------------------------------------------- partial waves
_WAVE = re.compile(r"^\^?\{?(?P<s>[13])\}?(?P<l>[SPDFGHI])_?\{?(?P<j>\d)\}?$")
_LETTERS = "SPDFGHI"


@dataclass(frozen=True)
class Wave:
    spin: int
    orbital: int
    total: int

    @property
    def name(self) -> str:
        return f"^{{{2 * self.spin + 1}}}{_LETTERS[self.orbital]}_{{{self.total}}}"

    @property
    def isospin(self) -> int:
        # antisymmetry of two nucleons: (-1)^(L + S + T) = -1
        return 0 if (self.orbital + self.spin) % 2 == 1 else 1


def read_wave(text: str) -> list[Wave]:
    t = text.replace(" ", "").replace("\\,", "")
    parts = re.split(r"[-\u2013,/]|\\leftrightarrow", t)
    waves = []
    for part in parts:
        m = _WAVE.match(part)
        if not m:
            raise refuse_q(
                "wave_unreadable",
                f"the partial wave '{part[:20]}' is not read: write ^{{2S+1}}L_J such as 1S0, 3P0, 3S1-3D1",
                Status.PARSE_ERROR,
                code=InputCode.SYNTAX,
                field="wave",
                suggestions=["1S0", "3S1-3D1", "3P0", "1P1"],
                recoverable=True,
            )
        s, l_, j = (int(m.group("s")) - 1) // 2, _LETTERS.index(m.group("l")), int(m.group("j"))
        if not abs(l_ - s) <= j <= l_ + s:
            raise refuse_q(
                "wave_not_allowed",
                f"{part}: J = {j} cannot be made from L = {l_} and S = {s}",
                Status.PARSE_ERROR,
                code=InputCode.SYNTAX,
                field="wave",
                recoverable=True,
            )
        waves.append(Wave(s, l_, j))
    if len(waves) == 2 and not (
        waves[0].spin == waves[1].spin == 1
        and waves[0].total == waves[1].total
        and abs(waves[0].orbital - waves[1].orbital) == 2
    ):
        raise refuse_q(
            "wave_not_coupled",
            "two waves are read only as a tensor-coupled pair 3(J-1)_J - 3(J+1)_J such as 3S1-3D1",
            Status.PARSE_ERROR,
            code=InputCode.SYNTAX,
            field="wave",
            recoverable=True,
        )
    if len(waves) > 2:
        raise refuse_q(
            "wave_unreadable",
            "at most two coupled waves",
            Status.PARSE_ERROR,
            code=InputCode.SYNTAX,
            field="wave",
            recoverable=True,
        )
    return waves


def closed_s12(a: Wave, b: Wave) -> sp.Expr:
    """<a|S_12|b> from the closed formulas (S = 1; zero for S = 0)."""
    if a.spin == 0 or b.spin == 0:
        return sp.Integer(0)
    j = sp.Integer(a.total)
    la, lb = a.orbital, b.orbital
    if la == lb:
        if la == a.total:
            return sp.Integer(2)
        if la == a.total - 1:
            return -2 * (j - 1) / (2 * j + 1)
        return -2 * (j + 2) / (2 * j + 1)
    return 6 * sp.sqrt(j * (j + 1)) / (2 * j + 1)


def closed_values(w: Wave) -> dict[str, sp.Expr]:
    s, l_, j, t = w.spin, w.orbital, w.total, w.isospin
    return {
        "sigma": sp.Integer(2 * s * (s + 1) - 3),
        "tau": sp.Integer(2 * t * (t + 1) - 3),
        "ls": sp.Rational(j * (j + 1) - l_ * (l_ + 1) - s * (s + 1), 2),
    }


def _cg(j1: float, m1: float, j2: float, m2: float, j: float, m: float) -> float:
    return float(
        CG(
            sp.nsimplify(j1),
            sp.nsimplify(m1),
            sp.nsimplify(j2),
            sp.nsimplify(m2),
            sp.nsimplify(j),
            sp.nsimplify(m),
        ).doit()
    )


def _spin_states(s: int) -> dict[int, NP]:
    """|S m> in the product basis |up,up>, |up,down>, |down,up>, |down,down> (Clebsch-Gordan)."""
    out = {}
    halves = ((0.5, 0), (-0.5, 1))
    for m in range(-s, s + 1):
        vec = np.zeros(4)
        for (m1, i1), (m2, i2) in itertools.product(halves, halves):
            if m1 + m2 == m:
                vec[2 * i1 + i2] = _cg(0.5, m1, 0.5, m2, s, m)
        out[m] = vec
    return out


_SIG = [
    np.array([[0, 1], [1, 0]], complex),
    np.array([[0, -1j], [1j, 0]]),
    np.array([[1, 0], [0, -1]], complex),
]


def _sigma_dot(nucleon: int, v: NP) -> NP:
    m = sum(v[i] * _SIG[i] for i in range(3))
    return np.kron(m, np.eye(2)) if nucleon == 1 else np.kron(np.eye(2), m)


def numeric_s12(a: Wave, b: Wave, m_total: int = 0) -> float:
    """<(L_a S) J M | S_12(r) | (L_b S) J M> by Gauss-Legendre x trapezoid quadrature over the sphere."""
    if a.spin == 0 or b.spin == 0:
        return 0.0
    x, w = roots_legendre(40)
    phis = np.linspace(0, 2 * np.pi, 81)[:-1]
    states = _spin_states(1)
    total = 0.0 + 0.0j
    jj = a.total
    for ct, wt in zip(x, w, strict=True):
        theta = float(np.arccos(ct))
        for phi in phis:
            n = np.array([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), ct])
            s12 = 3 * _sigma_dot(1, n) @ _sigma_dot(2, n) - sum(
                _sigma_dot(1, e) @ _sigma_dot(2, e) for e in np.eye(3)
            )
            bra = np.zeros(4, complex)
            ket = np.zeros(4, complex)
            for ms in (-1, 0, 1):
                ma, mb = m_total - ms, m_total - ms
                if abs(ma) <= a.orbital:
                    ya = complex(sph_harm_y(a.orbital, ma, theta, phi))
                    bra += _cg(a.orbital, ma, 1, ms, jj, m_total) * ya * states[ms]
                if abs(mb) <= b.orbital:
                    yb = complex(sph_harm_y(b.orbital, mb, theta, phi))
                    ket += _cg(b.orbital, mb, 1, ms, jj, m_total) * yb * states[ms]
            total += wt * (2 * np.pi / len(phis)) * (bra.conj() @ s12 @ ket)
    return float(total.real)


def _l_matrices(l_: int) -> list[NP]:
    ms = list(range(l_, -l_ - 1, -1))
    dim = len(ms)
    lz = np.diag(ms).astype(complex)
    lp = np.zeros((dim, dim), complex)
    for i in range(1, dim):
        m = ms[i]
        lp[i - 1, i] = np.sqrt(l_ * (l_ + 1) - m * (m + 1))
    lm = lp.conj().T
    return [(lp + lm) / 2, (lp - lm) / (2j), lz]


def numeric_values(w: Wave) -> dict[str, float]:
    """sigma.sigma, tau.tau and L.S from explicit states and matrices (no closed formula)."""
    s_states = _spin_states(w.spin)
    ss = sum(_sigma_dot(1, e) @ _sigma_dot(2, e) for e in np.eye(3))
    sig = float((s_states[0] @ ss @ s_states[0]).real)
    t_states = _spin_states(w.isospin)
    tau = float((t_states[0] @ ss @ t_states[0]).real)
    # L.S on |(L S) J M=J>: explicit L_i x S_i with S_i = (sigma_1 + sigma_2)_i / 2 projected on spin S
    lmat = _l_matrices(w.orbital)
    smats = [(_sigma_dot(1, e) + _sigma_dot(2, e)) / 2 for e in np.eye(3)]
    m_ls = list(range(w.orbital, -w.orbital - 1, -1))
    state = np.zeros(len(m_ls) * 4, complex)
    m_tot = w.total
    for i_l, ml in enumerate(m_ls):
        for ms, vec in s_states.items():
            if ml + ms == m_tot:
                coef = _cg(w.orbital, ml, w.spin, ms, w.total, m_tot)
                state[i_l * 4 : i_l * 4 + 4] += coef * vec
    ls = sum(np.kron(lmat[i], smats[i]) for i in range(3))
    return {"sigma": sig, "tau": tau, "ls": float((state.conj() @ ls @ state).real)}


def channel_table(wave: str) -> Outcome:
    waves = read_wave(wave)
    rows: list[FieldToolRow] = []
    checks: list[FieldToolCheck] = []
    w0 = waves[0]
    closed = closed_values(w0)
    numeric = numeric_values(w0)
    t = w0.isospin
    rows.append(
        FieldToolRow(
            label="channel",
            latex=rf"{w0.name}:\; S = {w0.spin},\; L = {w0.orbital},\; J = {w0.total},\; T = {t}",
            condition="T from the Pauli principle: (-1)^{L+S+T} = -1",
        )
    )
    rows.append(
        FieldToolRow(
            label="spin",
            latex=f"\\langle \\boldsymbol{{\\sigma}}_1\\cdot\\boldsymbol{{\\sigma}}_2\\rangle = {to_latex(closed['sigma'])}",
        )
    )
    rows.append(
        FieldToolRow(
            label="isospin",
            latex=f"\\langle \\boldsymbol{{\\tau}}_1\\cdot\\boldsymbol{{\\tau}}_2\\rangle = {to_latex(closed['tau'])}",
        )
    )
    if len(waves) == 1:
        rows.append(
            FieldToolRow(
                label="spin-orbit",
                latex=f"\\langle \\mathbf{{L}}\\cdot\\mathbf{{S}}\\rangle = {to_latex(closed['ls'])}",
            )
        )
    for key in ("sigma", "tau", "ls"):
        if len(waves) == 2 and key == "ls":
            continue
        checks.append(
            FieldToolCheck(
                name=f"{key}: closed formula {closed[key]} = explicit states {numeric[key]:.12f}",
                passed=abs(float(closed[key]) - numeric[key]) < 1e-10,
            )
        )
    pairs = [(waves[0], waves[0])] if len(waves) == 1 else [(a, b) for a in waves for b in waves]
    s12_rows = []
    for a, b in pairs:
        exact = closed_s12(a, b)
        num = numeric_s12(a, b)
        checks.append(
            FieldToolCheck(
                name=f"S12 <{a.name}|S12|{b.name}>: closed {float(exact):.12f} vs angular quadrature {num:.12f}",
                passed=abs(float(exact) - num) < 1e-9,
            )
        )
        s12_rows.append((a, b, exact))
    if len(waves) == 1:
        rows.append(
            FieldToolRow(
                label="tensor operator",
                latex=f"\\langle S_{{12}}\\rangle = {to_latex(s12_rows[0][2])}",
            )
        )
    else:
        mat = sp.Matrix(2, 2, [e for _, _, e in s12_rows])
        rows.append(
            FieldToolRow(
                label=f"tensor operator in ({waves[0].name}, {waves[1].name})",
                latex=f"S_{{12}} = {to_latex(mat)}",
            )
        )
    return Outcome(
        rows=rows,
        checks=checks,
        conditions=[
            "S_12(r) = 3 (sigma_1 . r)(sigma_2 . r)/r^2 - sigma_1 . sigma_2",
            "states |(L S) J M>, M averaged out by rotational invariance",
        ],
        exact=False,
        message="Partial-wave values from closed formulas, each checked with explicit states.",
    )


__all__ = ["Fraction", "channel_table", "identity_check", "kron", "read_wave", "single", "two"]
