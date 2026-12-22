"""Exact algebra on finite sums  c t^n e^{a t}  and exact solutions of linear constant-coefficient systems.

The coefficients c and exponents a live in a field of rational functions over the Gaussian rationals. Its
generators are the parameters and every irrational constant that occurs (`sqrt(k/m)`, `cos(phi)`); a square root is
reduced with W^2 = c. This module only *proposes*: what it returns is checked elsewhere, in the original equation.
"""

from __future__ import annotations

import math
import random
from collections.abc import Iterable, Sequence
from typing import Any

import mpmath as mp
import sympy as sp
from sympy import QQ_I

DPS = 50
ZERO = mp.mpf(10) ** -32


class NotClosed(Exception):
    """An expression or an equation outside the class this algebra solves; the text is safe to show."""


def _is_constant_atom(node: sp.Expr) -> bool:
    if isinstance(node, sp.Pow):
        return not node.exp.is_Integer
    return isinstance(node, sp.Function) or node in (sp.pi, sp.E)


def _linear_argument(arg: sp.Expr, t: sp.Symbol) -> tuple[sp.Expr, sp.Expr]:
    rate = sp.diff(arg, t)
    offset = arg.xreplace({t: sp.Integer(0)})
    if rate.has(t) or sp.expand(arg - rate * t - offset) != 0:
        raise NotClosed(
            "a function of the time other than powers, exponentials, sines and cosines occurs"
        )
    return rate, offset


class Field:
    """Rational functions over Q(i) in the constants of one problem, with a numerical zero test."""

    def __init__(self, expressions: Iterable[sp.Expr], variable: sp.Symbol, seed: int = 7) -> None:
        self.t = variable
        self.atoms: list[sp.Expr] = []
        symbols: set[sp.Symbol] = set()
        for expression in expressions:
            self._collect(sp.sympify(expression), symbols)
        ordered = sorted(symbols, key=lambda s: (s.name, str(s)))
        # an atom inside another one (nested roots) comes after it: the outer root is reduced first
        self.atoms.sort(key=lambda a: -sp.count_ops(a))
        self.gen_of: dict[sp.Expr, sp.Symbol] = {}
        for index, atom in enumerate(self.atoms):
            self.gen_of[atom] = sp.Symbol(f"minerva_g{index}")
        for symbol in ordered:
            self.gen_of[symbol] = sp.Symbol(f"minerva_s_{len(self.gen_of)}")
        self.back = {gen: expr for expr, gen in self.gen_of.items()}
        self.gens = list(self.gen_of.values()) or [sp.Symbol("minerva_unused")]
        self.K = QQ_I.frac_field(*self.gens)
        self.zero, self.one = self.K.zero, self.K.one
        self.i = self.K.from_sympy(sp.I)
        rng = random.Random(seed)  # noqa: S311 - deterministic sampling, not cryptographic
        with mp.workdps(DPS):
            at = {s: sp.Rational(rng.randint(1000, 4000), 1999) for s in ordered}
            values = []
            for gen in self.gens:
                expr = self.back.get(gen, sp.Integer(1))
                number = sp.N(expr.xreplace(at), DPS)
                re, im = number.as_real_imag()
                values.append(mp.mpc(mp.mpf(str(re)), mp.mpf(str(im))))
        self.values = values
        self.relations: list[tuple[int, Any]] = []
        self.numeric_zero = False
        for atom in self.atoms:
            if isinstance(atom, sp.Pow) and atom.exp in (sp.Rational(1, 2), sp.Rational(-1, 2)):
                square = self(atom.base if atom.exp > 0 else 1 / atom.base)
                self.relations.append((self.gens.index(self.gen_of[atom]), square))
        self.numeric_zero = bool(self.atoms)
        self.exponents: list[tuple[Any, Any]] = []

    # --- reading ---
    def _collect(self, node: sp.Expr, symbols: set[sp.Symbol]) -> None:
        if node == self.t or node.is_Number or node == sp.I:
            return
        if node.is_Symbol:
            symbols.add(node)
            return
        if node.has(self.t) and isinstance(node, (sp.Function, sp.exp)):
            rate, offset = _linear_argument(node.args[0], self.t)
            self._collect(rate, symbols)
            if offset != 0:
                for function in (sp.exp,) if isinstance(node, sp.exp) else (sp.cos, sp.sin):
                    self._collect(function(offset), symbols)
            return
        if not node.has(self.t) and _is_constant_atom(node):
            node = sp.sympify(node)
            for symbol in node.free_symbols:
                symbols.add(symbol)
            if node not in self.atoms:
                self.atoms.append(node)
            if isinstance(node, sp.Pow):
                self._collect(node.base, symbols)
            return
        for arg in node.args:
            self._collect(arg, symbols)

    def __call__(self, expression: sp.Expr) -> Any:
        expression = sp.sympify(expression)

        def replace(node: sp.Expr) -> sp.Expr:
            if node in self.gen_of:
                return self.gen_of[node]
            if not node.args:
                return node
            return node.func(*(replace(a) for a in node.args))

        try:
            return self.reduce(self.K.from_sympy(sp.together(replace(expression))))
        except (ZeroDivisionError, sp.CoercionFailed, sp.PolynomialError, ValueError):
            raise NotClosed("a coefficient could not be read as an algebraic expression") from None

    # --- normal form ---
    def _split(self, poly: Any, index: int, square: Any) -> tuple[Any, Any]:
        parts = [self.zero, self.zero]
        by_power: dict[int, Any] = {}
        for monomial, coefficient in poly.terms():
            power = monomial[index]
            rest = (*monomial[:index], 0, *monomial[index + 1 :])
            by_power.setdefault(power, []).append((rest, coefficient))
        for power, terms in by_power.items():
            element = self.K.field.new(poly.ring.from_dict(dict(terms)))
            parts[power % 2] += element * square ** (power // 2)
        return parts[0], parts[1]

    def reduce(self, element: Any) -> Any:
        for index, square in self.relations:
            degree = max(
                (m[index] for p in (element.numer, element.denom) for m, _ in p.terms()), default=0
            )
            if degree == 0:
                continue
            n0, n1 = self._split(element.numer, index, square)
            d0, d1 = self._split(element.denom, index, square)
            root = self.K.field.gens[index]
            element = ((n0 * d0 - n1 * d1 * square) + root * (n1 * d0 - n0 * d1)) / (
                d0**2 - d1**2 * square
            )
        return element

    def number(self, element: Any) -> Any:
        with mp.workdps(DPS):

            def value(poly: Any) -> Any:
                total = mp.mpc(0)
                for monomial, c in poly.terms():
                    term = mp.mpc(
                        mp.mpf(int(c.x.numerator)) / int(c.x.denominator),
                        mp.mpf(int(c.y.numerator)) / int(c.y.denominator),
                    )
                    for v, power in zip(self.values, monomial, strict=True):
                        if power:
                            term *= v**power
                    total += term
                return total

            return value(element.numer) / value(element.denom)

    def is_zero(self, element: Any) -> bool:
        if not element:
            return True
        return self.numeric_zero and abs(self.number(element)) < ZERO

    def key(self, exponent: Any) -> Any:
        """One representative for each exponent, so that equal ones written differently are combined."""
        exponent = self.reduce(exponent)
        value = self.number(exponent)
        for known, at in self.exponents:
            if abs(at - value) < ZERO:
                return known
        self.exponents.append((exponent, value))
        return exponent

    def substitute(self, element: Any, gen: sp.Expr, value: Any) -> Any:
        index = self.gens.index(self.gen_of[gen])

        def apply(poly: Any) -> Any:
            total = self.zero
            for monomial, coefficient in poly.terms():
                rest = (*monomial[:index], 0, *monomial[index + 1 :])
                part = self.K.field.new(poly.ring.from_dict({rest: coefficient}))
                total += part * value ** monomial[index] if monomial[index] else part
            return total

        return self.reduce(apply(element.numer) / apply(element.denom))

    def conjugate(self, element: Any) -> Any:
        """i -> -i with every generator held fixed (a formal operation, whatever is real)."""

        def flip(poly: Any) -> Any:
            return self.K.field.new(
                poly.ring.from_dict({m: QQ_I(c.x, -c.y) for m, c in poly.terms()})
            )

        return flip(element.numer) / flip(element.denom)

    def expr(self, element: Any) -> sp.Expr:
        out = self.K.to_sympy(self.reduce(element)).xreplace(self.back)
        return sp.factor(out) if sp.count_ops(out) < 400 else out

    # --- linear systems ---
    def solve(self, rows: list[list[Any]], right: list[Any]) -> tuple[list[Any], list[list[Any]]]:
        """One solution (free unknowns 0) and a basis of the null space; `NotClosed` when inconsistent."""
        n = len(rows[0])
        a = [[*row, r] for row, r in zip(rows, right, strict=True)]
        pivots: list[int] = []
        at = 0
        for column in range(n):
            pick = next((i for i in range(at, len(a)) if not self.is_zero(a[i][column])), None)
            if pick is None:
                continue
            a[at], a[pick] = a[pick], a[at]
            pivot = a[at][column]
            a[at] = [self.reduce(x / pivot) if x else x for x in a[at]]
            for i in range(len(a)):
                factor = a[i][column]
                if i != at and factor:
                    a[i] = [
                        self.reduce(x - factor * y) if y else x
                        for x, y in zip(a[i], a[at], strict=True)
                    ]
            pivots.append(column)
            at += 1
            if at == len(a):
                break
        if any(not self.is_zero(row[n]) for row in a[at:]):
            raise NotClosed("a linear system for the coefficients has no solution")
        solution = [self.zero] * n
        for i, column in enumerate(pivots):
            solution[column] = a[i][n]
        basis = []
        for free in (c for c in range(n) if c not in pivots):
            vector = [self.zero] * n
            vector[free] = self.one
            for i, column in enumerate(pivots):
                vector[column] = -a[i][free]
            basis.append(vector)
        return solution, basis


Terms = dict[tuple[Any, int], Any]  # (exponent a, power n) -> coefficient of t^n e^{a t}


class ExpPoly:
    def __init__(self, field: Field, terms: Terms | None = None) -> None:
        self.field = field
        self.terms: Terms = {}
        for key, c in (terms or {}).items():
            c = field.reduce(c)
            if not field.is_zero(c):
                self.terms[key] = c

    def __add__(self, other: ExpPoly) -> ExpPoly:
        out = dict(self.terms)
        for key, c in other.terms.items():
            out[key] = out.get(key, self.field.zero) + c
        return ExpPoly(self.field, out)

    def __mul__(self, other: ExpPoly) -> ExpPoly:
        out: Terms = {}
        for (a, n), c in self.terms.items():
            for (b, m), d in other.terms.items():
                key = (self.field.key(a + b), n + m)
                out[key] = out.get(key, self.field.zero) + c * d
        return ExpPoly(self.field, out)

    def scaled(self, c: Any) -> ExpPoly:
        return ExpPoly(self.field, {k: c * v for k, v in self.terms.items()})

    def diff(self) -> ExpPoly:
        out: Terms = {}
        for (a, n), c in self.terms.items():
            out[(a, n)] = out.get((a, n), self.field.zero) + a * c
            if n:
                out[(a, n - 1)] = out.get((a, n - 1), self.field.zero) + n * c
        return ExpPoly(self.field, out)

    def at_zero(self) -> Any:
        total = self.field.zero
        for (_, n), c in self.terms.items():
            if n == 0:
                total += c
        return self.field.reduce(total)

    def substitute(self, gen: sp.Expr, value: Any) -> ExpPoly:
        return ExpPoly(
            self.field, {k: self.field.substitute(c, gen, value) for k, c in self.terms.items()}
        )

    def real_terms(self) -> list[tuple[int, sp.Expr, sp.Expr, sp.Expr, sp.Expr]]:
        """(power n, decay rate re, frequency im, coefficient of cos, coefficient of sin), sorted."""
        f = self.field
        half = f(sp.Rational(1, 2))
        done: set[Any] = set()
        out = []
        for (a, n), c in self.terms.items():
            if (a, n) in done:
                continue
            conj = f.key(f.conjugate(a))
            re, im = f.reduce((a + conj) * half), f.reduce((a - conj) * half / f.i)
            if f.is_zero(im):
                out.append((n, f.expr(re), sp.Integer(0), f.expr(c), sp.Integer(0)))
                done.add((a, n))
                continue
            plus, minus = c, self.terms.get((conj, n), f.zero)
            if f.number(im).real < 0:
                im, plus, minus = -im, minus, plus
            done |= {(a, n), (conj, n)}
            out.append(
                (n, f.expr(re), f.expr(im), f.expr(plus + minus), f.expr(f.i * (plus - minus)))
            )
        values = {
            id(term): (abs(complex(self._size(term[1]))), complex(self._size(term[2])).real)
            for term in out
        }
        return sorted(out, key=lambda term: (term[0], *values[id(term)]))

    def _size(self, expression: sp.Expr) -> Any:
        return self.field.number(self.field(expression))

    def expr(self, variable: sp.Expr) -> sp.Expr:
        total: list[sp.Expr] = []
        for n, re, im, cosine, sine in self.real_terms():
            envelope = variable**n * sp.exp(re * variable)
            total.append(cosine * envelope * (sp.cos(im * variable) if im != 0 else 1))
            if sine != 0:
                total.append(sine * envelope * sp.sin(im * variable))
        return sp.Add(*total)

    @property
    def degree(self) -> int:
        return max((n for _, n in self.terms), default=0)


def read(expression: sp.Expr, field: Field, known: dict[sp.Symbol, ExpPoly]) -> ExpPoly:
    """A source term as an `ExpPoly`; `known` holds the lower orders that occur in it."""
    t = field.t
    zero = field.key(field.zero)
    names = set(known) | {t}

    def constant(c: Any) -> ExpPoly:
        return ExpPoly(field, {(zero, 0): c})

    def walk(node: sp.Expr) -> ExpPoly:
        if node in known:
            return known[node]
        if node == t:
            return ExpPoly(field, {(zero, 1): field.one})
        if not (node.free_symbols & names):
            return constant(field(node))
        if isinstance(node, sp.Add):
            total = ExpPoly(field)
            for arg in node.args:
                total = total + walk(arg)
            return total
        if isinstance(node, sp.Mul):
            product = constant(field.one)
            for arg in node.args:
                product = product * walk(arg)
            return product
        if isinstance(node, sp.Pow) and node.exp.is_Integer and node.exp > 0:
            base = walk(node.base)
            product = base
            for _ in range(int(node.exp) - 1):
                product = product * base
            return product
        if isinstance(node, (sp.exp, sp.sin, sp.cos, sp.sinh, sp.cosh)) and not (
            node.free_symbols & set(known)
        ):
            rate, offset = _linear_argument(node.args[0], t)
            r = field(rate)
            if isinstance(node, sp.exp):
                return ExpPoly(field, {(field.key(r), 0): field(sp.exp(offset))})
            if isinstance(node, (sp.sin, sp.cos)):
                up, down = field.key(field.i * r), field.key(-field.i * r)
                half = field(sp.Rational(1, 2))
                cosine = ExpPoly(field, {(up, 0): half}) + ExpPoly(field, {(down, 0): half})
                sine = ExpPoly(field, {(up, 0): half / field.i}) + ExpPoly(
                    field, {(down, 0): -half / field.i}
                )
                if offset == 0:
                    return cosine if isinstance(node, sp.cos) else sine
                c, s = field(sp.cos(offset)), field(sp.sin(offset))
                if isinstance(node, sp.cos):
                    return cosine.scaled(c) + sine.scaled(-s)
                return sine.scaled(c) + cosine.scaled(s)
        raise NotClosed(
            "a source term is not a finite sum of powers, exponentials, sines and cosines"
        )

    return walk(expression)


# --- characteristic roots ----------------------------------------------------------------------------
def square_root(value: sp.Expr) -> tuple[sp.Expr, sp.Expr]:
    """value = outside^2 * inside with nothing squared left inside; returns (outside, sqrt(inside))."""
    numerator, denominator = sp.fraction(sp.factor(sp.together(value)))
    outside = sp.Integer(1)
    inside = [sp.Integer(1), sp.Integer(1)]
    for side, part in enumerate((numerator, denominator)):
        constant, factors = sp.factor_list(part)
        for prime, power in sp.factorint(constant).items():
            factors = [*factors, (prime, power)]
        for factor, power in factors:
            whole = factor ** (int(power) // 2)
            outside = outside * whole if side == 0 else outside / whole
            if int(power) % 2:
                inside[side] *= factor
    rest = inside[0] / inside[1]
    if rest.is_Rational and rest != 1:  # sqrt(1/2) -> sqrt(2)/2
        outside, rest = outside / inside[1], inside[0] * inside[1]
    return outside, sp.sqrt(rest) if rest != 1 else sp.Integer(1)


def signed_root(minus_square: sp.Expr) -> sp.Expr:
    """s with s^2 = -minus_square, written i*sqrt(...) unless the sign makes it real."""
    p = sp.factor(minus_square)
    negative = p.is_negative or (not p.is_Add and p.could_extract_minus_sign())
    outside, root = square_root(-p if negative else p)
    return outside * root * (1 if negative else sp.I)


def characteristic_roots(matrices: Sequence[sp.Matrix]) -> list[tuple[sp.Expr, int]]:
    """Roots with multiplicity of det(sum_j M_j s^j), by factoring over the rationals."""
    s = sp.Symbol("minerva_s")
    det = sum((m * s**j for j, m in enumerate(matrices)), sp.zeros(*matrices[0].shape)).det(
        method="berkowitz"
    )
    numerator, _ = sp.fraction(sp.together(sp.expand(det)))
    roots: list[tuple[sp.Expr, int]] = []
    for factor, multiplicity in sp.factor_list(sp.expand(numerator), s)[1]:
        poly = sp.Poly(factor, s)
        degree = poly.degree()
        if degree == 0:
            continue
        found: list[sp.Expr] = []
        if degree == 1:
            found = [sp.factor(-poly.nth(0) / poly.nth(1))]
        elif degree == 2:
            a, b, c = (poly.nth(j) for j in (2, 1, 0))
            shift = sp.factor(-b / (2 * a))
            step = signed_root(sp.together(c / a - (b / (2 * a)) ** 2))
            found = [shift + step, shift - step]
        elif degree == 4 and poly.nth(1) == 0 and poly.nth(3) == 0:
            a, b, c = (poly.nth(j) for j in (4, 2, 0))
            outside, root = square_root(sp.together(b * b - 4 * a * c))
            for sign in (1, -1):
                step = signed_root((b + sign * outside * root) / (2 * a))
                found += [step, -step]
        else:
            raise NotClosed(
                "the frequencies of the zeroth-order equations have no simple closed form"
            )
        roots += [(r, int(multiplicity)) for r in found]
    return roots


class LinearSystem:
    """sum_j M_j x^(j) = f with constant M_j: exact solutions for sources in `ExpPoly`."""

    def __init__(
        self,
        field: Field,
        matrices: Sequence[sp.Matrix],
        roots: list[tuple[sp.Expr, int]],
        orders: list[int],
    ) -> None:
        self.field = field
        self.n = matrices[0].shape[0]
        self.orders = orders
        self.m = [
            [[field(m[i, j]) for j in range(self.n)] for i in range(self.n)] for m in matrices
        ]
        self.roots = [(field.key(field(r)), k) for r, k in roots]
        self.basis: list[list[ExpPoly]] = []
        for root, multiplicity in self.roots:
            rows = self._rows(root, multiplicity)
            _, null = field.solve(rows, [field.zero] * len(rows))
            self.basis += [self._unpack(root, vector) for vector in null]
        if len(self.basis) != sum(orders):
            raise NotClosed(
                "the zeroth-order equations do not have the expected number of solutions"
            )
        self.start = [
            [self._derivative(vector[i], j).at_zero() for vector in self.basis]
            for i in range(self.n)
            for j in range(orders[i])
        ]

    @staticmethod
    def _derivative(function: ExpPoly, times: int) -> ExpPoly:
        for _ in range(times):
            function = function.diff()
        return function

    def _rows(self, a: Any, size: int) -> list[list[Any]]:
        """The operator on e^{a t} sum_{m < size} c_m t^m, equation by equation and power by power."""
        f = self.field
        taylor = []  # P^(j)(a) / j!
        for j in range(len(self.m)):
            block = [[f.zero] * self.n for _ in range(self.n)]
            for power in range(j, len(self.m)):
                weight = math.comb(power, j) * a ** (power - j) if power > j else f.one
                for r in range(self.n):
                    for c in range(self.n):
                        block[r][c] += self.m[power][r][c] * weight
            taylor.append([[f.reduce(x) for x in row] for row in block])
        rows = []
        for m in range(size):
            for r in range(self.n):
                row = [f.zero] * (self.n * size)
                for j in range(len(taylor)):
                    if m + j < size:
                        scale = math.factorial(m + j) // math.factorial(m)
                        for c in range(self.n):
                            row[(m + j) * self.n + c] = taylor[j][r][c] * scale
                rows.append(row)
        return rows

    def _unpack(self, a: Any, vector: list[Any]) -> list[ExpPoly]:
        size = len(vector) // self.n
        return [
            ExpPoly(self.field, {(a, m): vector[m * self.n + i] for m in range(size)})
            for i in range(self.n)
        ]

    def particular(self, source: list[ExpPoly]) -> list[ExpPoly]:
        f = self.field
        out = [ExpPoly(f) for _ in range(self.n)]
        for a in {a: None for s in source for a, _ in s.terms}:
            top = max(n for s in source for b, n in s.terms if b == a)
            size = top + 1 + sum(k for root, k in self.roots if root == a)
            right = [
                source[r].terms.get((a, m), f.zero) for m in range(size) for r in range(self.n)
            ]
            solution, _ = f.solve(self._rows(a, size), right)
            out = [x + y for x, y in zip(out, self._unpack(a, solution), strict=True)]
        return out

    def start_values(self, functions: list[ExpPoly]) -> list[Any]:
        """Each function and its lower derivatives at time 0."""
        return [
            self._derivative(functions[i], j).at_zero()
            for i in range(self.n)
            for j in range(self.orders[i])
        ]

    def complete(self, driven: list[ExpPoly], missing: list[Any]) -> list[ExpPoly]:
        """`driven` plus the free motion whose data at time 0 are `missing` (the wanted data minus those of `driven`)."""
        f = self.field
        out = driven
        weights, _ = f.solve(self.start, [f.reduce(x) for x in missing])
        for weight, vector in zip(weights, self.basis, strict=True):
            if weight:
                out = [x + v.scaled(weight) for x, v in zip(out, vector, strict=True)]
        return out
