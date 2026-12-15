"""Names for the groups the tool meets (subgroups, quotients, images): found by an explicit isomorphism.

An abelian group is named from its element orders (the structure theorem makes that exact). A non-abelian group is
named only if a bijective homomorphism onto a group of a fixed library was found and verified on every pair; a
group the library does not reach is reported as `order k, not identified`, never guessed.
"""

from __future__ import annotations

import math
from functools import cache

from .core import Tab, abelian_invariants, find_isomorphism


def _prime_power_parts(inv: list[int]) -> list[int]:
    return inv


def abelian_name(t: Tab) -> str:
    if t.n == 1:
        return "trivial"
    # invariant factors from the prime-power cyclic factors
    pp = abelian_invariants(t)
    by_prime: dict[int, list[int]] = {}
    for q in pp:
        p = next(d for d in range(2, q + 1) if q % d == 0)
        by_prime.setdefault(p, []).append(q)
    cols = max(len(v) for v in by_prime.values())
    factors = [1] * cols
    for _p, powers in by_prime.items():
        for i, q in enumerate(sorted(powers, reverse=True)):
            factors[i] *= q
    factors = sorted(f for f in factors if f > 1)
    return " x ".join(f"C_{f}" for f in factors)


def _from_rule(n_a: int, n_b: int, rule: object) -> Tab:
    size = n_a * n_b
    elems = [(i, j) for j in range(n_b) for i in range(n_a)]
    pos = {e: k for k, e in enumerate(elems)}
    mul = [[pos[rule(a, b)] for b in elems] for a in elems]  # type: ignore[operator]
    return Tab(mul) if size else Tab([[0]])


def _metacyclic(n: int, m: int, s: int) -> Tab:
    # a^i b^j * a^k b^l = a^(i + s^j k) b^(j + l)
    def rule(x: tuple[int, int], y: tuple[int, int]) -> tuple[int, int]:
        return ((x[0] + pow(s, x[1], n) * y[0]) % n, (x[1] + y[1]) % m)

    return _from_rule(n, m, rule)


def _dicyclic(k: int) -> Tab:
    # order 4k: a^(2k) = 1, b^2 = a^k, b a b^-1 = a^-1; elements a^i b^j with j in {0, 1}
    n = 2 * k

    def rule(x: tuple[int, int], y: tuple[int, int]) -> tuple[int, int]:
        i = x[0] + (y[0] if x[1] == 0 else -y[0])
        j = x[1] + y[1]
        if j == 2:
            i += k
            j = 0
        return (i % n, j)

    return _from_rule(n, 2, rule)


def _product(a: Tab, b: Tab) -> Tab:
    mul = [[x2 * b.n + y2 for y2 in range(b.n) for _ in [0]] for x2 in range(0)]
    del mul
    rows = []
    for x1 in range(a.n):
        for x2 in range(b.n):
            rows.append(
                [a.mul[x1][y1] * b.n + b.mul[x2][y2] for y1 in range(a.n) for y2 in range(b.n)]
            )
    return Tab(rows)


@cache
def _symmetric_tab(n: int) -> Tab:
    from .build import symmetric

    return symmetric(n).tab


@cache
def _alternating_tab(n: int) -> Tab:
    from .build import alternating

    return alternating(n).tab


@cache
def _sl23() -> Tab:
    import itertools

    mats = [
        (a, b, c, d)
        for a, b, c, d in itertools.product(range(3), repeat=4)
        if (a * d - b * c) % 3 == 1
    ]
    pos = {m: i for i, m in enumerate(mats)}

    def mul(
        x: tuple[int, int, int, int], y: tuple[int, int, int, int]
    ) -> tuple[int, int, int, int]:
        return (
            (x[0] * y[0] + x[1] * y[2]) % 3,
            (x[0] * y[1] + x[1] * y[3]) % 3,
            (x[2] * y[0] + x[3] * y[2]) % 3,
            (x[2] * y[1] + x[3] * y[3]) % 3,
        )

    ident = (1, 0, 0, 1)
    ordered = [ident] + [m for m in mats if m != ident]
    pos = {m: i for i, m in enumerate(ordered)}
    return Tab([[pos[mul(a, b)] for b in ordered] for a in ordered])


def _named_bases() -> list[tuple[str, Tab]]:
    return [
        ("S_3", _metacyclic(3, 2, 2)),
        ("D_4", _metacyclic(4, 2, 3)),
        ("Q_8", _dicyclic(2)),
        ("A_4", _alternating_tab(4)),
        ("D_5", _metacyclic(5, 2, 4)),
    ]


@cache
def candidates(n: int) -> list[tuple[str, Tab]]:
    out: list[tuple[str, Tab]] = []
    fixed = {
        24: [("SL(2,3)", _sl23())],
        120: [("S_5", _symmetric_tab(5))],
        720: [("S_6", _symmetric_tab(6))],
    }
    if n == 12:
        out.append(("A_4", _alternating_tab(4)))
    if n == 24:
        out.append(("S_4", _symmetric_tab(4)))
    if n == 60:
        out.append(("A_5", _alternating_tab(5)))
    if n == 360:
        out.append(("A_6", _alternating_tab(6)))
    out.extend(fixed.get(n, []))
    if n % 4 == 0 and n // 4 >= 2:
        k = n // 4
        out.append(("Q_8" if k == 2 else ("Q_16" if k == 4 else f"Dic_{k}"), _dicyclic(k)))
    for a in range(2, n if n <= 120 else 0):
        if n % a:
            continue
        m = n // a
        if m < 2:
            continue
        for s in range(2, a) if a > 2 else []:
            if math.gcd(s, a) != 1 or pow(s, m, a) != 1:
                continue
            if m == 2 and s == a - 1 and a >= 3:
                out.append(("S_3" if a == 3 else f"D_{a}", _metacyclic(a, m, s)))
            else:
                out.append((f"C_{a} : C_{m}", _metacyclic(a, m, s)))
    for base_name, base in _named_bases() if n <= 120 else []:
        if n % base.n == 0 and n // base.n >= 2:
            c = n // base.n
            ct = Tab([[(i + j) % c for j in range(c)] for i in range(c)])
            out.append((f"{base_name} x C_{c}", _product(base, ct)))
    return out


def identify(t: Tab) -> str:
    """A name for the group of this table, or `order k, not identified`."""
    if t.n == 1:
        return "trivial"
    if t.abelian:
        return abelian_name(t)
    sig = t.signature()
    for name, cand in candidates(t.n):
        if cand.signature() != sig:
            continue
        res = find_isomorphism(t, cand, budget=60_000)
        if isinstance(res, list):
            return name
    return f"order {t.n}, not identified"
