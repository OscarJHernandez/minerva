"""Finite groups as multiplication tables over permutations: the exhaustive brute-force layer.

Everything here is plain set and table computation (no SymPy group algorithms). Products are read left to
right: `ab` means "first a, then b", so `(ab)(x) = b(a(x))` for permutations of points.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from functools import cached_property

Perm = tuple[int, ...]


class GroupError(Exception):
    """A refusal with a status name (`parse_error`, `unsupported`, `resource_limit`, `not_verified`)."""

    def __init__(self, status: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


# ------------------------------------------------------------------------------------ permutations


def compose(a: Perm, b: Perm) -> Perm:
    """`ab`: apply a first, then b."""
    return tuple(b[x] for x in a)


def invert(a: Perm) -> Perm:
    out = [0] * len(a)
    for i, j in enumerate(a):
        out[j] = i
    return tuple(out)


def identity(n: int) -> Perm:
    return tuple(range(n))


def cycle_lists(a: Perm) -> list[list[int]]:
    """Cycles of length >= 2 (0-based), each starting at its smallest point."""
    seen = [False] * len(a)
    out: list[list[int]] = []
    for s in range(len(a)):
        if seen[s]:
            continue
        cyc = [s]
        seen[s] = True
        j = a[s]
        while j != s:
            cyc.append(j)
            seen[j] = True
            j = a[j]
        if len(cyc) > 1:
            out.append(cyc)
    return out


def cycles_str(a: Perm) -> str:
    cs = cycle_lists(a)
    return "".join("(" + " ".join(str(i + 1) for i in c) + ")" for c in cs) if cs else "e"


def cycle_type(a: Perm) -> list[int]:
    """Lengths of every cycle including fixed points, longest first."""
    seen = [False] * len(a)
    lengths: list[int] = []
    for s in range(len(a)):
        if seen[s]:
            continue
        n, j = 0, s
        while not seen[j]:
            seen[j] = True
            j = a[j]
            n += 1
        lengths.append(n)
    return sorted(lengths, reverse=True)


def cycle_type_str(a: Perm) -> str:
    counts = Counter(cycle_type(a))
    return " ".join(
        f"{ln}^{c}" if c > 1 else f"{ln}" for ln, c in sorted(counts.items(), reverse=True)
    )


def perm_order(a: Perm) -> int:
    out = 1
    for ln in cycle_type(a):
        out = out * ln // math.gcd(out, ln)
    return out


def is_even(a: Perm) -> bool:
    return (len(a) - len(cycle_type(a))) % 2 == 0


_CYCLE = re.compile(r"\(\s*(\d+(?:[\s,]+\d+)*)?\s*\)")


def parse_cycles(text: str, degree: int) -> Perm:
    """`(1 2 3)(4 5)`, `(1,2,3)`, `()`, `e`: cycles compose left to right (first cycle first)."""
    s = text.strip().replace("\u00a0", " ")
    if s in {"e", "id"}:
        return identity(degree)
    if not s:
        raise GroupError("parse_error", "an empty permutation")
    pos, perm = 0, identity(degree)
    while pos < len(s):
        if s[pos].isspace():
            pos += 1
            continue
        m = _CYCLE.match(s, pos)
        if not m:
            raise GroupError(
                "parse_error", f"cannot read `{text}` as cycle notation such as (1 2 3)(4 5)"
            )
        pos = m.end()
        nums = [int(t) for t in re.split(r"[\s,]+", m.group(1) or "") if t]
        if len(set(nums)) != len(nums):
            raise GroupError("parse_error", f"a point repeats inside one cycle of `{text}`")
        for v in nums:
            if not 1 <= v <= degree:
                raise GroupError("parse_error", f"point {v} is outside 1..{degree} in `{text}`")
        step = list(range(degree))
        for i, v in enumerate(nums):
            step[v - 1] = nums[(i + 1) % len(nums)] - 1
        perm = compose(perm, tuple(step))
    return perm


# ----------------------------------------------------------------------------------- table groups


class Tab:
    """A finite group by its multiplication table; element 0 is the identity, `mul[a][b] = ab`."""

    def __init__(self, mul: list[list[int]]) -> None:
        self.n = len(mul)
        self.mul = mul
        self.inv = [0] * self.n
        for a in range(self.n):
            row = mul[a]
            for b in range(self.n):
                if row[b] == 0:
                    self.inv[a] = b
                    break

    # -- basic
    @cached_property
    def orders(self) -> list[int]:
        out = []
        for a in range(self.n):
            k, x = 1, a
            while x != 0:
                x = self.mul[x][a]
                k += 1
            out.append(k)
        return out

    @cached_property
    def abelian(self) -> bool:
        m = self.mul
        return all(m[a][b] == m[b][a] for a in range(self.n) for b in range(a))

    @cached_property
    def exponent(self) -> int:
        e = 1
        for o in self.orders:
            e = e * o // math.gcd(e, o)
        return e

    @cached_property
    def cyclic(self) -> bool:
        return any(o == self.n for o in self.orders)

    def conj(self, g: int, x: int) -> int:
        """g x g^-1."""
        return self.mul[self.mul[g][x]][self.inv[g]]

    def closure(self, gens: list[int] | set[int] | frozenset[int]) -> frozenset[int]:
        gl = [g for g in set(gens) if g != 0]
        seen = {0}
        frontier = [0]
        mul = self.mul
        while frontier:
            nxt = []
            for x in frontier:
                row = mul[x]
                for g in gl:
                    y = row[g]
                    if y not in seen:
                        seen.add(y)
                        nxt.append(y)
            frontier = nxt
        return frozenset(seen)

    @cached_property
    def classes(self) -> list[list[int]]:
        seen = [False] * self.n
        out: list[list[int]] = []
        for x in range(self.n):
            if seen[x]:
                continue
            cls = sorted({self.conj(g, x) for g in range(self.n)})
            for y in cls:
                seen[y] = True
            out.append(cls)
        return out

    @cached_property
    def class_of(self) -> list[int]:
        out = [0] * self.n
        for i, cls in enumerate(self.classes):
            for x in cls:
                out[x] = i
        return out

    @cached_property
    def center(self) -> frozenset[int]:
        m = self.mul
        return frozenset(z for z in range(self.n) if all(m[z][g] == m[g][z] for g in range(self.n)))

    @cached_property
    def derived(self) -> frozenset[int]:
        m, inv = self.mul, self.inv
        comms = {m[m[a][b]][m[inv[a]][inv[b]]] for a in range(self.n) for b in range(self.n)}
        return self.closure(comms)

    def conjugate_set(self, g: int, s: frozenset[int] | set[int]) -> frozenset[int]:
        return frozenset(self.conj(g, x) for x in s)

    def is_normal(self, h: frozenset[int], gens: list[int] | None = None) -> bool:
        """gHg^-1 is inside H for every g, tested on a generating set of H."""
        test = gens if gens is not None else list(h)
        return all(self.conj(g, x) in h for g in range(self.n) for x in test)

    def is_normal_by_classes(self, h: frozenset[int]) -> bool:
        """A second route: H is normal exactly when it is a union of conjugacy classes."""
        return all(
            all(x in h for x in cls) if cls[0] in h else not any(x in h for x in cls)
            for cls in self.classes
        )

    def centralizer(self, s: frozenset[int] | set[int]) -> frozenset[int]:
        m = self.mul
        return frozenset(g for g in range(self.n) if all(m[g][x] == m[x][g] for x in s))

    def normalizer(self, h: frozenset[int]) -> frozenset[int]:
        return frozenset(g for g in range(self.n) if self.conjugate_set(g, h) == h)

    def left_cosets(self, h: frozenset[int]) -> list[list[int]]:
        seen: set[int] = set()
        out = []
        for g in range(self.n):
            if g in seen:
                continue
            c = sorted(self.mul[g][x] for x in h)
            seen.update(c)
            out.append(c)
        return out

    def right_cosets(self, h: frozenset[int]) -> list[list[int]]:
        seen: set[int] = set()
        out = []
        for g in range(self.n):
            if g in seen:
                continue
            c = sorted(self.mul[x][g] for x in h)
            seen.update(c)
            out.append(c)
        return out

    def restrict(self, subset: frozenset[int] | list[int]) -> Tab:
        elems = sorted(subset)
        pos = {e: i for i, e in enumerate(elems)}
        return Tab([[pos[self.mul[a][b]] for b in elems] for a in elems])

    def quotient(self, normal: frozenset[int]) -> tuple[Tab, list[list[int]]]:
        cosets = self.left_cosets(normal)
        where = {x: i for i, c in enumerate(cosets) for x in c}
        # identity coset first
        table = [[where[self.mul[c1[0]][c2[0]]] for c2 in cosets] for c1 in cosets]
        return Tab(table), cosets

    def generating_set(self) -> list[int]:
        """A small generating set: greedy, largest order first (deterministic)."""
        order = sorted(range(1, self.n), key=lambda x: (-self.orders[x], x))
        gens: list[int] = []
        sub = frozenset({0})
        for g in order:
            if g in sub:
                continue
            gens.append(g)
            sub = self.closure(gens)
            if len(sub) == self.n:
                break
        return gens

    def signature(self) -> tuple[object, ...]:
        return (
            self.n,
            tuple(sorted(Counter(self.orders).items())),
            tuple(sorted(len(c) for c in self.classes)),
            len(self.center),
            len(self.derived),
        )

    def profile(self) -> list[tuple[int, int]]:
        sizes = [len(c) for c in self.classes]
        return [(self.orders[x], sizes[self.class_of[x]]) for x in range(self.n)]


MAX_SUBGROUPS = 600


def cyclic_generators(t: Tab) -> list[tuple[int, frozenset[int]]]:
    """One (generator, subgroup) for each cyclic subgroup, trivial excluded."""
    seen: dict[frozenset[int], int] = {}
    for g in range(1, t.n):
        c = t.closure([g])
        if c not in seen:
            seen[c] = g
    return [(g, c) for c, g in seen.items()]


def all_subgroups(t: Tab, cap: int = MAX_SUBGROUPS) -> dict[frozenset[int], list[int]]:
    """Every subgroup with a generating list, by joining with cyclic subgroups until nothing new appears."""
    cyc = cyclic_generators(t)
    triv = frozenset({0})
    subs: dict[frozenset[int], list[int]] = {triv: []}
    queue = [triv]
    while queue:
        h = queue.pop()
        hg = subs[h]
        for g, _c in cyc:
            if g in h:
                continue
            k = t.closure([*hg, g])
            if k not in subs:
                subs[k] = [*hg, g]
                queue.append(k)
                if len(subs) > cap:
                    raise GroupError("resource_limit", f"more than {cap} subgroups")
    return subs


def subgroup_conjugacy(t: Tab, subs: dict[frozenset[int], list[int]]) -> dict[frozenset[int], int]:
    """Class id (by smallest member in a fixed order) of every subgroup."""
    keyed: dict[frozenset[int], int] = {}
    order = sorted(subs, key=lambda s: (len(s), sorted(s)))
    for h in order:
        if h in keyed:
            continue
        cid = len({v for v in keyed.values()})
        cid = max(keyed.values(), default=-1) + 1
        for g in range(t.n):
            c = t.conjugate_set(g, h)
            keyed[c] = cid
    return keyed


def normal_subgroups(t: Tab, cap: int = MAX_SUBGROUPS) -> dict[frozenset[int], list[int]]:
    """Every normal subgroup: the joins of the subgroups generated by single conjugacy classes."""
    base = [(cls, t.closure(cls)) for cls in t.classes if cls[0] != 0]
    triv = frozenset({0})
    out: dict[frozenset[int], list[int]] = {triv: []}
    queue = [triv]
    while queue:
        n = queue.pop()
        ng = out[n]
        for cls, c in base:
            if c <= n:
                continue
            k = t.closure([*ng, *cls])
            # k is generated by whole conjugacy classes, so it is normal
            if k not in out:
                out[k] = [*ng, *cls]
                queue.append(k)
                if len(out) > cap:
                    raise GroupError("resource_limit", f"more than {cap} normal subgroups")
    return out


def derived_series(t: Tab) -> list[frozenset[int]]:
    cur = frozenset(range(t.n))
    out = [cur]
    while len(cur) > 1:
        sub = t.restrict(cur)
        nxt = frozenset(sorted(cur)[i] for i in sub.derived)
        if nxt == cur:
            break
        out.append(nxt)
        cur = nxt
    return out


# ---------------------------------------------------------------------------------- isomorphisms


def find_isomorphism(a: Tab, b: Tab, budget: int = 400_000) -> list[int] | str | None:
    """A bijective homomorphism a -> b (as a list of images), None if the search proves there is none,
    "undecided" when the work budget ran out."""
    if a.n != b.n:
        return None
    if a.signature() != b.signature():
        return None
    gens = a.generating_set()
    pa, pb = a.profile(), b.profile()
    cands = [[y for y in range(b.n) if pb[y] == pa[g]] for g in gens]
    work = 0

    def extend(images: list[int]) -> list[int] | None:
        phi = [-1] * a.n
        phi[0] = 0
        frontier = [0]
        while frontier:
            nxt = []
            for x in frontier:
                for g, h in zip(gens, images, strict=True):
                    y = a.mul[x][g]
                    v = b.mul[phi[x]][h]
                    if phi[y] == -1:
                        phi[y] = v
                        nxt.append(y)
                    elif phi[y] != v:
                        return None
            frontier = nxt
        return phi

    def rec(k: int, images: list[int]) -> list[int] | str | None:
        nonlocal work
        if k == len(gens):
            work += a.n
            phi = extend(images)
            if phi is None or len(set(phi)) != a.n:
                return None
            if all(
                phi[a.mul[x][y]] == b.mul[phi[x]][phi[y]] for x in range(a.n) for y in range(a.n)
            ):
                return phi
            return None
        for y in cands[k]:
            work += 1
            if work > budget:
                return "undecided"
            r = rec(k + 1, [*images, y])
            if r == "undecided":
                return r
            if r is not None:
                return r
        return None

    res = rec(0, [])
    return res


def abelian_invariants(t: Tab) -> list[int]:
    """Invariant factors of an abelian group, from its element-order counts (cyclic factors, prime-power form)."""
    counts = Counter(t.orders)
    n = t.n
    out: list[tuple[int, int]] = []  # prime power orders, e.g. [(2,1),(2,2),(3,1)]
    for p in {q for q in _prime_factors(n)}:
        e = 0
        m = n
        while m % p == 0:
            m //= p
            e += 1

        # number of elements with p^j x = 0 : sum of counts of orders dividing p^j
        def killed(j: int, p: int = p) -> int:
            return sum(c for o, c in counts.items() if (p**j) % o == 0)

        ranks = []
        prev = 1
        for j in range(1, e + 1):
            cur = killed(j)
            ranks.append(round(math.log(cur, p)) - round(math.log(prev, p)))
            prev = cur
        # ranks[j-1] = number of cyclic factors of order >= p^j
        for j in range(e, 0, -1):
            ge = ranks[j - 1]
            gt = ranks[j] if j < e else 0
            out.extend([(p, j)] * (ge - gt))
    return sorted(p**j for p, j in out)


def _prime_factors(n: int) -> list[int]:
    out, p = [], 2
    while n > 1:
        if n % p == 0:
            out.append(p)
            while n % p == 0:
                n //= p
        p += 1
    return out
