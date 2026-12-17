"""Feynman rules and diagrams of real scalar and Yukawa theories, from the user's own Lagrangian.

The user writes the interaction terms (``-\\frac{\\lambda}{4!}\\phi^4``), the field content, the
external operators of the correlator and the order in each coupling. Nothing is assumed about the
normalisation: the coefficient is read from the term.

Two routes that share no code decide every result:

* the enumeration (``enumerate_vector``) writes down every complete Wick pairing of the external
  operators and of the field slots of the vertices of the Dyson expansion, groups the pairings by
  graph isomorphism and records, per diagram, the number of pairings ``N`` and the sign of the
  Grassmann reordering;
* the check (``verify``) recomputes, from the diagram's graph alone, its symmetry factor as the
  order of the automorphism group, the number of pairings from
  ``N = (prod n_t! * prod (prod_a n_{t,a}!)^{n_t}) / |Aut|``, the closed-form total number of
  pairings (``(m-1)!!`` per scalar species, ``p!`` per Dirac species), the sign from the closed
  fermion loops and the matching of the open lines, and that no two diagrams are isomorphic.

Propagators and loop integrals are never evaluated: a diagram's value is its vertex factors and
its symmetry factor.
"""

from __future__ import annotations

import itertools
import math
import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Literal

import sympy as sp
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ..latexprint import to_latex

MAX_FIELDS = 12  # external operators plus field slots of all vertices
MAX_VERTICES = 6
MAX_CLASSES = 120

Kind = Literal["s", "psi", "psibar"]
Edge = tuple[int, int, str, str, int]  # node a, node b, species, "s" or "f", multiplicity


class FeynmanDiagramsInput(BaseModel):
    """Perturbation theory of the user's interaction terms; every convention is the user's."""

    model_config = ConfigDict(extra="forbid")

    action: Literal["vertices", "diagrams", "count"]
    fields: dict[str, Literal["real_scalar", "dirac_fermion"]] = Field(
        min_length=1,
        max_length=6,
        description="Field name (phi, chi, psi) to kind. Free parts are taken canonical.",
    )
    couplings: list[str] = Field(
        min_length=1, max_length=6, description="Names of the coupling constants (lambda, g)."
    )
    interaction: list[str] = Field(
        min_length=1,
        max_length=6,
        description="LaTeX interaction terms of L as the user writes them, one term per entry, "
        "with sign and normalisation, e.g. '-\\\\frac{\\\\lambda}{4!}\\\\phi^4'.",
    )
    external: list[str] | None = Field(
        default=None,
        max_length=8,
        description="Operators of the correlator in order ('phi', 'psi', 'psibar'); [] is a "
        "vacuum diagram. Required for diagrams and count.",
    )
    order: dict[str, int] | None = Field(
        default=None,
        description="Power of each coupling (exact order). Required for diagrams and count.",
    )
    select: Literal["connected", "normalized", "all", "one_particle_irreducible"] | None = Field(
        default=None,
        description="connected; normalized (no vacuum bubbles); all (the numerator with vacuum "
        "bubbles); one_particle_irreducible (needs amputated). Required for diagrams and count.",
    )
    amputated: bool | None = Field(
        default=None,
        description="Whether the external propagators are removed. Required for diagrams and count.",
    )


@dataclass(frozen=True)
class Term:
    index: int
    text: str
    coeff: Fraction
    couplings: tuple[tuple[str, int], ...]
    scalars: tuple[tuple[str, int], ...]
    fermion: str | None

    def slots(self) -> list[tuple[str, Kind]]:
        out: list[tuple[str, Kind]] = []
        if self.fermion:
            out += [(self.fermion, "psibar"), (self.fermion, "psi")]
        for name, power in self.scalars:
            out += [(name, "s")] * power
        return out

    def multiplicity(self) -> int:
        return math.prod(math.factorial(p) for _, p in self.scalars)


class _Refusal(Exception):
    def __init__(self, status: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


def _bad(message: str) -> _Refusal:
    return _Refusal("parse_error", message)


def _norm(name: str) -> str:
    return re.sub(r"[\\{}\s]", "", name)


_NAME = re.compile(r"(\\[A-Za-z]+|[A-Za-z])(?:_(\{[^{}]*\}|[A-Za-z0-9]))?")


def _read_braced(s: str, i: int) -> tuple[str, int]:
    if i >= len(s) or s[i] != "{":
        raise _bad("Expected a braced group in an interaction term.")
    depth = 0
    for j in range(i, len(s)):
        depth += s[j] == "{"
        depth -= s[j] == "}"
        if depth == 0:
            return s[i + 1 : j], j + 1
    raise _bad("Unbalanced braces in an interaction term.")


def _read_power(s: str, i: int) -> tuple[int, int]:
    if i < len(s) and s[i] == "^":
        if i + 1 < len(s) and s[i + 1] == "{":
            body, j = _read_braced(s, i + 1)
            if not body.strip().isdigit():
                raise _bad("Only positive integer powers are read in an interaction term.")
            return int(body), j
        if i + 1 < len(s) and s[i + 1].isdigit():
            return int(s[i + 1]), i + 2
        raise _bad("Only positive integer powers are read in an interaction term.")
    return 1, i


def _read_atom(s: str, i: int) -> tuple[str, Any, int, int]:
    """One atom: ('num', value, power, next), ('name', name, power, next) or ('bar', name, ...)."""
    m = re.match(r"\d+", s[i:])
    if m:
        value = Fraction(int(m.group()))
        j = i + m.end()
        if j < len(s) and s[j] == "!":
            value = Fraction(math.factorial(int(m.group())))
            j += 1
        power, j = _read_power(s, j)
        return "num", value**power, 1, j
    bar = re.match(r"\\(?:bar|overline)(?![A-Za-z])\s*", s[i:])
    if bar:
        j = i + bar.end()
        if j < len(s) and s[j] == "{":
            body, j = _read_braced(s, j)
            nm = _NAME.fullmatch(body.strip())
            if not nm:
                raise _bad("A barred field must be a single field name.")
            name = _norm(body)
        else:
            nm = _NAME.match(s, j)
            if not nm:
                raise _bad("A barred field must be a single field name.")
            name, j = _norm(nm.group()), nm.end()
        power, j = _read_power(s, j)
        return "bar", name, power, j
    nm = _NAME.match(s, i)
    if nm:
        name = _norm(nm.group())
        power, j = _read_power(s, nm.end())
        return "name", name, power, j
    raise _bad(f"Cannot read {s[i : i + 12]!r} in an interaction term.")


def _skip(s: str, i: int) -> int:
    while i < len(s):
        if s[i].isspace() or s[i] in "*":
            i += 1
        elif s.startswith(("\\cdot", "\\,", "\\;", "\\!"), i):
            i += 5 if s.startswith("\\cdot", i) else 2
        else:
            break
    return i


def _coefficient(group: str, couplings: set[str]) -> tuple[Fraction, Counter[str]]:
    """A product/quotient of integers, factorials and couplings (no fields)."""
    value = Fraction(1)
    cps: Counter[str] = Counter()
    i, divide = 0, False
    group = group.strip()
    while True:
        i = _skip(group, i)
        if i >= len(group):
            break
        if group[i] == "/":
            divide, i = True, i + 1
            continue
        kind, val, power, i = _read_atom(group, i)
        if kind == "num":
            value = value / val if divide else value * val
        elif kind == "name" and val in couplings:
            cps[val] += -power if divide else power
        else:
            raise _bad(f"{val!r} inside a coefficient is not a declared coupling or a number.")
        divide = False
    return value, cps


def read_term(index: int, text: str, fields: Mapping[str, str], couplings: set[str]) -> Term:
    s = text.strip()
    sign = 1
    while s and s[0] in "+-":
        sign *= -1 if s[0] == "-" else 1
        s = s[1:].lstrip()
    if not s or any(ch in s for ch in "()") or re.search(r"[^\\{^_]\s*[+-]", s):
        raise _bad("Give one product term per interaction entry, with no sums or brackets.")
    coeff = Fraction(sign)
    cps: Counter[str] = Counter()
    scalars: Counter[str] = Counter()
    psi: Counter[str] = Counter()
    psibar: Counter[str] = Counter()
    i, divide = 0, False
    while True:
        i = _skip(s, i)
        if i >= len(s):
            break
        if s[i] == "/":
            divide, i = True, i + 1
            continue
        frac = re.match(r"\\[dt]?frac(?![A-Za-z])\s*", s[i:])
        if frac:
            num, j = _read_braced(s, i + frac.end())
            j = _skip(s, j)
            den, j = _read_braced(s, j)
            n_val, n_cp = _coefficient(num, couplings)
            d_val, d_cp = _coefficient(den, couplings)
            coeff *= n_val / d_val
            cps.update(n_cp)
            cps.subtract(d_cp)
            i = j
            continue
        kind, val, power, i = _read_atom(s, i)
        if kind == "num":
            coeff = coeff / val if divide else coeff * val
        elif kind == "bar":
            if fields.get(val) != "dirac_fermion":
                raise _bad(f"{val!r} is barred but is not a declared Dirac field.")
            psibar[val] += power
        elif val in couplings:
            cps[val] += -power if divide else power
        elif val in fields:
            if fields[val] == "real_scalar":
                scalars[val] += power
            else:
                psi[val] += power
        else:
            raise _bad(f"{val!r} is neither a declared field nor a declared coupling.")
        divide = False
    if any(v < 0 for v in cps.values()):
        raise _bad("A coupling in a denominator is not a polynomial interaction.")
    cps = Counter({k: v for k, v in cps.items() if v})
    if not cps:
        raise _Refusal(
            "unsupported",
            "Every interaction term must carry a coupling: the order in the couplings counts vertices.",
        )
    fermion: str | None = None
    if psi or psibar:
        if set(psi) != set(psibar) or len(psi) != 1 or psi != psibar or sum(psi.values()) != 1:
            raise _Refusal(
                "unsupported",
                "A fermion term must contain exactly one barred and one unbarred copy of one Dirac "
                "field (a Yukawa-type bilinear); other fermion structures are not covered.",
            )
        fermion = next(iter(psi))
    degree = sum(scalars.values()) + (2 if fermion else 0)
    if degree < 3:
        raise _Refusal(
            "unsupported",
            "Terms of degree below 3 (mass or kinetic insertions) are not covered; use a "
            "polynomial interaction of degree at least 3.",
        )
    return Term(
        index,
        text.strip(),
        coeff,
        tuple(sorted(cps.items())),
        tuple(sorted(scalars.items())),
        fermion,
    )


def _read_operator(text: str, fields: Mapping[str, str]) -> tuple[str, Kind]:
    s = text.strip()
    m = re.fullmatch(r"(?:\\(?:bar|overline)\s*\{?\s*(\\?[A-Za-z]+(?:_\{?\w+\}?)?)\s*\}?)", s)
    if m:
        name = _norm(m.group(1))
        if fields.get(name) != "dirac_fermion":
            raise _bad(f"External {text!r}: {name!r} is not a declared Dirac field.")
        return name, "psibar"
    name = _norm(s)
    if name.endswith("bar") and fields.get(name[:-3]) == "dirac_fermion":
        return name[:-3], "psibar"
    if name in fields:
        return name, "s" if fields[name] == "real_scalar" else "psi"
    raise _bad(f"External operator {text!r} is not a declared field.")


@dataclass
class Setup:
    fields: Mapping[str, str]
    terms: list[Term]
    external: list[tuple[str, Kind]]
    order: dict[str, int]
    select: str
    amputated: bool
    couplings: list[str] = field(default_factory=list)


@dataclass
class DiagramRecord:
    counts: tuple[int, ...]
    graph: tuple[Edge, ...]
    n_pairings: int
    sign: int
    sym_factor: Fraction


def node_layout(setup: Setup, counts: tuple[int, ...]) -> list[tuple[str, int]]:
    """Node types: external operators in order, then vertices in term order."""
    nodes: list[tuple[str, int]] = [("e", k) for k in range(len(setup.external))]
    for term, n in zip(setup.terms, counts, strict=True):
        nodes += [("v", term.index)] * n
    return nodes


def node_slots(setup: Setup, counts: tuple[int, ...]) -> list[list[tuple[str, Kind]]]:
    out: list[list[tuple[str, Kind]]] = [[op] for op in setup.external]
    for term, n in zip(setup.terms, counts, strict=True):
        out += [term.slots() for _ in range(n)]
    return out


def vertex_counts(setup: Setup) -> list[tuple[int, ...]]:
    needed = setup.order
    terms = setup.terms
    limit = max(needed.values(), default=0)
    found: list[tuple[int, ...]] = []
    for counts in itertools.product(range(limit + 1), repeat=len(terms)):
        total: Counter[str] = Counter()
        for term, n in zip(terms, counts, strict=True):
            for c, p in term.couplings:
                total[c] += n * p
        if all(total[c] == needed.get(c, 0) for c in set(total) | set(needed)):
            found.append(counts)
    return found


def _norm_factor(setup: Setup, counts: tuple[int, ...]) -> int:
    value = math.prod(math.factorial(n) for n in counts)
    for term, n in zip(setup.terms, counts, strict=True):
        value *= term.multiplicity() ** n
    return value


def _parity(seq: list[int]) -> int:
    inv = sum(1 for a in range(len(seq)) for b in range(a + 1, len(seq)) if seq[a] > seq[b])
    return -1 if inv % 2 else 1


def _canonical(
    edges: Counter[tuple[int, int, str, str]], types: list[tuple[str, int]]
) -> tuple[tuple[Edge, ...], list[int]]:
    n_ext = sum(1 for t in types if t[0] == "e")
    groups: dict[int, list[int]] = {}
    for node in range(n_ext, len(types)):
        groups.setdefault(types[node][1], []).append(node)
    best: tuple[Edge, ...] | None = None
    best_map: list[int] = list(range(len(types)))
    group_list = list(groups.values())
    for perms in itertools.product(*[itertools.permutations(g) for g in group_list]):
        mapping = list(range(len(types)))
        for g, p in zip(group_list, perms, strict=True):
            for old, new in zip(g, p, strict=True):
                mapping[old] = new
        relabelled: Counter[Edge] = Counter()
        for (a, b, sp_, kind), m in edges.items():
            x, y = mapping[a], mapping[b]
            if kind == "s" and x > y:
                x, y = y, x
            relabelled[(x, y, sp_, kind, 0)] += m
        key = tuple(sorted((x, y, s_, k, m) for (x, y, s_, k, _), m in relabelled.items()))
        if best is None or key < best:
            best, best_map = key, mapping
    if best is None:
        raise _Refusal("internal_error", "No canonical form.")
    return best, best_map


def _enumerate_vector(
    setup: Setup, counts: tuple[int, ...]
) -> list[tuple[tuple[Edge, ...], int, int]]:
    types = node_layout(setup, counts)
    slot_lists = node_slots(setup, counts)
    flat: list[tuple[int, str, Kind]] = [
        (node, sp_, kind) for node, slots in enumerate(slot_lists) for sp_, kind in slots
    ]
    ferm_pos = {i: k for k, i in enumerate(i for i, (_, _, kd) in enumerate(flat) if kd != "s")}
    memo: dict[tuple[Any, ...], tuple[tuple[Edge, ...]]] = {}
    classes: dict[tuple[Edge, ...], list[Any]] = {}
    n = len(flat)

    def finish(pairs: list[tuple[int, int]]) -> None:
        edges: Counter[tuple[int, int, str, str]] = Counter()
        seq: list[int] = []
        for i, j in pairs:
            (ni, si, ki), (nj, _, _kj) = flat[i], flat[j]
            if ki == "s":
                edges[(min(ni, nj), max(ni, nj), si, "s")] += 1
            else:
                psi_i, bar_i = (i, j) if ki == "psi" else (j, i)
                edges[(flat[bar_i][0], flat[psi_i][0], si, "f")] += 1
                seq += [ferm_pos[psi_i], ferm_pos[bar_i]]
        sign = _parity(seq) if seq else 1
        raw = tuple(sorted(edges.items()))
        if raw not in memo:
            memo[raw] = (_canonical(edges, types)[0],)
        key = memo[raw][0]
        entry = classes.setdefault(key, [0, set()])
        entry[0] += 1
        entry[1].add(sign)

    def rec(free: list[int], pairs: list[tuple[int, int]]) -> None:
        if not free:
            finish(pairs)
            return
        first, rest = free[0], free[1:]
        _, s1, k1 = flat[first]
        for idx, other in enumerate(rest):
            _, s2, k2 = flat[other]
            ok = s1 == s2 and ((k1 == "s" and k2 == "s") or {k1, k2} == {"psi", "psibar"})
            if ok:
                rec(rest[:idx] + rest[idx + 1 :], [*pairs, (first, other)])

    rec(list(range(n)), [])
    out: list[tuple[tuple[Edge, ...], int, int]] = []
    for key, (npair, signs) in classes.items():
        if len(signs) != 1:
            raise _Refusal("not_verified", "Pairings of one diagram disagree in sign.")
        out.append((key, npair, next(iter(signs))))
    return out


# --- the independent check -------------------------------------------------------------------


def _aut_order(setup: Setup, counts: tuple[int, ...], graph: tuple[Edge, ...]) -> int:
    types = node_layout(setup, counts)
    n_ext = len(setup.external)
    groups: dict[int, list[int]] = {}
    for node in range(n_ext, len(types)):
        groups.setdefault(types[node][1], []).append(node)
    target = {(a, b, s_, k): m for a, b, s_, k, m in graph}
    group_list = list(groups.values())
    valid = 0
    for perms in itertools.product(*[itertools.permutations(g) for g in group_list]):
        mapping = list(range(len(types)))
        for g, p in zip(group_list, perms, strict=True):
            for old, new in zip(g, p, strict=True):
                mapping[old] = new
        image: Counter[tuple[int, int, str, str]] = Counter()
        for (a, b, s_, k), m in target.items():
            x, y = mapping[a], mapping[b]
            if k == "s" and x > y:
                x, y = y, x
            image[(x, y, s_, k)] += m
        valid += dict(image) == target
    factor = 1
    for (a, b, _, k), m in target.items():
        factor *= math.factorial(m)
        if a == b and k == "s":
            factor *= 2**m
    return valid * factor


def _components(n_nodes: int, graph: tuple[Edge, ...]) -> list[set[int]]:
    parent = list(range(n_nodes))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b, _, _, _ in graph:
        parent[find(a)] = find(b)
    comps: dict[int, set[int]] = {}
    for x in range(n_nodes):
        comps.setdefault(find(x), set()).add(x)
    return list(comps.values())


def structural_sign(setup: Setup, counts: tuple[int, ...], graph: tuple[Edge, ...]) -> int:
    """(-1)^(closed fermion loops) times the parity of the matching of the open external lines."""
    n_ext = len(setup.external)
    nxt: dict[int, int] = {}
    for a, b, _, k, m in graph:
        if k == "f":
            for _ in range(m):
                nxt[a] = b
    ext_psi = [i for i, (_, kd) in enumerate(setup.external) if kd == "psi"]
    ferm_order = [i for i, (_, kd) in enumerate(setup.external) if kd != "s"]
    rank = {node: k for k, node in enumerate(ferm_order)}
    matched: dict[int, int] = {}
    for src, (_, kd) in enumerate(setup.external):
        if kd != "psibar":
            continue
        node = src
        while node in nxt:
            node = nxt[node]
            if node < n_ext:
                break
        matched[node] = src
    seq: list[int] = []
    for psi_node in ext_psi:
        seq += [rank[psi_node], rank[matched[psi_node]]]
    loops = _fermion_loops(setup, counts, graph)
    return int((-1) ** loops * (_parity(seq) if seq else 1))


def _total_pairings(setup: Setup, counts: tuple[int, ...]) -> int:
    per: Counter[tuple[str, Kind]] = Counter()
    for slots in node_slots(setup, counts):
        for slot in slots:
            per[slot] += 1
    total = 1
    for name in {s for s, _ in per}:
        if setup.fields[name] == "real_scalar":
            m = per[(name, "s")]
            total *= 0 if m % 2 else math.prod(range(m - 1, 0, -2)) if m else 1
        else:
            p, q = per[(name, "psi")], per[(name, "psibar")]
            total *= math.factorial(p) if p == q else 0
    return total


def _isomorphic(
    setup: Setup, counts: tuple[int, ...], g1: tuple[Edge, ...], g2: tuple[Edge, ...]
) -> bool:
    types = node_layout(setup, counts)
    n_ext = len(setup.external)
    groups: dict[int, list[int]] = {}
    for node in range(n_ext, len(types)):
        groups.setdefault(types[node][1], []).append(node)
    t2 = {(a, b, s_, k): m for a, b, s_, k, m in g2}
    group_list = list(groups.values())
    for perms in itertools.product(*[itertools.permutations(g) for g in group_list]):
        mapping = list(range(len(types)))
        for g, p in zip(group_list, perms, strict=True):
            for old, new in zip(g, p, strict=True):
                mapping[old] = new
        image: Counter[tuple[int, int, str, str]] = Counter()
        for a, b, s_, k, m in g1:
            x, y = mapping[a], mapping[b]
            if k == "s" and x > y:
                x, y = y, x
            image[(x, y, s_, k)] += m
        if dict(image) == t2:
            return True
    return False


def _degrees_ok(setup: Setup, counts: tuple[int, ...], graph: tuple[Edge, ...]) -> bool:
    slots = node_slots(setup, counts)
    need: Counter[tuple[int, str, str]] = Counter()
    for node, sl in enumerate(slots):
        for sp_, kind in sl:
            need[(node, sp_, kind)] += 1
    have: Counter[tuple[int, str, str]] = Counter()
    for a, b, s_, k, m in graph:
        if k == "s":
            have[(a, s_, "s")] += m
            have[(b, s_, "s")] += m
        else:
            have[(a, s_, "psibar")] += m
            have[(b, s_, "psi")] += m
    return need == have


def verify(
    setup: Setup, counts: tuple[int, ...], records: list[DiagramRecord]
) -> list[tuple[str, bool]]:
    norm = _norm_factor(setup, counts)
    total = _total_pairings(setup, counts)
    aut = [_aut_order(setup, counts, r.graph) for r in records]
    checks: list[tuple[str, bool]] = []
    checks.append(
        (
            "every graph uses exactly the field slots of its vertices and external operators",
            all(_degrees_ok(setup, counts, r.graph) for r in records),
        )
    )
    checks.append(
        (
            "symmetry factor equals the order of the graph's automorphism group",
            all(r.sym_factor == Fraction(a) for r, a in zip(records, aut, strict=True)),
        )
    )
    checks.append(
        (
            "Wick-pairing count equals (vertex factorials x n!) / symmetry factor for every diagram",
            all(Fraction(norm, a) == r.n_pairings for r, a in zip(records, aut, strict=True)),
        )
    )
    checks.append(
        (
            "pairings of all diagrams add up to the closed-form total number of Wick pairings",
            sum(r.n_pairings for r in records) == total
            and sum(Fraction(norm, a) for a in aut) == total,
        )
    )
    distinct = True
    for i, r in enumerate(records):
        for other in records[i + 1 :]:
            if _isomorphic(setup, counts, r.graph, other.graph):
                distinct = False
    checks.append(("no two listed diagrams are isomorphic (none is counted twice)", distinct))
    checks.append(
        (
            "fermion sign equals (-1)^(closed loops) times the parity of the open-line matching",
            all(r.sign == structural_sign(setup, counts, r.graph) for r in records),
        )
    )
    return checks


def build_records(setup: Setup, counts: tuple[int, ...]) -> list[DiagramRecord]:
    norm = _norm_factor(setup, counts)
    return [
        DiagramRecord(counts, graph, n, sign, Fraction(norm, n))
        for graph, n, sign in _enumerate_vector(setup, counts)
    ]


# --- properties ------------------------------------------------------------------------------


@dataclass
class Props:
    connected: bool
    vacuum_pieces: int
    loops: int
    irreducible: bool
    internal: Counter[str]
    legs: Counter[str]
    fermion_loops: int


def properties(setup: Setup, counts: tuple[int, ...], r: DiagramRecord) -> Props:
    types = node_layout(setup, counts)
    n_ext = len(setup.external)
    comps = _components(len(types), r.graph)
    connected = len(comps) == 1
    vacuum = sum(1 for c in comps if all(x >= n_ext for x in c))
    internal: Counter[str] = Counter()
    legs: Counter[str] = Counter()
    vertex_edges: list[tuple[int, int]] = []
    for a, b, s_, _, m in r.graph:
        if a >= n_ext and b >= n_ext:
            internal[s_] += m
            vertex_edges += [(a, b)] * m
        else:
            legs[s_] += m
    vertices = list(range(n_ext, len(types)))
    vcomps = _components(len(types), tuple((a, b, "", "", 1) for a, b in vertex_edges))
    n_vcomp = sum(1 for c in vcomps if any(x >= n_ext for x in c))
    loops = len(vertex_edges) - len(vertices) + n_vcomp
    irreducible = connected and bool(vertices)
    if irreducible:
        for skip in range(len(vertex_edges)):
            rest = tuple((a, b, "", "", 1) for k, (a, b) in enumerate(vertex_edges) if k != skip)
            sub = _components(len(types), rest)
            if sum(1 for c in sub if any(x >= n_ext for x in c)) > n_vcomp:
                irreducible = False
                break
        # an external leg must also not hang off an isolated direct line
        if any(a < n_ext and b < n_ext for a, b, _, _, _ in r.graph):
            irreducible = False
    fl = 0
    if abs(r.sign) == 1 and any(k == "f" for _, _, _, k, _ in r.graph):
        fl = _fermion_loops(setup, counts, r.graph)
    return Props(connected, vacuum, loops, irreducible, internal, legs, fl)


def _fermion_loops(setup: Setup, counts: tuple[int, ...], graph: tuple[Edge, ...]) -> int:
    n_ext = len(setup.external)
    nxt: dict[int, int] = {}
    for a, b, _, k, m in graph:
        if k == "f":
            for _ in range(m):
                nxt[a] = b
    open_nodes: set[int] = set()
    for i, (_, kd) in enumerate(setup.external):
        if kd == "psibar":
            node = i
            while node in nxt:
                node = nxt[node]
                if node < n_ext:
                    break
                open_nodes.add(node)
    seen: set[int] = set()
    loops = 0
    for start in nxt:
        if start < n_ext or start in open_nodes or start in seen:
            continue
        node = start
        while node not in seen:
            seen.add(node)
            node = nxt[node]
        loops += 1
    return loops


def selected(setup: Setup, props: Props) -> bool:
    if setup.select == "all":
        return True
    if setup.select == "connected":
        return props.connected
    if setup.select == "normalized":
        return props.vacuum_pieces == 0
    return props.irreducible


def _node_names(setup: Setup, counts: tuple[int, ...]) -> list[str]:
    names = [f"x{i + 1}" for i in range(len(setup.external))]
    v = 0
    for n in counts:
        for _ in range(n):
            v += 1
            names.append(f"v{v}")
    return names


def describe(setup: Setup, counts: tuple[int, ...], r: DiagramRecord) -> str:
    names = _node_names(setup, counts)
    parts = []
    for a, b, s_, k, m in r.graph:
        mult = f" x{m}" if m > 1 else ""
        if a == b:
            parts.append(f"{names[a]} self-loop [{s_}]{mult}")
        elif k == "f":
            parts.append(f"{names[a]} -> {names[b]} [{s_}]{mult}")
        else:
            parts.append(f"{names[a]} -- {names[b]} [{s_}]{mult}")
    return "; ".join(parts) if parts else "no lines"


def standard_name(setup: Setup, counts: tuple[int, ...], r: DiagramRecord, p: Props) -> str:
    n_ext = len(setup.external)
    types = node_layout(setup, counts)
    nv = len(types) - n_ext
    if nv == 0:
        return "free propagators (no vertex)"
    if not p.connected:
        return "disconnected product"
    internal_edges = [e for e in r.graph if e[0] >= n_ext and e[1] >= n_ext]
    loops_at: Counter[int] = Counter()
    between: Counter[tuple[int, int]] = Counter()
    for a, b, _, _, m in internal_edges:
        if a == b:
            loops_at[a] += m
        else:
            between[(a, b)] += m
    ext_at: Counter[int] = Counter()
    for a, b, _, _, m in r.graph:
        if a < n_ext <= b:
            ext_at[b] += m
        elif b < n_ext <= a:
            ext_at[a] += m
    if p.fermion_loops:
        return f"{p.loops}-loop diagram with {p.fermion_loops} closed fermion loop(s)"
    if n_ext == 0 and nv == 1 and sum(loops_at.values()) == 2:
        return "figure eight (two loops on one vertex)"
    if n_ext == 0 and nv == 2 and not loops_at and len(between) == 1:
        return "sunset (melon: all lines between two vertices)"
    if n_ext == 0 and nv == 2 and len(loops_at) == 2 and sum(between.values()) == 2:
        return "double bubble (a loop on each vertex, two lines between)"
    if n_ext == 2 and nv == 1 and p.loops == 1:
        return "tadpole on the propagator (one loop at a vertex)"
    if n_ext == 2 and nv == 2 and p.loops == 2 and not loops_at and len(ext_at) == 2:
        return "sunset (three lines between the vertices)"
    if n_ext == 2 and nv == 2 and len(loops_at) == 1 and len(ext_at) == 1:
        return "double scoop (both externals on one vertex, loop on the other)"
    if n_ext == 2 and nv == 2 and len(loops_at) == 2:
        return "chain of two tadpoles (a loop on each vertex)"
    if p.loops == 0 and nv == 1:
        return "contact vertex (tree)"
    if p.loops == 0:
        return "tree exchange"
    if p.loops == 1 and nv == 2 and n_ext == 4 and not loops_at:
        groups = sorted(
            tuple(
                sorted(
                    i + 1
                    for a, b, _, _, _ in r.graph
                    for i in (a, b)
                    if i < n_ext and (a == v or b == v)
                )
            )
            for v in range(n_ext, n_ext + 2)
        )
        return f"one-loop bubble, externals grouped {groups[0]} | {groups[1]}"
    if any(k == "f" for _, _, _, k, _ in r.graph):
        ext_f = [k for k, (_, kd) in enumerate(setup.external) if kd != "s"]
        ext_s = n_ext - len(ext_f)
        if p.loops == 1 and nv == 2 and len(ext_f) == 2 and ext_s == 0:
            return "fermion self-energy (one loop)"
        if p.loops == 1 and nv == 3 and len(ext_f) == 2 and ext_s == 1:
            return "vertex correction (one loop)"
    return f"{p.loops}-loop diagram with {nv} vertices"


# --- the operation ---------------------------------------------------------------------------


def _result(
    status: str,
    message: str,
    *,
    rows: list[dict[str, Any]] | None = None,
    checks: list[Any] | None = None,
    conditions: list[str] | None = None,
) -> dict[str, Any]:
    return dict(
        status=status,
        message=message,
        rows=rows or [],
        checks=checks or [],
        conditions=conditions or [],
    )


CONVENTIONS = [
    "Free parts are taken canonical (real scalar (1/2)(d phi)^2 - (1/2) m^2 phi^2, Dirac psibar (i d-slash - m) psi).",
    "Vertex factor = i x (coefficient of the term as you wrote it) x prod n_a! over the n_a identical fields of the term.",
    "A diagram's factor is the product of its vertex factors divided by its symmetry factor, times (-1) per closed fermion loop and for the ordering of open fermion lines; propagators and loop integrals are not evaluated.",
]


def read_setup(args: FeynmanDiagramsInput) -> Setup:
    fields = {_norm(k): v for k, v in args.fields.items()}
    couplings = [_norm(c) for c in args.couplings]
    if len(set(couplings)) != len(couplings) or set(couplings) & set(fields):
        raise _bad("Coupling names must be distinct and different from the fields.")
    terms = [read_term(i, t, fields, set(couplings)) for i, t in enumerate(args.interaction)]
    external: list[tuple[str, Kind]] = []
    order: dict[str, int] = {}
    select, amputated = "connected", False
    if args.action != "vertices":
        missing = [
            n
            for n, v in (
                ("external", args.external),
                ("order", args.order),
                ("select", args.select),
                ("amputated", args.amputated),
            )
            if v is None
        ]
        if missing:
            raise _Refusal(
                "parse_error",
                "These choices are yours and have no default: " + ", ".join(missing) + ".",
            )
        if (
            args.external is None
            or args.order is None
            or args.select is None
            or args.amputated is None
        ):
            raise _bad("Missing choice.")
        external = [_read_operator(e, fields) for e in args.external]
        order = {_norm(k): v for k, v in args.order.items()}
        used = {c for t in terms for c, _ in t.couplings}
        if set(order) != used:
            raise _bad("Give the order in every coupling that the terms contain, and only those.")
        if any(v < 0 or v > 6 for v in order.values()):
            raise _Refusal("resource_limit", "Orders above 6 in a coupling are not enumerated.")
        select, amputated = args.select, args.amputated
        if select == "one_particle_irreducible":
            if not amputated:
                raise _Refusal(
                    "conditions_not_satisfied",
                    "One-particle-irreducible diagrams are defined with the external propagators removed: set amputated to true.",
                )
            if not external:
                raise _Refusal("unsupported", "A vacuum diagram has no 1PI part to list.")
        if select == "normalized" and not external:
            raise _Refusal(
                "unsupported", "A vacuum correlator has no normalized form; use connected or all."
            )
    return Setup(fields, terms, external, order, select, amputated, couplings)


def _vertex_rows(setup: Setup) -> tuple[list[dict[str, Any]], list[Any]]:
    rows: list[dict[str, Any]] = []
    checks: list[Any] = []
    i = sp.I
    for term in setup.terms:
        coupling = sp.Mul(*[sp.Symbol(c) ** p for c, p in term.couplings])
        factor = i * sp.Rational(term.coeff.numerator, term.coeff.denominator) * coupling
        factor *= term.multiplicity()
        legs = ", ".join(f"{n}^{p}" if p > 1 else n for n, p in term.scalars)
        if term.fermion:
            legs = f"{term.fermion}bar, {term.fermion}" + (f", {legs}" if legs else "")
        # independent recount: species-preserving assignments of labelled legs to the slots
        slot_kinds = term.slots()
        recount = sum(
            1
            for perm in itertools.permutations(range(len(slot_kinds)))
            if all(slot_kinds[perm[k]] == slot_kinds[k] for k in range(len(slot_kinds)))
        )
        ok = recount == term.multiplicity()
        checks.append(
            {
                "name": f"vertex {term.index + 1}: combinatorial factor {term.multiplicity()} recounted by listing the leg assignments",
                "passed": bool(ok),
            }
        )
        rows.append(
            {
                "label": f"vertex:{term.index + 1}",
                "latex": to_latex(factor),
                "condition": f"from {term.text} (coefficient {term.coeff}); legs {legs}; "
                f"combinatorial factor {term.multiplicity()}",
            }
        )
    return rows, checks


def op_feynman_diagrams(payload: dict[str, Any]) -> dict[str, Any]:
    try:
        args = FeynmanDiagramsInput.model_validate(payload.get("input", payload))
    except ValidationError:
        return _result(
            "parse_error",
            "Give action, fields, couplings and interaction terms (and, for diagrams and count, "
            "external, order, select and amputated).",
        )
    try:
        return _run(args)
    except _Refusal as exc:
        return _result(exc.status, exc.message)


def _run(args: FeynmanDiagramsInput) -> dict[str, Any]:
    setup = read_setup(args)
    if args.action == "vertices":
        rows, checks = _vertex_rows(setup)
        status = "ok" if all(c["passed"] for c in checks) else "not_verified"
        if status != "ok":
            return _result(
                "not_verified", "A vertex factor did not survive its recount.", checks=checks
            )
        return _result(
            "ok",
            "Feynman rules read from your interaction terms.",
            rows=rows,
            checks=checks,
            conditions=CONVENTIONS[:2],
        )
    vectors = vertex_counts(setup)
    if not vectors:
        return _result(
            "ok",
            "No combination of the terms has this order in every coupling: there is no diagram.",
            conditions=CONVENTIONS,
        )
    for counts in vectors:
        if (
            sum(counts) > MAX_VERTICES
            or len(setup.external)
            + sum(len(t.slots()) * n for t, n in zip(setup.terms, counts, strict=True))
            > MAX_FIELDS
        ):
            return _result(
                "resource_limit",
                f"More than {MAX_FIELDS} fields (external operators plus vertex legs) are not enumerated.",
            )
    out_rows: list[dict[str, Any]] = []
    checks_out: list[Any] = []
    all_ok = True
    total_listed = 0
    total_pairings = 0
    emitted = 0
    vertex_factor = {}
    for term in setup.terms:
        coupling = sp.Mul(*[sp.Symbol(c) ** p for c, p in term.couplings])
        vertex_factor[term.index] = (
            sp.I
            * sp.Rational(term.coeff.numerator, term.coeff.denominator)
            * coupling
            * term.multiplicity()
        )
    for counts in vectors:
        records = build_records(setup, counts)
        results = verify(setup, counts, records)
        for name, passed in results:
            all_ok &= passed
            checks_out.append({"name": name, "passed": passed})
        total_pairings += sum(r.n_pairings for r in records)
        kept = []
        for r in sorted(records, key=lambda x: _sort_key(setup, counts, x)):
            props = properties(setup, counts, r)
            if selected(setup, props):
                kept.append((r, props))
        total_listed += len(kept)
        for r, props in kept:
            emitted += 1
            if emitted > MAX_CLASSES:
                return _result("resource_limit", "More diagrams than can be listed.")
            name = standard_name(setup, counts, r, props)
            value: sp.Expr = sp.Integer(r.sign) / sp.Integer(int(r.sym_factor))
            for term, n in zip(setup.terms, counts, strict=True):
                value *= vertex_factor[term.index] ** n
            vtext = (
                ", ".join(
                    f"{n} x vertex {t.index + 1}"
                    for t, n in zip(setup.terms, counts, strict=True)
                    if n
                )
                or "no vertex"
            )
            internal = ", ".join(f"{c} x {s}" for s, c in sorted(props.internal.items())) or "none"
            legs = ", ".join(f"{c} x {s}" for s, c in sorted(props.legs.items())) or "none"
            if setup.amputated:
                lines = (
                    f"internal propagators: {internal}; external legs amputated ({legs} removed)"
                )
            else:
                lines = f"internal propagators: {internal}; external propagators: {legs}"
            floop = f"; closed fermion loops {props.fermion_loops}" if props.fermion_loops else ""
            if args.action == "count":
                latex = str(r.n_pairings)
                label = f"contractions:{emitted}"
            else:
                latex = to_latex(value)
                label = f"diagram:{emitted}"
            out_rows.append(
                {
                    "label": f"{label} {name}",
                    "latex": latex,
                    "condition": f"vertices: {vtext}; {lines}; loops {props.loops}; symmetry factor "
                    f"{r.sym_factor}; sign {'+' if r.sign > 0 else '-'}{floop}; Wick contractions "
                    f"{r.n_pairings}; structure: {describe(setup, counts, r)}",
                }
            )
    if not all_ok:
        return _result(
            "not_verified",
            "The enumeration and the independent check disagree; no diagram is shown.",
            checks=checks_out,
        )
    out_rows.append(
        {
            "label": "total Wick contractions (all diagrams, before selection)",
            "latex": str(total_pairings),
            "condition": f"{total_listed} diagram(s) listed after the selection '{setup.select}'",
        }
    )
    unique_checks = list(dict.fromkeys(c["name"] for c in checks_out))
    return _result(
        "ok",
        f"{total_listed} diagram(s) at this order, each checked by the automorphism count, the "
        "closed-form pairing totals and the fermion-sign route.",
        rows=out_rows,
        checks=[{"name": n, "passed": True} for n in unique_checks],
        conditions=[
            *CONVENTIONS,
            f"Selection: {setup.select}; external propagators {'removed' if setup.amputated else 'kept'}.",
            "The grouping of external points in a bubble label is by the order you listed them.",
        ],
    )


def _sort_key(setup: Setup, counts: tuple[int, ...], r: DiagramRecord) -> tuple[Any, ...]:
    p = properties(setup, counts, r)
    return (p.loops, r.sym_factor, describe(setup, counts, r))
