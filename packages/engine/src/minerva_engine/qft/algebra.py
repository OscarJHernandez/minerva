"""The exact (symbolic) route: Clifford-algebra reduction of contracted indices and traces of gamma matrices.

This route only *proposes*: ``numeric.py`` evaluates the same expressions with explicit matrices and never calls it.

Tensor atoms of a result (all with the user's metric ``g``, contravariant components):

* ``("dot", a, b)``: ``a.b`` of two momenta, ``a^mu`` of a momentum and an index, ``g^{mu nu}`` of two indices;
* ``("eps", a, b, c, d)``: ``epsilon^{abcd}`` where a momentum slot is contracted with its lowered components.
"""

from __future__ import annotations

from collections import Counter
from functools import lru_cache

import sympy as sp

from ..models import Status
from ..notation.models import InputCode
from .conventions import D_SYM, Convention, refuse_q
from .notation import GREEK, Word, WPoly

Atom = tuple[str, ...]
TPoly = dict[tuple[Atom, ...], sp.Expr]

MAX_TRACE_LETTERS = 10
_FRESH = "_s"


def is_index(label: str) -> bool:
    return label in GREEK or label.startswith("_")


# ------------------------------------------------------------------------------------------ tensor polynomials


def _dot(a: str, b: str) -> Atom:
    return ("dot", *sorted((a, b)))


def _eps_canon(entries: tuple[str, ...]) -> tuple[Atom, int] | None:
    if len(set(entries)) < 4:
        return None
    order = sorted(range(4), key=lambda i: entries[i])
    # parity of the permutation `order`
    sign = 1
    seen = [False] * 4
    for i in range(4):
        if not seen[i]:
            j, ln = i, 0
            while not seen[j]:
                seen[j] = True
                j = order[j]
                ln += 1
            if ln % 2 == 0:
                sign = -sign
    return ("eps", *[entries[i] for i in order]), sign


def _tadd(p: TPoly, q: TPoly, scale: sp.Expr | int = 1) -> TPoly:
    out = dict(p)
    for k, v in q.items():
        out[k] = out.get(k, sp.S.Zero) + v * scale
    return out


def _tscale(p: TPoly, s: sp.Expr | int) -> TPoly:
    return {k: v * s for k, v in p.items()}


def _tmul_atom(p: TPoly, atom: Atom | None) -> TPoly:
    if atom is None:
        return dict(p)
    return {tuple(sorted((*k, atom))): v for k, v in p.items()}


def _contract_atoms(atoms: tuple[Atom, ...], d: sp.Expr) -> tuple[tuple[Atom, ...], sp.Expr] | None:
    """Sum repeated index labels. Returns None when a term vanishes."""
    items = list(atoms)
    factor: sp.Expr = sp.S.One
    changed = True
    while changed:
        changed = False
        for a in items:
            if a[0] == "dot" and a[1] == a[2] and is_index(a[1]):
                items.remove(a)
                factor = factor * d
                changed = True
                break
        if changed:
            continue
        count: Counter[str] = Counter()
        for a in items:
            for lab in a[1:]:
                if is_index(lab):
                    count[lab] += 1
        for lab, n in count.items():
            if n < 2:
                continue
            holders = [a for a in items if lab in a[1:]]
            if len(holders) == 2 and holders[0] == holders[1] and holders[0][0] == "dot":
                holders = [
                    holders[0],
                    tuple(holders[1]),
                ]  # the same atom twice: two separate list entries
            dots = [a for a in holders if a[0] == "dot"]
            eps = [a for a in holders if a[0] == "eps"]
            if len(dots) >= 1 and len(holders) == 2:
                first = dots[0]
                other_in_first = first[2] if first[1] == lab else first[1]
                second = holders[1] if holders[0] is first else holders[0]
                if second == first:
                    second = holders[1]
                items.remove(first)
                items.remove(second)
                if second[0] == "dot":
                    other2 = second[2] if second[1] == lab else second[1]
                    items.append(_dot(other_in_first, other2))
                else:
                    ent = tuple(other_in_first if e == lab else e for e in second[1:])
                    canon = _eps_canon(ent)
                    if canon is None:
                        return None
                    atom, sgn = canon
                    items.append(atom)
                    factor = factor * sgn
                changed = True
                break
            if len(eps) == 1 and len(dots) == 0 and eps[0][1:].count(lab) == 2:
                return None
            raise refuse_q(
                "unsupported_index_structure",
                "an index structure that is not reduced here",
                Status.UNSUPPORTED,
            )
    return tuple(sorted(items)), factor


def simplify_tensor(p: TPoly, d: sp.Expr) -> TPoly:
    out: TPoly = {}
    for atoms, coef in p.items():
        r = _contract_atoms(atoms, d)
        if r is None:
            continue
        new_atoms, f = r
        out[new_atoms] = out.get(new_atoms, sp.S.Zero) + coef * f
    return {k: sp.expand(v) for k, v in out.items() if sp.expand(v) != 0}


# ------------------------------------------------------------------------------------------ traces


def _label(item: tuple[str, ...]) -> str:
    return item[1]


@lru_cache(maxsize=4096)
def _trace_plain(letters: tuple[str, ...], c: int) -> tuple[tuple[tuple[Atom, ...], int], ...]:
    """tr(a1 ... an) with tr(1) = 4 as a sum of products of dot atoms (coefficient integer)."""
    n = len(letters)
    if n == 0:
        return (((), 4),)
    if n % 2:
        return ()
    out: dict[tuple[Atom, ...], int] = {}
    a1 = letters[0]
    for k in range(1, n):
        sign = 1 if (k + 1) % 2 == 0 else -1  # (-1)^(k+1) for 1-based position k+1
        rest = letters[1:k] + letters[k + 1 :]
        atom = _dot(a1, letters[k])
        for atoms, coef in _trace_plain(rest, c):
            key = tuple(sorted((*atoms, atom)))
            out[key] = out.get(key, 0) + c * sign * coef
    return tuple((k, v) for k, v in out.items() if v)


def trace_plain(letters: list[str], conv: Convention, d: sp.Expr) -> TPoly:
    raw = _trace_plain(tuple(letters), conv.c)
    return simplify_tensor({k: sp.Integer(v) for k, v in raw}, d)


def trace_g5(letters: list[str], conv: Convention, d: sp.Expr) -> TPoly:
    """tr(gamma5 a1 ... an) in four dimensions, letters distinct, via the Chisholm identity and the n = 4 base case."""
    e = conv.eps0123
    if not (e is not None):
        raise TypeError("internal: an input that was validated earlier is missing")
    n = len(letters)
    if n % 2 or n < 4:
        return {}
    if n == 4:
        canon = _eps_canon(tuple(letters))
        if canon is None:
            return {}
        atom, sgn = canon
        return {(atom,): sp.Integer(-4) * sp.I * e * sgn}
    a1, a2, a3 = letters[:3]
    rest = letters[3:]
    out: TPoly = {}
    for coef_dot, pair, other in (
        (1, (a1, a2), a3),
        (1, (a2, a3), a1),
        (-1, (a1, a3), a2),
    ):
        sub = trace_g5([other, *rest], conv, d)
        out = _tadd(out, _tmul_atom(sub, _dot(*pair)), conv.c * coef_dot)
    k = sp.I * e * conv.sigma
    canon = _eps_canon((a1, a2, a3, _FRESH))
    if canon is not None:
        atom, sgn = canon
        tr_rest = trace_plain([_FRESH, *rest], conv, d)
        term = {tuple(sorted((*k_, atom))): v for k_, v in tr_rest.items()}
        out = _tadd(out, term, -k * sgn)
    return simplify_tensor(out, d)


# ------------------------------------------------------------------------------------------ contraction reduction


def _gen_letter(label: str) -> tuple[str, ...]:
    return ("p", label) if not is_index(label) else ("i", label)


def _phi(
    a: tuple[tuple[str, ...], ...], c: int, d: sp.Expr
) -> list[tuple[sp.Expr, tuple[tuple[str, ...], ...]]]:
    """gamma^mu A gamma_mu as a list of (coefficient, word), by moving gamma_mu leftwards through A."""
    if not a:
        return [(sp.Integer(c) * d, ())]
    *init, last = a
    out: list[tuple[sp.Expr, tuple[tuple[str, ...], ...]]] = [(sp.Integer(2 * c), (last, *init))]
    for coef, w in _phi(tuple(init), c, d):
        out.append((-coef, (*w, last)))
    return out


def eliminate_contractions(p: WPoly, conv: Convention, d: sp.Expr, four_dim: bool) -> WPoly:
    """Remove every summed index pair with the Clifford relation (gamma5, when present, is first moved to the end)."""
    result: WPoly = {}
    work: list[tuple[sp.Expr, Word]] = [(coef, word) for word, coef in p.items()]
    guard = 0
    while work:
        guard += 1
        if guard > 200000:
            raise refuse_q("resource_limit", "the reduction did not finish", Status.RESOURCE_LIMIT)
        coef, word = work.pop()
        # gamma5 to the right end
        if any(it[0] == "5" for it in word):
            if not four_dim:
                raise gamma5_refusal()
            n5 = sum(1 for it in word if it[0] == "5")
            # move each gamma5 to the end: it passes every gamma letter to its right
            sign = 1
            gam_letters: list[tuple[str, ...]] = []
            for idx, it in enumerate(word):
                if it[0] == "5":
                    passes = sum(1 for x in word[idx + 1 :] if x[0] != "5")
                    sign *= (-1) ** passes
                else:
                    gam_letters.append(it)
            word = (*gam_letters, *([("5",)] if n5 % 2 else []))
            coef = coef * sign
        gam = [(i, it) for i, it in enumerate(word) if it[0] != "5"]
        counts = Counter(it[1] for _, it in gam if it[0] == "i")
        pair = next((lab for lab, n in counts.items() if n == 2), None)
        if pair is None:
            key = word
            result[key] = result.get(key, sp.S.Zero) + coef
            continue
        pos = [i for i, it in gam if it == ("i", pair)]
        i, j = pos[0], pos[1]
        inner = word[i + 1 : j]
        for cf, w in _phi(inner, conv.c, d):
            work.append((coef * cf, (*word[:i], *w, *word[j + 1 :])))
    return {w: sp.expand(c) for w, c in result.items() if sp.expand(c) != 0}


def gamma5_refusal() -> Exception:
    return refuse_q(
        "gamma5_scheme",
        "gamma5 is only defined here in four dimensions: in d != 4 the choice of a gamma5 scheme (anticommuting "
        "'naive' with the cyclic trace dropped, 't Hooft-Veltman or Breitenlohner-Maison, Larin ...) changes the "
        "answer, it is the user's choice and has no default. Give dimension 4, or state the scheme and compute "
        "in it by hand",
        Status.UNSUPPORTED,
        code=InputCode.GAMMA5_SCHEME,
        field="dimension",
        suggestions=["4"],
    )


def trace_poly(p: WPoly, conv: Convention, d: sp.Expr, four_dim: bool) -> TPoly:
    """tr of a polynomial in gamma-matrix words (tr 1 = 4); gamma5 only in four dimensions."""
    total: TPoly = {}
    has5 = any(it[0] == "5" for w in p for it in w)
    if has5:
        if not four_dim:
            raise gamma5_refusal()
        if conv.eps0123 is None:
            raise AssertionError("epsilon convention required")
        if conv.kappa != 1:
            raise refuse_q(
                "gamma5_convention",
                "gamma5 traces are implemented for the conventions in which the gamma matrices are the standard "
                "Hermitian-type ones (+--- with {gamma,gamma}=+2g, or -+++ with {gamma,gamma}=-2g)",
                Status.UNSUPPORTED,
            )
        reduced = eliminate_contractions(p, conv, d, four_dim=True)
        for word, coef in reduced.items():
            n5 = sum(1 for it in word if it[0] == "5")
            letters = [it[1] for it in word if it[0] != "5"]
            if n5 == 0:
                total = _tadd(total, trace_plain(letters, conv, d), coef)
            else:
                total = _tadd(total, trace_g5(letters, conv, d), coef)
    else:
        for word, coef in p.items():
            letters = [it[1] for it in word]
            if len(letters) > MAX_TRACE_LETTERS:
                raise refuse_q(
                    "too_many_gamma_matrices",
                    f"a trace of more than {MAX_TRACE_LETTERS} gamma matrices is not computed",
                    Status.RESOURCE_LIMIT,
                )
            total = _tadd(total, trace_plain(letters, conv, d), coef)
    return {k: sp.expand(v) for k, v in simplify_tensor(total, d).items() if sp.expand(v) != 0}


# ------------------------------------------------------------------------------------------ helpers


def dim_symbol(dimension: str) -> tuple[sp.Expr, bool]:
    if dimension == "4":
        return sp.Integer(4), True
    return D_SYM, False
