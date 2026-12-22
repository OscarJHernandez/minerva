"""One order of the energy or of a state coefficient, laid out as the sum over intermediate states.

With D_k = E_n - E_k and V' = V - E^(1), all sums over states other than n:
    E^(2) = sum V_nk V_kn / D_k
    E^(3) = sum V_nk V'_kl V_ln / (D_k D_l)
    E^(4) = sum V_nk V'_kl V'_lm V_mn / (D_k D_l D_m) - E^(2) sum |V_kn|^2 / D_k^2
These path sums are a second route to the energies: their total must equal the recursion of the module, which is
itself checked against the exact eigenproblem. A state coefficient is laid out with the recursion
    c_k^(r) = [sum_m V_km c_m^(r-1) - sum_{s=1}^{r-1} E^(s) c_k^(r-s)] / D_k   (k != n).
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import sympy as sp

from ..field_report import FieldToolCheck, FieldToolRow
from ..latexprint import to_latex

MAX_PATHS = 24


@dataclass
class Path:
    states: tuple[int, ...]
    numerator: Any
    denominator: Any
    value: Any


def energy_paths(
    order: int,
    n: int,
    coupled: Callable[[int], list[int]],
    elem: Callable[[int, int], Any],
    gap: Callable[[int], Any],
    e1: Any,
    fast: Callable[[Any], Any],
) -> list[Path]:
    """Every nonzero product V_n,k1 V'_k1,k2 ... V_k,n over order - 1 intermediate states."""
    paths: list[Path] = []

    def inner(a: int, b: int) -> Any:
        return fast(elem(a, b) - (e1 if a == b else 0))

    def walk(states: list[int], numerator: Any) -> None:
        here = states[-1]
        if len(states) == order:
            last = elem(n, here)
            if last != 0:
                top = fast(numerator * last)
                bottom = fast(sp.Mul(*[gap(k) for k in states[1:]]))
                paths.append(Path((*states, n), top, bottom, fast(top / bottom)))
            return
        targets = set(coupled(here)) | {here}
        for k in sorted(targets - {n}):
            element = elem(k, here) if here == n else inner(k, here)
            if element != 0:
                walk([*states, k], numerator * element)

    if order == 1:
        return [Path((n, n), elem(n, n), sp.S.One, elem(n, n))]
    walk([n], sp.S.One)
    return paths


def _fraction(top: Any, bottom: Any, value: Any, show: Callable[[Any], str]) -> str:
    if bottom == 1:
        return show(value)
    return rf"\frac{{{show(top)}}}{{{show(bottom)}}} = {show(value)}"


def symbols_of(states: tuple[int, ...]) -> str:
    """V_{0,2} V'_{2,4} V_{4,0} / (D_2 D_4), the factors of one path from right to left in time."""
    chain = states[::-1]
    factors = []
    for i, (a, b) in enumerate(itertools.pairwise(chain)):
        prime = "'" if 0 < i < len(chain) - 2 else ""
        factors.append(f"V{prime}_{{{a},{b}}}")
    inner = " ".join(f"D_{{{k}}}" for k in chain[1:-1])
    return " ".join(factors) + (f" / ({inner})" if inner else "")


def energy_rows(
    order: int,
    n: int,
    paths: list[Path],
    subtraction: list[tuple[int, Any, Any]],
    total: Any,
    size: Callable[[Any], float],
    simp: Callable[[Any], Any],
    show: Callable[[Any], str] = to_latex,
) -> list[FieldToolRow]:
    """`subtraction` holds (k, |V_kn|^2 / D_k^2, -E2 times it) at fourth order."""
    ranked = sorted(paths, key=lambda p: -size(p.value))
    kept, rest = ranked[:MAX_PATHS], ranked[MAX_PATHS:]
    rows = [
        FieldToolRow(
            label=r"\text{path }" + r" \to ".join(str(k) for k in p.states),
            latex=_fraction(simp(p.numerator), simp(p.denominator), simp(p.value), show),
            condition=symbols_of(p.states),
        )
        for p in sorted(kept, key=lambda p: p.states)
    ]
    if rest:
        rows.append(
            FieldToolRow(
                label=f"{len(rest)} smaller paths together",
                latex=show(simp(sum((p.value for p in rest), sp.S.Zero))),
                condition="not listed one by one",
            )
        )
    for k, weight, value in subtraction[:MAX_PATHS]:
        rows.append(
            FieldToolRow(
                label=rf"-E_{{{n}}}^{{(2)}}\,|V_{{{k},{n}}}|^2/D_{{{k}}}^2",
                latex=show(simp(value)),
                condition=f"normalization term: |V_{{{k},{n}}}|^2/D_{{{k}}}^2 = {show(simp(weight))}",
            )
        )
    if len(subtraction) > MAX_PATHS:
        rows.append(
            FieldToolRow(
                label=f"{len(subtraction) - MAX_PATHS} smaller normalization terms together",
                latex=show(simp(sum((x[2] for x in subtraction[MAX_PATHS:]), sp.S.Zero))),
            )
        )
    rows.append(
        FieldToolRow(
            label=f"E_{{{n}}}^{{({order})}}",
            latex=show(simp(total)),
            condition="the sum of the terms above",
        )
    )
    return rows


def formula(order: int) -> str:
    return {
        1: "E^(1) = <n|V|n>.",
        2: "E^(2) = sum over k of V_nk V_kn / D_k.",
        3: "E^(3) = sum over k, l of V_nk V'_kl V_ln / (D_k D_l).",
        4: "E^(4) = sum over k, l, m of V_nk V'_kl V'_lm V_mn / (D_k D_l D_m), minus E^(2) times the sum of |V_kn|^2 / D_k^2.",
    }[order] + (
        ""
        if order == 1
        else " D_k = E_n - E_k is the signed gap, V' = V - E^(1) (it differs from V only on the diagonal), and no intermediate state is n."
    )


def path_check(
    paths: list[Path],
    v: np.ndarray,
    e: np.ndarray,
    index: dict[int, int],
    pos: int,
    number: Callable[[Any], complex],
    tag: str,
) -> FieldToolCheck:
    """Each numerator and denominator again, as a product of entries of the numerical matrices."""
    e1 = complex(v[pos, pos])
    ok = True
    for p in paths:
        top, bottom = 1 + 0j, 1.0
        for i, (a, b) in enumerate(zip(p.states, p.states[1:], strict=False)):
            element = complex(v[index[b], index[a]])
            if a == b and 0 < i < len(p.states) - 2:
                element -= e1
            top *= element
            if i < len(p.states) - 2:
                bottom *= float(e[pos] - e[index[b]])
        for found, wanted in ((number(p.numerator), top), (number(p.denominator), bottom)):
            ok = ok and abs(found - wanted) <= 1e-8 * max(abs(found), abs(wanted), 1e-30)
    return FieldToolCheck(
        name=f"{tag}: numerator and denominator of each of the {len(paths)} paths agree with the numerical matrices",
        passed=bool(ok),
    )


def numeric_paths(
    order: int, e: np.ndarray, v: np.ndarray, pos: int
) -> tuple[list[Path], float, int]:
    """The largest paths of a dense real matrix, their full sum and the number of nonzero ones (states counted from 1)."""
    n = pos + 1
    if order == 1:
        value = float(v[pos, pos])
        return [Path((n, n), value, 1.0, value)], value, 1
    others = np.array([k for k in range(len(e)) if k != pos])
    first = v[others, pos]
    gaps = e[pos] - e[others]
    x = first / gaps
    inner = v[np.ix_(others, others)] - v[pos, pos] * np.eye(len(others))
    if order == 2:
        values = first * x
    elif order == 3:
        values = x[:, None] * inner * x[None, :]
    else:
        values = np.einsum("a,ab,b,bc,c->abc", x, inner, 1 / gaps, inner, x)
    flat = np.abs(values).ravel()
    top = float(flat.max()) if len(flat) else 0.0
    live = int(np.sum(flat > 1e-14 * top))
    keep = np.argsort(-flat, kind="stable")[: min(MAX_PATHS, live)]
    paths = []
    for index in zip(*np.unravel_index(keep, values.shape), strict=True):
        chain = [int(i) for i in index]
        states = (n, *(int(others[i]) + 1 for i in chain), n)
        top_value = (
            float(first[chain[0]] * first[chain[-1]]) if order > 2 else float(first[chain[0]] ** 2)
        )
        for a, b in itertools.pairwise(chain):
            top_value *= float(inner[b, a])
        bottom = float(np.prod(gaps[chain]))
        paths.append(Path(states, top_value, bottom, top_value / bottom))
    return paths, float(values.sum()), live
