"""Clebsch-Gordan coefficients <j1 m1; j2 m2 | J M> in the Condon-Shortley convention.

Candidate (a proposal only): SymPy's Racah-formula ``CG``. Independent construction, exact and sharing no code
with it: start from |J = j1 + j2, M = J> = |j1 j1>|j2 j2>, and for each smaller J find |J J> as the vector of
the M = J subspace annihilated by the total raising operator (the Condon-Shortley phase: the coefficient with
m1 = j1 is positive); lower with J_-|J M> = sqrt((J+M)(J-M+1)) hbar |J M-1>. The work is done on the
unnormalised states (J_-)^k |j j>, on which both ladder operators act with rational coefficients; the norms
of those states are rational as well, so every coefficient is an exact square root of a rational number.
Orthogonality (both orderings) is then checked exactly on the table itself.
"""

from __future__ import annotations

from math import factorial

import sympy as sp
from sympy.physics.quantum.cg import CG

from ..field_report import FieldToolCheck
from ..models import Status
from .angular import MAX_J
from .common import refuse

Table = dict[tuple[sp.Rational, sp.Rational], dict[tuple[sp.Rational, sp.Rational], sp.Expr]]


def _norm2(t: int, k: int) -> int:
    """||(J_-)^k |j j>||^2 / hbar^(2k) for t = 2j."""
    return factorial(k) * factorial(t) // factorial(t - k)


def construct(j1: sp.Rational, j2: sp.Rational) -> Table:
    """{(J, M): {(m1, m2): coefficient}} built by lowering and orthogonality."""
    t1, t2 = int(2 * j1), int(2 * j2)
    table: Table = {}
    top = t1 + t2
    for T in range(top, abs(t1 - t2) - 1, -2):
        n = (top - T) // 2
        ks = [k1 for k1 in range(t1 + 1) if 0 <= n - k1 <= t2]
        if n == 0:
            nulls = [sp.Matrix([1])]
        else:
            prev = [k1 for k1 in range(t1 + 1) if 0 <= n - 1 - k1 <= t2]
            raising = sp.zeros(len(prev), len(ks))
            for c, k1 in enumerate(ks):
                k2 = n - k1
                if k1 >= 1 and k1 - 1 in prev:
                    raising[prev.index(k1 - 1), c] += k1 * (t1 - k1 + 1)
                if k2 >= 1 and k1 in prev:
                    raising[prev.index(k1), c] += k2 * (t2 - k2 + 1)
            nulls = raising.nullspace()
        if len(nulls) != 1:
            raise refuse(
                "construction_failed", "the coupled state is not unique", Status.UNSUPPORTED
            )
        raw = {k1: sp.nsimplify(nulls[0][i]) for i, k1 in enumerate(ks)}
        norm2 = sum(v * v * _norm2(t1, k1) * _norm2(t2, n - k1) for k1, v in raw.items())
        scale = 1 / sp.sqrt(norm2)
        lead = raw.get(0, sp.S.Zero)
        if lead == 0:
            raise refuse(
                "construction_failed",
                "the Condon-Shortley coefficient vanishes",
                Status.UNSUPPORTED,
            )
        if lead < 0:
            raw = {k: -v for k, v in raw.items()}
        J = sp.Rational(T, 2)
        M = J
        while True:
            coeffs: dict[tuple[sp.Rational, sp.Rational], sp.Expr] = {}
            for k1, v in raw.items():
                k2 = (top - T) // 2 + int(J - M) - k1
                value = scale * v * sp.sqrt(_norm2(t1, k1) * _norm2(t2, k2))
                if value != 0:
                    coeffs[(j1 - k1, j2 - k2)] = (
                        sp.nsimplify(value) if value.is_Rational else sp.simplify(value)
                    )
            table[(J, M)] = coeffs
            if M == -J:
                break
            lowered: dict[int, sp.Expr] = {}
            s = int(J - M) + n + 1  # k1 + k2 of the lowered states
            for k1, v in raw.items():
                k2 = s - 1 - k1
                if k1 + 1 <= t1:
                    lowered[k1 + 1] = lowered.get(k1 + 1, sp.S.Zero) + v
                if k2 + 1 <= t2:
                    lowered[k1] = lowered.get(k1, sp.S.Zero) + v
            raw = {k: v for k, v in lowered.items() if v != 0}
            scale = scale / sp.sqrt((J + M) * (J - M + 1))
            M = M - 1
    return table


def racah(
    j1: sp.Rational,
    j2: sp.Rational,
    J: sp.Rational,
    M: sp.Rational,
    m1: sp.Rational,
    m2: sp.Rational,
) -> sp.Expr:
    return sp.simplify(CG(j1, m1, j2, m2, J, M).doit())


def full_table(j1: sp.Rational, j2: sp.Rational) -> Table:
    """The proposal: every coefficient from the Racah formula."""
    out: Table = {}
    for J in _js(j1, j2):
        for M in _ms(J):
            block: dict[tuple[sp.Rational, sp.Rational], sp.Expr] = {}
            for m1 in _ms(j1):
                m2 = M - m1
                if abs(m2) <= j2:
                    value = racah(j1, j2, J, M, m1, m2)
                    if value != 0:
                        block[(m1, m2)] = value
            out[(J, M)] = block
    return out


def _js(j1: sp.Rational, j2: sp.Rational) -> list[sp.Rational]:
    return [abs(j1 - j2) + k for k in range(int(j1 + j2 - abs(j1 - j2)) + 1)]


def _ms(j: sp.Rational) -> list[sp.Rational]:
    return [j - k for k in range(int(2 * j) + 1)]


def tables_agree(candidate: Table, built: Table) -> bool:
    if set(candidate) != set(built):
        return False
    for key, block in candidate.items():
        other = built[key]
        if set(block) != set(other):
            return False
        for pair, value in block.items():
            if sp.simplify(sp.radsimp(value - other[pair])) != 0:
                return False
    return True


def orthogonality(table: Table, j1: sp.Rational, j2: sp.Rational) -> tuple[bool, bool]:
    """Rows orthonormal (sum over m1, m2) and columns complete (sum over J), exactly, per value of M."""
    rows_ok = cols_ok = True
    for M in {m for (_, m) in table}:
        js = [J for (J, m) in table if m == M]
        pairs = sorted({p for J in js for p in table[(J, M)]}, key=str)
        mat = sp.Matrix([[table[(J, M)].get(p, sp.S.Zero) for p in pairs] for J in js])
        if mat.rows != mat.cols:
            return False, False
        eye = sp.eye(mat.rows)
        rows_ok = rows_ok and all(sp.simplify(e) == 0 for e in (mat * mat.T - eye))
        cols_ok = cols_ok and all(sp.simplify(e) == 0 for e in (mat.T * mat - eye))
    return rows_ok, cols_ok


def verify(
    candidate: Table, built: Table, j1: sp.Rational, j2: sp.Rational
) -> list[FieldToolCheck]:
    rows_ok, cols_ok = orthogonality(candidate, j1, j2)
    return [
        FieldToolCheck(
            name="every coefficient equals the one built by lowering from |j1 + j2, j1 + j2> and the Condon-Shortley phase, an exact algorithm that shares no code with Racah's formula",
            passed=tables_agree(candidate, built),
        ),
        FieldToolCheck(
            name="orthogonality of the coupled states, sum over m1, m2 of <J M|m1 m2><m1 m2|J' M'> = delta, holds exactly",
            passed=rows_ok,
        ),
        FieldToolCheck(
            name="completeness, sum over J, M of <m1 m2|J M><J M|m1' m2'> = delta, holds exactly",
            passed=cols_ok,
        ),
    ]


def check_spins(j1: sp.Rational, j2: sp.Rational) -> None:
    if j1 > MAX_J or j2 > MAX_J:
        raise refuse("j_too_large", f"spins above {MAX_J} are not computed", Status.RESOURCE_LIMIT)
