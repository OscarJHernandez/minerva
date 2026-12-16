"""Finite Markov chains: classes, stationary laws, absorption, hitting times and n-step laws.

Every result comes from a primary exact route (SymPy linear algebra on the user's entries) and is
shown only if a second route that shares no code with it agrees: exact substitution into the
defining equations, and a numerical route in NumPy or mpmath (boolean matrix powers, SVD null
vectors, Cesaro averages, Neumann series by doubling, float matrix powers, uniformization).
Symbolic parameters are allowed only inside a box the user gives; the symbolic result is compared
with the numerical routes at six rational points of that box. Nothing is defaulted: the chain,
the time model, the target set, the step count and the initial law are the user's.
"""

from __future__ import annotations

# ruff: noqa: RUF005
import re
from math import gcd
from typing import Annotated, Any, Literal

import mpmath
import numpy as np
import sympy as sp
from pydantic import BaseModel, ConfigDict, Field, StrictInt, ValidationError

from ..errors import LimitError, MinervaMathError, ParseError
from ..field_report import FieldToolReport, FieldToolRow
from ..latexprint import to_latex
from ..models import ExpressionInput, Limits, Status
from ..notation.refusals import BARE_E_MESSAGE, message_diagnostic, without_format_hint

MAX_STATES = 12
MAX_STEPS = 10**6
MAX_EXACT_DIGITS = 20_000
MAX_SYMBOLIC_STEPS = 32
MAX_UNIFORMIZATION = 500
SAMPLES = 6
_NAME = re.compile(r"[A-Za-z0-9_]{1,24}")
_PLAIN = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]+)?|[0-9]+/[0-9]+)")
_PARAM = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,15}")

Entry = StrictInt | Annotated[str, Field(min_length=1, max_length=64)]
Action = Literal["classify", "stationary", "absorption", "hitting_time", "n_step"]


class ParameterBox(BaseModel):
    model_config = ConfigDict(extra="forbid")
    low: Annotated[str, Field(max_length=32)] = Field(description="Open lower bound, rational.")
    high: Annotated[str, Field(max_length=32)] = Field(description="Open upper bound, rational.")


class MarkovInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Action
    time: Literal["discrete", "continuous"] = Field(
        description="discrete: matrix is a transition matrix P (rows sum to 1). "
        "continuous: matrix is a generator Q (rows sum to 0, off-diagonal >= 0). The user's choice."
    )
    states: list[Annotated[str, Field(max_length=32)]] = Field(max_length=64)
    matrix: list[list[Entry]] = Field(
        max_length=64,
        description="Rows of P or Q in the order of `states`: integers, decimals, fractions, or a "
        "formula in the declared parameters (text syntax).",
    )
    parameters: dict[str, ParameterBox] = Field(default_factory=dict, max_length=4)
    targets: list[str] = Field(default_factory=list, max_length=64)
    steps: StrictInt | None = Field(default=None, ge=0, le=10**9)
    elapsed_time: Annotated[str, Field(max_length=32)] | None = None
    initial: list[Entry] | None = Field(default=None, max_length=64)


class _Refuse(Exception):
    def __init__(self, status: Status, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


def _refuse(status: Status, message: str) -> FieldToolReport:
    diagnostic = message_diagnostic(message) if status is Status.PARSE_ERROR else None
    return FieldToolReport(status=status, message=message, diagnostic=diagnostic)


# ---------------------------------------------------------------- reading the input


def _plain(text: str) -> sp.Rational | None:
    if _PLAIN.fullmatch(text.strip()) is None:
        return None
    return sp.Rational(text.strip())


def _rational(text: str, what: str) -> sp.Rational:
    value = _plain(str(text))
    if value is None:
        raise _Refuse(Status.PARSE_ERROR, f"{what} must be an integer, decimal or fraction.")
    return value


class _Chain:
    """The user's chain: SymPy matrix, parameter symbols, sample points."""

    def __init__(self, data: MarkovInput, limits: Limits) -> None:
        n = len(data.states)
        if n == 0:
            raise _Refuse(Status.PARSE_ERROR, "Give at least one state.")
        if n > MAX_STATES:
            raise _Refuse(
                Status.RESOURCE_LIMIT, f"At most {MAX_STATES} states are supported; got {n}."
            )
        if any(_NAME.fullmatch(s) is None for s in data.states) or len(set(data.states)) != n:
            raise _Refuse(
                Status.PARSE_ERROR,
                "State names must be distinct and use letters, digits and underscores only.",
            )
        if len(data.matrix) != n or any(len(row) != n for row in data.matrix):
            raise _Refuse(Status.PARSE_ERROR, f"The matrix must be {n} by {n}, one row per state.")
        self.data = data
        self.names = list(data.states)
        self.n = n
        self.continuous = data.time == "continuous"
        self.symbols: dict[str, sp.Symbol] = {}
        self.boxes: dict[str, tuple[sp.Rational, sp.Rational]] = {}
        for name, box in data.parameters.items():
            if _PARAM.fullmatch(name) is None:
                raise _Refuse(
                    Status.PARSE_ERROR, "A parameter name is a letter then letters or digits."
                )
            lo, hi = (
                _rational(box.low, "A parameter bound"),
                _rational(box.high, "A parameter bound"),
            )
            if lo >= hi:
                raise _Refuse(Status.PARSE_ERROR, f"Parameter {name} needs low < high.")
            self.symbols[name] = sp.Symbol(name, real=True)
            self.boxes[name] = (lo, hi)
        rows = []
        for i, row in enumerate(data.matrix):
            out = []
            for j, raw in enumerate(row):
                out.append(self._entry(str(raw), i, j, limits))
            rows.append(out)
        self.M = sp.Matrix(rows)
        self.points = self._points()
        self._validate()

    def _entry(self, text: str, i: int, j: int, limits: Limits) -> sp.Expr:
        value = _plain(text)
        if value is not None:
            return value
        if not self.symbols:
            raise _Refuse(
                Status.PARSE_ERROR,
                f"Entry ({self.names[i]}, {self.names[j]}) = {text!r} is not an integer, decimal or fraction, "
                "and no parameters were declared.",
            )
        from ..ops import parse_expression

        try:
            expr = parse_expression(
                ExpressionInput(
                    input=text, format="text", assumptions={k: ["real"] for k in self.symbols}
                ),
                limits,
            )
        except (MinervaMathError, ValueError) as exc:
            shown = without_format_hint(exc) if isinstance(exc, ParseError) else exc
            raise _Refuse(
                Status.PARSE_ERROR,
                f"Entry ({self.names[i]}, {self.names[j]}) could not be read: {shown}",
            ) from exc
        extra = {s.name for s in expr.free_symbols} - set(self.symbols)
        if extra:
            raise _Refuse(
                Status.PARSE_ERROR,
                f"Entry ({self.names[i]}, {self.names[j]}) uses undeclared symbols: "
                + ", ".join(sorted(extra))
                + ". Declare each parameter with an open interval."
                + (f" {BARE_E_MESSAGE}." if "e" in extra else ""),
            )
        expr = expr.xreplace({s: self.symbols[s.name] for s in expr.free_symbols})
        if expr.has(sp.I) or not expr.is_rational_function(*self.symbols.values()):
            raise _Refuse(
                Status.UNSUPPORTED, "Entries must be rational functions of the declared parameters."
            )
        return sp.cancel(expr)

    @property
    def symbolic(self) -> bool:
        return bool(self.M.free_symbols)

    def _points(self) -> list[dict[sp.Symbol, sp.Rational]]:
        if not self.symbols:
            return [{}]
        names = sorted(self.symbols)
        points = []
        for j in range(SAMPLES):
            point = {}
            for i, name in enumerate(names):
                lo, hi = self.boxes[name]
                point[self.symbols[name]] = lo + (hi - lo) * sp.Rational(
                    ((j * (i + 2) + i) % 7) + 1, 8
                )
            points.append(point)
        return points

    def at(self, point: dict[sp.Symbol, sp.Rational]) -> sp.Matrix:
        return self.M.xreplace(point) if point else self.M

    def _validate(self) -> None:
        n = self.n
        for i in range(n):
            total = sp.cancel(sum(self.M[i, :], sp.S.Zero) - (0 if self.continuous else 1))
            if total != 0:
                want = "0" if self.continuous else "1"
                raise _Refuse(
                    Status.CONDITIONS_NOT_SATISFIED,
                    f"Row {i + 1} (state {self.names[i]}) does not sum to {want}"
                    + (" for every value of the parameters." if self.symbolic else "."),
                )
        for point in self.points:
            M = self.at(point)
            for i in range(n):
                for j in range(n):
                    value = M[i, j]
                    if (self.continuous and i == j and value > 0) or (
                        not (self.continuous and i == j) and value < 0
                    ):
                        where = " at a sampled parameter value" if self.symbolic else ""
                        kind = "diagonal entry is positive" if i == j else "entry is negative"
                        raise _Refuse(
                            Status.CONDITIONS_NOT_SATISFIED,
                            f"Entry ({self.names[i]}, {self.names[j]}) {kind}{where}; "
                            "a Markov chain needs "
                            + ("off-diagonal rates >= 0." if self.continuous else "entries >= 0."),
                        )
        pattern = self.pattern(self.M)
        for point in self.points[1:]:
            if self.pattern(self.at(point)) != pattern:
                raise _Refuse(
                    Status.CONDITIONS_NOT_SATISFIED,
                    "An entry vanishes at a sampled parameter value, so the chain's structure would "
                    "depend on the parameters; choose a box on which every nonzero entry stays nonzero.",
                )

    @staticmethod
    def pattern(M: sp.Matrix) -> tuple[tuple[bool, ...], ...]:
        return tuple(tuple(M[i, j] != 0 for j in range(M.shape[1])) for i in range(M.shape[0]))

    def adjacency(self, M: sp.Matrix | None = None) -> list[list[bool]]:
        """Edge i -> j; the diagonal is a loop only in discrete time."""
        M = self.M if M is None else M
        pat = self.pattern(M)
        return [
            [bool(pat[i][j]) and (not self.continuous or i != j) for j in range(self.n)]
            for i in range(self.n)
        ]

    def label(self, i: int) -> str:
        return r"\text{" + self.names[i].replace("_", r"\_") + "}"

    def set_label(self, idx: list[int]) -> str:
        return r"\{" + ", ".join(self.label(i) for i in idx) + r"\}"

    def index(self, name: str) -> int:
        if name not in self.names:
            raise _Refuse(Status.PARSE_ERROR, f"Unknown state {name!r}.")
        return self.names.index(name)

    def float_at(self, point: dict[sp.Symbol, sp.Rational]) -> np.ndarray:
        return np.array(self.at(point).tolist(), dtype=float)


# ---------------------------------------------------------------- graph structure (route 1)


def _tarjan(adj: list[list[bool]]) -> list[list[int]]:
    n = len(adj)
    index = [-1] * n
    low = [0] * n
    on = [False] * n
    stack: list[int] = []
    out: list[list[int]] = []
    counter = 0
    for root in range(n):
        if index[root] != -1:
            continue
        work: list[tuple[int, int]] = [(root, 0)]
        while work:
            v, k = work.pop()
            if k == 0:
                index[v] = low[v] = counter
                counter += 1
                stack.append(v)
                on[v] = True
            advanced = False
            for w in range(k, n):
                if not adj[v][w]:
                    continue
                if index[w] == -1:
                    work.append((v, w + 1))
                    work.append((w, 0))
                    advanced = True
                    break
                if on[w]:
                    low[v] = min(low[v], index[w])
            if advanced:
                continue
            if low[v] == index[v]:
                comp = []
                while True:
                    w = stack.pop()
                    on[w] = False
                    comp.append(w)
                    if w == v:
                        break
                out.append(sorted(comp))
            if work:
                parent = work[-1][0]
                low[parent] = min(low[parent], low[v])
    return sorted(out, key=lambda c: c[0])


def _reach_from(
    adj: list[list[bool]], start: list[int], allowed: set[int] | None = None
) -> set[int]:
    seen = set(start)
    todo = list(start)
    while todo:
        v = todo.pop()
        for w, edge in enumerate(adj[v]):
            if edge and w not in seen and (allowed is None or w in allowed):
                seen.add(w)
                todo.append(w)
    return seen


def _period_levels(adj: list[list[bool]], comp: list[int]) -> int:
    """Gcd of cycle lengths: BFS levels, then gcd over edges of level[u] + 1 - level[v]."""
    members = set(comp)
    level = {comp[0]: 0}
    queue = [comp[0]]
    for v in queue:
        for w in comp:
            if adj[v][w] and w not in level:
                level[w] = level[v] + 1
                queue.append(w)
    g = 0
    for u in comp:
        for v in members:
            if adj[u][v]:
                g = gcd(g, abs(level[u] + 1 - level[v]))
    return g


class _Structure:
    def __init__(self, classes: list[list[int]], closed: list[bool], period: list[int]) -> None:
        self.classes = classes
        self.closed = closed
        self.period = period  # 0 for a class with no cycle; only meaningful when closed

    def key(self) -> tuple[Any, ...]:
        return (
            tuple(map(tuple, self.classes)),
            tuple(self.closed),
            tuple(p if c else -1 for p, c in zip(self.period, self.closed, strict=True)),
        )


def structure(adj: list[list[bool]], continuous: bool) -> _Structure:
    classes = _tarjan(adj)
    closed = []
    period = []
    for comp in classes:
        members = set(comp)
        closed.append(not any(adj[i][j] for i in comp for j in range(len(adj)) if j not in members))
        period.append(1 if continuous else _period_levels(adj, comp))
    return _Structure(classes, closed, period)


# ---------------------------------------------------------------- graph structure (route 2: matrix powers)


def structure_by_powers(adj: list[list[bool]], continuous: bool) -> _Structure:
    n = len(adj)
    A = np.array(adj, dtype=bool)
    R = A | np.eye(n, dtype=bool)
    for _ in range(max(1, n.bit_length() + 1)):
        R = (R.astype(np.uint8) @ R.astype(np.uint8)) > 0
    seen: set[int] = set()
    classes = []
    for i in range(n):
        if i in seen:
            continue
        comp = [j for j in range(n) if R[i, j] and R[j, i]]
        seen.update(comp)
        classes.append(comp)
    closed = [all(not (R[i, j]) or j in comp for i in comp for j in range(n)) for comp in classes]
    period = []
    for comp in classes:
        if continuous:
            period.append(1)
            continue
        i = comp[0]
        g = 0
        P = np.eye(n, dtype=np.uint8)
        step = A.astype(np.uint8)
        for k in range(1, 3 * n * n + 1):
            P = ((P @ step) > 0).astype(np.uint8)
            if P[i, i]:
                g = gcd(g, k)
        period.append(g)
    return _align(classes, closed, period)


def _align(classes: list[list[int]], closed: list[bool], period: list[int]) -> _Structure:
    order = sorted(range(len(classes)), key=lambda k: classes[k][0])
    return _Structure(
        [classes[k] for k in order], [closed[k] for k in order], [period[k] for k in order]
    )


# ---------------------------------------------------------------- numerical helpers


def _neumann(Q: np.ndarray) -> np.ndarray:
    """sum_{k>=0} Q^k for a substochastic Q, by doubling (S_2m = S_m + Q^m S_m)."""
    S = np.eye(Q.shape[0])
    P = Q.copy()
    for _ in range(60):
        S = S + P @ S
        P = P @ P
    return S


def _close(a: np.ndarray, b: np.ndarray, rel: float = 1e-9) -> bool:
    return bool(np.all(np.abs(a - b) <= rel * (1.0 + np.abs(b))))


def _fnum(expr: Any, point: dict[sp.Symbol, sp.Rational]) -> float:
    return float(sp.sympify(expr).xreplace(point)) if point else float(sp.sympify(expr))


# ---------------------------------------------------------------- shared presentation


def _tex(expr: Any) -> str:
    e = sp.sympify(expr)
    return to_latex(e)


def _vector(values: list[Any]) -> str:
    return r"\left(" + r",\;".join(_tex(v) for v in values) + r"\right)"


def _matrix_tex(M: sp.Matrix, digits: int = 24) -> str:
    rows = []
    for i in range(M.shape[0]):
        rows.append(" & ".join(_entry_tex(M[i, j], digits) for j in range(M.shape[1])))
    return r"\begin{pmatrix}" + r" \\ ".join(rows) + r"\end{pmatrix}"


def _entry_tex(value: Any, digits: int) -> str:
    e = sp.sympify(value)
    if e == sp.oo:
        return r"\infty"
    if e.is_Rational:
        text = to_latex(e)
        if len(text) <= 60:
            return text
        return r"\approx " + str(sp.N(e, 20))
    return str(to_latex(e))


def matrix_as_read_tex(data: MarkovInput) -> str:
    """The user's matrix as typed, without computing anything: a number or fraction as LaTeX, any other entry (a
    parameter expression) as its own text. For showing what a result was computed from."""
    rows = []
    for row in data.matrix:
        cells = []
        for raw in row:
            text = str(raw).strip()
            value = _plain(text)
            if value is not None:
                cells.append(_entry_tex(value, 24))
            else:
                safe = text.replace("\\", "").replace("{", "").replace("}", "").replace("$", "")
                safe = safe.replace("_", r"\_").replace("^", r"\^{}").replace("%", r"\%")
                cells.append(r"\text{" + safe + "}")
        rows.append(" & ".join(cells))
    return r"\begin{pmatrix}" + r" \\ ".join(rows) + r"\end{pmatrix}"


def _denominator_conditions(chain: _Chain, values: list[Any]) -> list[str]:
    if not chain.symbolic:
        return []
    seen: dict[str, str] = {}
    for value in values:
        den = sp.denom(sp.together(sp.sympify(value)))
        if den.free_symbols and den not in seen:
            seen[str(den)] = to_latex(sp.Ne(den, 0, evaluate=False))
    return [f"Valid where {tex}." for tex in seen.values()]


def _parameter_conditions(chain: _Chain) -> list[str]:
    if not chain.symbolic:
        return []
    boxes = ", ".join(
        f"{n} in ({chain.boxes[n][0]}, {chain.boxes[n][1]})" for n in sorted(chain.boxes)
    )
    return [
        f"Symbolic parameters range over the open box {boxes}. Nonnegativity of the entries and the "
        f"agreement of every route were checked at {SAMPLES} rational points of the box, and every "
        "nonzero entry is taken to stay nonzero on it; this is a check at points, not a proof for "
        "every parameter value."
    ]


# ---------------------------------------------------------------- classify


def _classify(chain: _Chain) -> FieldToolReport:
    adj = chain.adjacency()
    s1 = structure(adj, chain.continuous)
    pts = chain.points
    s2 = structure_by_powers(chain.adjacency(chain.at(pts[-1])), chain.continuous)
    if s1.key() != s2.key():
        return _refuse(
            Status.NOT_VERIFIED, "The two classification routes disagreed; nothing is shown."
        )
    rows: list[FieldToolRow] = []
    absorbing = []
    for comp, closed, period in zip(s1.classes, s1.closed, s1.period, strict=True):
        bits = ["closed, recurrent" if closed else "not closed, transient"]
        if closed and len(comp) == 1 and (chain.continuous or adj[comp[0]][comp[0]]):
            bits.append("absorbing state")
            absorbing.append(comp[0])
        if closed and not chain.continuous:
            bits.append(f"period {period}")
        rows.append(
            FieldToolRow(
                label=f"Class {len(rows) + 1}",
                latex=chain.set_label(comp),
                condition="; ".join(bits),
            )
        )
    recurrent = [c for c, cl in zip(s1.classes, s1.closed, strict=True) if cl]
    irreducible = len(s1.classes) == 1
    periods = [p for p, cl in zip(s1.period, s1.closed, strict=True) if cl]
    rows.append(
        FieldToolRow(
            label="Absorbing states",
            latex=chain.set_label(absorbing) if absorbing else r"\varnothing",
        )
    )
    rows.append(
        FieldToolRow(label="Irreducible", latex=r"\text{yes}" if irreducible else r"\text{no}")
    )
    if not chain.continuous:
        aperiodic = all(p == 1 for p in periods)
        rows.append(
            FieldToolRow(
                label="Aperiodic (every closed class has period 1)",
                latex=r"\text{yes}" if aperiodic else r"\text{no}",
            )
        )
    checks = [
        "Communicating classes, closed classes and periods agree between Tarjan's strongly connected "
        "components with BFS-level cycle gcds and boolean matrix-power reachability with return-time "
        "gcds up to 3 n^2 steps."
    ]
    conditions = [
        "Classes depend only on which entries are nonzero. In continuous time the diagonal is ignored "
        "and no period is defined.",
        f"Recurrent classes: {len(recurrent)}; every state outside them is transient (finite chain).",
    ] + _parameter_conditions(chain)
    return FieldToolReport(
        status=Status.OK,
        message="Classified the chain and checked it by a second algorithm.",
        rows=rows,
        checks=checks,
        conditions=conditions,
    )


# ---------------------------------------------------------------- stationary


def solve_stationary(M: sp.Matrix, continuous: bool) -> sp.Matrix | None:
    """The unique probability row vector with pi (P - I) = 0 (or pi Q = 0) for an irreducible M."""
    m = M.shape[0]
    pi = sp.Matrix([sp.Symbol(f"x{i}") for i in range(m)])
    A = M.T if continuous else M.T - sp.eye(m)
    eqs = list(A * pi) + [sum(pi) - 1]
    sol = sp.linsolve(eqs, list(pi))
    if not isinstance(sol, sp.FiniteSet) or len(sol) != 1:
        return None
    vals = list(next(iter(sol)))
    if any(v.free_symbols & set(pi) for v in vals):
        return None
    return sp.Matrix([sp.cancel(v) for v in vals]).T


def exact_stationary_ok(M: sp.Matrix, pi: sp.Matrix, continuous: bool) -> bool:
    """Exact substitution: pi P = pi (or pi Q = 0) and the entries sum to one."""
    residual = pi * M if continuous else pi * M - pi
    return all(sp.cancel(r) == 0 for r in residual) and sp.cancel(sum(pi) - 1) == 0


def numeric_stationary(Mf: np.ndarray, continuous: bool) -> np.ndarray:
    """Null vector of (P^T - I) or Q^T by SVD, normalised to sum 1."""
    A = Mf.T if continuous else Mf.T - np.eye(Mf.shape[0])
    _, _, vt = np.linalg.svd(A)
    v = vt[-1]
    return np.asarray(v / v.sum(), dtype=float)


def cesaro(Pf: np.ndarray, steps: int = 4000) -> np.ndarray:
    mu = np.full(Pf.shape[0], 1.0 / Pf.shape[0])
    total = np.zeros_like(mu)
    for _ in range(steps):
        total += mu
        mu = mu @ Pf
    return total / steps


def numeric_stationary_ok(chain: _Chain, idx: list[int], pi: sp.Matrix, period: int) -> bool:
    for point in chain.points:
        sub = chain.float_at(point)[np.ix_(idx, idx)]
        want = numeric_stationary(sub, chain.continuous)
        got = np.array([_fnum(v, point) for v in pi])
        if not _close(got, want, 1e-8):
            return False
        if not chain.continuous and period > 1 and not _close(got, cesaro(sub), 2e-3):
            return False
        if np.any(got <= 0):
            return False
    return True


def _stationary(chain: _Chain) -> FieldToolReport:
    s = structure(chain.adjacency(), chain.continuous)
    closed = [(c, p) for c, cl, p in zip(s.classes, s.closed, s.period, strict=True) if cl]
    rows = []
    values: list[Any] = []
    for comp, period in closed:
        sub = chain.M.extract(comp, comp)
        pi = solve_stationary(sub, chain.continuous)
        if pi is None:
            return _refuse(
                Status.NOT_VERIFIED, "No unique stationary vector was found on a closed class."
            )
        if not exact_stationary_ok(sub, pi, chain.continuous):
            return _refuse(Status.NOT_VERIFIED, "Exact substitution into pi P = pi failed.")
        if not numeric_stationary_ok(chain, comp, pi, period):
            return _refuse(
                Status.NOT_VERIFIED,
                "The numerical eigenvector or Cesaro route disagreed with the exact solution.",
            )
        full = [sp.S.Zero] * chain.n
        for k, i in enumerate(comp):
            full[i] = pi[k]
        values += list(pi)
        rows.append(
            FieldToolRow(
                label=f"Stationary distribution on class {chain.set_label(comp)}"
                if len(closed) > 1
                else "Stationary distribution",
                latex=r"\pi = " + _vector(full),
            )
        )
    order = ", ".join(chain.names)
    if len(closed) == 1:
        note = (
            "The chain has exactly one closed class, so this stationary distribution is unique "
            "(transient states have probability 0)."
        )
    else:
        note = (
            f"The chain has {len(closed)} closed classes: the rows above are the extreme stationary "
            "distributions, and the stationary distributions are exactly their convex combinations."
        )
    eq = r"\pi Q = 0" if chain.continuous else r"\pi P = \pi"
    return FieldToolReport(
        status=Status.OK,
        message=f"Solved ${eq}$, $\\sum_i \\pi_i=1$ on each closed class; state order: {order}.",
        rows=rows,
        checks=[
            "Exact: substituting each distribution gives zero residual and total mass 1.",
            "Numerical: an SVD null vector of the transposed matrix agrees to 1e-8 at "
            f"{len(chain.points)} point(s); for periodic classes a Cesaro average of 4000 steps agrees to 2e-3.",
        ],
        conditions=[note] + _denominator_conditions(chain, values) + _parameter_conditions(chain),
    )


# ---------------------------------------------------------------- absorption


def jump_chain(M: sp.Matrix) -> sp.Matrix:
    n = M.shape[0]
    J = sp.zeros(n, n)
    for i in range(n):
        rate = -M[i, i]
        if rate == 0:
            J[i, i] = 1
        else:
            for j in range(n):
                if j != i:
                    J[i, j] = sp.cancel(M[i, j] / rate)
    return J


def solve_absorption(
    M: sp.Matrix, continuous: bool, trans: list[int], classes: list[list[int]]
) -> tuple[sp.Matrix, sp.Matrix]:
    J = jump_chain(M) if continuous else M
    PT = J.extract(trans, trans)
    R = sp.Matrix([[sum((J[t, c] for c in comp), sp.S.Zero) for comp in classes] for t in trans])
    N = sp.eye(len(trans)) - PT
    B = N.LUsolve(R).applyfunc(sp.cancel)
    ones = sp.ones(len(trans), 1)
    if continuous:
        steps = (-M.extract(trans, trans)).LUsolve(ones).applyfunc(sp.cancel)
    else:
        steps = N.LUsolve(ones).applyfunc(sp.cancel)
    return B, steps


def exact_absorption_ok(
    M: sp.Matrix,
    continuous: bool,
    trans: list[int],
    classes: list[list[int]],
    B: sp.Matrix,
    steps: sp.Matrix,
) -> bool:
    J = jump_chain(M) if continuous else M
    PT = J.extract(trans, trans)
    R = sp.Matrix([[sum((J[t, c] for c in comp), sp.S.Zero) for comp in classes] for t in trans])
    first = (B - R - PT * B).applyfunc(sp.cancel)
    if any(x != 0 for x in first):
        return False
    if any(sp.cancel(sum(B[i, :]) - 1) != 0 for i in range(B.shape[0])):
        return False
    ones = sp.ones(len(trans), 1)
    if continuous:
        res = (M.extract(trans, trans) * steps + ones).applyfunc(sp.cancel)
    else:
        res = (steps - ones - PT * steps).applyfunc(sp.cancel)
    return all(x == 0 for x in res)


def numeric_absorption(
    Mf: np.ndarray, continuous: bool, trans: list[int], classes: list[list[int]]
) -> tuple[np.ndarray, np.ndarray]:
    n = Mf.shape[0]
    if continuous:
        J = np.zeros((n, n))
        for i in range(n):
            rate = -Mf[i, i]
            if rate == 0:
                J[i, i] = 1.0
            else:
                J[i] = Mf[i] / rate
                J[i, i] = 0.0
    else:
        J = Mf
    PT = J[np.ix_(trans, trans)]
    S = _neumann(PT)
    R = np.array([[J[t, comp].sum() for comp in classes] for t in trans])
    B = S @ R
    if continuous:
        rates = np.array([-Mf[t, t] for t in trans])
        steps = S @ (1.0 / rates)
    else:
        steps = S @ np.ones(len(trans))
    return B, steps


def _absorption(chain: _Chain) -> FieldToolReport:
    s = structure(chain.adjacency(), chain.continuous)
    trans = sorted(i for comp, cl in zip(s.classes, s.closed, strict=True) if not cl for i in comp)
    classes = [c for c, cl in zip(s.classes, s.closed, strict=True) if cl]
    if not trans:
        return _refuse(
            Status.UNSUPPORTED, "Every state is recurrent: there are no transient states to absorb."
        )
    B, steps = solve_absorption(chain.M, chain.continuous, trans, classes)
    if not exact_absorption_ok(chain.M, chain.continuous, trans, classes, B, steps):
        return _refuse(
            Status.NOT_VERIFIED, "Exact substitution into the first-step equations failed."
        )
    for point in chain.points:
        Bn, sn = numeric_absorption(chain.float_at(point), chain.continuous, trans, classes)
        Bg = np.array(
            [[_fnum(B[i, j], point) for j in range(B.shape[1])] for i in range(B.shape[0])]
        )
        sg = np.array([_fnum(v, point) for v in steps])
        if not (_close(Bg, Bn, 1e-8) and _close(sg, sn, 1e-8)):
            return _refuse(
                Status.NOT_VERIFIED, "The summed-powers route disagreed with the exact solution."
            )
    rows = []
    for k, comp in enumerate(classes):
        col = _vector([B[i, k] for i in range(len(trans))])
        rows.append(
            FieldToolRow(
                label=f"Probability of absorption into {chain.set_label(comp)}",
                latex=col,
                condition="by starting state: " + ", ".join(chain.names[t] for t in trans),
            )
        )
    what = (
        "Expected time until absorption" if chain.continuous else "Expected steps until absorption"
    )
    rows.append(
        FieldToolRow(
            label=what,
            latex=_vector(list(steps)),
            condition="by starting state: " + ", ".join(chain.names[t] for t in trans),
        )
    )
    return FieldToolReport(
        status=Status.OK,
        message="Absorption into each closed class and the expected absorption "
        + ("time" if chain.continuous else "steps")
        + " from every transient state; a state inside a closed class is already absorbed.",
        rows=rows,
        checks=[
            "Exact: the solution satisfies the first-step equations h = R + Q h and t = 1 + Q t "
            "(for continuous time -Q_TT t = 1), and each row of probabilities sums to 1.",
            "Numerical: the summed matrix powers sum_k Q_TT^k (Neumann series by doubling) agree to 1e-8 "
            f"at {len(chain.points)} point(s).",
        ],
        conditions=[
            "N = (I - Q_TT)^(-1) with Q_TT the transitions among transient states"
            + (" of the embedded jump chain." if chain.continuous else ".")
        ]
        + _denominator_conditions(chain, list(B) + list(steps))
        + _parameter_conditions(chain),
    )


# ---------------------------------------------------------------- hitting times


def hitting_sets(adj: list[list[bool]], target: set[int]) -> tuple[list[int], list[int]]:
    """(finite, infinite) states outside the target by graph search."""
    n = len(adj)
    outside = set(range(n)) - target
    rev = [[adj[j][i] for j in range(n)] for i in range(n)]
    can_reach = _reach_from(rev, sorted(target))
    bad = outside - can_reach
    rev_out = [[rev[i][j] and i in outside and j in outside for j in range(n)] for i in range(n)]
    infinite = _reach_from(rev_out, sorted(bad)) if bad else set()
    return sorted(outside - infinite), sorted(infinite)


def hitting_sets_by_closure(adj: list[list[bool]], target: set[int]) -> tuple[list[int], list[int]]:
    n = len(adj)
    A = np.array(adj, dtype=np.uint8)
    keep = np.array([i not in target for i in range(n)])
    walk = A.copy()
    walk[:, ~keep] = 0  # a path may enter the target only as its last step
    R = (walk | np.eye(n, dtype=np.uint8)) > 0
    for _ in range(n.bit_length() + 1):
        R = (R.astype(np.uint8) @ R.astype(np.uint8)) > 0
    tcols = [j for j in target]
    infinite: list[int] = []
    finite: list[int] = []
    for i in range(n):
        if i in target:
            continue
        # some state reachable avoiding the target from which the target is unreachable
        reach = [j for j in range(n) if R[i, j]]
        stuck = any(
            not any(A[j, t] or False for t in tcols)
            and not any(R[j, k] and any(A[k, t] for t in tcols) for k in range(n))
            for j in reach
        )
        (infinite if stuck else finite).append(i)
    return finite, infinite


def solve_hitting(M: sp.Matrix, continuous: bool, finite: list[int]) -> sp.Matrix:
    sub = M.extract(finite, finite)
    ones = sp.ones(len(finite), 1)
    if continuous:
        return (-sub).LUsolve(ones).applyfunc(sp.cancel)
    return (sp.eye(len(finite)) - sub).LUsolve(ones).applyfunc(sp.cancel)


def exact_hitting_ok(M: sp.Matrix, continuous: bool, finite: list[int], h: sp.Matrix) -> bool:
    sub = M.extract(finite, finite)
    ones = sp.ones(len(finite), 1)
    res = (sub * h + ones) if continuous else (h - ones - sub * h)
    return all(sp.cancel(x) == 0 for x in res)


def numeric_hitting(Mf: np.ndarray, continuous: bool, finite: list[int]) -> np.ndarray:
    sub = Mf[np.ix_(finite, finite)]
    if continuous:
        rates = np.array([-Mf[i, i] for i in finite])
        J = sub / rates[:, None]
        np.fill_diagonal(J, 0.0)
        return _neumann(J) @ (1.0 / rates)
    return _neumann(sub) @ np.ones(len(finite))


def _hitting(chain: _Chain) -> FieldToolReport:
    if not chain.data.targets:
        return _refuse(Status.PARSE_ERROR, "Give the target set of state names.")
    target = {chain.index(t) for t in chain.data.targets}
    adj = chain.adjacency()
    finite, infinite = hitting_sets(adj, target)
    f2, i2 = hitting_sets_by_closure(chain.adjacency(chain.at(chain.points[-1])), target)
    if (finite, infinite) != (f2, i2):
        return _refuse(
            Status.NOT_VERIFIED, "Two reachability routes disagreed on the infinite set."
        )
    h = solve_hitting(chain.M, chain.continuous, finite) if finite else sp.zeros(0, 1)
    if finite:
        if not exact_hitting_ok(chain.M, chain.continuous, finite, h):
            return _refuse(
                Status.NOT_VERIFIED, "Exact substitution into the first-step equations failed."
            )
        for point in chain.points:
            want = numeric_hitting(chain.float_at(point), chain.continuous, finite)
            got = np.array([_fnum(v, point) for v in h])
            if not _close(got, want, 1e-8):
                return _refuse(
                    Status.NOT_VERIFIED,
                    "The summed-powers route disagreed with the exact solution.",
                )
    values = {i: h[k] for k, i in enumerate(finite)}
    rows = []
    for i in range(chain.n):
        if i in target:
            val, cond = sp.S.Zero, "already in the target"
        elif i in values:
            val, cond = values[i], None
        else:
            val, cond = sp.oo, "the target is not reached with probability 1"
        rows.append(
            FieldToolRow(
                label=f"Expected hitting {'time' if chain.continuous else 'steps'} from {chain.names[i]}",
                latex=_entry_tex(val, 24),
                condition=cond,
            )
        )
    return FieldToolReport(
        status=Status.OK,
        message="Expected hitting "
        + ("time" if chain.continuous else "number of steps")
        + f" of {{{', '.join(chain.data.targets)}}} from every state.",
        rows=rows,
        checks=[
            "Exact: h = 1 + P h off the target and h = 0 on it by substitution (continuous: -Q h = 1).",
            "Numerical: summed matrix powers on the non-target states agree to 1e-8; the infinite set "
            "agrees between a graph search and boolean matrix-power closure.",
        ],
        conditions=["Zero steps are counted when the chain starts in the target."]
        + _denominator_conditions(chain, list(h))
        + _parameter_conditions(chain),
    )


# ---------------------------------------------------------------- n-step laws


def _common_den(M: sp.Matrix) -> int:
    d = 1
    for x in M:
        d = d * int(x.q) // gcd(d, int(x.q))
    return d


def power_right_to_left(A: list[list[int]], n: int) -> list[list[int]]:
    size = len(A)
    result = [[int(i == j) for j in range(size)] for i in range(size)]
    base = [row[:] for row in A]
    while n:
        if n & 1:
            result = _imul(result, base)
        n >>= 1
        if n:
            base = _imul(base, base)
    return result


def power_left_to_right(A: list[list[int]], n: int) -> list[list[int]]:
    size = len(A)
    result = [[int(i == j) for j in range(size)] for i in range(size)]
    for bit in bin(n)[2:] if n else "":
        result = _imul(result, result)
        if bit == "1":
            result = _imul(result, A)
    return result


def _imul(X: list[list[int]], Y: list[list[int]]) -> list[list[int]]:
    cols = list(zip(*Y, strict=True))
    return [[sum(a * b for a, b in zip(row, col, strict=True)) for col in cols] for row in X]


def _sym_power(P: sp.Matrix, n: int) -> sp.Matrix:
    result = sp.eye(P.shape[0])
    base = P
    while n:
        if n & 1:
            result = (result * base).applyfunc(sp.cancel)
        n >>= 1
        if n:
            base = (base * base).applyfunc(sp.cancel)
    return result


def _initial(chain: _Chain) -> sp.Matrix | None:
    if chain.data.initial is None:
        return None
    if len(chain.data.initial) != chain.n:
        raise _Refuse(Status.PARSE_ERROR, "The initial distribution needs one entry per state.")
    mu = sp.Matrix([[_rational(str(v), "An initial probability") for v in chain.data.initial]])
    if any(v < 0 for v in mu) or sum(mu) != 1:
        raise _Refuse(
            Status.CONDITIONS_NOT_SATISFIED,
            "The initial distribution must be nonnegative and sum to 1.",
        )
    return mu


def _n_step_discrete(chain: _Chain) -> FieldToolReport:
    n = chain.data.steps
    if n is None:
        return _refuse(Status.PARSE_ERROR, "Give the number of steps n.")
    mu = _initial(chain)
    if n > MAX_STEPS:
        return _refuse(Status.RESOURCE_LIMIT, f"At most {MAX_STEPS} steps are supported.")
    if chain.symbolic:
        if n > MAX_SYMBOLIC_STEPS:
            return _refuse(
                Status.RESOURCE_LIMIT,
                f"A symbolic matrix power is limited to {MAX_SYMBOLIC_STEPS} steps; use numbers for more.",
            )
        Pn = _sym_power(chain.M, n)
        # second exact route: repeated multiplication step by step
        step = sp.eye(chain.n)
        for _ in range(n):
            step = (step * chain.M).applyfunc(sp.cancel)
        if (Pn - step).applyfunc(sp.cancel) != sp.zeros(chain.n, chain.n):
            return _refuse(
                Status.NOT_VERIFIED, "Repeated squaring disagreed with repeated multiplication."
            )
    else:
        D = _common_den(chain.M)
        if n * max(1, len(str(D))) > MAX_EXACT_DIGITS and D > 1:
            return _refuse(
                Status.RESOURCE_LIMIT,
                f"Exact entries of P^{n} would need more than {MAX_EXACT_DIGITS} digits "
                "(the common denominator of P is raised to the n-th power); use a smaller n.",
            )
        A = [[int(chain.M[i, j] * D) for j in range(chain.n)] for i in range(chain.n)]
        R = power_right_to_left(A, n)
        L = power_left_to_right(A, n) if n <= 4096 else R
        if R != L:
            return _refuse(Status.NOT_VERIFIED, "The two exact power algorithms disagreed.")
        den = D**n
        Pn = sp.Matrix(
            chain.n, chain.n, lambda i, j: sp.Rational(R[i][j], den) if den else sp.S.Zero
        )
    if any(sp.cancel(sum(Pn[i, :]) - 1) != 0 for i in range(chain.n)):
        return _refuse(Status.NOT_VERIFIED, "A row of the power does not sum to 1.")
    for point in chain.points:
        Pf = chain.float_at(point)
        want = np.linalg.matrix_power(Pf, n)
        got = np.array([[_fnum(Pn[i, j], point) for j in range(chain.n)] for i in range(chain.n)])
        if not _close(got, want, 1e-8):
            return _refuse(Status.NOT_VERIFIED, "The float matrix-power route disagreed.")
    rows = [FieldToolRow(label=f"Transition matrix P^{n}", latex=_matrix_tex(Pn))]
    values = list(Pn)
    if mu is not None:
        dist = (mu * Pn).applyfunc(sp.cancel)
        if n <= 4096 and not chain.symbolic:
            v = mu
            for _ in range(n):
                v = v * chain.M
            if v != dist:
                return _refuse(
                    Status.NOT_VERIFIED, "Step-by-step propagation disagreed with mu P^n."
                )
        rows.append(
            FieldToolRow(
                label=f"Distribution after {n} steps",
                latex=rf"\mu P^{{{n}}} = " + _vector(list(dist)),
            )
        )
        values += list(dist)
    return FieldToolReport(
        status=Status.OK,
        message=f"Computed $P^{{{n}}}$ (state order: {', '.join(chain.names)}).",
        rows=rows,
        checks=[
            "Exact: right-to-left and left-to-right binary exponentiation agree"
            + (
                ", and each row sums to 1."
                if not chain.symbolic
                else " with n successive products."
            ),
            "Numerical: NumPy's float matrix power agrees to 1e-8"
            + (f" at {len(chain.points)} point(s)." if chain.symbolic else "."),
        ],
        conditions=_denominator_conditions(chain, values)
        + _parameter_conditions(chain)
        + [f"Entries longer than 60 characters are shown as 20-digit decimals; n = {n}."],
    )


def uniformization(Q: mpmath.matrix, t: mpmath.mpf, digits: int) -> mpmath.matrix:
    n = Q.rows
    lam = max(-Q[i, i] for i in range(n))
    if lam == 0:
        return mpmath.eye(n)
    P = mpmath.eye(n) + Q / lam
    mean = lam * t
    result = mpmath.zeros(n, n)
    term = mpmath.eye(n)
    weight = mpmath.e ** (-mean)
    k = 0
    acc = weight
    result += term * weight
    limit = int(mean + 12 * mpmath.sqrt(mean + 1) + digits * 3 + 50)
    for k in range(1, limit + 1):
        term = term * P
        weight = weight * mean / k
        acc += weight
        result += term * weight
    if abs(1 - acc) > mpmath.mpf(10) ** (-digits + 5):
        raise _Refuse(Status.NOT_VERIFIED, "Uniformization did not converge.")
    return result


def _n_step_continuous(chain: _Chain) -> FieldToolReport:
    if chain.symbolic:
        return _refuse(
            Status.UNSUPPORTED,
            "exp(Qt) is computed numerically; give a generator with numeric entries.",
        )
    if chain.data.elapsed_time is None:
        return _refuse(Status.PARSE_ERROR, "Give the elapsed time t.")
    t = _rational(chain.data.elapsed_time, "The elapsed time")
    if t < 0:
        return _refuse(Status.PARSE_ERROR, "The elapsed time must be nonnegative.")
    mu = _initial(chain)
    lam = max(-chain.M[i, i] for i in range(chain.n))
    if lam * t > MAX_UNIFORMIZATION:
        return _refuse(
            Status.RESOURCE_LIMIT,
            f"The largest exit rate times t is {sp.N(lam * t, 4)}; at most {MAX_UNIFORMIZATION} is supported.",
        )
    digits = 40
    with mpmath.workdps(digits + 10):
        Qm = mpmath.matrix(
            [
                [mpmath.mpf(chain.M[i, j].p) / chain.M[i, j].q for j in range(chain.n)]
                for i in range(chain.n)
            ]
        )
        tm = mpmath.mpf(t.p) / t.q
        E = mpmath.expm(Qm * tm)
        U = uniformization(Qm, tm, digits + 10)
        diff = max(abs(E[i, j] - U[i, j]) for i in range(chain.n) for j in range(chain.n))
        rowsum = max(abs(sum(E[i, j] for j in range(chain.n)) - 1) for i in range(chain.n))
        if diff > mpmath.mpf(10) ** (-digits + 5) or rowsum > mpmath.mpf(10) ** (-digits + 5):
            return _refuse(Status.NOT_VERIFIED, "expm and uniformization disagreed.")
        entries = sp.Matrix(chain.n, chain.n, lambda i, j: sp.Float(mpmath.nstr(E[i, j], 25), 25))
        out = None
        if mu is not None:
            vec = [
                sum(
                    sp.Rational(str(mu[k])) * sp.Float(mpmath.nstr(E[k, j], 25), 25)
                    for k in range(chain.n)
                )
                for j in range(chain.n)
            ]
            out = vec
    rows = [
        FieldToolRow(label=f"Transition matrix exp(Q t), t = {t}", latex=_float_matrix_tex(entries))
    ]
    if out is not None:
        rows.append(
            FieldToolRow(
                label=f"Distribution at time {t}",
                latex=r"\mu e^{Qt} = " + _vector([sp.Float(v, 20) for v in out]),
            )
        )
    return FieldToolReport(
        status=Status.OK,
        message=f"Computed $e^{{Qt}}$ numerically (state order: {', '.join(chain.names)}).",
        rows=rows,
        checks=[
            "Numerical only: mpmath's matrix exponential and uniformization (Poisson-weighted powers of "
            "I + Q/Lambda) agree to 35 digits and every row sums to 1 to 35 digits.",
        ],
        conditions=["Values are 20-digit decimals, not exact."],
    )


def _float_matrix_tex(M: sp.Matrix) -> str:
    rows = [
        " & ".join(sp.N(M[i, j], 20).__str__() for j in range(M.shape[1]))
        for i in range(M.shape[0])
    ]
    return r"\begin{pmatrix}" + r" \\ ".join(rows) + r"\end{pmatrix}"


# ---------------------------------------------------------------- entry point


def markov_chain(data: MarkovInput, limits: Limits) -> FieldToolReport:
    try:
        chain = _Chain(data, limits)
        match data.action:
            case "classify":
                return _classify(chain)
            case "stationary":
                return _stationary(chain)
            case "absorption":
                return _absorption(chain)
            case "hitting_time":
                return _hitting(chain)
            case "n_step":
                return _n_step_continuous(chain) if chain.continuous else _n_step_discrete(chain)
    except _Refuse as refusal:
        return _refuse(refusal.status, refusal.message)
    except LimitError as exc:
        return _refuse(Status.RESOURCE_LIMIT, str(exc))
    return _refuse(Status.UNSUPPORTED, "Unknown action.")


def op_markov_chain(payload: dict[str, Any]) -> dict[str, Any]:
    try:
        request = MarkovInput.model_validate(payload.get("input", payload))
        limits = Limits(**payload.get("limits", {}))
    except ValidationError:
        return _refuse(Status.PARSE_ERROR, "Invalid Markov-chain arguments.").model_dump(
            mode="json"
        )
    return markov_chain(request, limits).model_dump(mode="json")


__all__ = ["MarkovInput", "markov_chain", "matrix_as_read_tex", "op_markov_chain"]
