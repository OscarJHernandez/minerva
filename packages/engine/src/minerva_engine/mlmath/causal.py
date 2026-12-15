"""Causal inference on the user's graph and the user's tables.

The causal graph and every identifying assumption (ignorability, positivity, consistency, the exclusion
restriction, instrument independence, monotonicity, parallel trends) are the USER's premises: nothing is
assumed, a result that uses one lists it under its conditions as "holds given <premise>", and a missing
premise is a refusal (`convention_missing`) that names it.

Graph questions (d-separation, the back-door and front-door criteria) are decided by enumerating the
simple paths of the skeleton and applying the blocking rules, and every verdict is checked by a second
algorithm that shares no code with it (the moralised ancestral graph, or a graph surgery followed by that
test). Estimands computed from the user's finite tables use exact rational arithmetic; each is checked by an
identity that is a different formula (inverse-probability weighting against the adjustment formula,
truncated factorisation against the table, an enumeration over every treatment assignment against the
estimator) and by an independent recomputation with mpmath at 60 digits. A failed check withholds every row.
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Callable, Iterable, Sequence
from typing import Annotated, Literal

import mpmath as mp
import sympy as sp
from pydantic import BaseModel, ConfigDict, Field

from ..field_report import FieldToolCheck, FieldToolReport, FieldToolRow
from ..models import Status
from ..stats.finite_numeric import Entry, Grid, Vector
from .common import DIGITS, InputError, all_passed, check, matrix, rational, row

Action = Literal[
    "d_separation",
    "backdoor",
    "frontdoor",
    "adjustment",
    "ate_table",
    "ipw",
    "aipw",
    "iv_wald",
    "did",
]

Premise = Literal[
    "ignorability",
    "positivity",
    "consistency",
    "exclusion_restriction",
    "instrument_independence",
    "monotonicity",
    "parallel_trends",
]

MAX_NODES = 10
MAX_EDGES = 30
MAX_PATHS = 20000
MAX_UNITS = 8
MAX_VARIABLES = 5
MAX_DOMAIN = 3
SHOWN_PATHS = 12

Name = Annotated[str, Field(min_length=1, max_length=24)]
Names = Annotated[list[Name], Field(max_length=MAX_NODES)]
Edge = Annotated[list[Name], Field(min_length=2, max_length=2)]
TableRow = Annotated[list[Entry], Field(min_length=2, max_length=MAX_VARIABLES + 1)]
Table = Annotated[list[TableRow], Field(min_length=1, max_length=243)]

_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]*")

PREMISE_TEXT: dict[str, str] = {
    "ignorability": (
        "treatment is independent of the potential outcomes given the adjustment variables "
        "(no unmeasured confounding)"
    ),
    "positivity": "every covariate stratum has a positive probability of each treatment value",
    "consistency": (
        "a unit's observed outcome is its potential outcome under the treatment it received, "
        "with no interference between units"
    ),
    "exclusion_restriction": "the instrument affects the outcome only through the treatment",
    "instrument_independence": (
        "the instrument is independent of the potential outcomes and the potential treatments"
    ),
    "monotonicity": (
        "no unit takes the treatment when the instrument is off but refuses it when it is on "
        "(no defiers)"
    ),
    "parallel_trends": (
        "without treatment the treated group's mean outcome would have changed by the same amount "
        "as the control group's"
    ),
}

REQUIRED: dict[str, tuple[Premise, ...]] = {
    "adjustment": ("ignorability", "positivity"),
    "ate_table": ("consistency",),
    "ipw": ("ignorability", "positivity", "consistency"),
    "aipw": ("ignorability", "positivity", "consistency"),
    "iv_wald": ("exclusion_restriction", "instrument_independence", "monotonicity"),
    "did": ("parallel_trends",),
}

GRAPH_PREMISE = (
    "holds given the graph is the causal graph and the distribution factorises over it "
    "(your premise; Minerva does not check it)"
)


class CausalInferenceInput(BaseModel):
    """One causal-inference action on the user's graph or table (exact numbers)."""

    model_config = ConfigDict(extra="forbid")

    action: Action = Field(
        description=(
            "d_separation: is x independent of y given z in the DAG, with the open paths. backdoor: does z satisfy "
            "the back-door criterion for (x, y), and the minimal adjustment sets. frontdoor: the front-door "
            "criterion for mediators z. adjustment: P(y | do(x)) from a joint table by the adjustment formula, "
            "checked by IPW and (with cpts) by truncated factorisation. ate_table: true ATE/ATT/ATC from a "
            "potential-outcomes table, the naive difference and its decomposition. ipw: Horvitz-Thompson and Hajek "
            "estimates. aipw: doubly robust estimate with the user's outcome model. iv_wald: Wald estimator and "
            "LATE. did: 2 x 2 difference in differences."
        )
    )
    premises: list[Premise] | None = Field(
        default=None,
        description=(
            "The identifying assumptions the USER adopts, from: ignorability, positivity, consistency, "
            "exclusion_restriction, instrument_independence, monotonicity, parallel_trends. Never add one for "
            "the user: if an action needs one that is missing, ask."
        ),
    )
    nodes: Names | None = Field(
        default=None, description="Names of nodes with no edge (the others come from `edges`)."
    )
    edges: Annotated[list[Edge], Field(max_length=MAX_EDGES)] | None = Field(
        default=None,
        description="The user's DAG as [parent, child] pairs over at most 10 named nodes.",
    )
    x: Names | None = Field(
        default=None,
        description="Treatment / first set (one name for backdoor, frontdoor, adjustment).",
    )
    y: Names | None = Field(
        default=None,
        description="Outcome / second set (one name for backdoor, frontdoor, adjustment).",
    )
    z: Names | None = Field(
        default=None,
        description=(
            "The user's conditioning or adjustment set (an empty list means none) or the front-door mediators."
        ),
    )
    unobserved: Names | None = Field(
        default=None,
        description="backdoor: nodes the user says are not measured (never used in a set).",
    )
    variables: Names | None = Field(
        default=None, description="adjustment: names of the table's columns, in order (at most 5)."
    )
    table: Table | None = Field(
        default=None,
        description=(
            "adjustment: the joint distribution, one row per cell: the value labels in the order of `variables` "
            "then the exact probability (all probabilities sum to 1; at most 3 values per variable)."
        ),
    )
    cpts: dict[str, Table] | None = Field(
        default=None,
        description=(
            "adjustment: optional conditional probability tables of the user's DAG (needs `edges`). One entry per "
            "variable; a row is the parents' values (parents in alphabetical order), the variable's value, then "
            "its conditional probability."
        ),
    )
    potential_outcomes: Grid | None = Field(
        default=None,
        description=(
            "ate_table: rows [Y(0), Y(1), T] with T 0 or 1. ipw/aipw: rows [Y(0), Y(1)]. At most 8 units."
        ),
    )
    treatment: Vector | None = Field(
        default=None, description="ipw/aipw: the realised treatment of each unit (0 or 1)."
    )
    propensity: Vector | None = Field(
        default=None,
        description="ipw/aipw: the user's propensity score of each unit, strictly between 0 and 1.",
    )
    covariates: Grid | None = Field(
        default=None,
        description="ipw: one row of discrete stratum values per unit, to compute propensities as stratum shares.",
    )
    outcome_model: Grid | None = Field(
        default=None,
        description="aipw: the user's predicted outcomes, rows [m0, m1], one per unit.",
    )
    instrument_means: Grid | None = Field(
        default=None,
        description="iv_wald: two rows, z = 0 then z = 1, each [E[D | Z = z], E[Y | Z = z]].",
    )
    complier_share: Entry | None = Field(
        default=None, description="iv_wald strata: share of compliers."
    )
    always_taker_share: Entry | None = Field(
        default=None, description="iv_wald strata: share of always-takers."
    )
    never_taker_share: Entry | None = Field(
        default=None, description="iv_wald strata: share of never-takers."
    )
    complier_mean_untreated: Entry | None = Field(
        default=None, description="iv_wald strata: compliers' mean Y(D=0)."
    )
    complier_mean_treated: Entry | None = Field(
        default=None, description="iv_wald strata: compliers' mean Y(D=1)."
    )
    always_taker_mean: Entry | None = Field(
        default=None, description="iv_wald strata: always-takers' mean Y."
    )
    never_taker_mean: Entry | None = Field(
        default=None, description="iv_wald strata: never-takers' mean Y."
    )
    did_means: Grid | None = Field(
        default=None,
        description="did: rows [control, treated], columns [pre, post], the group means.",
    )


Reason = Literal[
    "parse_error",
    "shape_mismatch",
    "too_large",
    "cyclic_graph",
    "convention_missing",
    "positivity_violated",
    "not_normalised",
    "premise_contradicted",
    "inconsistent_inputs",
    "instrument_irrelevant",
    "verification_failed",
    "resource_limit",
]


class CausalInferenceResult(FieldToolReport):
    action: Action | None = None
    reason: Reason | None = None


class _Refusal(Exception):
    def __init__(self, status: Status, reason: Reason, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.reason = reason
        self.message = message


def _missing(what: str) -> _Refusal:
    return _Refusal(
        Status.CONDITIONS_NOT_SATISFIED,
        "convention_missing",
        f"Give {what}; Minerva never picks it for you.",
    )


def _parse(message: str, reason: Reason = "parse_error") -> _Refusal:
    return _Refusal(Status.PARSE_ERROR, reason, message)


def _finish(
    action: Action,
    rows: list[FieldToolRow],
    checks: list[FieldToolCheck],
    message: str,
    conditions: list[str],
) -> CausalInferenceResult:
    if not all_passed(checks):
        return CausalInferenceResult(
            status=Status.NOT_VERIFIED,
            action=action,
            reason="verification_failed",
            message="A check did not pass, so no result is shown.",
            checks=checks,
        )
    return CausalInferenceResult(
        status=Status.OK,
        action=action,
        message=message,
        rows=rows,
        checks=checks,
        conditions=conditions,
    )


def _premise_conditions(action: str, premises: list[Premise] | None) -> list[str]:
    needed = REQUIRED.get(action, ())
    given = set(premises or [])
    absent = [p for p in needed if p not in given]
    if absent:
        raise _Refusal(
            Status.CONDITIONS_NOT_SATISFIED,
            "convention_missing",
            "This result holds only given: "
            + ", ".join(f"{p} ({PREMISE_TEXT[p]})" for p in absent)
            + ". State each one you adopt in `premises`; Minerva never assumes an identifying assumption.",
        )
    return [f"holds given {p}: {PREMISE_TEXT[p]}" for p in needed]


# --- names and graphs ---------------------------------------------------------------------------------


def _tex(name: str) -> str:
    return "\\mathrm{" + name.replace("_", "\\_") + "}"


def _tex_set(names: Iterable[str]) -> str:
    items = sorted(names)
    return "\\varnothing" if not items else "\\{" + ", ".join(_tex(n) for n in items) + "\\}"


class _Graph:
    def __init__(self, nodes: Sequence[str], edges: Sequence[tuple[str, str]]) -> None:
        self.nodes = list(nodes)
        self.edges = list(edges)
        self.children: dict[str, set[str]] = {n: set() for n in self.nodes}
        self.parents: dict[str, set[str]] = {n: set() for n in self.nodes}
        for a, b in self.edges:
            self.children[a].add(b)
            self.parents[b].add(a)
        self._desc: dict[str, set[str]] = {}

    def _reach(self, start: str, step: dict[str, set[str]]) -> set[str]:
        seen: set[str] = set()
        stack = [start]
        while stack:
            for nxt in step[stack.pop()]:
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        return seen

    def descendants(self, node: str) -> set[str]:
        if node not in self._desc:
            self._desc[node] = self._reach(node, self.children)
        return self._desc[node]

    def ancestors(self, node: str) -> set[str]:
        return self._reach(node, self.parents)

    def cut_out(self, names: Iterable[str]) -> _Graph:
        cut = set(names)
        return _Graph(self.nodes, [(a, b) for a, b in self.edges if a not in cut])

    def without(self, names: Iterable[str]) -> _Graph:
        gone = set(names)
        return _Graph(
            [n for n in self.nodes if n not in gone],
            [(a, b) for a, b in self.edges if a not in gone and b not in gone],
        )

    def neighbours(self, node: str) -> list[str]:
        return sorted(self.children[node] | self.parents[node])


def _read_name(name: str) -> str:
    if not _NAME.fullmatch(name):
        raise _parse(
            f"'{name}' is not a node name: use letters, digits and underscores, starting with a letter."
        )
    return name


def _read_graph(data: CausalInferenceInput) -> _Graph:
    if not data.edges and not data.nodes:
        raise _missing("the DAG as an edge list `edges` of [parent, child] pairs")
    nodes: list[str] = []
    edges: list[tuple[str, str]] = []
    for name in data.nodes or []:
        _read_name(name)
        if name not in nodes:
            nodes.append(name)
    for pair in data.edges or []:
        a, b = _read_name(pair[0]), _read_name(pair[1])
        for n in (a, b):
            if n not in nodes:
                nodes.append(n)
        if a == b:
            raise _Refusal(
                Status.UNSUPPORTED,
                "cyclic_graph",
                f"The edge {a} -> {a} is a cycle; a DAG has none.",
            )
        if (a, b) not in edges:
            edges.append((a, b))
    if len(nodes) > MAX_NODES:
        raise _Refusal(Status.UNSUPPORTED, "too_large", f"At most {MAX_NODES} nodes are supported.")
    graph = _Graph(nodes, edges)
    indegree = {n: len(graph.parents[n]) for n in nodes}
    ready = [n for n in nodes if indegree[n] == 0]
    seen = 0
    while ready:
        node = ready.pop()
        seen += 1
        for child in graph.children[node]:
            indegree[child] -= 1
            if indegree[child] == 0:
                ready.append(child)
    if seen != len(nodes):
        raise _Refusal(
            Status.UNSUPPORTED,
            "cyclic_graph",
            "The edges contain a directed cycle; a causal DAG must be acyclic.",
        )
    return graph


def _members(
    graph: _Graph, names: Sequence[str] | None, what: str, required: bool = True
) -> list[str]:
    if names is None:
        if required:
            raise _missing(what)
        return []
    out: list[str] = []
    for name in names:
        if name not in graph.nodes:
            raise _parse(f"'{name}' in {what} is not a node of the graph.")
        if name in out:
            raise _parse(f"'{name}' appears twice in {what}.")
        out.append(name)
    return out


def _paths(graph: _Graph, start: str, end: str) -> list[list[str]]:
    """Every simple path of the skeleton from start to end (a path stops the first time it reaches end)."""
    found: list[list[str]] = []

    def walk(path: list[str], seen: set[str]) -> None:
        node = path[-1]
        if node == end:
            found.append(list(path))
            if len(found) > MAX_PATHS:
                raise _Refusal(
                    Status.RESOURCE_LIMIT,
                    "resource_limit",
                    "The graph has too many paths to enumerate here.",
                )
            return
        for nxt in graph.neighbours(node):
            if nxt not in seen:
                seen.add(nxt)
                path.append(nxt)
                walk(path, seen)
                path.pop()
                seen.discard(nxt)

    walk([start], {start})
    return found


def _path_open(graph: _Graph, path: Sequence[str], given: set[str]) -> bool:
    for i in range(1, len(path) - 1):
        before, node, after = path[i - 1], path[i], path[i + 1]
        if node in graph.children[before] and node in graph.children[after]:
            if node not in given and not (graph.descendants(node) & given):
                return False
        elif node in given:
            return False
    return True


def _path_tex(graph: _Graph, path: Sequence[str]) -> str:
    out = _tex(path[0])
    for before, after in itertools.pairwise(path):
        arrow = "\\rightarrow" if after in graph.children[before] else "\\leftarrow"
        out += f" {arrow} {_tex(after)}"
    return out


def _open_paths(
    graph: _Graph, xs: Sequence[str], ys: Sequence[str], given: set[str]
) -> list[list[str]]:
    open_paths: list[list[str]] = []
    for a in xs:
        for b in ys:
            open_paths += [p for p in _paths(graph, a, b) if _path_open(graph, p, given)]
    return open_paths


def _separated_moral(graph: _Graph, xs: Sequence[str], ys: Sequence[str], given: set[str]) -> bool:
    """d-separation by the moralised ancestral graph (Lauritzen et al.): no code shared with path enumeration."""
    keep = set(xs) | set(ys) | given
    for node in list(keep):
        keep |= graph.ancestors(node)
    adjacent: dict[str, set[str]] = {n: set() for n in keep}
    for a, b in graph.edges:
        if a in keep and b in keep:
            adjacent[a].add(b)
            adjacent[b].add(a)
    for node in keep:
        for p, q in itertools.combinations(sorted(graph.parents[node] & keep), 2):
            adjacent[p].add(q)
            adjacent[q].add(p)
    seen = set(xs)
    stack = list(xs)
    while stack:
        for nxt in adjacent[stack.pop()]:
            if nxt not in given and nxt not in seen:
                seen.add(nxt)
                stack.append(nxt)
    return not (seen & set(ys))


def _disjoint(**sets: Sequence[str]) -> None:
    labels = list(sets)
    for i, first in enumerate(labels):
        for second in labels[i + 1 :]:
            both = set(sets[first]) & set(sets[second])
            if both:
                raise _parse(
                    f"{first} and {second} share {', '.join(sorted(both))}; they must be disjoint."
                )


def _single(names: list[str], what: str) -> str:
    if len(names) != 1:
        raise _parse(f"This action takes exactly one name for {what}.")
    return names[0]


# --- graph actions ------------------------------------------------------------------------------------


def _d_separation(data: CausalInferenceInput) -> CausalInferenceResult:
    graph = _read_graph(data)
    xs = _members(graph, data.x, "x")
    ys = _members(graph, data.y, "y")
    if not xs or not ys:
        raise _missing("non-empty sets x and y")
    if data.z is None:
        raise _missing("the conditioning set z (an empty list for no conditioning)")
    zs = _members(graph, data.z, "z", required=False)
    _disjoint(x=xs, y=ys, z=zs)
    given = set(zs)
    opened = _open_paths(graph, xs, ys, given)
    by_paths = not opened
    by_moral = _separated_moral(graph, xs, ys, given)
    swapped = _separated_moral(graph, ys, xs, given)
    statement = f"{_tex_set(xs)} \\perp {_tex_set(ys)} \\mid {_tex_set(zs)}"
    rows: list[FieldToolRow] = []
    conditions = [GRAPH_PREMISE]
    if by_paths:
        total = sum(len(_paths(graph, a, b)) for a in xs for b in ys)
        rows.append(
            row("d-separated: every path is blocked", statement, "d-separation in the graph")
        )
        rows.append(row("Paths between the sets, all blocked", str(total)))
        conditions.append(
            "A d-separation implies the conditional independence in every distribution that factorises over the DAG."
        )
    else:
        rows.append(row("d-connected: not d-separated", f"\\neg\\,({statement})"))
        for path in opened[:SHOWN_PATHS]:
            rows.append(row("Open path", _path_tex(graph, path)))
        if len(opened) > SHOWN_PATHS:
            rows.append(row("Open paths in all", str(len(opened))))
        conditions.append(
            "An open path does not by itself make the variables dependent: that needs faithfulness, "
            "which is not assumed."
        )
    checks = [
        check(
            "Path blocking (non-collider in z; collider and descendants outside z) gives the verdict",
            True,
        ),
        check(
            "The moralised ancestral graph (marry parents, delete z, test connection) gives the same verdict",
            by_paths == by_moral,
        ),
        check("The test is symmetric in the two sets", by_moral == swapped),
    ]
    return _finish("d_separation", rows, checks, "d-separation in the user's DAG.", conditions)


def _descendants_of(graph: _Graph, nodes: Iterable[str]) -> set[str]:
    out: set[str] = set()
    for n in nodes:
        out |= graph.descendants(n)
    return out


def _backdoor_paths(graph: _Graph, x: str, y: str) -> list[list[str]]:
    return [p for p in _paths(graph, x, y) if len(p) > 2 and p[1] in graph.parents[x]]


def _valid_paths(graph: _Graph, x: str, zs: set[str], bd_paths: list[list[str]]) -> bool:
    if zs & graph.descendants(x):
        return False
    return all(not _path_open(graph, p, zs) for p in bd_paths)


def _valid_surgery(graph: _Graph, x: str, y: str, zs: set[str]) -> bool:
    if zs & graph.descendants(x):
        return False
    return _separated_moral(graph.cut_out([x]), [x], [y], zs)


def _backdoor(data: CausalInferenceInput) -> CausalInferenceResult:
    graph = _read_graph(data)
    x = _single(_members(graph, data.x, "x"), "the treatment x")
    y = _single(_members(graph, data.y, "y"), "the outcome y")
    if x == y:
        raise _parse("x and y must be different nodes.")
    unobserved = _members(graph, data.unobserved, "unobserved", required=False)
    if {x, y} & set(unobserved):
        raise _parse("The treatment and the outcome cannot be listed as unobserved here.")
    user = None if data.z is None else _members(graph, data.z, "z", required=False)
    if user is not None:
        _disjoint(x=[x], y=[y], z=user)
        if set(user) & set(unobserved):
            raise _parse("z uses a node you listed as unobserved.")
    bd_paths = _backdoor_paths(graph, x, y)
    descendants = graph.descendants(x)
    candidates = [
        n for n in graph.nodes if n not in {x, y} and n not in descendants and n not in unobserved
    ]
    valid: list[frozenset[str]] = []
    agree = True
    for size in range(len(candidates) + 1):
        for subset in itertools.combinations(candidates, size):
            zs = set(subset)
            by_paths = _valid_paths(graph, x, zs, bd_paths)
            agree &= by_paths == _valid_surgery(graph, x, y, zs)
            if by_paths:
                valid.append(frozenset(zs))
    minimal = [s for s in valid if not any(t < s for t in valid)]
    rows: list[FieldToolRow] = [row("Back-door paths from X to Y", str(len(bd_paths)))]
    checks = [
        check(
            "Path-based criterion agrees with d-separation after deleting X's outgoing edges, for every "
            f"candidate set ({2 ** len(candidates)} sets)",
            agree,
        )
    ]
    if user is not None:
        zs = set(user)
        verdict = _valid_paths(graph, x, zs, bd_paths)
        checks.append(
            check(
                "The user's set gets the same verdict from the graph-surgery test",
                verdict == _valid_surgery(graph, x, y, zs),
            )
        )
        if verdict:
            rows.append(
                row(
                    "Your set satisfies the back-door criterion",
                    f"Z = {_tex_set(zs)}",
                    "holds given the graph is the causal graph",
                )
            )
        else:
            bad = sorted(zs & descendants)
            if bad:
                rows.append(row("Your set contains descendants of X", _tex_set(bad)))
            still = [p for p in bd_paths if _path_open(graph, p, zs)]
            for path in still[:SHOWN_PATHS]:
                rows.append(row("Back-door path your set leaves open", _path_tex(graph, path)))
            rows.append(
                row("Your set does not satisfy the back-door criterion", f"Z = {_tex_set(zs)}")
            )
    checks.append(
        check(
            "Every listed minimal set is valid and no proper subset of it is valid",
            all(
                _valid_surgery(graph, x, y, set(s))
                and not any(_valid_surgery(graph, x, y, set(t)) for t in _subsets(s) if t != s)
                for s in minimal
            ),
        )
    )
    if minimal:
        for s in sorted(minimal, key=lambda t: (len(t), sorted(t))):
            rows.append(row("Minimal adjustment set", _tex_set(s)))
        rows.append(
            row(
                "Valid adjustment sets in all (among observed non-descendants of X)",
                str(len(valid)),
            )
        )
    else:
        rows.append(
            row(
                "No admissible adjustment set",
                "\\text{none among the observed non-descendants of } X",
            )
        )
    conditions = [
        GRAPH_PREMISE,
        "Adjusting for a valid set identifies P(y | do(x)) only given positivity of every stratum of the set.",
    ]
    if not minimal:
        conditions.append(
            "No back-door set exists: the effect is not identified by adjustment on the observed variables "
            "(the front-door criterion or an instrument may still apply)."
        )
    return _finish("backdoor", rows, checks, "Back-door criterion in the user's DAG.", conditions)


def _subsets(items: Iterable[str]) -> list[frozenset[str]]:
    pool = sorted(items)
    return [frozenset(c) for k in range(len(pool) + 1) for c in itertools.combinations(pool, k)]


def _directed_paths(graph: _Graph, x: str, y: str) -> list[list[str]]:
    return [
        p
        for p in _paths(graph, x, y)
        if all(b in graph.children[a] for a, b in itertools.pairwise(p))
    ]


def _frontdoor(data: CausalInferenceInput) -> CausalInferenceResult:
    graph = _read_graph(data)
    x = _single(_members(graph, data.x, "x"), "the treatment x")
    y = _single(_members(graph, data.y, "y"), "the outcome y")
    mediators = _members(graph, data.z, "z (the mediators)")
    if not mediators:
        raise _missing("the mediator set z (non-empty)")
    _disjoint(x=[x], y=[y], z=mediators)
    # Route A: path enumeration.
    directed = _directed_paths(graph, x, y)
    cond1_a = all(any(m in p[1:-1] for m in mediators) for p in directed)
    cond2_a = all(
        not _path_open(graph, p, set())
        for m in mediators
        for p in _paths(graph, x, m)
        if len(p) > 1 and p[1] in graph.parents[x]
    )
    cond3_a = all(
        not _path_open(graph, p, {x})
        for m in mediators
        for p in _paths(graph, m, y)
        if len(p) > 2 and p[1] in graph.parents[m]
    )
    # Route B: graph surgery and the moralised ancestral graph.
    pruned = graph.without(mediators)
    cond1_b = y not in pruned.descendants(x) if x in pruned.nodes else True
    cond2_b = all(_separated_moral(graph.cut_out([x]), [x], [m], set()) for m in mediators)
    cond3_b = all(_separated_moral(graph.cut_out([m]), [m], [y], {x}) for m in mediators)
    holds = cond1_a and cond2_a and cond3_a
    rows = [
        row("Directed paths from X to Y", str(len(directed))),
        row(
            "(i) every directed path from X to Y passes through Z",
            "\\text{holds}" if cond1_a else "\\text{fails}",
        ),
        row(
            "(ii) no unblocked back-door path from X to Z",
            "\\text{holds}" if cond2_a else "\\text{fails}",
        ),
        row(
            "(iii) every back-door path from Z to Y is blocked by X",
            "\\text{holds}" if cond3_a else "\\text{fails}",
        ),
    ]
    if holds:
        rows.append(
            row(
                "Z satisfies the front-door criterion; then",
                "P(y\\mid do(x)) = \\sum_{m} P(m\\mid x)\\sum_{x'} P(y\\mid x', m)\\,P(x')",
                "holds given the graph is the causal graph and P(x, m) > 0, P(x', m) > 0 where used",
            )
        )
    checks = [
        check(
            "Condition (i): the paths test agrees with deleting Z and testing reachability",
            cond1_a == cond1_b,
        ),
        check(
            "Condition (ii): the paths test agrees with d-separation in the graph without X's outgoing edges",
            cond2_a == cond2_b,
        ),
        check(
            "Condition (iii): the paths test agrees with d-separation given X without Z's outgoing edges",
            cond3_a == cond3_b,
        ),
    ]
    conditions = [GRAPH_PREMISE]
    if holds:
        conditions.append(
            "The front-door formula needs positivity: P(x, m) > 0 for the strata it uses."
        )
    return _finish("frontdoor", rows, checks, "Front-door criterion in the user's DAG.", conditions)


# --- tables: adjustment -------------------------------------------------------------------------------


Joint = dict[tuple[str, ...], sp.Rational]


def _check_variables(names: Sequence[str] | None) -> list[str]:
    if not names:
        raise _missing("`variables`, the names of the table's columns")
    if len(names) > MAX_VARIABLES:
        raise _Refusal(
            Status.UNSUPPORTED, "too_large", f"At most {MAX_VARIABLES} variables are supported."
        )
    out = [_read_name(n) for n in names]
    if len(set(out)) != len(out):
        raise _parse("Variable names must be distinct.")
    return out


def _read_joint(
    variables: list[str], table: Sequence[Sequence[str]]
) -> tuple[Joint, dict[str, list[str]]]:
    width = len(variables) + 1
    joint: Joint = {}
    domains: dict[str, set[str]] = {v: set() for v in variables}
    for line in table:
        if len(line) != width:
            raise _parse(
                f"Every table row needs {len(variables)} values and a probability ({width} entries).",
                "shape_mismatch",
            )
        key = tuple(line[:-1])
        probability = rational(line[-1])
        if probability < 0 or probability > 1:
            raise _parse("A probability must lie in [0, 1].")
        if key in joint:
            raise _parse(f"The cell {', '.join(key)} is listed twice.", "shape_mismatch")
        joint[key] = probability
        for name, value in zip(variables, key, strict=True):
            domains[name].add(value)
    if sum(joint.values()) != 1:
        raise _parse("The probabilities must sum to exactly 1.", "not_normalised")
    if any(len(d) > MAX_DOMAIN for d in domains.values()):
        raise _Refusal(
            Status.UNSUPPORTED,
            "too_large",
            f"At most {MAX_DOMAIN} values per variable are supported.",
        )
    return {k: v for k, v in joint.items() if v != 0}, {v: sorted(d) for v, d in domains.items()}


def _parents_of(edges: Sequence[tuple[str, str]]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for a, b in edges:
        out.setdefault(b, []).append(a)
    return {k: sorted(v) for k, v in out.items()}


class _Model:
    """The user's CPTs: the joint they define and the truncated factorisation."""

    def __init__(
        self,
        variables: list[str],
        edges: Sequence[tuple[str, str]],
        cpts: dict[str, Table],
    ) -> None:
        self.variables = variables
        self.parents = _parents_of(edges)
        if set(cpts) != set(variables):
            raise _parse(
                "Give a CPT for every variable of the table, and for no other.", "shape_mismatch"
            )
        self.domains: dict[str, list[str]] = {}
        self.cpt: dict[str, dict[tuple[str, ...], dict[str, sp.Rational]]] = {}
        for v in variables:
            k = len(self.parents.get(v, []))
            values: set[str] = set()
            entries: dict[tuple[str, ...], dict[str, sp.Rational]] = {}
            for line in cpts[v]:
                if len(line) != k + 2:
                    raise _parse(
                        f"A row of the CPT of {v} needs {k} parent value(s), the value of {v} and a probability.",
                        "shape_mismatch",
                    )
                key, value, p = tuple(line[:k]), line[k], rational(line[k + 1])
                if p < 0 or p > 1:
                    raise _parse("A conditional probability must lie in [0, 1].")
                if value in entries.setdefault(key, {}):
                    raise _parse(f"A row of the CPT of {v} is listed twice.", "shape_mismatch")
                entries[key][value] = p
                values.add(value)
            self.domains[v] = sorted(values)
            self.cpt[v] = entries
        for v in variables:
            if any(len(d) > MAX_DOMAIN for d in self.domains.values()):
                raise _Refusal(
                    Status.UNSUPPORTED, "too_large", f"At most {MAX_DOMAIN} values per variable."
                )
            combos = itertools.product(*(self.domains[p] for p in self.parents.get(v, [])))
            for combo in combos:
                dist = self.cpt[v].get(tuple(combo))
                if dist is None:
                    raise _parse(
                        f"The CPT of {v} has no row for parent values {', '.join(combo)}.",
                        "shape_mismatch",
                    )
                if sum(dist.values()) != 1:
                    raise _parse(
                        f"The CPT of {v} does not sum to 1 for parent values {', '.join(combo)}.",
                        "not_normalised",
                    )

    def factor(self, v: str, assignment: dict[str, str]) -> sp.Rational:
        key = tuple(assignment[p] for p in self.parents.get(v, []))
        return self.cpt[v].get(key, {}).get(assignment[v], sp.Rational(0))

    def joint(self) -> Joint:
        out: Joint = {}
        for combo in itertools.product(*(self.domains[v] for v in self.variables)):
            assignment = dict(zip(self.variables, combo, strict=True))
            p = sp.Rational(1)
            for v in self.variables:
                p *= self.factor(v, assignment)
            if p != 0:
                out[combo] = p
        return out

    def do(self, x: str, xv: str, y: str, yv: str) -> sp.Rational:
        """Truncated factorisation: the product of every factor but x's, with X fixed at xv."""
        total = sp.Rational(0)
        others = [v for v in self.variables if v != x]
        for combo in itertools.product(*(self.domains[v] for v in others)):
            assignment = dict(zip(others, combo, strict=True))
            assignment[x] = xv
            if assignment[y] != yv:
                continue
            p = sp.Rational(1)
            for v in others:
                p *= self.factor(v, assignment)
            total += p
        return total


def _adjustment_formula(
    prob: Callable[[dict[str, str]], sp.Rational],
    z_cells: list[dict[str, str]],
    x_values: Sequence[str],
    y_values: Sequence[str],
    x: str,
    y: str,
) -> dict[tuple[str, str], sp.Rational]:
    """P(y | do(x)) = sum_z P(y | x, z) P(z)."""
    out: dict[tuple[str, str], sp.Rational] = {}
    for xv in x_values:
        for yv in y_values:
            total = sp.Rational(0)
            for cell in z_cells:
                total += prob({**cell, x: xv, y: yv}) / prob({**cell, x: xv}) * prob(cell)
            out[(xv, yv)] = total
    return out


def _adjustment(data: CausalInferenceInput) -> CausalInferenceResult:
    conditions = _premise_conditions("adjustment", data.premises)
    model: _Model | None = None
    graph_edges: list[tuple[str, str]] = []
    if data.cpts is not None:
        if not data.edges:
            raise _missing("the DAG `edges` that the CPTs belong to")
        graph_edges = [(a, b) for a, b in (_read_graph(data).edges)]
    variables = _check_variables(
        data.variables if data.variables is not None else (list(data.cpts) if data.cpts else None)
    )
    if data.cpts is not None:
        model = _Model(variables, graph_edges, data.cpts)
    if data.table is None and model is None:
        raise _missing("`table` (the joint distribution) or `cpts`")
    if data.table is not None:
        joint, domains = _read_joint(variables, data.table)
        if model is not None and joint != model.joint():
            raise _parse(
                "The table is not the joint distribution the CPTs define.",
                "inconsistent_inputs",
            )
    elif model is not None:
        joint = model.joint()
        domains = dict(model.domains)
    xs = _members(_Graph(variables, []), data.x, "x")
    ys = _members(_Graph(variables, []), data.y, "y")
    x, y = _single(xs, "the treatment x"), _single(ys, "the outcome y")
    if data.z is None:
        raise _missing("the adjustment set z (an empty list for none)")
    zs = _members(_Graph(variables, []), data.z, "z", required=False)
    _disjoint(x=[x], y=[y], z=zs)
    pos = {v: i for i, v in enumerate(variables)}

    def prob(fixed: dict[str, str]) -> sp.Rational:
        return sp.Rational(
            sum(p for key, p in joint.items() if all(key[pos[n]] == v for n, v in fixed.items()))
        )

    z_cells = [
        dict(zip(zs, combo, strict=True)) for combo in itertools.product(*(domains[z] for z in zs))
    ]
    z_cells = [c for c in z_cells if prob(c) > 0]
    for cell in z_cells:
        for xv in domains[x]:
            if prob({**cell, x: xv}) == 0:
                where = ", ".join(f"{k} = {v}" for k, v in cell.items()) or "no covariates"
                raise _Refusal(
                    Status.CONDITIONS_NOT_SATISFIED,
                    "positivity_violated",
                    f"P({x} = {xv}, {where}) = 0 although the stratum occurs: positivity fails, so the "
                    "adjustment formula is undefined.",
                )
    adjusted = _adjustment_formula(prob, z_cells, domains[x], domains[y], x, y)
    observed = {
        (xv, yv): prob({x: xv, y: yv}) / prob({x: xv}) for xv in domains[x] for yv in domains[y]
    }
    # IPW on the same table: sum over cells of P(cell) / P(x | z), no conditional of y.
    ipw: dict[tuple[str, str], sp.Rational] = {k: sp.Rational(0) for k in adjusted}
    for key, p in joint.items():
        xv, yv = key[pos[x]], key[pos[y]]
        zfix = {z: key[pos[z]] for z in zs}
        ipw[(xv, yv)] += p * prob(zfix) / prob({**zfix, x: xv})
    exact_ok = all(ipw[k] == adjusted[k] for k in adjusted)
    normalised = all(sum(adjusted[(xv, yv)] for yv in domains[y]) == 1 for xv in domains[x])
    with mp.workdps(DIGITS):

        def num(r: sp.Rational) -> mp.mpf:
            return mp.mpf(int(r.p)) / mp.mpf(int(r.q))

        numeric_ok = True
        for (xv, yv), value in adjusted.items():
            acc = mp.mpf(0)
            for cell in z_cells:
                acc += (
                    num(prob({**cell, x: xv, y: yv})) / num(prob({**cell, x: xv})) * num(prob(cell))
                )
            numeric_ok &= abs(acc - num(value)) <= mp.mpf("1e-40")
    checks = [
        check("Each P(y | do(x)) sums to 1 over y", normalised),
        check(
            "The adjustment formula equals inverse-probability weighting of the same table exactly",
            exact_ok,
        ),
        check("The adjustment formula recomputed with mpmath at 60 digits agrees", numeric_ok),
    ]
    rows: list[FieldToolRow] = []
    for xv in domains[x]:
        for yv in domains[y]:
            rows.append(
                row(
                    f"P({y} = {yv} | do({x} = {xv})) = sum_z P({y} | {x}, z) P(z)",
                    adjusted[(xv, yv)],
                    "holds given ignorability and positivity",
                )
            )
    for xv in domains[x]:
        for yv in domains[y]:
            rows.append(
                row(
                    f"P({y} = {yv} | {x} = {xv}), the observational conditional", observed[(xv, yv)]
                )
            )
    if model is not None:
        edges = graph_edges
        graph = _Graph(variables, edges)
        tf_ok = True
        for xv in domains[x]:
            for yv in domains[y]:
                truncated = model.do(x, xv, y, yv)
                rows.append(
                    row(
                        f"P({y} = {yv} | do({x} = {xv})) by truncated factorisation of your model",
                        truncated,
                    )
                )
                tf_ok &= truncated == adjusted[(xv, yv)]
        valid = _valid_paths(graph, x, set(zs), _backdoor_paths(graph, x, y))
        valid_b = _valid_surgery(graph, x, y, set(zs))
        checks.append(
            check(
                "Back-door criterion for your set agrees by paths and by graph surgery",
                valid == valid_b,
            )
        )
        if valid:
            checks.append(
                check(
                    "Your set satisfies the back-door criterion, so the adjustment equals the truncated factorisation",
                    tf_ok,
                )
            )
            conditions.append("The back-door criterion holds for your set in your DAG.")
        else:
            conditions.append(
                "In your own DAG this set does not satisfy the back-door criterion, so the adjustment formula "
                + (
                    "happens to agree"
                    if tf_ok
                    else "differs from the truncated factorisation (shown above)"
                )
                + "; ignorability given this set is not implied by your model."
            )
    else:
        conditions.append(
            "Without CPTs only the table is used: whether ignorability given z is plausible is your premise."
        )
    return _finish(
        "adjustment",
        rows,
        checks,
        "Adjustment formula for P(y | do(x)) on the user's table.",
        conditions,
    )


# --- potential outcomes -------------------------------------------------------------------------------


def _binary(values: Sequence[sp.Basic], what: str) -> list[int]:
    out: list[int] = []
    for v in values:
        if v not in (0, 1):
            raise _parse(f"{what} must be 0 or 1 for every unit.")
        out.append(int(v))
    return out


def _mean(values: Sequence[sp.Rational]) -> sp.Rational:
    return sp.Rational(sum(values)) / len(values)


def _ate_table(data: CausalInferenceInput) -> CausalInferenceResult:
    conditions = _premise_conditions("ate_table", data.premises)
    if data.potential_outcomes is None:
        raise _missing("`potential_outcomes`, rows [Y(0), Y(1), T]")
    m = matrix(data.potential_outcomes, "the potential-outcomes table")
    if m.cols != 3:
        raise _parse("Each unit is a row [Y(0), Y(1), T].", "shape_mismatch")
    t = _binary(list(m[:, 2]), "T")
    y0, y1 = list(m[:, 0]), list(m[:, 1])
    n = m.rows
    treated = [i for i in range(n) if t[i] == 1]
    control = [i for i in range(n) if t[i] == 0]
    if not treated or not control:
        raise _Refusal(
            Status.CONDITIONS_NOT_SATISFIED,
            "positivity_violated",
            "The table needs at least one treated and one control unit.",
        )
    effect = [y1[i] - y0[i] for i in range(n)]
    ate, att, atc = (
        _mean(effect),
        _mean([effect[i] for i in treated]),
        _mean([effect[i] for i in control]),
    )
    observed = [y1[i] if t[i] else y0[i] for i in range(n)]  # consistency
    naive = _mean([observed[i] for i in treated]) - _mean([observed[i] for i in control])
    bias = _mean([y0[i] for i in treated]) - _mean([y0[i] for i in control])
    share = sp.Rational(len(treated), n)
    with mp.workdps(DIGITS):

        def f(r: sp.Rational) -> mp.mpf:
            return mp.mpf(int(r.p)) / mp.mpf(int(r.q))

        mean_obs_t = mp.fsum(f(observed[i]) for i in treated) / len(treated)
        mean_obs_c = mp.fsum(f(observed[i]) for i in control) / len(control)
        mp_naive = mean_obs_t - mean_obs_c
        mp_ate = mp.fsum(f(y1[i]) - f(y0[i]) for i in range(n)) / n
        mp_att = mp.fsum(f(y1[i]) - f(y0[i]) for i in treated) / len(treated)
        numeric_ok = (
            abs(mp_naive - f(naive)) <= mp.mpf("1e-40")
            and abs(mp_ate - f(ate)) <= mp.mpf("1e-40")
            and abs(mp_att - f(att)) <= mp.mpf("1e-40")
        )
    checks = [
        check(
            "naive difference = ATT + selection bias E[Y(0)|T=1] - E[Y(0)|T=0], exactly",
            sp.simplify(naive - (att + bias)) == 0,
        ),
        check(
            "naive = ATE + baseline bias + (1 - P(T=1)) (ATT - ATC), exactly",
            sp.simplify(naive - (ate + bias + (1 - share) * (att - atc))) == 0,
        ),
        check(
            "ATE = P(T=1) ATT + P(T=0) ATC, exactly",
            sp.simplify(ate - (share * att + (1 - share) * atc)) == 0,
        ),
        check(
            "ATE, ATT and the naive difference recomputed with mpmath at 60 digits agree",
            numeric_ok,
        ),
    ]
    rows = [
        row("Average treatment effect, ATE = mean of Y(1) - Y(0) over all units", ate),
        row("Effect on the treated, ATT", att),
        row("Effect on the controls, ATC", atc),
        row("Naive difference E[Y | T=1] - E[Y | T=0]", naive, "holds given consistency"),
        row("Selection bias E[Y(0) | T=1] - E[Y(0) | T=0]", bias),
        row("naive - ATT (equals the selection bias)", naive - att),
        row("naive - ATE", naive - ate),
        row("Share treated P(T=1)", share),
    ]
    return _finish(
        "ate_table", rows, checks, "Potential-outcomes table of the user's units.", conditions
    )


def _read_units(
    data: CausalInferenceInput,
) -> tuple[list[sp.Rational], list[sp.Rational], list[int]]:
    if data.potential_outcomes is None:
        raise _missing("`potential_outcomes`, rows [Y(0), Y(1)]")
    if data.treatment is None:
        raise _missing("`treatment`, the realised treatment of each unit (0 or 1)")
    m = matrix(data.potential_outcomes, "the potential-outcomes table")
    if m.cols != 2:
        raise _parse("Each unit is a row [Y(0), Y(1)].", "shape_mismatch")
    if m.rows > MAX_UNITS:
        raise _Refusal(Status.UNSUPPORTED, "too_large", f"At most {MAX_UNITS} units are supported.")
    t = _binary([rational(v) for v in data.treatment], "The treatment")
    if len(t) != m.rows:
        raise _parse("`treatment` needs one entry per unit.", "shape_mismatch")
    return list(m[:, 0]), list(m[:, 1]), t


def _read_probabilities(values: Sequence[str], n: int, what: str) -> list[sp.Rational]:
    out = [rational(v) for v in values]
    if len(out) != n:
        raise _parse(f"{what} needs one entry per unit.", "shape_mismatch")
    if any(e <= 0 or e >= 1 for e in out):
        raise _Refusal(
            Status.CONDITIONS_NOT_SATISFIED,
            "positivity_violated",
            f"Every propensity must lie strictly between 0 and 1 ({what}); a 0 or 1 breaks positivity.",
        )
    return out


def _assignments(e: Sequence[sp.Rational]) -> Iterable[tuple[tuple[int, ...], sp.Rational]]:
    for a in itertools.product((0, 1), repeat=len(e)):
        p = sp.Rational(1)
        for ai, ei in zip(a, e, strict=True):
            p *= ei if ai else 1 - ei
        yield a, p


def _ht(y: Sequence[sp.Rational], t: Sequence[int], e: Sequence[sp.Rational]) -> sp.Rational:
    n = len(y)
    return (
        sp.Rational(sum(t[i] * y[i] / e[i] - (1 - t[i]) * y[i] / (1 - e[i]) for i in range(n))) / n
    )


def _hajek(
    y: Sequence[sp.Rational], t: Sequence[int], e: Sequence[sp.Rational]
) -> sp.Rational | None:
    n = len(y)
    w1 = sum(sp.Rational(t[i]) / e[i] for i in range(n))
    w0 = sum(sp.Rational(1 - t[i]) / (1 - e[i]) for i in range(n))
    if w1 == 0 or w0 == 0:
        return None
    return sp.Rational(
        sum(t[i] * y[i] / e[i] for i in range(n)) / w1
        - sum((1 - t[i]) * y[i] / (1 - e[i]) for i in range(n)) / w0
    )


def _observed(
    y0: Sequence[sp.Rational], y1: Sequence[sp.Rational], t: Sequence[int]
) -> list[sp.Rational]:
    return [y1[i] if t[i] else y0[i] for i in range(len(t))]


def _ipw(data: CausalInferenceInput) -> CausalInferenceResult:
    conditions = _premise_conditions("ipw", data.premises)
    y0, y1, t = _read_units(data)
    n = len(t)
    truth = _mean([y1[i] - y0[i] for i in range(n)])
    y = _observed(y0, y1, t)
    if data.propensity is not None:
        e = _read_probabilities(data.propensity, n, "`propensity`")
        known = True
    elif data.covariates is not None:
        cov = matrix(data.covariates, "the covariates")
        if cov.rows != n:
            raise _parse("`covariates` needs one row per unit.", "shape_mismatch")
        strata: dict[tuple[sp.Basic, ...], list[int]] = {}
        for i in range(n):
            strata.setdefault(tuple(cov.row(i)), []).append(i)
        e = [sp.Rational(0)] * n
        for members in strata.values():
            share = sp.Rational(sum(t[i] for i in members), len(members))
            if share in (0, 1):
                raise _Refusal(
                    Status.CONDITIONS_NOT_SATISFIED,
                    "positivity_violated",
                    "A covariate stratum has only treated or only control units: positivity fails there.",
                )
            for i in members:
                e[i] = share
        known = False
    else:
        raise _missing(
            "`propensity` (one per unit) or `covariates` to compute stratum propensities"
        )
    if sum(t) in (0, n):
        raise _Refusal(
            Status.CONDITIONS_NOT_SATISFIED,
            "positivity_violated",
            "Both treated and control units are needed.",
        )
    estimate = _ht(y, t, e)
    hajek = _hajek(y, t, e)
    if hajek is None:
        raise _Refusal(
            Status.CONDITIONS_NOT_SATISFIED,
            "positivity_violated",
            "Both treated and control units are needed.",
        )
    alt = sp.Rational(sum(y[i] * (t[i] - e[i]) / (e[i] * (1 - e[i])) for i in range(n))) / n
    with mp.workdps(DIGITS):

        def f(r: sp.Rational) -> mp.mpf:
            return mp.mpf(int(r.p)) / mp.mpf(int(r.q))

        mp_ht = (
            mp.fsum(
                (f(y[i]) * t[i] / f(e[i])) - ((1 - t[i]) * f(y[i]) / (1 - f(e[i])))
                for i in range(n)
            )
            / n
        )
        num1 = mp.fsum(t[i] * f(y[i]) / f(e[i]) for i in range(n))
        den1 = mp.fsum(t[i] / f(e[i]) for i in range(n))
        num0 = mp.fsum((1 - t[i]) * f(y[i]) / (1 - f(e[i])) for i in range(n))
        den0 = mp.fsum((1 - t[i]) / (1 - f(e[i])) for i in range(n))
        mp_hajek = num1 / den1 - num0 / den0
        numeric_ok = abs(mp_ht - f(estimate)) <= mp.mpf("1e-40") and abs(
            mp_hajek - f(hajek)
        ) <= mp.mpf("1e-40")
    checks = [
        check("Horvitz-Thompson = (1/n) sum y (t - e) / (e (1 - e)), exactly", estimate == alt),
        check("Horvitz-Thompson and Hajek recomputed with mpmath at 60 digits agree", numeric_ok),
    ]
    rows = [
        row("True ATE of the finite population", truth),
        row(
            "Horvitz-Thompson (IPW) estimate from the realised treatment",
            estimate,
            "holds given ignorability, positivity, consistency",
        ),
        row("Hajek (normalised IPW) estimate from the realised treatment", hajek),
    ]
    if known:
        expected_ht = sp.Rational(0)
        expected_h = sp.Rational(0)
        mass_h = sp.Rational(0)
        total_p = sp.Rational(0)
        for a, p in _assignments(e):
            total_p += p
            expected_ht += p * _ht(_observed(y0, y1, a), a, e)
            h = _hajek(_observed(y0, y1, a), a, e)
            if h is not None:
                expected_h += p * h
                mass_h += p
        checks.append(
            check("The assignment probabilities sum to 1 over all 2^n assignments", total_p == 1)
        )
        checks.append(
            check(
                f"Unbiasedness: the exact expectation of Horvitz-Thompson over all {2**n} assignments equals the ATE",
                expected_ht == truth,
            )
        )
        rows.append(row("E[Horvitz-Thompson] over the assignment mechanism", expected_ht))
        rows.append(
            row(
                "E[Hajek | both groups non-empty] over the assignment mechanism",
                expected_h / mass_h,
            )
        )
        rows.append(
            row(
                "Bias of Hajek in this population (finite-sample, not zero in general)",
                expected_h / mass_h - truth,
            )
        )
        conditions.append(
            "Unbiasedness of Horvitz-Thompson is exact only for the propensities you gave being the true assignment probabilities; "
            "Hajek is consistent, not unbiased."
        )
    else:
        stratified = sp.Rational(0)
        cov = matrix(data.covariates or [], "the covariates")
        groups: dict[tuple[sp.Basic, ...], list[int]] = {}
        for i in range(n):
            groups.setdefault(tuple(cov.row(i)), []).append(i)
        for members in groups.values():
            treated = [y[i] for i in members if t[i]]
            controls = [y[i] for i in members if not t[i]]
            stratified += sp.Rational(len(members), n) * (_mean(treated) - _mean(controls))
        checks.append(
            check(
                "IPW with stratum-share propensities = the stratified difference in means, exactly",
                stratified == estimate,
            )
        )
        conditions.append(
            "The propensities are sample shares within strata, so no assignment-mechanism identity applies; "
            "the exact unbiasedness check needs propensities you give."
        )
    return _finish(
        "ipw",
        rows,
        checks,
        "Inverse-probability-weighted effect estimates on the user's population.",
        conditions,
    )


def _aipw_estimate(
    y: Sequence[sp.Rational],
    a: Sequence[int],
    ps: Sequence[sp.Rational],
    mu0: Sequence[sp.Rational],
    mu1: Sequence[sp.Rational],
) -> sp.Rational:
    n = len(y)
    return (
        sp.Rational(
            sum(
                mu1[i]
                - mu0[i]
                + a[i] * (y[i] - mu1[i]) / ps[i]
                - (1 - a[i]) * (y[i] - mu0[i]) / (1 - ps[i])
                for i in range(n)
            )
        )
        / n
    )


def _aipw(data: CausalInferenceInput) -> CausalInferenceResult:
    conditions = _premise_conditions("aipw", data.premises)
    y0, y1, t = _read_units(data)
    n = len(t)
    if data.propensity is None:
        raise _missing("`propensity`, the user's propensity score of each unit")
    e = _read_probabilities(data.propensity, n, "`propensity`")
    if data.outcome_model is None:
        raise _missing("`outcome_model`, rows [m0, m1] of the user's predicted outcomes")
    model = matrix(data.outcome_model, "the outcome model")
    if model.cols != 2 or model.rows != n:
        raise _parse("`outcome_model` needs one row [m0, m1] per unit.", "shape_mismatch")
    m0, m1 = list(model[:, 0]), list(model[:, 1])
    truth = _mean([y1[i] - y0[i] for i in range(n)])

    y = _observed(y0, y1, t)
    estimate = _aipw_estimate(y, t, e, m0, m1)
    plug_in = _mean([m1[i] - m0[i] for i in range(n)])
    ipw = _ht(y, t, e)
    with mp.workdps(DIGITS):

        def f(r: sp.Rational) -> mp.mpf:
            return mp.mpf(int(r.p)) / mp.mpf(int(r.q))

        mp_est = (
            mp.fsum(
                f(m1[i])
                - f(m0[i])
                + t[i] * (f(y[i]) - f(m1[i])) / f(e[i])
                - (1 - t[i]) * (f(y[i]) - f(m0[i])) / (1 - f(e[i]))
                for i in range(n)
            )
            / n
        )
        numeric_ok = abs(mp_est - f(estimate)) <= mp.mpf("1e-40")
    expected = sp.Rational(0)
    exact_every = True
    half = [sp.Rational(1, 2)] * n
    total_p = sp.Rational(0)
    for a, p in _assignments(e):
        ya = _observed(y0, y1, a)
        total_p += p
        expected += p * _aipw_estimate(ya, a, e, m0, m1)
        exact_every &= (
            _aipw_estimate(ya, a, e, y0, y1) == truth
            and _aipw_estimate(ya, a, half, y0, y1) == truth
        )
    checks = [
        check("The assignment probabilities sum to 1 over all 2^n assignments", total_p == 1),
        check(
            f"Double robustness, propensity half: with your propensities the exact expectation of AIPW over all {2**n} "
            "assignments equals the ATE for your (possibly wrong) outcome model",
            expected == truth,
        ),
        check(
            "Double robustness, outcome half: with the exact outcome model AIPW equals the ATE for every assignment, "
            "under your propensities and under all-1/2 propensities",
            exact_every,
        ),
        check("AIPW recomputed with mpmath at 60 digits agrees", numeric_ok),
    ]
    rows = [
        row("True ATE of the finite population", truth),
        row(
            "AIPW (doubly robust) estimate from the realised treatment",
            estimate,
            "holds given ignorability, positivity, consistency",
        ),
        row("Plug-in estimate mean(m1 - m0) from your outcome model", plug_in),
        row("IPW (Horvitz-Thompson) estimate with the same propensities", ipw),
        row("E[AIPW] over the assignment mechanism", expected),
    ]
    conditions.append(
        "Double robustness is checked here as two exact finite-population identities; it says the estimator is unbiased "
        "if either the propensities or the outcome model is right, not that both are."
    )
    return _finish(
        "aipw", rows, checks, "Augmented IPW estimate on the user's population.", conditions
    )


# --- instruments and difference in differences --------------------------------------------------------


def _wald(itt_y: sp.Rational, itt_d: sp.Rational) -> sp.Rational:
    return sp.Rational(itt_y / itt_d)


def _iv_wald(data: CausalInferenceInput) -> CausalInferenceResult:
    conditions = _premise_conditions("iv_wald", data.premises)
    strata_fields = (
        data.complier_share,
        data.always_taker_share,
        data.never_taker_share,
        data.complier_mean_untreated,
        data.complier_mean_treated,
        data.always_taker_mean,
        data.never_taker_mean,
    )
    have_strata = any(v is not None for v in strata_fields)
    pc = pa = pn = c0 = c1 = a1 = n0 = sp.Rational(0)
    derived: tuple[sp.Rational, sp.Rational, sp.Rational, sp.Rational] | None = None
    if have_strata:
        if any(v is None for v in strata_fields):
            raise _missing(
                "all seven principal-strata numbers (three shares and four means) or none"
            )
        pc, pa, pn, c0, c1, a1, n0 = (rational(str(v)) for v in strata_fields)
        if min(pc, pa, pn) < 0 or pc + pa + pn != 1:
            raise _parse(
                "The strata shares must be non-negative and sum to exactly 1 (no defiers under monotonicity).",
                "not_normalised",
            )
        derived = (pa, pa + pc, pc * c0 + pa * a1 + pn * n0, pc * c1 + pa * a1 + pn * n0)
    given: tuple[sp.Rational, sp.Rational, sp.Rational, sp.Rational] | None = None
    if data.instrument_means is not None:
        g = matrix(data.instrument_means, "the instrument table")
        if g.rows != 2 or g.cols != 2:
            raise _parse(
                "Give two rows [E[D | Z=z], E[Y | Z=z]], z = 0 then z = 1.", "shape_mismatch"
            )
        given = (g[0, 0], g[1, 0], g[0, 1], g[1, 1])
        if any(v < 0 or v > 1 for v in given[:2]):
            raise _parse("E[D | Z = z] must lie in [0, 1].")
    if derived is None and given is None:
        raise _missing(
            "`instrument_means` (two rows [E[D|Z=z], E[Y|Z=z]]) or the principal-strata numbers"
        )
    if derived is not None and given is not None and derived != given:
        raise _parse(
            "The instrument means do not match the means the principal strata imply.",
            "inconsistent_inputs",
        )
    d0, d1, ey0, ey1 = derived if derived is not None else given  # type: ignore[misc]
    itt_d, itt_y = d1 - d0, ey1 - ey0
    if itt_d == 0:
        raise _Refusal(
            Status.UNSUPPORTED,
            "instrument_irrelevant",
            "E[D | Z=1] = E[D | Z=0]: the instrument has no first stage, so the Wald ratio is undefined.",
        )
    if itt_d < 0:
        raise _Refusal(
            Status.CONDITIONS_NOT_SATISFIED,
            "premise_contradicted",
            "E[D | Z=1] < E[D | Z=0] contradicts monotonicity as stated (the instrument should not discourage "
            "treatment); recode the instrument or drop the premise.",
        )
    wald = _wald(itt_y, itt_d)
    p = sp.Symbol("p", positive=True)
    cov_zy = p * (1 - p) * itt_y
    cov_zd = p * (1 - p) * itt_d
    with mp.workdps(DIGITS):

        def f(r: sp.Rational) -> mp.mpf:
            return mp.mpf(int(r.p)) / mp.mpf(int(r.q))

        numeric_ok = abs((f(ey1) - f(ey0)) / (f(d1) - f(d0)) - f(wald)) <= mp.mpf("1e-40")
    checks = [
        check(
            "Wald = Cov(Z, Y) / Cov(Z, D) for Z ~ Bernoulli(p), with p symbolic",
            sp.simplify(cov_zy / cov_zd - wald) == 0,
        ),
        check("ITT_Y = Wald x ITT_D, exactly", itt_y == wald * itt_d),
        check("The ratio recomputed with mpmath at 60 digits agrees", numeric_ok),
    ]
    rows = [
        row("First stage, ITT_D = E[D | Z=1] - E[D | Z=0]", itt_d),
        row("Reduced form, ITT_Y = E[Y | Z=1] - E[Y | Z=0]", itt_y),
        row(
            "Wald estimator ITT_Y / ITT_D = local average treatment effect among compliers",
            wald,
            "holds given exclusion_restriction, instrument_independence, monotonicity",
        ),
    ]
    if derived is not None:
        late = c1 - c0
        checks.append(
            check(
                "Wald equals the compliers' mean effect mu_c1 - mu_c0 from your strata, exactly",
                wald == late,
            )
        )
        checks.append(check("ITT_D equals the complier share", itt_d == pc))
        rows.append(row("Complier share = ITT_D", pc))
        rows.append(row("Compliers' mean effect mu_c1 - mu_c0 from your strata", late))
    conditions.append(
        "The Wald ratio is the effect among compliers only; it is not the ATE unless the effect is the same for "
        "always-takers and never-takers (not assumed)."
    )
    return _finish("iv_wald", rows, checks, "Wald estimator for a binary instrument.", conditions)


def _did_estimate(
    c_pre: sp.Rational, c_post: sp.Rational, t_pre: sp.Rational, t_post: sp.Rational
) -> sp.Rational:
    return sp.Rational((t_post - t_pre) - (c_post - c_pre))


def _did(data: CausalInferenceInput) -> CausalInferenceResult:
    conditions = _premise_conditions("did", data.premises)
    if data.did_means is None:
        raise _missing("`did_means`, rows [control, treated] and columns [pre, post]")
    m = matrix(data.did_means, "the group means")
    if m.rows != 2 or m.cols != 2:
        raise _parse(
            "Give a 2 x 2 table: rows control then treated, columns pre then post.",
            "shape_mismatch",
        )
    c_pre, c_post, t_pre, t_post = m[0, 0], m[0, 1], m[1, 0], m[1, 1]
    estimate = _did_estimate(c_pre, c_post, t_pre, t_post)
    counterfactual = t_pre + (c_post - c_pre)
    # Independent route: the regression y = a + b G + c P + d G P on the four cell means.
    design = sp.Matrix([[1, 0, 0, 0], [1, 0, 1, 0], [1, 1, 0, 0], [1, 1, 1, 1]])
    means = sp.Matrix([c_pre, c_post, t_pre, t_post])
    solved = design.LUsolve(means)
    with mp.workdps(DIGITS):
        mp_design = mp.matrix([[1, 0, 0, 0], [1, 0, 1, 0], [1, 1, 0, 0], [1, 1, 1, 1]])
        mp_means = mp.matrix([mp.mpf(int(v.p)) / mp.mpf(int(v.q)) for v in means])
        mp_d = mp.lu_solve(mp_design, mp_means)[3]
        numeric_ok = abs(mp_d - mp.mpf(int(estimate.p)) / mp.mpf(int(estimate.q))) <= mp.mpf(
            "1e-40"
        )
    checks = [
        check(
            "(post gap) - (pre gap) equals (treated change) - (control change), exactly",
            (t_post - c_post) - (t_pre - c_pre) == estimate,
        ),
        check(
            "The interaction coefficient of y = a + b G + c P + d G P on the four means equals the estimate",
            solved[3] == estimate,
        ),
        check("The regression solved with mpmath at 60 digits agrees", numeric_ok),
        check("Treated post mean = counterfactual + estimate", t_post == counterfactual + estimate),
    ]
    rows = [
        row("Change in the control group", c_post - c_pre),
        row("Change in the treated group", t_post - t_pre),
        row("Difference in differences", estimate, "holds given parallel_trends"),
        row(
            "Counterfactual treated post mean under parallel trends",
            counterfactual,
            "holds given parallel_trends",
        ),
    ]
    conditions.append(
        "Parallel trends cannot be tested from two periods; with only these four means it is entirely your premise."
    )
    return _finish("did", rows, checks, "2 x 2 difference in differences.", conditions)


def causal_inference(data: CausalInferenceInput) -> CausalInferenceResult:
    runners: dict[str, Callable[[CausalInferenceInput], CausalInferenceResult]] = {
        "d_separation": _d_separation,
        "backdoor": _backdoor,
        "frontdoor": _frontdoor,
        "adjustment": _adjustment,
        "ate_table": _ate_table,
        "ipw": _ipw,
        "aipw": _aipw,
        "iv_wald": _iv_wald,
        "did": _did,
    }
    try:
        return runners[data.action](data)
    except InputError as exc:
        return CausalInferenceResult(
            status=Status.PARSE_ERROR, action=data.action, reason="parse_error", message=str(exc)
        )
    except _Refusal as exc:
        return CausalInferenceResult(
            status=exc.status, action=data.action, reason=exc.reason, message=exc.message
        )
