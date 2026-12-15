"""Lattice-model entries: every stated formula is checked by brute-force enumeration on small graphs."""

import itertools
import math

import pytest
from minerva_knowledge import KnowledgeBase, SearchQuery

Edge = tuple[int, int]

TRIANGLE: tuple[int, list[Edge]] = (3, [(0, 1), (1, 2), (0, 2)])
SQUARE: tuple[int, list[Edge]] = (4, [(0, 1), (1, 2), (2, 3), (3, 0)])
K4: tuple[int, list[Edge]] = (4, [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)])
TREE: tuple[int, list[Edge]] = (6, [(0, 1), (1, 2), (1, 3), (3, 4), (3, 5)])
GRID: tuple[int, list[Edge]] = (
    9,
    [(0, 1), (1, 2), (3, 4), (4, 5), (0, 3), (1, 4), (4, 7), (5, 8), (6, 7)],
)
GRAPHS = {"triangle": TRIANGLE, "square": SQUARE, "k4": K4, "tree": TREE, "grid": GRID}
BETA_J = [(0.3, 1.0), (0.7, 0.8), (1.1, -0.6)]
REL = 1e-12


def ising_z(n: int, edges: list[Edge], beta: float, j: float) -> float:
    total = 0.0
    for s in itertools.product((-1, 1), repeat=n):
        energy = -j * sum(s[a] * s[b] for a, b in edges)
        total += math.exp(-beta * energy)
    return total


def potts_z(n: int, edges: list[Edge], q: int, beta: float, j: float) -> float:
    total = 0.0
    for sg in itertools.product(range(q), repeat=n):
        energy = -j * sum(sg[a] == sg[b] for a, b in edges)
        total += math.exp(-beta * energy)
    return total


def components(n: int, edges: list[Edge], count_isolated: bool = True) -> int:
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in edges:
        parent[find(a)] = find(b)
    touched = {v for e in edges for v in e}
    roots = {find(v) for v in range(n) if count_isolated or v in touched}
    return len(roots)


def subsets(edges: list[Edge]) -> list[list[Edge]]:
    return [
        [e for e, keep in zip(edges, mask, strict=True) if keep]
        for mask in itertools.product((0, 1), repeat=len(edges))
    ]


def is_even(n: int, sub: list[Edge]) -> bool:
    deg = [0] * n
    for a, b in sub:
        deg[a] += 1
        deg[b] += 1
    return all(d % 2 == 0 for d in deg)


def loop_expansion(n: int, edges: list[Edge], beta: float, j: float, even_only: bool) -> float:
    t = math.tanh(beta * j)
    total = sum(t ** len(a) for a in subsets(edges) if not even_only or is_even(n, a))
    return 2**n * math.cosh(beta * j) ** len(edges) * total


def fk_sum(n: int, edges: list[Edge], q: int, beta: float, j: float, isolated: bool) -> float:
    w = math.exp(beta * j) - 1
    return sum(w ** len(a) * q ** components(n, a, isolated) for a in subsets(edges))


@pytest.mark.parametrize("name", GRAPHS)
@pytest.mark.parametrize(("beta", "j"), BETA_J)
def test_ising_equals_potts_q2(name: str, beta: float, j: float) -> None:
    n, edges = GRAPHS[name]
    lhs = ising_z(n, edges, beta, j)
    rhs = math.exp(-beta * j * len(edges)) * potts_z(n, edges, 2, beta, 2 * j)
    assert lhs == pytest.approx(rhs, rel=REL)
    # wrong twin: the shift factor dropped
    assert lhs != pytest.approx(potts_z(n, edges, 2, beta, 2 * j), rel=1e-6)


@pytest.mark.parametrize("name", GRAPHS)
@pytest.mark.parametrize(("beta", "j"), BETA_J)
def test_loop_expansion(name: str, beta: float, j: float) -> None:
    n, edges = GRAPHS[name]
    z = ising_z(n, edges, beta, j)
    assert loop_expansion(n, edges, beta, j, True) == pytest.approx(z, rel=REL)
    if name != "tree":  # a tree has no cycles, so the wrong twin coincides only there
        assert loop_expansion(n, edges, beta, j, False) != pytest.approx(z, rel=1e-6)


@pytest.mark.parametrize("name", GRAPHS)
@pytest.mark.parametrize("q", [2, 3])
def test_random_cluster_representation(name: str, q: int) -> None:
    n, edges = GRAPHS[name]
    for beta, j in BETA_J[:2]:
        z = potts_z(n, edges, q, beta, j)
        assert fk_sum(n, edges, q, beta, j, True) == pytest.approx(z, rel=REL)
        # wrong twin: k(A) without isolated vertices
        assert fk_sum(n, edges, q, beta, j, False) != pytest.approx(z, rel=1e-6)


@pytest.mark.parametrize("q", [2, 3, 4])
def test_potts_on_a_tree(q: int) -> None:
    n, edges = TREE
    for beta, j in BETA_J:
        z = potts_z(n, edges, q, beta, j)
        assert z == pytest.approx(q * (math.exp(beta * j) + q - 1) ** (n - 1), rel=REL)
        assert z != pytest.approx(q * (math.exp(beta * j) + q) ** (n - 1), rel=1e-6)


@pytest.mark.parametrize("graph", [TREE, (4, [(0, 1), (1, 2), (2, 3)])])
def test_ising_on_a_tree_or_open_chain(graph: tuple[int, list[Edge]]) -> None:
    n, edges = graph
    for beta, j in BETA_J:
        z = ising_z(n, edges, beta, j)
        assert z == pytest.approx(2 * (2 * math.cosh(beta * j)) ** len(edges), rel=REL)
        assert z == pytest.approx(2**n * math.cosh(beta * j) ** len(edges), rel=REL)


def test_the_tree_formula_fails_on_a_cycle() -> None:
    n, edges = TRIANGLE
    beta, j = 0.7, 0.8
    assert ising_z(n, edges, beta, j) != pytest.approx(
        2**n * math.cosh(beta * j) ** len(edges), rel=1e-6
    )


def correlation(n: int, edges: list[Edge], beta: float, j: float, a: int, b: int) -> float:
    num = den = 0.0
    for s in itertools.product((-1, 1), repeat=n):
        w = math.exp(beta * j * sum(s[x] * s[y] for x, y in edges))
        num += s[a] * s[b] * w
        den += w
    return num / den


def test_tree_correlation_is_tanh_to_the_distance() -> None:
    n, edges = TREE
    dist = {(0, 1): 1, (0, 2): 2, (2, 3): 2, (0, 4): 3, (2, 5): 3, (4, 5): 2}
    for beta, j in BETA_J:
        t = math.tanh(beta * j)
        for (a, b), d in dist.items():
            assert correlation(n, edges, beta, j, a, b) == pytest.approx(t**d, rel=1e-10)
            assert correlation(n, edges, beta, j, a, b) != pytest.approx(t ** (d + 1), rel=1e-6)


def test_onsager_critical_temperature() -> None:
    x = 2 / math.log(1 + math.sqrt(2))
    assert x == pytest.approx(2.269185314, rel=1e-9)
    assert math.sinh(2 / x) == pytest.approx(1.0, rel=1e-12)
    assert math.sinh(2 / 2.5) != pytest.approx(1.0, rel=1e-3)  # wrong twin


def test_mean_field_origin_loses_stability_at_beta_zj_equal_one() -> None:
    z, j = 4, 0.9
    for beta_zj, stable in [(0.9, True), (1.0, None), (1.1, False)]:
        beta = beta_zj / (z * j)
        slope = beta * z * j / math.cosh(0.0) ** 2  # derivative of tanh(beta z J m) at m = 0
        if stable is None:
            assert slope == pytest.approx(1.0, rel=1e-12)
        else:
            assert (slope < 1) is stable

    # above the threshold a nonzero fixed point exists, below it iteration collapses to 0
    def iterate(c: float) -> float:
        m = 0.5
        for _ in range(5000):
            m = math.tanh(c * m)
        return m

    assert iterate(1.1) > 0.1
    assert iterate(0.9) < 1e-3


@pytest.mark.parametrize(
    ("query", "entry_id"),
    [
        ("Ising model", "statmech.lattice.ising_graph_hamiltonian"),
        ("Potts model", "statmech.lattice.potts_hamiltonian"),
        ("Ising model on a graph", "statmech.lattice.ising_graph_hamiltonian"),
        ("random cluster", "statmech.lattice.potts_random_cluster"),
        ("Fortuin Kasteleyn", "statmech.lattice.potts_random_cluster"),
        ("high temperature expansion", "statmech.lattice.ising_high_temperature_expansion"),
        ("Onsager critical temperature", "statmech.lattice.onsager_critical_temperature"),
        ("mean field Ising", "statmech.lattice.curie_weiss_mean_field"),
    ],
)
def test_retrieval(kb: KnowledgeBase, query: str, entry_id: str) -> None:
    assert entry_id in [e.id for e in kb.search(SearchQuery(text=query))]
