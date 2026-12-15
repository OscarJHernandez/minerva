"""Finite Markov chains: textbook values, refusals and wrong twins of every check."""

from __future__ import annotations

import math

import numpy as np
import pytest
import sympy as sp
from minerva_engine import Engine, MarkovInput
from minerva_engine.models import Limits
from minerva_engine.stats import markov
from minerva_engine.testing import budget_limits

R = sp.Rational


@pytest.fixture(scope="module")
def engine() -> Engine:
    return Engine(budget_limits(max_concurrency=2))


def run(engine: Engine, **kw):  # type: ignore[no-untyped-def]
    return engine.markov_chain(MarkovInput(**kw))


def tex(report) -> list[str]:  # type: ignore[no-untyped-def]
    return [row.latex for row in report.rows]


RUIN = [[1, 0, 0, 0], ["1/2", 0, "1/2", 0], [0, "1/2", 0, "1/2"], [0, 0, 0, 1]]
RUIN_STATES = ["s0", "s1", "s2", "s3"]
WALK3 = [["1/2", "1/2", 0], ["1/4", "1/2", "1/4"], [0, "1/2", "1/2"]]


def test_classify_gamblers_ruin(engine: Engine) -> None:
    r = run(engine, action="classify", time="discrete", states=RUIN_STATES, matrix=RUIN)
    assert r.status.value == "ok"
    labels = [row.condition for row in r.rows if row.condition]
    assert labels[0].startswith("closed, recurrent; absorbing state")
    assert labels[1].startswith("not closed, transient")
    assert tex(r)[-3:] == [r"\{\text{s0}, \text{s3}\}", r"\text{no}", r"\text{yes}"]


def test_bipartite_chain_has_period_two_and_wrong_twin_is_caught() -> None:
    adj = [[False, True], [True, False]]
    s1 = markov.structure(adj, False)
    s2 = markov.structure_by_powers(adj, False)
    assert s1.period == [2] and s2.period == [2] and s1.key() == s2.key()
    wrong = markov._Structure(s1.classes, s1.closed, [1])  # period 1 for a bipartite chain
    assert wrong.key() != s2.key()


def test_period_three_cycle_with_chord() -> None:
    adj = [[False, True, False], [False, False, True], [True, False, False]]
    assert markov.structure(adj, False).period == [3]
    assert markov.structure_by_powers(adj, False).period == [3]
    adj[0][2] = True  # chord 0 -> 2 makes cycle lengths 2 and 3
    assert markov.structure(adj, False).period == [1]
    assert markov.structure_by_powers(adj, False).period == [1]


def test_stationary_textbook_and_unique(engine: Engine) -> None:
    r = run(engine, action="stationary", time="discrete", states=["a", "b", "c"], matrix=WALK3)
    assert r.status.value == "ok"
    assert tex(r) == [r"\pi = \left(\frac{1}{4},\;\frac{1}{2},\;\frac{1}{4}\right)"]
    assert any("unique" in c for c in r.conditions)


def test_stationary_two_closed_classes(engine: Engine) -> None:
    r = run(engine, action="stationary", time="discrete", states=RUIN_STATES, matrix=RUIN)
    assert r.status.value == "ok" and len(r.rows) == 2
    assert any("convex combinations" in c for c in r.conditions)


def test_stationary_periodic_chain_uses_cesaro(engine: Engine) -> None:
    r = run(
        engine, action="stationary", time="discrete", states=["a", "b"], matrix=[[0, 1], [1, 0]]
    )
    assert r.status.value == "ok"
    assert tex(r) == [r"\pi = \left(\frac{1}{2},\;\frac{1}{2}\right)"]


def test_stationary_continuous(engine: Engine) -> None:
    # two-state generator with rates a = 1, b = 2: pi = (b, a) / (a + b)
    r = run(
        engine, action="stationary", time="continuous", states=["u", "d"], matrix=[[-1, 1], [2, -2]]
    )
    assert tex(r) == [r"\pi = \left(\frac{2}{3},\;\frac{1}{3}\right)"]


def test_stationary_wrong_twins() -> None:
    P = sp.Matrix([[R(1, 2), R(1, 2), 0], [R(1, 4), R(1, 4), R(1, 2)], [0, R(1, 2), R(1, 2)]])
    pi = markov.solve_stationary(P, False)
    assert pi is not None and markov.exact_stationary_ok(P, pi, False)
    # stationary law of the transpose is not stationary for P
    pit = markov.solve_stationary(P.T, False)
    assert pit is not None and pit != pi
    assert not markov.exact_stationary_ok(P, pit, False)
    bumped = pi.copy()
    bumped[0] += R(1, 10**6)
    bumped[1] -= R(1, 10**6)
    assert not markov.exact_stationary_ok(P, bumped, False)


def test_numeric_stationary_rejects_a_1e6_error() -> None:
    P = np.array([[0.5, 0.5, 0.0], [0.25, 0.25, 0.5], [0.0, 0.5, 0.5]])
    exact = markov.numeric_stationary(P, False)
    assert np.allclose(exact, [0.2, 0.4, 0.4])
    assert markov._close(exact, exact, 1e-8)
    bad = exact + np.array([1e-6, -1e-6, 0.0])
    assert not markov._close(bad, exact, 1e-8)


def test_absorption_gamblers_ruin(engine: Engine) -> None:
    r = run(engine, action="absorption", time="discrete", states=RUIN_STATES, matrix=RUIN)
    assert r.status.value == "ok"
    assert tex(r) == [
        r"\left(\frac{2}{3},\;\frac{1}{3}\right)",
        r"\left(\frac{1}{3},\;\frac{2}{3}\right)",
        r"\left(2,\;2\right)",
    ]


def test_absorption_continuous_time(engine: Engine) -> None:
    # birth-death 0 <- 1 -> 2 with exit rate 2 split evenly; absorbing at both ends
    Q = [[0, 0, 0], [1, -2, 1], [0, 0, 0]]
    r = run(engine, action="absorption", time="continuous", states=["l", "m", "r"], matrix=Q)
    assert tex(r) == [
        r"\left(\frac{1}{2}\right)",
        r"\left(\frac{1}{2}\right)",
        r"\left(\frac{1}{2}\right)",
    ]


def test_absorption_wrong_blocks_are_rejected() -> None:
    M = sp.Matrix(RUIN).applyfunc(sp.Rational)
    trans, classes = [1, 2], [[0], [3]]
    B, steps = markov.solve_absorption(M, False, trans, classes)
    assert markov.exact_absorption_ok(M, False, trans, classes, B, steps)
    # a transposed block (wrong block of the matrix) gives a different answer that fails the check
    wrongB = B.copy()
    wrongB[0, :], wrongB[1, :] = B[1, :], B[0, :]
    assert not markov.exact_absorption_ok(M, False, trans, classes, wrongB, steps)
    assert not markov.exact_absorption_ok(
        M, False, trans, classes, B, steps + sp.ones(2, 1) * R(1, 10**6)
    )
    Mf = np.array(M.tolist(), dtype=float)
    Bn, sn = markov.numeric_absorption(Mf, False, trans, classes)
    assert np.allclose(Bn, [[2 / 3, 1 / 3], [1 / 3, 2 / 3]]) and np.allclose(sn, [2, 2])


def test_hitting_times(engine: Engine) -> None:
    # symmetric walk on a 4-cycle: expected hitting time of state 0 from 1, 2, 3 is 3, 4, 3
    C4 = [[0, "1/2", 0, "1/2"], ["1/2", 0, "1/2", 0], [0, "1/2", 0, "1/2"], ["1/2", 0, "1/2", 0]]
    r = run(
        engine,
        action="hitting_time",
        time="discrete",
        states=["a", "b", "c", "d"],
        matrix=C4,
        targets=["a"],
    )
    assert tex(r) == ["0", "3", "4", "3"]


def test_hitting_time_infinite_and_continuous(engine: Engine) -> None:
    r = run(
        engine,
        action="hitting_time",
        time="discrete",
        states=RUIN_STATES,
        matrix=RUIN,
        targets=["s3"],
    )
    assert tex(r) == [r"\infty", r"\infty", r"\infty", "0"]
    assert any(row.condition and "probability 1" in row.condition for row in r.rows)
    r = run(
        engine,
        action="hitting_time",
        time="continuous",
        states=["u", "d"],
        matrix=[[-1, 1], [2, -2]],
        targets=["d"],
    )
    assert tex(r) == ["1", "0"]


def test_hitting_wrong_twin_off_by_one() -> None:
    C4 = sp.Matrix(
        [
            [0, R(1, 2), 0, R(1, 2)],
            [R(1, 2), 0, R(1, 2), 0],
            [0, R(1, 2), 0, R(1, 2)],
            [R(1, 2), 0, R(1, 2), 0],
        ]
    )
    fin = [1, 2, 3]
    h = markov.solve_hitting(C4, False, fin)
    assert list(h) == [3, 4, 3]
    assert markov.exact_hitting_ok(C4, False, fin, h)
    assert not markov.exact_hitting_ok(C4, False, fin, h - sp.ones(3, 1))
    Cf = np.array(C4.tolist(), dtype=float)
    assert np.allclose(markov.numeric_hitting(Cf, False, fin), [3, 4, 3])


def test_hitting_sets_two_routes_agree() -> None:
    graph = [[bool(x) for x in row] for row in RUIN]
    assert markov.hitting_sets(graph, {3}) == markov.hitting_sets_by_closure(graph, {3})
    assert markov.hitting_sets(graph, {0, 3}) == markov.hitting_sets_by_closure(graph, {0, 3})


def test_n_step_exact_two_state(engine: Engine) -> None:
    r = run(
        engine,
        action="n_step",
        time="discrete",
        states=["a", "b"],
        matrix=[["0.9", "0.1"], ["0.5", "0.5"]],
        steps=2,
        initial=[1, 0],
    )
    assert r.status.value == "ok"
    assert (
        tex(r)[0]
        == r"\begin{pmatrix}\frac{43}{50} & \frac{7}{50} \\ \frac{7}{10} & \frac{3}{10}\end{pmatrix}"
    )
    # closed form: P^n = pi + lambda^n (P^0 - pi) with lambda = 0.4, pi = (5/6, 1/6)
    n = 7
    r = run(
        engine,
        action="n_step",
        time="discrete",
        states=["a", "b"],
        matrix=[["0.9", "0.1"], ["0.5", "0.5"]],
        steps=n,
    )
    entry = sp.Rational(5, 6) + sp.Rational(2, 5) ** n * (1 - sp.Rational(5, 6))
    assert sp.latex(entry) in tex(r)[0]


def test_n_step_large_n_zero_one_matrix(engine: Engine) -> None:
    r = run(
        engine,
        action="n_step",
        time="discrete",
        states=["a", "b"],
        matrix=[[0, 1], [1, 0]],
        steps=10**6,
    )
    assert r.status.value == "ok"
    assert "1 & 0" in tex(r)[0]


def test_n_step_digit_limit(engine: Engine) -> None:
    r = run(
        engine,
        action="n_step",
        time="discrete",
        states=["a", "b"],
        matrix=[["1/3", "2/3"], ["1/2", "1/2"]],
        steps=10**6,
    )
    assert r.status.value == "resource_limit"


def test_n_step_continuous_two_state_closed_form(engine: Engine) -> None:
    a, b, t = 1, 2, R(1, 2)
    r = run(
        engine,
        action="n_step",
        time="continuous",
        states=["u", "d"],
        matrix=[[-a, a], [b, -b]],
        elapsed_time="1/2",
    )
    assert r.status.value == "ok"
    p00 = b / (a + b) + a / (a + b) * math.exp(-(a + b) * float(t))
    assert tex(r)[0].startswith(r"\begin{pmatrix}" + f"{p00:.12f}")
    assert any(c.startswith("Numerical only") for c in r.checks if isinstance(c, str))


def test_uniformization_rejects_wrong_generator() -> None:
    import mpmath

    mpmath.mp.dps = 40
    Q = mpmath.matrix([[-1, 1], [2, -2]])
    E = mpmath.expm(Q * mpmath.mpf("0.5"))
    U = markov.uniformization(Q, mpmath.mpf("0.5"), 40)
    assert max(abs(E[i, j] - U[i, j]) for i in range(2) for j in range(2)) < mpmath.mpf(10) ** -30
    Uwrong = markov.uniformization(Q.T, mpmath.mpf("0.5"), 40)
    assert (
        max(abs(E[i, j] - Uwrong[i, j]) for i in range(2) for j in range(2)) > mpmath.mpf(10) ** -6
    )


def test_symbolic_two_state(engine: Engine) -> None:
    boxes = {"p": {"low": "0", "high": "1"}, "q": {"low": "0", "high": "1"}}
    M = [["1-p", "p"], ["q", "1-q"]]
    r = run(
        engine, action="stationary", time="discrete", states=["a", "b"], matrix=M, parameters=boxes
    )
    assert tex(r) == [r"\pi = \left(\frac{q}{p + q},\;\frac{p}{p + q}\right)"]
    assert any("box" in c for c in r.conditions)
    r = run(
        engine,
        action="hitting_time",
        time="discrete",
        states=["a", "b"],
        matrix=M,
        parameters=boxes,
        targets=["b"],
    )
    assert tex(r) == [r"\frac{1}{p}", "0"]
    r = run(
        engine,
        action="n_step",
        time="discrete",
        states=["a", "b"],
        matrix=M,
        parameters=boxes,
        steps=2,
    )
    assert r.status.value == "ok"


def test_symbolic_requires_declared_box_and_row_sums(engine: Engine) -> None:
    r = run(
        engine,
        action="stationary",
        time="discrete",
        states=["a", "b"],
        matrix=[["1-p", "p"], ["q", "1-q"]],
    )
    assert r.status.value == "parse_error"
    boxes = {"p": {"low": "0", "high": "1"}}
    r = run(
        engine,
        action="stationary",
        time="discrete",
        states=["a", "b"],
        matrix=[["1-p", "p"], ["p", "1-p/2"]],
        parameters=boxes,
    )
    assert r.status.value == "conditions_not_satisfied"
    # a probability that goes negative inside the box
    r = run(
        engine,
        action="stationary",
        time="discrete",
        states=["a", "b"],
        matrix=[["2*p-1", "2-2*p"], ["1/2", "1/2"]],
        parameters=boxes,
    )
    assert r.status.value == "conditions_not_satisfied"


def test_refusals(engine: Engine) -> None:
    r = run(
        engine,
        action="classify",
        time="discrete",
        states=["a", "b"],
        matrix=[["1/2", "1/3"], ["1/2", "1/2"]],
    )
    assert r.status.value == "conditions_not_satisfied" and "Row 1" in r.message
    r = run(
        engine,
        action="classify",
        time="discrete",
        states=["a", "b"],
        matrix=[["3/2", "-1/2"], ["1/2", "1/2"]],
    )
    assert r.status.value == "conditions_not_satisfied" and "negative" in r.message
    n = 13
    big = [[1 if i == j else 0 for j in range(n)] for i in range(n)]
    r = run(
        engine, action="classify", time="discrete", states=[f"s{i}" for i in range(n)], matrix=big
    )
    assert r.status.value == "resource_limit"
    r = run(
        engine, action="classify", time="continuous", states=["a", "b"], matrix=[[-1, 2], [1, -1]]
    )
    assert r.status.value == "conditions_not_satisfied" and "Row 1" in r.message
    r = run(
        engine,
        action="hitting_time",
        time="discrete",
        states=["a", "b"],
        matrix=[[0, 1], [1, 0]],
        targets=["z"],
    )
    assert r.status.value == "parse_error"
    r = run(
        engine, action="absorption", time="discrete", states=["a", "b"], matrix=[[0, 1], [1, 0]]
    )
    assert r.status.value == "unsupported"
    r = run(engine, action="n_step", time="discrete", states=["a", "b"], matrix=[[0, 1], [1, 0]])
    assert r.status.value == "parse_error"


def test_op_rejects_unknown_fields() -> None:
    out = markov.op_markov_chain(
        {"input": {"action": "classify", "bogus": 1}, "limits": Limits().model_dump()}
    )
    assert out["status"] == "parse_error"
