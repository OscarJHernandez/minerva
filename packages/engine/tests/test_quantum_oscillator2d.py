"""The two-dimensional isotropic oscillator: known exact spectra, a brute-force cross-check, and refusals."""

from __future__ import annotations

import mpmath as mp
import pytest
import sympy as sp
from minerva_engine.models import Status
from minerva_engine.quantum import oscillator2d
from minerva_engine.quantum.perturbation import QuantumPerturbationInput, quantum_perturbation


def run(**kw):  # type: ignore[no-untyped-def]
    base = {"basis": "oscillator", "mass": "1", "omega": "1"}
    return quantum_perturbation(QuantumPerturbationInput(**{**base, **kw}))


def energies(report, order):  # type: ignore[no-untyped-def]
    from minerva_engine.latexparse import parse_latex

    hbar = sp.Symbol("hbar")
    return [
        parse_latex(r.latex).subs(hbar, 1)
        for r in report.rows
        if r.label.startswith(f"E^{{({order})}}_") or r.label == f"E_{{1}}^{{({order})}}"
    ]


# H = p^2/2 + r^2/2 + lambda x y separates in (x +- y)/sqrt(2) with frequencies sqrt(1 +- lambda).
LAM = sp.Symbol("lambda")
UP, DOWN = sp.sqrt(1 + LAM), sp.sqrt(1 - LAM)


def coefficient(expr: sp.Expr, order: int) -> sp.Expr:
    return sp.series(expr, LAM, 0, order + 1).removeO().coeff(LAM, order)


@pytest.mark.parametrize("potential", ["x*y", "x y", "x_1 x_2", "x_{1}*x_{2}"])
def test_the_first_excited_level_agrees_with_the_exact_frequencies(potential: str) -> None:
    report = run(action="degenerate", potential=potential, level=1, order=4)
    assert report.status == Status.OK, report.message
    branches = [(3 * DOWN + UP) / 2, (3 * UP + DOWN) / 2]
    for order in (1, 2, 3, 4):
        expected = [coefficient(b, order) for b in branches]
        assert [sp.simplify(x) for x in energies(report, order)] == expected
    kets = " ".join(r.latex for r in report.rows)
    assert r"\left|1,0\right\rangle" in kets and r"\left|0,1\right\rangle" in kets
    assert any("1 = |1,0>, 2 = |0,1>" in c for c in report.conditions)


def test_the_ground_state_through_fourth_order() -> None:
    report = run(action="nondegenerate", potential="x*y", level=0, order=4)
    assert report.status == Status.OK, report.message
    for order in (1, 2, 3, 4):
        assert energies(report, order) == [coefficient((UP + DOWN) / 2, order)]


def test_a_named_coupling_and_units() -> None:
    report = run(
        action="degenerate",
        potential="lambda*x*y",
        level=1,
        scalars=["lambda", "m", "w"],
        mass="m",
        omega="w",
    )
    assert report.status == Status.OK, report.message
    rows = {r.label: r.latex for r in report.rows}
    assert rows["E^{(1)}_{2}"] == r"\frac{\hbar \lambda}{2 m w}"


def test_a_level_split_at_second_order_against_brute_force() -> None:
    """V = x y^2 has no matrix element inside the level; the oracle builds x and y as large matrices itself."""
    report = run(action="degenerate", potential="x*y^2", level=1, order=2)
    assert report.status == Status.OK, report.message
    size, lam = 9, mp.mpf("1e-6")
    with mp.workdps(40):
        q = mp.matrix(size + 4, size + 4)
        for k in range(size + 3):
            q[k, k + 1] = q[k + 1, k] = mp.sqrt(mp.mpf(k + 1) / 2)
        q2 = q * q
        states = [(i, j) for i in range(size) for j in range(size) if i + j < size]
        h = mp.matrix(len(states), len(states))
        for a, (i, j) in enumerate(states):
            for b, (k, m) in enumerate(states):
                h[a, b] = lam * q[i, k] * q2[j, m] + (i + j + 1 if a == b else 0)
        values = sorted(mp.eigsy(h, eigvals_only=True))[1:3]
        expected = [float((v - 2) / lam**2) for v in values]
    assert [float(x) for x in energies(report, 2)] == pytest.approx(expected, rel=1e-6)


def test_a_wrong_matrix_element_shows_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    """A wrong matrix element (a factor 1 + 1e-6 on one side) breaks the Hermitian matrix and shows nothing."""
    original = oscillator2d.apply_ladder

    def wrong(poly, n):  # type: ignore[no-untyped-def]
        out = original(poly, n)
        return {k: c * (1 + sp.Rational(1, 10**6)) if k > 0 else c for k, c in out.items()}

    monkeypatch.setattr(oscillator2d, "apply_ladder", wrong)
    report = run(action="degenerate", potential="x*y^2", level=1, order=2)
    assert report.status != Status.OK and not report.rows


@pytest.mark.parametrize(
    ("kw", "status", "reason"),
    [
        ({"action": "nondegenerate", "potential": "x*y", "level": 1}, None, "degenerate_level"),
        ({"action": "degenerate", "potential": "x*y", "level": 0}, None, "not_degenerate"),
        ({"action": "degenerate", "potential": "sin(x*y)", "level": 1}, None, "non_polynomial"),
        ({"action": "degenerate", "potential": "I*x*y", "level": 1}, None, "potential_not_real"),
        ({"action": "degenerate", "potential": "x*y", "level": 9}, None, "level_range"),
        (
            {"action": "nondegenerate", "potential": "x^4*y^4", "level": 0, "order": 4},
            Status.RESOURCE_LIMIT,
            "too_many_states",
        ),
        (
            {"action": "degenerate", "potential": "lambda*x*y", "level": 1},
            None,
            "implicit_coupling",
        ),
    ],
)
def test_refusals(kw, status, reason) -> None:  # type: ignore[no-untyped-def]
    report = run(**kw)
    assert report.status != Status.OK and reason in (report.message or "")
    assert status is None or report.status == status


def test_one_dimension_is_unchanged_and_y_may_be_a_scalar() -> None:
    assert not oscillator2d.is_two_dimensional("g*x^4", ["g"])
    assert not oscillator2d.is_two_dimensional("y*x^3", ["y"])
    report = run(action="nondegenerate", potential="y*x^3", scalars=["y"], level=0)
    assert report.status == Status.OK


def test_a_matrix_may_use_the_letter_a() -> None:
    report = quantum_perturbation(
        QuantumPerturbationInput(
            action="nondegenerate",
            basis="matrix",
            scalars=["a", "b", "c"],
            h0=[["0", "0", "0"], ["0", "1", "0"], ["0", "0", "3"]],
            v=[["0", "a", "b"], ["a", "0", "c"], ["b", "c", "0"]],
            level=1,
            order=3,
        )
    )
    assert report.status == Status.OK, report.message
    a, b, c = sp.symbols("a b c")
    assert sp.expand(energies(report, 2)[0] + a**2 + b**2 / 3) == 0
    assert sp.expand(energies(report, 3)[0] - 2 * a * b * c / 3) == 0
    # With ladder operators in the entry `a` is the annihilation operator and stays reserved.
    assert run(action="nondegenerate", potential="a*x", scalars=["a"], level=0).status != Status.OK
