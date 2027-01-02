"""Linear algebra on explicit matrices: hand-computed answers, refusals and wrong twins."""

from __future__ import annotations

import pytest
import sympy as sp
from minerva_engine import Engine, LinearAlgebraInput, Status
from minerva_engine.mlmath import linear_algebra as la
from minerva_engine.testing import budget_limits


def run(**kwargs: object) -> la.LinearAlgebraResult:
    return la.linear_algebra(LinearAlgebraInput(**kwargs))  # type: ignore[arg-type]


def rows(result: la.LinearAlgebraResult) -> dict[str, str]:
    return {row.label: row.latex for row in result.rows}


def test_eigen_of_symmetric_two_by_two() -> None:
    result = run(action="eigen", matrix=[["2", "1"], ["1", "2"]])
    assert result.status is Status.OK
    assert all(c.passed for c in result.checks)
    values = [row.latex for row in result.rows]
    assert "\\lambda = 3" in values and "\\lambda = 1" in values


def test_defective_matrix_gets_a_jordan_form() -> None:
    result = run(action="eigen", matrix=[["1", "1"], ["0", "1"]])
    assert result.status is Status.OK
    assert any("Jordan" in label for label in rows(result))
    assert "Not diagonalisable" in result.conditions[0]


def test_spectral_definiteness_and_cholesky() -> None:
    result = run(action="spectral", matrix=[["2", "1"], ["1", "2"]])
    assert result.status is Status.OK
    assert "positive definite" in result.conditions[0]
    indefinite = run(action="spectral", matrix=[["1", "2"], ["2", "1"]])
    assert indefinite.status is Status.OK and "indefinite" in indefinite.conditions[0]


def test_svd_values_and_eckart_young() -> None:
    result = run(action="svd", matrix=[["3", "0"], ["4", "5"]], rank=1)
    assert result.status is Status.OK
    found = rows(result)
    # A^T A has eigenvalues 45 and 5, so sigma = 3 sqrt(5), sqrt(5)
    assert "3 \\sqrt{5}" in found["Singular values (descending)"]
    assert found["||A - A_1||_F^2 = sum of the dropped sigma_i^2"] == "5"


def test_least_squares_line_fit() -> None:
    result = run(
        action="least_squares", matrix=[["1", "0"], ["1", "1"], ["1", "2"]], vector=["6", "0", "0"]
    )
    assert result.status is Status.OK
    assert rows(result)["Least-squares solution x = (A^T A)^{-1} A^T b"].replace(" ", "") == (
        "\\left[\\begin{matrix}5\\\\-3\\end{matrix}\\right]"
    )


def test_ridge_agrees_with_svd_route() -> None:
    result = run(
        action="least_squares",
        matrix=[["1", "0"], ["1", "1"], ["1", "2"]],
        vector=["6", "0", "0"],
        ridge="1",
    )
    assert result.status is Status.OK
    assert "12" in rows(result)["Ridge solution x = (A^T A + 1 I)^{-1} A^T b"]


def test_projection_and_subspaces() -> None:
    result = run(
        action="projection", matrix=[["1", "0"], ["1", "1"], ["1", "2"]], vector=["6", "0", "0"]
    )
    assert result.status is Status.OK
    found = rows(result)
    assert "Left null space N(A^T), dimension 1" in found
    assert "Null space N(A), dimension 0" in found


def test_pca_needs_the_divisor_from_the_user() -> None:
    refused = run(action="pca", matrix=[["1", "2"], ["3", "3"], ["5", "7"]])
    assert (
        refused.status is Status.CONDITIONS_NOT_SATISFIED and refused.reason == "convention_missing"
    )
    result = run(
        action="pca",
        matrix=[["1", "2"], ["3", "3"], ["5", "7"], ["7", "8"]],
        covariance_divisor="n",
    )
    assert result.status is Status.OK


def test_woodbury_matches_direct_inverse() -> None:
    result = run(
        action="inverse_update",
        matrix=[["2", "0"], ["0", "3"]],
        update_u=[["1"], ["1"]],
        update_v=[["1"], ["2"]],
    )
    assert result.status is Status.OK
    assert "\\frac{5}{13}" in rows(result)["(A + U C V^T)^{-1} by Woodbury"]


def test_refusals() -> None:
    assert run(action="cholesky", matrix=[["1", "2"], ["2", "1"]]).reason == "not_positive_definite"
    assert run(action="spectral", matrix=[["1", "2"], ["3", "4"]]).reason == "not_symmetric"
    assert run(action="eigen", matrix=[["1", "2"]]).reason == "not_square"
    assert run(action="qr", matrix=[["1", "2"], ["2", "4"]]).reason == "rank_deficient"
    assert run(action="eigen", matrix=[["x", "1"], ["1", "2"]]).status is Status.PARSE_ERROR


def test_wrong_eigenvector_is_withheld(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    real = la._orthonormal_eigenbasis

    def wrong(a: sp.Matrix) -> tuple[list[sp.Expr], list[sp.Matrix]]:
        values, vectors = real(a)
        return values, [vectors[0] * sp.Rational(1000001, 1000000), *vectors[1:]]

    monkeypatch.setattr(la, "_orthonormal_eigenbasis", wrong)
    result = run(action="spectral", matrix=[["2", "1"], ["1", "2"]])
    assert result.status is Status.NOT_VERIFIED and not result.rows


def test_wrong_singular_value_is_withheld(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    real = la._svd_parts

    def wrong(a: sp.Matrix):  # type: ignore[no-untyped-def]
        sigmas, lefts, rights = real(a)
        return [sigmas[0] + sp.Rational(1, 10**6), *sigmas[1:]], lefts, rights

    monkeypatch.setattr(la, "_svd_parts", wrong)
    assert run(action="svd", matrix=[["3", "0"], ["4", "5"]]).status is Status.NOT_VERIFIED


def test_through_the_sandboxed_engine() -> None:
    result = Engine(budget_limits()).linear_algebra(
        LinearAlgebraInput(action="lu", matrix=[["0", "1"], ["2", "3"]])
    )
    assert result.status is Status.OK and result.duration_ms is not None


def test_inverse_is_exact_and_in_decimals_and_a_singular_matrix_is_refused() -> None:
    result = run(action="inverse", matrix=[["2", "1"], ["1", "3"]])
    assert result.status is Status.OK and all(c.passed for c in result.checks)
    assert r"\frac{3}{5}" in result.rows[0].latex and "0.6" in result.rows[1].latex
    assert run(action="inverse", matrix=[["1", "2"], ["2", "4"]]).reason == "singular"
    assert run(action="inverse", matrix=[["1", "2", "3"], ["2", "4", "5"]]).reason == "not_square"


def test_a_wrong_inverse_is_not_shown(monkeypatch: pytest.MonkeyPatch) -> None:
    right = la.sp.Matrix.inv
    monkeypatch.setattr(
        la.sp.MutableDenseMatrix, "inv", lambda self: right(self) * (1 + la.sp.Rational(1, 10**6))
    )
    assert run(action="inverse", matrix=[["2", "1"], ["1", "3"]]).status is Status.NOT_VERIFIED


def test_unreadably_long_exact_entries_are_given_in_decimals() -> None:
    big = [
        ["19395907123457/1000003", "160871234567/1000033"],
        ["160871234567/1000033", "110634171234567/1000037"],
    ]
    result = run(action="svd", matrix=big)
    assert result.status is Status.OK
    assert all(len(r.latex) <= 1000 for r in result.rows)
    assert any("rounded to 12 digits" in r.label for r in result.rows)
