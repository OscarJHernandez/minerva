"""Information theory: hand-computed answers, refusals and wrong twins."""

from __future__ import annotations

from typing import Any

import sympy as sp
from minerva_engine.mlmath import information as info
from minerva_engine.mlmath.information import InformationInput, InformationResult
from minerva_engine.models import Status


def run(**kwargs: Any) -> InformationResult:
    return info.information_theory(InformationInput(**kwargs))


def rows(result: InformationResult) -> dict[str, str]:
    return {r.label.replace(" ", ""): r.latex.replace(" ", "") for r in result.rows}


def ok(result: InformationResult) -> InformationResult:
    assert result.status is Status.OK, (result.status, result.reason, result.message)
    assert result.checks and all(getattr(c, "passed", False) for c in result.checks)
    return result


def test_entropy_of_a_dyadic_distribution_is_exact() -> None:
    # -(1/2) log2(1/2) - 2 (1/4) log2(1/4) = 1/2 + 1 = 3/2 bits
    result = ok(run(action="entropy", base="2", p=["1/2", "1/4", "1/4"]))
    assert rows(result)["EntropyH(p)inbase2"] == "\\frac{3}{2}"


def test_entropy_of_the_uniform_distribution_is_log_n_and_base_changes_the_unit() -> None:
    nats = ok(run(action="entropy", base="e", p=["1/3", "1/3", "1/3"]))
    assert rows(nats)["EntropyH(p)inbasee"] == "\\log{\\left(3\\right)}"
    assert "uniform" in nats.conditions[0]
    bits = ok(run(action="entropy", base="2", p=["1/2", "1/2"]))
    assert rows(bits)["EntropyH(p)inbase2"] == "1"
    tens = ok(run(action="entropy", base="10", p=["1/8"] * 8))
    assert (
        rows(tens)["EntropyH(p)inbase10"]
        == "\\frac{3\\log{\\left(2\\right)}}{\\log{\\left(10\\right)}}"
    )


def test_zero_probability_terms_contribute_zero() -> None:
    result = ok(run(action="entropy", base="2", p=["1", "0", "0"]))
    assert rows(result)["EntropyH(p)inbase2"] == "0"


def test_kl_between_two_coins() -> None:
    # KL((1/2,1/2) || (1/4,3/4)) = 1/2 log2 2 + 1/2 log2 (2/3) = 1 - (1/2) log2 3 = 0.20751874963942...
    result = ok(run(action="kl", base="2", p=["1/2", "1/2"], q=["1/4", "3/4"]))
    found = rows(result)
    assert (
        found["KL(p||q)inbase2"] == "-\\frac{\\log{\\left(3\\right)}}{2\\log{\\left(2\\right)}}+1"
    )
    assert found["KLasadecimal"].startswith("0.2075187496394")
    assert abs(float(found["KLasadecimal"]) - (1 - 0.5 * 1.584962500721156)) < 1e-12


def test_kl_is_not_symmetric_and_zero_for_equal_distributions() -> None:
    zero = ok(run(action="kl", base="e", p=["1/3", "2/3"], q=["1/3", "2/3"]))
    assert rows(zero)["KL(p||q)inbasee"] == "0"
    one_way = ok(run(action="kl", base="2", p=["1/2", "1/2"], q=["1/4", "3/4"]))
    # the reverse direction is 3/4 log2 3 - 1
    assert (
        rows(one_way)["KL(q||p),theotherdirection"]
        == "-1+\\frac{3\\log{\\left(3\\right)}}{4\\log{\\left(2\\right)}}"
    )


def test_kl_is_infinite_when_q_is_zero_where_p_is_not() -> None:
    result = run(action="kl", base="2", p=["1/2", "1/2"], q=["1", "0"])
    assert (
        result.status is Status.UNSUPPORTED
        and result.reason == "infinite_divergence"
        and not result.rows
    )
    assert "infinity" in result.message
    assert (
        run(action="cross_entropy", base="2", p=["1/2", "1/2"], q=["1", "0"]).reason
        == "infinite_divergence"
    )
    # the other direction is finite and is shown
    finite = ok(run(action="kl", base="2", p=["1", "0"], q=["1/2", "1/2"]))
    assert rows(finite)["KL(p||q)inbase2"] == "1"
    assert "infinity" in finite.conditions[-1]


def test_cross_entropy_decomposes_into_entropy_plus_kl() -> None:
    # H(p, q) = -sum p log2 q = 1/2*2 + 1/2*(2 - log2 3) = 2 - (1/2) log2 3 for p = (1/2,1/2), q = (1/4,3/4)
    result = ok(run(action="cross_entropy", base="2", p=["1/2", "1/2"], q=["1/4", "3/4"]))
    found = rows(result)
    assert (
        found["Cross-entropyH(p,q)inbase2"]
        == "-\\frac{\\log{\\left(3\\right)}}{2\\log{\\left(2\\right)}}+2"
    )
    assert found["EntropyH(p)"] == "1"
    assert abs(float(found["H(p,q)asadecimal"]) - (2 - 0.5 * 1.584962500721156)) < 1e-12


def test_js_of_disjoint_distributions_is_one_bit_and_is_symmetric() -> None:
    result = ok(run(action="js", base="2", p=["1", "0"], q=["0", "1"]))
    assert rows(result)["Jensen-Shannondivergenceinbase2"] == "1"
    other = ok(run(action="js", base="e", p=["1/2", "1/2"], q=["1/4", "3/4"]))
    swapped = ok(run(action="js", base="e", p=["1/4", "3/4"], q=["1/2", "1/2"]))
    assert rows(other)["JSasadecimal"] == rows(swapped)["JSasadecimal"]


def test_mutual_information_of_a_perfectly_correlated_pair_and_of_independent_ones() -> None:
    correlated = ok(run(action="mutual_information", base="2", joint=[["1/2", "0"], ["0", "1/2"]]))
    found = rows(correlated)
    assert found["JointentropyH(X,Y)"] == "1"
    assert found["ConditionalentropyH(Y|X)"] == "0"
    assert found["MutualinformationI(X;Y)=H(X)+H(Y)-H(X,Y)"] == "1"
    independent = ok(
        run(action="mutual_information", base="2", joint=[["1/6", "1/3"], ["1/6", "1/3"]])
    )
    assert rows(independent)["MutualinformationI(X;Y)=H(X)+H(Y)-H(X,Y)"] == "0"
    assert "independent" in independent.conditions[0]


def test_mutual_information_of_a_noisy_channel() -> None:
    # P(x, y) = [[3/8, 1/8], [1/8, 3/8]]: H(X) = H(Y) = 1, H(X,Y) = 2*(3/8)log2(8/3) + 2*(1/8)*3
    # = 3 - (3/4) log2 3 + 3/4... computed: I = 1 + 1 - H(X,Y) = (3/4) log2 3 - 1
    result = ok(run(action="mutual_information", base="2", joint=[["3/8", "1/8"], ["1/8", "3/8"]]))
    found = rows(result)
    assert (
        found["MutualinformationI(X;Y)=H(X)+H(Y)-H(X,Y)"]
        == "-1+\\frac{3\\log{\\left(3\\right)}}{4\\log{\\left(2\\right)}}"
    )
    assert abs(float(found["I(X;Y)asadecimal"]) - (0.75 * 1.584962500721156 - 1)) < 1e-12


def test_relations_on_a_pair_and_a_joint() -> None:
    result = ok(
        run(
            action="relations",
            base="e",
            p=["1/2", "1/2"],
            q=["1/4", "3/4"],
            joint=[["1/8", "3/8"], ["3/8", "1/8"]],
        )
    )
    found = rows(result)
    assert (
        found["H(p,q)"]
        == found["H(p)+KL(p||q)"]
        == "-\\frac{\\log{\\left(3\\right)}}{2}+2\\log{\\left(2\\right)}"
    )
    assert found["I(X;Y)=H(X)+H(Y)-H(X,Y)"] == found["KL(P(X,Y)||P(X)P(Y))"]
    assert found["Chainrule:H(X)+H(Y|X)"] == found["H(X,Y)"]


def test_relations_with_a_joint_only() -> None:
    ok(run(action="relations", base="2", joint=[["1/4", "1/4"], ["1/4", "1/4"]]))


# --- refusals ---------------------------------------------------------------------------------------------


def test_the_base_has_no_default() -> None:
    result = run(action="entropy", p=["1/2", "1/2"])
    assert (
        result.status is Status.CONDITIONS_NOT_SATISFIED
        and result.reason == "convention_missing"
        and not result.rows
    )


def test_probabilities_must_be_exact_and_normalised() -> None:
    assert run(action="entropy", base="2", p=["0.5", "0.4"]).reason == "not_normalised"
    assert run(action="entropy", base="2", p=["3/2", "-1/2"]).reason == "negative_probability"
    assert run(action="entropy", base="2", p=["1/3", "1/3", "0.333"]).reason == "not_normalised"
    assert run(action="entropy", base="2", p=["a", "b"]).status is Status.PARSE_ERROR
    assert (
        run(action="mutual_information", base="2", joint=[["1/2", "1/4"], ["1/8", "1/16"]]).reason
        == "not_normalised"
    )
    assert (
        run(action="kl", base="2", p=["1/2", "1/2"], q=["1/3", "1/3", "1/3"]).reason
        == "shape_mismatch"
    )
    assert run(action="relations", base="2").reason == "shape_mismatch"


# --- wrong twins -------------------------------------------------------------------------------------------


def test_wrong_entropy_is_withheld(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    real = info._entropy
    monkeypatch.setattr(info, "_entropy", lambda base, p: real(base, p) + sp.Rational(1, 10**6))
    result = run(action="entropy", base="2", p=["1/2", "1/4", "1/4"])
    assert result.status is Status.NOT_VERIFIED and not result.rows


def test_wrong_kl_is_withheld(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    real = info._kl
    monkeypatch.setattr(info, "_kl", lambda base, p, q: real(base, p, q) + sp.Rational(1, 10**6))
    result = run(action="kl", base="2", p=["1/2", "1/2"], q=["1/4", "3/4"])
    assert result.status is Status.NOT_VERIFIED and not result.rows
    assert (
        run(action="cross_entropy", base="2", p=["1/2", "1/2"], q=["1/4", "3/4"]).status
        is Status.NOT_VERIFIED
    )


def test_wrong_conditional_entropy_is_withheld(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    real = info._joint_quantities

    def wrong(base: sp.Expr, table: sp.Matrix) -> Any:
        px, py, hx, hy, hxy, hy_x, hx_y = real(base, table)
        return px, py, hx, hy, hxy, hy_x + sp.Rational(1, 10**6), hx_y

    monkeypatch.setattr(info, "_joint_quantities", wrong)
    result = run(action="mutual_information", base="2", joint=[["3/8", "1/8"], ["1/8", "3/8"]])
    assert result.status is Status.NOT_VERIFIED and not result.rows
    assert (
        run(action="relations", base="2", joint=[["3/8", "1/8"], ["1/8", "3/8"]]).status
        is Status.NOT_VERIFIED
    )
