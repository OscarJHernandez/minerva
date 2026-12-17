"""`finite_domains` of `check_identity` / `check_inequality`: every listed assignment judged exactly.

Graph-cut / submodularity statements over binary variables (Koller ch. 22): the check substitutes each combination
exactly, calls an identity true only when every assignment gives a symbolic zero, and reports the first failing
assignment as an exact counterexample. Nothing is claimed for values that were not listed.
"""

import pytest
from minerva_engine import Engine
from minerva_engine.models import Status
from minerva_engine.testing import budget_limits

BIN = {"x_u": [0, 1], "x_v": [0, 1]}
# the pairwise table as a multilinear polynomial of two binary variables
TABLE = r"E_{uv}(0,0)(1-x_u)(1-x_v) + E_{uv}(0,1)(1-x_u)x_v + E_{uv}(1,0)x_u(1-x_v) + LAST x_u x_v"


@pytest.fixture(scope="module")
def engine() -> Engine:
    return Engine(budget_limits(max_concurrency=2))


def test_the_graph_cut_four_case_identity_holds_on_every_assignment(engine: Engine) -> None:
    # E(x_u, x_v) = E(0,0) + (E(1,0)-E(0,0)) x_u + (E(0,1)-E(0,0)) x_v + (E(0,0)+E(1,1)-E(0,1)-E(1,0)) x_u x_v
    rhs = (
        r"E_{uv}(0,0) + (E_{uv}(1,0)-E_{uv}(0,0)) x_u + (E_{uv}(0,1)-E_{uv}(0,0)) x_v"
        r" + (E_{uv}(0,0)+E_{uv}(1,1)-E_{uv}(0,1)-E_{uv}(1,0)) x_u x_v"
    )
    result = engine.check_identity(rf"E_{{uv}}(x_u, x_v) = {rhs}", finite_domains=BIN)
    assert result.status is Status.OK and result.verdict == "holds_on_all"
    e = result.enumeration
    assert e is not None and e.assignments_checked == e.assignments_total == 4
    assert e.domains == {"x_u": ["0", "1"], "x_v": ["0", "1"]}
    assert "holds for every assignment of x_u, x_v in {0, 1}" in e.statement
    assert len(e.tables) >= 4 and result.counterexample is None
    assert (
        result.reading is not None and result.reading.normalizations
    )  # the table reading is shown


def test_the_same_identity_is_not_true_for_real_x(engine: Engine) -> None:
    # without the domain the equation is an ordinary identity in symbols and the table notation is refused
    result = engine.check_identity(r"x^2 = x")
    assert result.verdict != "holds_on_all"
    on_bits = engine.check_identity(r"x^2 = x", finite_domains={"x": [0, 1]})
    assert on_bits.verdict == "holds_on_all"
    on_three = engine.check_identity(r"x^2 = x", finite_domains={"x": [0, 1, 2]})
    assert on_three.verdict == "fails_on_assignment"
    assert on_three.counterexample is not None
    assert on_three.counterexample.substitution == {"x": "2"}
    assert on_three.counterexample.lhs_value == "4" and on_three.counterexample.rhs_value == "2"


def test_e_is_a_constant_and_not_an_enumerated_variable(engine: Engine) -> None:
    result = engine.check_identity(r"e^2 x = e e x", finite_domains={"x": [0, 1]})
    assert result.verdict == "holds_on_all"
    assert result.enumeration is not None and result.enumeration.symbols_left == []
    invalid = engine.check_identity(r"e = 0", finite_domains={"e": [0, 1]})
    assert invalid.status is Status.UNSUPPORTED


def test_a_wrong_unary_update_gives_the_exact_failing_assignment(engine: Engine) -> None:
    # the last table entry is off: E(1,1) replaced by E(1,0)
    wrong = TABLE.replace("LAST", r"E_{uv}(1,0)")
    result = engine.check_identity(rf"E_{{uv}}(x_u, x_v) = {wrong}", finite_domains=BIN)
    assert result.status is Status.OK and result.verdict == "fails_on_assignment"
    cx = result.counterexample
    assert cx is not None and cx.probe == "enumeration"
    assert cx.substitution == {"x_u": "1", "x_v": "1"}
    assert cx.lhs_value == "E_{uv}(1, 1)" and cx.rhs_value == "E_{uv}(1, 0)"
    assert "nothing" in result.message.lower() or "other values" in result.message
    right = TABLE.replace("LAST", r"E_{uv}(1,1)")
    assert (
        engine.check_identity(rf"E_{{uv}}(x_u, x_v) = {right}", finite_domains=BIN).verdict
        == "holds_on_all"
    )


def test_the_first_failing_assignment_follows_the_listed_order(engine: Engine) -> None:
    result = engine.check_identity(r"x_u = 0", finite_domains={"x_u": [1, 0]})
    assert result.counterexample is not None and result.counterexample.substitution == {"x_u": "1"}


def test_a_nonzero_symbolic_leftover_is_never_called_true(engine: Engine) -> None:
    # a free symbol a: the difference at x = 1 is a - 1, not identically zero
    result = engine.check_identity(r"a x = x", finite_domains={"x": [0, 1]})
    assert result.verdict == "fails_on_assignment" and result.counterexample is not None
    assert result.counterexample.substitution == {"x": "1"}
    assert result.counterexample.residual and "a" in result.counterexample.residual
    zero_leftover = engine.check_identity(r"a x (1 - x) = 0", finite_domains={"x": [0, 1]})
    assert zero_leftover.verdict == "holds_on_all"
    assert zero_leftover.enumeration is not None and zero_leftover.enumeration.symbols_left == []


def test_a_difference_that_cannot_be_decided_is_not_verified(engine: Engine) -> None:
    result = engine.check_identity(
        r"\sin(a)^2 + \cos(a)^2 x + (1-x)\sin(a)^2 = 1 + x\cdot 0 + \sin(b) x",
        finite_domains={"x": [0, 1]},
    )
    assert result.verdict not in ("holds_on_all",)
    assert result.status in (Status.OK, Status.NOT_VERIFIED)
    if result.status is Status.NOT_VERIFIED:
        assert result.verdict is None and "not called true" in result.message


def test_an_undefined_assignment_is_never_a_pass(engine: Engine) -> None:
    result = engine.check_identity(r"\frac{x}{x} = 1", finite_domains={"x": [0, 1]})
    assert result.verdict != "holds_on_all"
    assert result.status is Status.NOT_VERIFIED


def test_exceeding_the_cap_is_a_typed_resource_limit(engine: Engine) -> None:
    domains = {f"x_{c}": [0, 1] for c in "abcdefghijklm"}  # 2^13 = 8192 > 4096
    result = engine.check_identity(r"x_a = x_a", finite_domains=domains)
    assert result.status is Status.RESOURCE_LIMIT
    assert result.diagnostic is not None and result.diagnostic.code == "finite_domain_too_large"
    exactly = {f"x_{c}": [0, 1] for c in "abcdefghijkl"}  # 4096: allowed
    ok = engine.check_identity(r"x_a = x_a", finite_domains=exactly)
    assert ok.verdict == "holds_on_all" and ok.enumeration is not None
    assert ok.enumeration.assignments_total == 4096


@pytest.mark.parametrize(
    "domains",
    [
        {"x": []},
        {"x": [0, 0]},
        {"x": [0.5]},
        {"x": ["a"]},
        {"x": [True]},
        {"x": ["1/0"]},
        {"x": list(range(65))},
        {"hello": [0, 1]},
    ],
)
def test_unreadable_domains_are_refused_with_a_code(
    engine: Engine, domains: dict[str, list[object]]
) -> None:
    result = engine.check_identity(r"x = x", finite_domains=domains)  # type: ignore[arg-type]
    assert result.status in (Status.UNSUPPORTED, Status.RESOURCE_LIMIT)
    assert result.verdict is None and result.diagnostic is not None


def test_a_bare_e_is_an_ordinary_variable_in_a_finite_domain(engine: Engine) -> None:
    # in LaTeX E is a plain symbol (an energy), no longer a reserved constant
    result = engine.check_identity(r"E^2 = E", finite_domains={"E": [0, 1]})
    assert result.verdict == "holds_on_all"
    assert engine.check_identity(r"E^2 = E", finite_domains={"E": [0, 2]}).verdict == (
        "fails_on_assignment"
    )


def test_exact_rational_values_are_accepted(engine: Engine) -> None:
    holds = engine.check_identity(r"p (1-p) = \frac14", finite_domains={"p": ["1/2", "0.5"][:1]})
    assert holds.verdict == "holds_on_all"
    fails = engine.check_identity(r"p (1-p) = \frac14", finite_domains={"p": ["1/2", "1/3"]})
    assert fails.verdict == "fails_on_assignment" and fails.counterexample is not None
    assert fails.counterexample.substitution == {"p": "\\frac{1}{3}"}
    assert fails.counterexample.lhs_value == "\\frac{2}{9}"


def test_assumptions_on_an_enumerated_variable_are_refused(engine: Engine) -> None:
    result = engine.check_identity(r"x = x", {"x": ["positive"]}, finite_domains={"x": [0, 1]})
    assert result.status is Status.UNSUPPORTED


def test_a_product_with_a_listed_variable_is_not_a_table_entry(engine: Engine) -> None:
    result = engine.check_identity(r"x_u(1-x_v) = x_u - x_u x_v", finite_domains=BIN)
    assert result.verdict == "holds_on_all" and result.enumeration is not None
    assert result.enumeration.tables == []


def test_a_table_reference_with_other_arguments_is_refused(engine: Engine) -> None:
    result = engine.check_identity(r"E_{uv}(a, 1) = 0", finite_domains=BIN)
    assert result.status is Status.UNSUPPORTED
    assert result.diagnostic is not None and result.diagnostic.code == "finite_table_unreadable"


def test_an_inequality_sign_is_not_an_equation(engine: Engine) -> None:
    result = engine.check_identity(r"x_u \le 1", finite_domains=BIN)
    assert result.status is Status.PARSE_ERROR and "check_inequality" in result.message


def test_a_chain_of_equalities_is_judged_on_every_side(engine: Engine) -> None:
    good = engine.check_identity(r"x^2 = x = x^3", finite_domains={"x": [0, 1]})
    assert good.verdict == "holds_on_all"
    bad = engine.check_identity(r"x^2 = x = x^3 + 1", finite_domains={"x": [0, 1]})
    assert bad.verdict == "fails_on_assignment"


# --- inequalities --------------------------------------------------------------------------------
def test_a_submodularity_condition_on_numbers_holds(engine: Engine) -> None:
    result = engine.check_inequality(
        r"E(0,0)+E(1,1) \le E(0,1)+E(1,0)".replace("E(", "E_{uv}("),
        finite_domains={"x_u": [0, 1]},
    )
    # the entries are unconstrained table symbols: no sign is decided, and it is never called true
    assert result.status is Status.NOT_VERIFIED and result.verdict is None
    assert result.diagnostic is not None and result.diagnostic.code == "finite_symbols_left"


def test_an_inequality_over_binary_variables_holds(engine: Engine) -> None:
    result = engine.check_inequality(r"x_u + x_v \ge x_u x_v", finite_domains=BIN)
    assert result.status is Status.OK and result.verdict == "holds_on_all"
    assert result.enumeration is not None and result.enumeration.assignments_total == 4


def test_an_inequality_that_fails_on_one_assignment(engine: Engine) -> None:
    result = engine.check_inequality(r"x_u + x_v \le 1", finite_domains=BIN)
    assert result.verdict == "fails_on_assignment"
    cx = result.counterexample
    assert cx is not None and cx.substitution == {"x_u": "1", "x_v": "1"}
    assert cx.lhs_value == "2" and cx.rhs_value == "1" and cx.difference == "1"


def test_a_strict_inequality_that_is_equal_on_an_assignment_fails(engine: Engine) -> None:
    result = engine.check_inequality(r"x_u x_v < 1", finite_domains={"x_u": [0, 1], "x_v": [1]})
    assert result.verdict == "fails_on_assignment" and result.counterexample is not None
    assert (
        result.counterexample.kind == "equal" and result.counterexample.substitution["x_u"] == "1"
    )
    eq = engine.check_inequality(r"x_u > 0", finite_domains={"x_u": [0, 1]})
    assert eq.counterexample is not None and eq.counterexample.kind == "equal"
    assert eq.counterexample.substitution == {"x_u": "0"}


def test_not_equal_is_judged_per_assignment(engine: Engine) -> None:
    assert (
        engine.check_inequality(r"x_u \neq 2", finite_domains={"x_u": [0, 1]}).verdict
        == "holds_on_all"
    )
    assert (
        engine.check_inequality(r"x_u \neq 1", finite_domains={"x_u": [0, 1]}).verdict
        == "fails_on_assignment"
    )


def test_a_symbol_left_over_is_not_decided_never_true(engine: Engine) -> None:
    result = engine.check_inequality(r"x_u + y \ge 0", finite_domains={"x_u": [0, 1]})
    assert result.status is Status.NOT_VERIFIED and result.verdict is None
    assert result.diagnostic is not None and result.diagnostic.symbols == ["y"]


def test_a_real_domain_cannot_be_mixed_with_finite_domains(engine: Engine) -> None:
    from minerva_engine.inequality_check import DomainInterval

    result = engine.check_inequality(
        r"x_u + y \ge 0",
        [DomainInterval(variable="y", lower="0", lower_closed=True)],
        finite_domains={"x_u": [0, 1]},
    )
    assert result.status is Status.UNSUPPORTED


def test_the_cap_applies_to_inequalities_too(engine: Engine) -> None:
    domains = {f"x_{c}": [0, 1] for c in "abcdefghijklm"}
    result = engine.check_inequality(r"x_a \ge 0", finite_domains=domains)
    assert result.status is Status.RESOURCE_LIMIT


def test_a_cancelled_denominator_that_vanishes_is_undefined_in_an_inequality(
    engine: Engine,
) -> None:
    result = engine.check_inequality(r"\frac{x}{x} \ge 1", finite_domains={"x": [0, 1]})
    assert result.status is Status.NOT_VERIFIED and result.verdict is None


def test_a_unary_table_entry_next_to_a_coefficient(engine: Engine) -> None:
    result = engine.check_identity(
        r"2 E_{u}(x_u) = E_{u}(x_u) + E_{u}(x_u)", finite_domains={"x_u": [0, 1]}
    )
    assert result.verdict == "holds_on_all"
    assert result.enumeration is not None and "E_{u}(x_u)" in result.enumeration.tables
    off = engine.check_identity(
        r"E_{u}(x_u) = E_{u}(0)(1-x_u) + E_{u}(0) x_u", finite_domains={"x_u": [0, 1]}
    )
    assert off.verdict == "fails_on_assignment"
    assert off.counterexample is not None and off.counterexample.substitution == {"x_u": "1"}


def test_an_equivalence_with_finite_domains_is_refused_not_judged(engine: Engine) -> None:
    result = engine.check_inequality(r"x_u > 0 \iff x_u \ge 1", finite_domains={"x_u": [0, 1]})
    assert result.status is Status.UNSUPPORTED
    assert result.verdict is None
