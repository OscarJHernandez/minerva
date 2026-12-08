"""`check_equation_step`: do two equations have the same solutions on the user's domain, and which way does a step fail?

Expected verdicts are derived by hand (the derivation is in the comment of each case), never read off the code.
This is a statement about solution SETS of equations, not about equality of expressions.
"""

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from minerva_engine import Engine, equation_step
from minerva_engine.equation_step import EquationStepResult
from minerva_engine.inequality_check import DomainInterval
from minerva_engine.models import Limits, Status
from minerva_engine.testing import budget_limits


@pytest.fixture(scope="module")
def engine() -> Engine:
    return Engine(budget_limits(max_concurrency=2))


def run(
    engine: Engine, before: str, after: str, domain: str | None = "real", **kw
) -> EquationStepResult:  # type: ignore[no-untyped-def]
    return engine.check_equation_step(before, after, "x", domain, **kw)


def interval(lo: str, hi: str, closed: bool = True) -> DomainInterval:
    return DomainInterval(
        variable="x", lower=lo, upper=hi, lower_closed=closed, upper_closed=closed
    )


# (before, after, domain, verdict, reason, witness key and value)
HAND_DERIVED = [
    # sqrt(x+2)=x: x+2=x^2 has roots 2 and -1; at -1 sqrt(1)=1 != -1, so -1 is introduced. 2 solves both.
    ("sqrt(x+2)=x", "x+2=x^2", "real", "forward_only", "squared_both_sides", ("introduced", "-1")),
    # x^2=x has roots 0, 1; x=1 has root 1: 0 is lost.
    ("x^2=x", "x=1", "real", "backward_only", "cancelled_common_factor", ("lost", "0")),
    # (x^2-1)/(x-1)=0: numerator roots +-1, 1 is a pole: S={-1}; x+1=0: S={-1}.
    ("(x^2-1)/(x-1)=0", "x+1=0", "real", "equivalent", None, None),
    # wrong twin: multiplying by x-1 gives x^2-1=0 with S={-1,1}; 1 is introduced.
    (
        "(x^2-1)/(x-1)=0",
        "x^2-1=0",
        "real",
        "forward_only",
        "multiplied_by_possibly_zero",
        ("introduced", "1"),
    ),
    # wrong twin: cancelling the wrong way, x-1=0: S={1} against {-1}.
    ("(x^2-1)/(x-1)=0", "x-1=0", "real", "neither", None, None),
    # log(x^2)=0: x^2=1, x^2>0: S={-1,1}; 2 log x=0: x>0, x^2=1: S={1}; -1 lost, by the log's domain.
    ("log(x^2)=0", "2*log(x)=0", "real", "backward_only", "domain_changed", ("lost", "-1")),
    # x^3=1: real roots {1}; complex roots 1 and two more.
    ("x^3=1", "x=1", "real", "equivalent", None, None),
    ("x^3=1", "x=1", "complex", "backward_only", None, None),
    ("x^2=0", "x=0", "real", "equivalent", None, None),
    ("2x+3=7", "x=2", "real", "equivalent", None, None),  # 2x=4
    ("x^2-5x+6=0", "(x-2)*(x-3)=0", "real", "equivalent", None, None),
    # the sign condition of squaring: sqrt(x)=x-2 -> x=x^2-4x+4 (x=1,4); x=1: 1 != -1 introduced; x=4: 2=2.
    ("sqrt(x)=x-2", "x=(x-2)^2", "real", "forward_only", "squared_both_sides", ("introduced", "1")),
    ("x^2=4", "x=2", "real", "backward_only", None, ("lost", "-2")),
    ("x^2=4", "x=-2", "real", "backward_only", None, ("lost", "2")),
    ("x^2=4", "x=3", "real", "neither", None, None),
    # both sides empty over the reals
    ("x^2=-1", "x^2=-4", "real", "equivalent", None, None),
    ("x^2=-1", "x^2=-4", "complex", "neither", None, None),  # {i, -i} against {2i, -2i}
]


@pytest.mark.parametrize(
    ("before", "after", "domain", "verdict", "reason", "witness"), HAND_DERIVED
)
def test_hand_derived_steps(engine, before, after, domain, verdict, reason, witness) -> None:  # type: ignore[no-untyped-def]
    result = run(engine, before, after, domain, show_witness=True)
    assert result.verdict == verdict, result.message
    if (
        reason is not None or verdict == "equivalent"
    ):  # None elsewhere: the category is not what the row tests
        assert result.reason == reason
    if verdict in ("equivalent", "forward_only", "backward_only", "neither"):
        assert result.status is Status.OK
    if witness is not None:
        assert result.witness is not None
        assert getattr(result.witness, witness[0]) == witness[1]


def test_the_offending_factor_is_the_users_own(engine) -> None:  # type: ignore[no-untyped-def]
    result = run(engine, "(x^2-1)/(x-1)=0", "x^2-1=0")
    assert result.offending_latex == "x - 1"
    # a factor the user never wrote is not named (naming it would solve the problem)
    dropped = run(engine, "x^2-1=0", "x-1=0")
    assert dropped.verdict == "backward_only" and dropped.offending_latex is None


def test_the_domain_is_never_defaulted(engine) -> None:  # type: ignore[no-untyped-def]
    result = run(engine, "x^3=1", "x=1", None)
    assert result.verdict == "domain_missing" and result.status is Status.NOT_VERIFIED
    assert result.witness is None


def test_a_stated_interval_is_the_domain(engine) -> None:  # type: ignore[no-untyped-def]
    # x^2=4 has roots +-2; on [0,5] only 2 counts.
    on = run(engine, "x^2=4", "x=2", None, interval=interval("0", "5"))
    assert on.verdict == "equivalent" and on.domain is not None and on.domain.kind == "interval"
    assert run(engine, "x^2=4", "x=2", "real").verdict == "backward_only"
    # an open end excludes its own endpoint: x(x-5)=0 on (0, 5) has no solution, as x=7 has none there
    assert (
        run(engine, "x*(x-5)=0", "x=7", None, interval=interval("0", "5", False)).verdict
        == "equivalent"
    )
    # on [0, 5] the roots 0 and 5 are solutions of the first only
    assert (
        run(engine, "x*(x-5)=0", "x=7", None, interval=interval("0", "5", True)).verdict
        == "backward_only"
    )


def test_multiplicity_is_only_counted_on_request(engine) -> None:  # type: ignore[no-untyped-def]
    assert run(engine, "x^2=0", "x=0").verdict == "equivalent"
    counted = run(engine, "x^2=0", "x=0", multiplicity=True)
    assert counted.verdict == "backward_only" and counted.reason == "multiplicity_changed"
    assert run(engine, "x^2=0", "x^3=0", multiplicity=True).reason == "multiplicity_changed"
    assert run(engine, "x^2=0", "x^2=0", multiplicity=True).verdict == "equivalent"


def test_a_parameter_gives_a_conditional_verdict(engine) -> None:  # type: ignore[no-untyped-def]
    # a*x=a: for a != 0 it is x=1; at a=0 every x solves it and x=1 does not.
    result = run(engine, "a*x=a", "x=1", parameters={"a": ["real"]})
    assert result.verdict == "conditional" and result.reason == "parameter_degenerate"
    cases = {c.condition_latex: c.verdict for c in result.parameter_cases}
    assert cases["a = 0"] == "backward_only"
    assert [v for c, v in cases.items() if c != "a = 0"] == ["equivalent", "equivalent"]
    # with a declared positive, the degenerate value is outside the domain of the parameter
    positive = run(engine, "a*x=a", "x=1", parameters={"a": ["positive"]})
    assert positive.verdict == "equivalent"
    # an undeclared symbol is a question, never a default
    assert run(engine, "a*x=a", "x=1").verdict == "not_verified"
    # a*x=a -> x=a is wrong for every a except 0 and 1: neither/conditional
    assert run(engine, "x=1", "x=a", parameters={"a": ["real"]}).verdict == "conditional"


def test_a_new_unknown_is_a_substitution_not_decided(engine) -> None:  # type: ignore[no-untyped-def]
    result = run(engine, "x^4-5*x^2+4=0", "y^2-5*y+4=0")
    assert result.verdict == "unsupported" and result.reason == "noninvertible_substitution"


@pytest.mark.parametrize(
    "before",
    ["sin(x)=0", "exp(x)=2", "x*log(x)=1", "sqrt(x)+sqrt(x+1)=2", "x^(1/3)=2", "Abs(x)=1"],
)
def test_outside_the_class_is_not_verified_never_equivalent(engine, before) -> None:  # type: ignore[no-untyped-def]
    result = run(engine, before, before)
    assert result.verdict in ("not_verified", "unsupported")
    assert result.verdict != "equivalent"


def test_a_complex_domain_with_a_root_is_not_verified(engine) -> None:  # type: ignore[no-untyped-def]
    result = run(engine, "sqrt(x)=1", "x=1", "complex")
    assert result.verdict == "not_verified" and result.reason == "branch_restriction"


def test_a_forced_clock_cut_is_not_verified(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(equation_step, "WORK_SECONDS", -1.0)
    result = equation_step.check_equation_step(
        "x^2=x", "x=1", "x", "real", None, {}, False, True, Limits()
    )
    assert result.status is Status.NOT_VERIFIED and result.verdict == "not_verified"
    assert result.incomplete and result.witness is None


def test_the_witness_is_withheld_unless_asked(engine) -> None:  # type: ignore[no-untyped-def]
    hidden = run(engine, "sqrt(x+2)=x", "x+2=x^2")
    assert hidden.witness is None and hidden.verdict == "forward_only"
    assert hidden.solution_introduced is True
    dumped = hidden.model_dump_json()
    assert '"-1"' not in dumped and "-1" not in hidden.message
    shown = run(engine, "sqrt(x+2)=x", "x+2=x^2", show_witness=True)
    assert shown.witness is not None and shown.witness.introduced == "-1"


def test_equations_not_expressions(engine) -> None:  # type: ignore[no-untyped-def]
    # (x^2-1)/(x-1) and x+1 are equal as expressions away from 1, but (x^2-1)/(x-1)=2 has no solution (x=1 is
    # the pole) while x+1=2 has x=1: the equations are not equivalent even though the expressions agree
    assert run(engine, "(x^2-1)/(x-1)=2", "x+1=2").verdict == "forward_only"
    # (x^2-1)/(x-1) = x+1 holds for every x but 1; x+1=x+1 holds for every x: the second has x=1 extra
    assert run(engine, "(x^2-1)/(x-1)=x+1", "x+1=x+1").verdict == "forward_only"


def test_bad_input_is_typed(engine) -> None:  # type: ignore[no-untyped-def]
    assert run(engine, "x^2", "x=1").status is Status.PARSE_ERROR
    assert run(engine, "x<1", "x=1").status is Status.PARSE_ERROR
    assert run(engine, "x=1", "x=1=1").status is Status.PARSE_ERROR
    assert run(engine, "y=1", "y=2").status is Status.PARSE_ERROR  # the unknown does not occur


# --- property: dropping a factor of a product of linear factors ----------------------------------------------
@settings(max_examples=40, deadline=None)
@given(
    roots=st.lists(st.integers(-6, 6), min_size=2, max_size=5),
    drop=st.integers(0, 4),
    lo=st.integers(-6, 0),
    width=st.integers(1, 12),
)
def test_dropping_a_factor_loses_exactly_the_unshared_roots_in_the_domain(
    roots, drop, lo, width
) -> None:  # type: ignore[no-untyped-def]
    drop %= len(roots)
    hi = lo + width
    kept = roots[:drop] + roots[drop + 1 :]
    before = "*".join(f"(x-({r}))" for r in roots) + "=0"
    after = "*".join(f"(x-({r}))" for r in kept) + "=0"
    dom = DomainInterval(
        variable="x", lower=str(lo), upper=str(hi), lower_closed=True, upper_closed=True
    )
    result = equation_step.check_equation_step(
        before, after, "x", None, dom, {}, False, True, Limits()
    )
    lost = roots[drop] not in kept and lo <= roots[drop] <= hi
    # hand rule: the solution set of `before` is the roots inside [lo, hi]; `after` keeps all but the dropped one
    assert result.verdict == ("backward_only" if lost else "equivalent"), (before, after, lo, hi)
    if lost:
        assert result.witness is not None and result.witness.lost == str(roots[drop])
