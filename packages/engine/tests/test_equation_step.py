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


# --- the domain of each equation is read from the expression AS WRITTEN (verification defects F1-F8) ----------
WRITTEN_DOMAIN = [
    # F1: 1/x is undefined at 0, so S(before) = R \ {0}; x = x holds everywhere: 0 is introduced.
    ("1/x=1/x", "x=x"),
    # 1/x - (2/x - 1/x) = 0 for x != 0 (undefined at 0); x = x: 0 introduced.
    ("1/x=2/x-1/x", "x=x"),
    ("x/x=x/x", "x=x"),  # x/x is undefined at 0
    ("1/x=1/x", "x^2=x^2"),
    # F2: x^2/x = 0 means x = 0 with x != 0 (x^2/x undefined at 0): S = {} ; x = 0 has S = {0}.
    ("x^2/x=0", "x=0"),
    # F3: x/x = 1 holds on R \ {0}; 1 = 1 holds on all of R: 0 introduced.
    ("x/x=1", "1=1"),
    ("x^2/x^2=1", "1=1"),  # same: undefined at 0 only
    # (x-1)/(x-1) = 1 != 0 wherever defined: S = {}; 0 = 0 holds for every x: everything introduced.
    ("(x-1)/(x-1)=0", "0=0"),
]


@pytest.mark.parametrize(("before", "after"), WRITTEN_DOMAIN)
def test_a_cancelled_denominator_still_excludes_its_zero(engine, before, after) -> None:  # type: ignore[no-untyped-def]
    result = run(engine, before, after, show_witness=True)
    assert result.status is Status.OK
    assert result.verdict == "forward_only", result.message
    assert result.solution_introduced is True and result.solution_lost is not True


def test_the_introduced_pole_is_zero_and_the_reverse_step_loses_it(engine) -> None:  # type: ignore[no-untyped-def]
    forward = run(engine, "x/x=1", "1=1", show_witness=True)
    assert forward.witness is not None and forward.witness.introduced == "0"
    # the converse is backward_only: every solution of 1 = 1 ... except 0 solves x/x = 1, and 0 is lost
    back = run(engine, "1=1", "x/x=1", show_witness=True)
    assert back.verdict == "backward_only"
    assert back.witness is not None and back.witness.lost == "0"
    # correct twin: writing the same denominator on both sides keeps the domain, so the step is equivalent
    assert run(engine, "1/x=1/x", "1/x=1/x").verdict == "equivalent"
    assert run(engine, "x^2/x=0", "x/x*x=0").verdict == "equivalent"


def test_a_pole_inside_a_parameter_equation_is_kept(engine) -> None:  # type: ignore[no-untyped-def]
    # a/x = a/x on R \ {0} for every real a; x = x on R: 0 is introduced whatever a is
    result = run(engine, "a/x=a/x", "x=x", parameters={"a": ["real"]})
    assert result.verdict == "forward_only"


def test_a_root_cancelled_by_the_parser_is_not_verified(engine) -> None:  # type: ignore[no-untyped-def]
    # sqrt(x)*sqrt(x) is read as x, losing x >= 0; the check refuses instead of deciding on the wrong set
    result = run(engine, "sqrt(x)*sqrt(x)=1", "x=1")
    assert result.verdict == "not_verified" and result.verdict != "equivalent"


# F4: `\left(` begins with `\le`, which is not an inequality.
@pytest.mark.parametrize(
    ("before", "after"),
    [
        (r"\left(x-1\right)(x+1)=0", "x^2=1"),  # (x-1)(x+1) = x^2 - 1: S = {1,-1}
        (r"\left(x-1\right)\left(x+1\right)=0", "(x-1)(x+1)=0"),
    ],
)
def test_left_and_right_delimiters_are_not_an_inequality(engine, before, after) -> None:  # type: ignore[no-untyped-def]
    assert run(engine, before, after).verdict == "equivalent"


@pytest.mark.parametrize(
    "text", ["x<1", "x>1", r"x\le 1", r"x\leq 1", r"x\ge 1", r"x\geq 1", r"x\neq 1", r"x \lt 1"]
)
def test_real_inequality_tokens_are_still_refused(engine, text) -> None:  # type: ignore[no-untyped-def]
    assert run(engine, text, "x=1").status is Status.PARSE_ERROR
    assert run(engine, "x=1", text).status is Status.PARSE_ERROR


# F5: only the multiplicity moves: no solution is lost or added.
@pytest.mark.parametrize(
    ("before", "after", "verdict"),
    [
        ("x^3=0", "x=0", "backward_only"),  # multiplicity 3 -> 1: lower in the second
        ("x^2=0", "x^3=0", "forward_only"),  # 2 -> 3: higher in the second
        ("x^2*(x-1)=0", "x*(x-1)^2=0", "neither"),  # root 0: 2 -> 1, root 1: 1 -> 2
    ],
)
def test_a_multiplicity_only_change_does_not_claim_a_lost_solution(
    engine, before, after, verdict
) -> None:  # type: ignore[no-untyped-def]
    result = run(engine, before, after, multiplicity=True, show_witness=True)
    assert result.verdict == verdict and result.reason == "multiplicity_changed"
    assert result.solution_lost is False and result.solution_introduced is False
    assert result.witness is None
    assert "multiplicity" in result.message
    assert "extra solutions" not in result.message and "was lost" not in result.message
    # without the flag the sets are equal
    assert run(engine, before, after).verdict == "equivalent"


# F6: an operation is named only when it is recognisable in the user's own equations.
@pytest.mark.parametrize(
    ("before", "after", "verdict"),
    [
        ("x^2=49", "x=7", "backward_only"),  # -7 lost; no factor x+7 was written
        ("x=1", "x^2=1", "forward_only"),  # -1 introduced; no factor x+1 was written
    ],
)
def test_no_operation_is_named_when_none_is_recognisable(engine, before, after, verdict) -> None:  # type: ignore[no-untyped-def]
    result = run(engine, before, after)
    assert result.verdict == verdict
    assert result.reason == "other" and result.operation_text is None
    assert "divided out" not in result.message and "multiplied by" not in result.message


# F7
@pytest.mark.parametrize(
    "iv",
    [
        DomainInterval(variable="x", lower="0", upper=None, lower_closed=True, upper_closed=True),
        DomainInterval(variable="x", lower=None, upper="3", lower_closed=True, upper_closed=False),
    ],
)
def test_a_closed_infinite_end_is_refused(engine, iv) -> None:  # type: ignore[no-untyped-def]
    assert run(engine, "x=1", "x=1", None, interval=iv).status is Status.PARSE_ERROR


def test_an_open_infinite_end_is_accepted(engine) -> None:  # type: ignore[no-untyped-def]
    iv = DomainInterval(variable="x", lower="0", upper=None, lower_closed=True, upper_closed=False)
    # x^2 = 4 on [0, oo) has the one solution 2
    assert run(engine, "x^2=4", "x=2", None, interval=iv).verdict == "equivalent"


# F8: e is Euler's number unless declared.
def test_e_is_eulers_number_unless_declared(engine) -> None:  # type: ignore[no-untyped-def]
    result = run(engine, "e^{x}=1", "x=0")
    assert result.verdict == "not_verified" and result.status is Status.NOT_VERIFIED
    assert "declare" not in result.message and "parameter" not in result.message
    # a rational-coefficient equation with e as a declared parameter is still a parameter
    declared = run(engine, "e*x=e", "x=1", parameters={"e": ["positive"]})
    assert declared.verdict == "equivalent"
    # a transcendental common factor is cleared exactly (e is a positive constant): e x = e has S = {1}
    # (the earlier limitation "not decided" is lifted, see test_exact_constants_*)
    assert run(engine, "e*x=e", "x=1").verdict == "equivalent"


# ---------------------------------------------------------------------------------------------------------
# QA round 2: a parameter that zeroes a written denominator, exact constants, constant equations, a single
# point domain, the wording of a domain change.


def _cases(result: EquationStepResult) -> list[tuple[str, str]]:
    return [(c.condition_latex, c.verdict) for c in result.parameter_cases]


def test_a_parameter_that_zeroes_a_written_denominator_is_a_case(engine) -> None:  # type: ignore[no-untyped-def]
    # x/a = 1: for a != 0 the solution is x = a, the same as x = a. For a = 0 the first equation is undefined
    # (no solution) while x = 0 has the solution 0: the second has an extra solution, forward_only.
    for before in ("x/a=1", "(a x)/a=1"):
        after = "x=a" if before == "x/a=1" else "x=1"
        res = run(engine, before, after, parameters={"a": ["real"]})
        assert res.verdict == "conditional", before
        assert _cases(res) == [
            ("a \\in (-\\infty, 0)", "equivalent"),
            ("a = 0", "forward_only"),
            ("a \\in (0, \\infty)", "equivalent"),
        ]
    # a declared nonzero (or positive) parameter has no degenerate case
    assert run(engine, "x/a=1", "x=a", parameters={"a": ["positive"]}).verdict == "equivalent"


def test_a_parameter_case_where_both_equations_are_undefined(engine) -> None:  # type: ignore[no-untyped-def]
    # x/a = 1 has S = {a}, x/a = 2 has S = {2a} for a != 0 (neither: they differ unless a = 0); at a = 0 both
    # are undefined, so both are empty and equivalent.
    res = run(engine, "x/a=1", "x/a=2", parameters={"a": ["real"]})
    assert res.verdict == "conditional"
    assert _cases(res) == [
        ("a \\in (-\\infty, 0)", "neither"),
        ("a = 0", "equivalent"),
        ("a \\in (0, \\infty)", "neither"),
    ]


def test_a_wrong_twin_of_the_parameter_step_is_still_rejected(engine) -> None:  # type: ignore[no-untyped-def]
    # x/a = 1 -> x = 1: S1 = {a}, S2 = {1}; equal only at a = 1; at a = 0 S1 is empty and S2 = {1}.
    res = run(engine, "x/a=1", "x=1", parameters={"a": ["real"]})
    assert res.verdict == "conditional"
    assert _cases(res) == [
        ("a \\in (-\\infty, 0)", "neither"),
        ("a = 0", "forward_only"),
        ("a \\in (0, 1)", "neither"),
        ("a = 1", "equivalent"),
        ("a \\in (1, \\infty)", "neither"),
    ]


@pytest.mark.parametrize(
    ("before", "after", "verdict"),
    [
        # e x = e: S = {1} (e > 0); x = 1: S = {1}.
        (r"\mathrm{e}x=\mathrm{e}", "x=1", "equivalent"),
        # wrong twin: x = 2 has S = {2}, disjoint from {1}.
        (r"\mathrm{e}x=\mathrm{e}", "x=2", "neither"),
        # pi x = pi^2: S = {pi}; x = pi: S = {pi}.
        (r"\pi x=\pi^2", r"x=\pi", "equivalent"),
        (r"\pi x=\pi^2", "x=1", "neither"),
        # x^2 = 2: S = {-sqrt2, sqrt2}; x = sqrt2 loses -sqrt2.
        ("x^2=2", r"x=\sqrt{2}", "backward_only"),
        ("x^2=2", r"x=-\sqrt{2}", "backward_only"),
        # (x - sqrt2)(x + sqrt2) = x^2 - 2.
        ("x^2-2=0", r"(x-\sqrt{2})(x+\sqrt{2})=0", "equivalent"),
        # x^2 = 3 has S = {+-sqrt3}: disjoint from {sqrt2}.
        ("x^2=3", r"x=\sqrt{2}", "neither"),
        # x^2 - 2x - 1 = (x - 1)^2 - 2: roots 1 +- sqrt2.
        ("x^2-2x-1=0", r"x=1+\sqrt{2}", "backward_only"),
        # x^4 = 2: real roots +-2^(1/4).
        ("x^4=2", r"x=2^{1/4}", "backward_only"),
        # (x - sqrt2)/(x^2 - 2): the numerator root sqrt2 is a pole (x^2-2 = 0 there): S is empty.
        (r"(x-\sqrt{2})/(x^2-2)=0", "1=0", "equivalent"),
    ],
)
def test_exact_constants_are_decided_exactly(engine, before, after, verdict) -> None:  # type: ignore[no-untyped-def]
    res = run(engine, before, after)
    assert res.status is Status.OK
    assert res.verdict == verdict


def test_an_irrational_root_is_the_lost_witness(engine) -> None:  # type: ignore[no-untyped-def]
    res = run(engine, "x^2=2", r"x=\sqrt{2}", show_witness=True)
    assert res.verdict == "backward_only" and res.solution_lost is True
    assert res.witness is not None and res.witness.lost == "- \\sqrt{2}"
    assert run(engine, "x^2=2", r"x=\sqrt{2}").witness is None


def test_irrational_roots_respect_the_domain(engine) -> None:  # type: ignore[no-untyped-def]
    # on [0, 2] only sqrt2 (> 0) is a solution of x^2 = 2, so x = sqrt2 is equivalent there; sqrt2 < 2.
    assert (
        run(engine, "x^2=2", r"x=\sqrt{2}", None, interval=interval("0", "2")).verdict
        == "equivalent"
    )
    # on [0, 1] both are empty (sqrt2 > 1)
    assert (
        run(engine, "x^2=2", r"x=\sqrt{2}", None, interval=interval("0", "1")).verdict
        == "equivalent"
    )


def test_an_undecidable_irrational_factor_is_not_verified(engine) -> None:  # type: ignore[no-untyped-def]
    # x^2 - sqrt2 is irreducible over Q(sqrt2) with an irrational coefficient: not compared, never guessed.
    res = run(engine, r"x^4=2", r"x^2=\sqrt{2}")
    assert res.verdict == "not_verified" and res.status is Status.NOT_VERIFIED
    assert run(engine, "x^2=2", r"x=\sqrt{2}", multiplicity=True).verdict in (
        "not_verified",
        "unsupported",
    )


@pytest.mark.parametrize(
    ("before", "after", "verdict"),
    [
        ("1=1", "2=2", "equivalent"),  # both true for every x
        ("2=3", "2=3", "equivalent"),  # both false: no solution
        ("x^{0}=1", "1=1", "equivalent"),  # x^0 = 1
        ("1=1", "2=3", "backward_only"),  # all x -> none: every solution lost
        ("2=3", "1=1", "forward_only"),  # none -> all x: all are extra
    ],
)
def test_constant_equations_compare_their_truth(engine, before, after, verdict) -> None:  # type: ignore[no-untyped-def]
    res = run(engine, before, after)
    assert res.status is Status.OK and res.verdict == verdict


def test_the_unknown_missing_but_another_symbol_present_is_still_an_error(engine) -> None:  # type: ignore[no-untyped-def]
    assert run(engine, "y=1", "y=2").status is Status.PARSE_ERROR


@pytest.mark.parametrize(
    ("before", "after", "verdict"),
    [
        # over C: x^2 = -1 has S = {i, -i}; x = i loses -i.
        ("x^2=-1", r"x=\mathrm{i}", "backward_only"),
        ("x^2=-1", "x^2+1=0", "equivalent"),
        ("x^2=-1", r"(x-\mathrm{i})(x+\mathrm{i})=0", "equivalent"),
        # wrong twin: x = 2i is not a solution of x^2 = -1 (it solves x^2 = -4): disjoint.
        ("x^2=-1", r"x=2\mathrm{i}", "neither"),
        # (x - i)/(x^2 + 1): i is a pole (x^2+1 = (x-i)(x+i)), so S is empty.
        (r"(x-\mathrm{i})/(x^2+1)=0", "1=0", "equivalent"),
        # x^2 = -4: S = {2i, -2i}; x = 2i loses -2i.
        ("x^2=-4", r"x=2\mathrm{i}", "backward_only"),
    ],
)
def test_gaussian_constants_over_the_complex_numbers(engine, before, after, verdict) -> None:  # type: ignore[no-untyped-def]
    res = run(engine, before, after, "complex")
    assert res.status is Status.OK and res.verdict == verdict


def test_a_complex_constant_over_the_reals_is_still_refused(engine) -> None:  # type: ignore[no-untyped-def]
    assert run(engine, "x^2=-1", r"x=\mathrm{i}").verdict == "not_verified"


def test_a_single_point_interval_is_a_domain(engine) -> None:  # type: ignore[no-untyped-def]
    # on [2, 2] the domain is {2}: x^2 = 4 and x = 2 both have S = {2}; x = -2 has S = {} (the loss of 2).
    assert run(engine, "x^2=4", "x=2", None, interval=interval("2", "2")).verdict == "equivalent"
    lost = run(engine, "x^2=4", "x=-2", None, interval=interval("2", "2"))
    assert lost.verdict == "backward_only"
    # a half-open single point is empty
    res = run(engine, "x^2=4", "x=2", None, interval=interval("2", "2", closed=False))
    assert res.status is Status.PARSE_ERROR


def test_domain_changed_is_worded_for_its_cause(engine) -> None:  # type: ignore[no-untyped-def]
    res = run(
        engine, "1/x=1/x", "x=x"
    )  # x = 0 is introduced: the first equation is undefined there
    assert res.reason == "domain_changed"
    assert "denominator" in res.message and "logarithm" not in res.message
    log = run(engine, "\\log(x^2)=0", "2\\log(x)=0")
    assert log.reason == "domain_changed"
    assert "logarithm" in log.message and "denominator" not in log.message


def test_the_logarithm_note_appears_once(engine) -> None:  # type: ignore[no-untyped-def]
    res = run(engine, "\\log(x^2)=0", "2\\log(x)=0")
    assert len(res.notes) == len(set(res.notes)) and res.notes


# Known limits, kept as strict xfails with their defect ids (docs/verification-defects.md): fixing one must
# promote the row.
@pytest.mark.xfail(
    strict=True, reason="E-001: the parser cancels sqrt(x)*sqrt(x) before it is read"
)
def test_known_limit_cancelled_root_product(engine) -> None:  # type: ignore[no-untyped-def]
    # S1 = [0, inf) (sqrt x needs x >= 0), S2 = R: the second has extra solutions.
    assert run(engine, r"\sqrt{x}\sqrt{x}=x", "x=x").verdict == "forward_only"


@pytest.mark.xfail(strict=True, reason="E-002: sqrt(x^2) is read as |x|, which is not compared")
def test_known_limit_sqrt_of_square(engine) -> None:  # type: ignore[no-untyped-def]
    # S1 = {x : |x| = x} = [0, inf), S2 = R.
    assert run(engine, r"\sqrt{x^2}=x", "x=x").verdict == "forward_only"
