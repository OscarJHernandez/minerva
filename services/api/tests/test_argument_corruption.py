"""The corruption test: every known model mistake, on every reference call of the benchmark, is harmless.

A corrupted call must give the clean call's result or fail with a typed reason. A verified result that differs
from the clean one means a normalisation changed the mathematics; a failure with no typed reason means the
model gets only prose. Both are defects and both must stay at zero. The operators are the inverses of the
normalisations, so a normalisation cannot be added without the mistake it repairs being tried.
"""

import json
from pathlib import Path

import pytest
from minerva_api.agent.evaluation import corruption
from minerva_api.agent.evaluation.corruption import (
    DEFECTS,
    DIAGNOSED,
    DIFFERENT,
    OPERATORS,
    SAME,
    UNTYPED,
    Reference,
    classify,
    run_call,
    run_corruptions,
)
from minerva_api.agent.tools import TOOLS, ToolContext
from minerva_engine import Engine, Limits
from minerva_engine.notation.transport import DAMAGE
from minerva_knowledge import KnowledgeBase

DOCS = Path(__file__).resolve().parents[3] / "docs" / "benchmarks"


@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return ToolContext(
        engine=Engine(Limits(timeout_seconds=120, max_concurrency=2)), kb=KnowledgeBase.load()
    )


@pytest.fixture(scope="module")
def report(ctx: ToolContext) -> dict:  # type: ignore[type-arg]
    return run_corruptions(ctx)


def test_every_damage_has_an_operator_and_the_reverse() -> None:
    assert {n for n in OPERATORS if n.startswith("transport:")} == {
        f"transport:{n}" for n in DAMAGE
    }


def test_every_registered_tool_has_a_reference_call_or_a_stated_reason() -> None:
    covered = {r.tool for r in corruption.references()}
    missing = set(TOOLS) - covered - set(corruption.EXEMPT)
    assert not missing, (
        f"add a reference call (benchmark case) or an EXEMPT reason for: {sorted(missing)}"
    )
    assert set(corruption.EXEMPT) <= set(TOOLS)
    assert all(reason for reason in corruption.EXEMPT.values())


def test_no_corruption_changes_a_result_or_fails_without_a_reason(report: dict) -> None:  # type: ignore[type-arg]
    assert report["defects"] == []
    assert all(report["totals"][d] == 0 for d in DEFECTS)


def test_the_cleaning_layer_recovers_almost_everything(report: dict) -> None:  # type: ignore[type-arg]
    assert report["applied"] >= 400
    assert report["recovery_rate"] >= 0.97


def test_the_stored_report_is_current(report: dict) -> None:  # type: ignore[type-arg]
    stored = json.loads((DOCS / "corruption.json").read_text())
    assert corruption.deterministic_view(stored) == corruption.deterministic_view(report)


# -- the oracle itself: a harness that cannot fail proves nothing ----------------------------------

_SIMPLIFY = Reference("sanity", "simplify", {"latex": r"\frac{x^2-1}{x-1}"})


def test_a_corruption_that_changes_the_mathematics_is_reported_first(ctx: ToolContext) -> None:
    clean = run_call("simplify", _SIMPLIFY.arguments, ctx)
    wrong = run_call("simplify", {"latex": r"\frac{x^2-1}{x+1}"}, ctx)
    assert classify(clean, wrong) == DIFFERENT


def test_a_refusal_without_a_typed_reason_is_a_defect(ctx: ToolContext) -> None:
    clean = run_call("simplify", _SIMPLIFY.arguments, ctx)
    unreadable = run_call("simplify", {"latex": r"\frac{x^2-1}{"}, ctx)
    assert unreadable.status == "parse_error" and unreadable.reason_code is None
    assert classify(clean, unreadable) == UNTYPED


def test_a_typed_refusal_and_an_identical_result_are_accepted(ctx: ToolContext) -> None:
    clean = run_call("simplify", _SIMPLIFY.arguments, ctx)
    assert classify(clean, run_call("simplify", _SIMPLIFY.arguments, ctx)) == SAME
    letters = run_call(
        "analyze_lagrangian",
        {"lagrangian": r"\frac12 m xdot^2", "coordinates": ["x"], "format": "latex"},
        ctx,
    )
    assert letters.reason_code == "unrecognized_derivative"
    assert classify(clean, letters) == DIAGNOSED


def test_an_operator_that_does_not_apply_is_skipped_not_counted(ctx: ToolContext) -> None:
    only = {"derivative:joined": OPERATORS["derivative:joined"]}
    one = run_corruptions(ctx, operators=only, refs=[_SIMPLIFY])
    assert one["applied"] == 0 and one["not_applicable"] == {"derivative:joined": 1}


_GRADIENTS = [
    Reference(
        "gradient-quadratic-form",
        "matrix_calculus",
        {
            "latex": "transpose(x)*A*x",
            "matrices": [{"name": "x", "rows": 3, "cols": 1}, {"name": "A", "rows": 3}],
            "action": "gradient",
            "variable": "x",
        },
    ),
    Reference(
        "gradient-centred-form",
        "matrix_calculus",
        {
            "latex": "transpose(x - m)*A*(x - m)",
            "matrices": [
                {"name": "x", "rows": 3, "cols": 1},
                {"name": "m", "rows": 3, "cols": 1},
                {"name": "A", "rows": 3},
            ],
            "action": "gradient",
            "variable": "m",
        },
    ),
    Reference(
        "gradient-gram",
        "matrix_calculus",
        {
            "latex": "tr(transpose(X)*X)",
            "matrices": [{"name": "X", "rows": 3, "cols": 2}],
            "action": "gradient",
            "variable": "X",
        },
    ),
    Reference(
        "identity-transpose-of-a-product",
        "matrix_calculus",
        {
            "latex": "transpose(A*B) = transpose(B)*transpose(A)",
            "matrices": [{"name": "A", "rows": 3, "cols": 2}, {"name": "B", "rows": 2, "cols": 3}],
            "action": "identity",
        },
    ),
]


def test_the_transpose_suffix_is_harmless_on_gradient_calls(ctx: ToolContext) -> None:
    """`syntax:transpose_notation` is the inverse of `matrix.transpose_notation.read_transpose`. The PR-tier
    benchmark has no gradient reference call (the gradient cases are in the held-out suites, which are not
    part of it), so the operator is run here on gradient and identity calls of its own, each corrupted call through the
    engine: the verified result must be the clean call's."""
    only = {"syntax:transpose_notation": OPERATORS["syntax:transpose_notation"]}
    report = run_corruptions(ctx, operators=only, refs=_GRADIENTS, per_pair=None)
    assert report["applied"] == 4 and report["defects"] == []
    assert report["totals"][DIFFERENT] == 0 and report["totals"][UNTYPED] == 0
    assert report["totals"][SAME] == 4


_MATRIX_SPELLINGS = [
    *_GRADIENTS,
    Reference(
        "gradient-logdet-and-trace",
        "matrix_calculus",
        {
            "latex": "logdet(Sigma) + tr(inv(Sigma)*S)",
            "matrices": [
                {"name": "Sigma", "rows": 3, "symmetric": True, "positive_definite": True},
                {"name": "S", "rows": 3, "symmetric": True},
            ],
            "action": "gradient",
            "variable": "Sigma",
        },
    ),
    Reference(
        "identity-inverse-and-eye",
        "matrix_calculus",
        {
            "latex": "inv(A)*A = eye(3)",
            "matrices": [{"name": "A", "rows": 3}],
            "invertible": ["A"],
            "action": "identity",
        },
    ),
    Reference(
        "identity-two-square-sizes",
        "matrix_calculus",
        {
            "latex": "A*eye(3) = A",
            "matrices": [{"name": "A", "rows": 3}, {"name": "Q", "rows": 2}],
            "action": "identity",
        },
    ),
]


def test_the_matrix_spellings_are_harmless_on_gradient_and_identity_calls(ctx: ToolContext) -> None:
    """`syntax:matrix_latex`, `syntax:transpose_attribute` and `syntax:identity_symbol` are the inverses of the
    closed readings of `matrix.input_reading` (LaTeX for declared names, `X.T`, `I` for `eye(n)`). Each corrupted
    call must give the clean call's verified result or a typed refusal; a changed result or an untyped failure
    is a defect."""
    names = ("syntax:matrix_latex", "syntax:transpose_attribute", "syntax:identity_symbol")
    only = {name: OPERATORS[name] for name in names}
    report = run_corruptions(ctx, operators=only, refs=_MATRIX_SPELLINGS, per_pair=None)
    assert report["defects"] == []
    assert report["totals"][DIFFERENT] == 0 and report["totals"][UNTYPED] == 0
    for name in names:
        assert sum(report["by_operator"][name].values()) >= 2, name
    assert report["totals"][SAME] >= 6


def test_an_engine_that_answers_nothing_is_a_defect_not_a_full_score() -> None:
    # Two calls that both time out have the same status: before, a dead engine recovered 100%.
    dead = ToolContext(
        engine=Engine(Limits(timeout_seconds=0.001, max_concurrency=1)), kb=KnowledgeBase.load()
    )
    one = run_corruptions(
        dead,
        full=True,
        operators={"transport:code_fence": OPERATORS["transport:code_fence"]},
        refs=[_SIMPLIFY],
    )
    assert [d["outcome"] for d in one["defects"]] == [corruption.CLEAN_FAILED]
    assert one["applied"] == 0 and one["not_comparable"] == 1
    assert "were not compared" in corruption.markdown(one)


def test_the_shards_are_disjoint_and_cover_every_reference_call() -> None:
    whole = corruption.references()
    parts = [corruption.shard(whole, i, 3) for i in (1, 2, 3)]
    assert sorted((r.tool, r.case) for p in parts for r in p) == [(r.tool, r.case) for r in whole]
    assert max(map(len, parts)) - min(map(len, parts)) <= 1
    with pytest.raises(ValueError, match="between 1 and 3"):
        corruption.shard(whole, 4, 3)
