"""`matrix_calculus` as a tutoring session meets it: identities, declarations between calls, scalar assumptions.

Each test is a failure of the machine-learning tutoring benchmark, reproduced with an input written for it.
"""

from typing import Any

import pytest
from minerva_api.agent.arguments import repair_arguments
from minerva_api.agent.tools import TOOLS, ToolContext, execute
from minerva_engine import Engine
from minerva_engine.testing import budget_limits
from minerva_knowledge import KnowledgeBase

MATRIX = TOOLS["matrix_calculus"].args_model


@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return ToolContext(engine=Engine(budget_limits(max_concurrency=2)), kb=KnowledgeBase.load())


def sized(name: str, rows: int, cols: int | None = None, **flags: Any) -> dict[str, Any]:
    return {"name": name, "rows": rows, "cols": cols or rows, **flags}


def identity(text: str, matrices: list[dict[str, Any]], **extra: Any) -> dict[str, Any]:
    return {"latex": text, "matrices": matrices, "action": "identity", **extra}


# ----------------------------------------------------------------------- inverses were read as letters


def test_inv_is_refused_in_simplify_instead_of_being_read_as_the_letters_i_n_v(ctx) -> None:
    out = execute(
        "matrix_calculus",
        {"latex": "inv(Q)*Q", "matrices": [sized("Q", 2)], "action": "simplify"},
        ctx,
    )
    assert out.status == "unsupported" and out.reason_code == "matrix_function_unsupported"
    assert "action identity" in out.for_model and "diagnostic:" in out.for_model
    assert "i n v" not in out.for_model


def test_the_kalman_gain_identity_is_checked_with_inverses_and_transposes(ctx) -> None:
    matrices = [sized("Q", 2), sized("H", 1, 2), sized("R", 1)]
    gain = (
        "Q*transpose(H)*inv(H*Q*transpose(H) + R) = "
        "inv(inv(Q) + transpose(H)*inv(R)*H)*transpose(H)*inv(R)"
    )
    ok = execute("matrix_calculus", identity(gain, matrices, invertible=["Q", "R"]), ctx)
    assert ok.status == "ok"
    assert "evaluated=NO" in ok.for_model and "checks, not a proof" in ok.for_model
    wrong = execute(
        "matrix_calculus",
        identity(
            gain.replace("transpose(H)*inv(R)", "transpose(H)*R"), matrices, invertible=["Q", "R"]
        ),
        ctx,
    )
    assert wrong.status == "not_verified" and "not an identity" in wrong.for_model
    assert wrong.card.data["result"]["equation_latex"] is None


def test_an_identity_result_is_never_a_verified_formula_of_the_reply(ctx) -> None:
    wrong = execute(
        "matrix_calculus",
        identity("A*B = B*A", [sized("A", 3), sized("B", 3)]),
        ctx,
    )
    assert wrong.status == "not_verified"
    assert wrong.known_latex == []


def test_evaluate_rectangular_spinor_contraction_and_wrong_sign_twin(ctx: ToolContext) -> None:
    def contract(lower: str) -> dict[str, Any]:
        out = execute(
            "matrix_calculus",
            {
                "action": "evaluate",
                "latex": r"\frac{1}{\sqrt{2}} H P",
                "matrices": [
                    {"name": "H", "entries": [["-3", "3", lower, "-1"]]},
                    {"name": "P", "entries": [["3"], ["0"], ["1"], ["0"]]},
                ],
            },
            ctx,
        )
        assert out.status == "ok", out.for_model
        assert out.evidence is not None and out.evidence.accepted
        result: dict[str, Any] = out.card.data["result"]
        return result

    correct = contract("1")
    wrong = contract("-1")
    assert correct["result_entries"] == [["-4*sqrt(2)"]]
    assert wrong["result_entries"] == [["-5*sqrt(2)"]]
    for result in (correct, wrong):
        assert result["method"] == "evaluate_explicit"
        assert result["verification"]["passed"]
        assert "ordered matrix arithmetic" in result["verification"]["method"]
        assert result["verification"]["symbolic_zero"] is None


def test_real_identity_transpose_does_not_infer_a_complex_adjoint(ctx: ToolContext) -> None:
    out = execute(
        "matrix_calculus",
        identity(
            "transpose(A)*A = R",
            [
                {"name": "A", "entries": [[r"1+\imaginaryI"], [r"2-\imaginaryI"]]},
                {"name": "R", "entries": [["7"]]},
            ],
        ),
        ctx,
    )
    assert out.status == "unsupported"
    assert "works over the real numbers" in out.for_model
    assert out.card.data["result"]["equation_latex"] is None


# ----------------------------------------------------------------------- declarations between calls


def test_a_matrix_declared_earlier_but_not_in_this_call_is_refused_with_the_fix() -> None:
    ctx = ToolContext(
        engine=Engine(budget_limits(max_concurrency=2)),
        kb=KnowledgeBase.load(),
        matrices=frozenset({"S_B", "S_W"}),
    )
    out = execute(
        "matrix_calculus",
        {
            "latex": "transpose(w)*S_B*w",
            "matrices": [sized("w", 3, 1)],
            "action": "gradient",
            "variable": "w",
        },
        ctx,
    )
    assert out.status == "error" and out.reason_code == "undeclared_matrix_name"
    assert "S_B" in out.for_model and "diagnostic:" in out.for_model
    redeclared = execute(
        "matrix_calculus",
        {
            "latex": "transpose(w)*S_B*w",
            "matrices": [sized("w", 3, 1), sized("S_B", 3, symmetric=True)],
            "action": "gradient",
            "variable": "w",
        },
        ctx,
    )
    assert redeclared.status == "ok" and "result=$2 S_B w$" in redeclared.for_model


def test_the_numeric_evaluator_refusal_points_to_the_identity_check() -> None:
    ctx = ToolContext(
        engine=Engine(budget_limits(max_concurrency=2)),
        kb=KnowledgeBase.load(),
        matrices=frozenset({"Q", "H"}),
    )
    out = execute(
        "evaluate_numeric",
        {"action": "evaluate", "latex": "Q*H - H*Q", "values": {"Q": "2", "H": "1"}},
        ctx,
    )
    assert out.status == "error"
    assert "matrix_calculus" in out.for_model and "identity" in out.for_model


# ----------------------------------------------------------------------- scalar assumptions on matrices


def test_real_said_of_a_declared_matrix_is_dropped_where_the_action_is_real_already() -> None:
    arguments = {
        "latex": "transpose(y - X*w)*(y - X*w)",
        "action": "gradient",
        "variable": "w",
        "matrices": [sized("X", 3, 2), sized("y", 3, 1), sized("w", 2, 1)],
        "assumptions": {"X": ["real"], "w": ["real"], "lam": ["positive"]},
    }
    repaired, notes = repair_arguments(MATRIX, arguments)
    assert repaired["assumptions"] == {"lam": ["positive"]}
    assert notes and "already the case" in notes[0].note


def test_positive_said_of_a_declared_matrix_is_not_repaired_and_is_refused_with_the_fix(
    ctx,
) -> None:
    arguments = {
        "latex": "-1/2*(logdet(S) + tr(inv(S)*B))",
        "action": "gradient",
        "variable": "S",
        "matrices": [sized("S", 2, positive_definite=True), sized("B", 2, positive_definite=True)],
        "assumptions": {"S": ["positive"]},
    }
    repaired, _ = repair_arguments(MATRIX, arguments)
    assert repaired["assumptions"] == {"S": ["positive"]}
    out = execute("matrix_calculus", repaired, ctx)
    assert out.status == "parse_error" and "drop the assumption" in out.for_model


def test_real_is_kept_for_an_action_over_the_complex_numbers() -> None:
    arguments = {
        "latex": "A B",
        "action": "simplify",
        "matrices": [sized("A", 2), sized("B", 2)],
        "assumptions": {"A": ["real"]},
    }
    repaired, notes = repair_arguments(MATRIX, arguments)
    assert repaired["assumptions"] == {"A": ["real"]} and notes == ()


# ----------------------------------------------------------------------- gradients: names and an intercept


def test_the_ridge_gradient_with_an_unpenalised_intercept_and_a_lambda_that_is_a_name(ctx) -> None:
    """`lambda` is a Python keyword; the penalty matrix D leaves the intercept (its first weight) out."""
    out = execute(
        "matrix_calculus",
        {
            "latex": "transpose(y - X*w)*(y - X*w) + lambda*transpose(w)*D*w",
            "action": "gradient",
            "variable": "w",
            "matrices": [
                sized("X", 4, 3),
                sized("y", 4, 1),
                sized("w", 3, 1),
                {"name": "D", "entries": [["0", "0", "0"], ["0", "1", "0"], ["0", "0", "1"]]},
            ],
            "assumptions": {"X": ["real"], "lambda": ["positive"]},
        },
        ctx,
    )
    assert (
        out.status == "parse_error"
    )  # without the loop's repair `X: real` is still refused, with the fix


def test_the_ridge_gradient_after_the_loop_repairs_the_assumption(ctx) -> None:
    arguments = {
        "latex": "transpose(y - X*w)*(y - X*w) + lambda*transpose(w)*D*w",
        "action": "gradient",
        "variable": "w",
        "matrices": [
            sized("X", 4, 3),
            sized("y", 4, 1),
            sized("w", 3, 1),
            {"name": "D", "entries": [["0", "0", "0"], ["0", "1", "0"], ["0", "0", "1"]]},
        ],
        "assumptions": {"X": ["real"], "lambda": ["positive"]},
    }
    repaired, _ = repair_arguments(MATRIX, arguments)
    out = execute("matrix_calculus", repaired, ctx)
    assert out.status == "ok", out.for_model
    assert "lambda" in out.for_model.replace("\\lambda", "lambda")
    wrong = execute(
        "matrix_calculus",
        {
            **repaired,
            "candidate": None,
            "latex": "transpose(y - X*w)*(y - X*w) + lambda*transpose(w)*w",
        },
        ctx,
    )
    assert wrong.status == "ok"
    assert wrong.for_model != out.for_model  # the penalty on the intercept changes the gradient


def test_a_product_written_without_a_star_is_refused_with_the_spelling_that_reads(ctx) -> None:
    out = execute(
        "matrix_calculus",
        {
            "latex": "w^T A w",
            "action": "gradient",
            "variable": "w",
            "matrices": [sized("w", 3, 1), sized("A", 3)],
        },
        ctx,
    )
    assert out.status == "parse_error"
    assert "transpose(w)*A*w" in out.for_model


# ----------------------------------------------------------------------- definitions and the larger limit


def test_the_conditioning_identity_with_definitions_is_checked_through_the_tool(ctx) -> None:
    mats = [
        sized("W_h", 2, 3),
        sized("W_v", 4, 3),
        sized("Sigma_0", 3, positive_definite=True),
        sized("Psi_h", 2, positive_definite=True),
        sized("Psi_v", 4, positive_definite=True),
    ]
    defs = {
        "Sigma_hh": "W_h*Sigma_0*W_h^T + Psi_h",
        "Sigma_hv": "W_h*Sigma_0*W_v^T",
        "Sigma_vh": "W_v*Sigma_0*W_h^T",
        "Sigma_vv": "W_v*Sigma_0*W_v^T + Psi_v",
    }
    text = (
        "W_h*Sigma_0*W_h^T + Psi_h - W_h*Sigma_0*W_v^T*inv(W_v*Sigma_0*W_v^T + Psi_v)*W_v*Sigma_0*W_h^T"
        " = Sigma_hh - Sigma_hv*inv(Sigma_vv)*Sigma_vh"
    )
    ok = execute("matrix_calculus", identity(text, mats, definitions=defs), ctx)
    assert ok.status == "ok" and "definition: Sigma_hv := " in ok.for_model
    wrong = execute(
        "matrix_calculus",
        identity(text.replace("inv(Sigma_vv)", "Sigma_vv"), mats, definitions=defs),
        ctx,
    )
    assert wrong.status != "ok"


def test_thirteen_matrices_are_refused_with_the_limit_in_the_reason(ctx) -> None:
    mats = [sized(f"A{i}", 2) for i in range(13)]
    out = execute("matrix_calculus", identity("A0 = A0", mats), ctx)
    assert out.status == "invalid_arguments" or out.reason_code is not None
    assert "12" in out.for_model
