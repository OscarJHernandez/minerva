"""A call the matrix reader cannot read says which one and how to write it (QA after PR 311: `matrix_calculus`
answered a bare "unsupported function call" and the model never got the step checked)."""

from __future__ import annotations

import pytest
from minerva_engine.matrix import mexpr

CTX = mexpr.Context({"A": (3, 3), "B": (3, 3), "x": (3, 1)})


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("x.dot(A*x)", "transpose(x)*y"),
        ("A.trace()", "write tr(A)"),
        ("np.trace(A)", "write tr(A)"),
        ("tr(A, B)", "tr(A*B)"),
        ("inv(A, B)", "inv(A*B)"),
        ("trace(A)", "tr(A), det(A)"),
        ("diag(x)", "unsupported function 'diag'"),
        ("f(x, A)", "f(...) with 2 arguments"),
    ],
)
def test_the_message_names_the_call_and_the_spelling_that_is_read(text: str, expected: str) -> None:
    with pytest.raises(mexpr.MatrixExprError) as info:
        mexpr.parse(text, CTX)
    message = str(info.value)
    assert expected in message
    assert message != "unsupported function call"


def test_a_supported_call_still_reads() -> None:
    assert mexpr.parse("tr(A*B) + transpose(x)*A*x", CTX) is not None
