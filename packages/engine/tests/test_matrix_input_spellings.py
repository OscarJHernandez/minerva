"""The spellings a tutoring QA run sent to the plain-text matrix actions, one test per failure kind.

Each input is written for the test (not copied from a transcript). A spelling is read only by a closed rule and
shown as a `Normalization`; every other spelling keeps its typed refusal; and each acceptance has a wrong twin that
must not be read (a scalar power as an inverse, an `I` whose size is not forced, a component reading).
"""

from __future__ import annotations

import pytest
from minerva_engine import Engine, ExpressionInput, Status
from minerva_engine.matrix import MatrixCalculusInput, MatrixDecl
from minerva_engine.matrix.input_reading import read_matrix_text
from minerva_engine.notation.models import InputCode, NormalizationKind


def M(name: str, rows: int, cols: int | None = None, **flags):
    return {"name": name, "rows": rows, "cols": cols or rows, **flags}


@pytest.fixture(scope="module")
def run(engine: Engine):
    def go(text, mats, *, action="identity", var=None, assumptions=None, **kw):
        return engine.matrix_calculus(
            MatrixCalculusInput(
                expression=ExpressionInput(
                    input=text, format="text", assumptions=assumptions or {}
                ),
                matrices=[MatrixDecl(**m) for m in mats],
                action=action,
                variable=var,
                **kw,
            )
        )

    return go


def kinds(result) -> list[NormalizationKind]:
    return [n.kind for n in (result.reading.normalizations if result.reading else [])]


# ------------------------------------------------------------------------------ 1: LaTeX for declared names


def test_latex_for_declared_names_is_read_shown_and_verified(run) -> None:
    mats = [M("Sigma_XX", 3, symmetric=True), M("Sigma_XY", 3, 1)]
    r = run(
        r"\Sigma_{XY}^T \Sigma_{XX}^{-1} = \left(\Sigma_{XX}^{-1}\Sigma_{XY}\right)^T",
        mats,
        invertible=["Sigma_XX"],
    )
    assert r.status is Status.OK and r.verification is not None and r.verification.passed
    assert kinds(r)[-1] is NormalizationKind.MATRIX_LATEX
    note = r.reading.normalizations[-1]  # type: ignore[union-attr]
    assert note.target == "transpose(Sigma_XY)*inv(Sigma_XX) = transpose(inv(Sigma_XX)*Sigma_XY)"


def test_the_latex_reading_does_not_change_the_mathematics(run) -> None:
    """Wrong twin: the same equation for a matrix that is not symmetric is still not an identity."""
    r = run(
        r"\Sigma_{XY}^T \Sigma_{XX}^{-1} = \left(\Sigma_{XX}^{-1}\Sigma_{XY}\right)^T",
        [M("Sigma_XX", 3), M("Sigma_XY", 3, 1)],
        invertible=["Sigma_XX"],
    )
    assert r.status is Status.NOT_VERIFIED and r.reason == "not_an_identity"


@pytest.mark.parametrize(
    ("latex", "plain"),
    [
        (r"\log\det\Sigma", "logdet(Sigma)"),
        (r"\log|\Sigma|", "logdet(Sigma)"),
        (r"x^\top A x", "transpose(x)*A*x"),
        (r"\operatorname{tr}(A B)", "tr(A*B)"),
        (r"\mathrm{tr}\left(A^{-1}\cdot B\right)", "tr(inv(A)* B)"),
        (r"\det A + \text{tr}(A)", "det(A) + tr(A)"),
    ],
)
def test_each_closed_latex_form_is_read(latex: str, plain: str) -> None:
    names = {"A", "B", "x", "Sigma"}
    text, notes = read_matrix_text(latex, names)
    assert text == plain
    assert notes[-1].kind is NormalizationKind.MATRIX_LATEX


def test_the_gradient_of_a_latex_spelling_is_the_gradient_of_the_plain_one(run) -> None:
    mats = [M("Sigma", 3, symmetric=True, positive_definite=True)]
    latex = run(r"\log\det\Sigma", mats, action="gradient", var="Sigma")
    plain = run("logdet(Sigma)", mats, action="gradient", var="Sigma")
    assert latex.status is Status.OK and plain.status is Status.OK
    assert latex.result_text == plain.result_text
    assert kinds(latex) == [NormalizationKind.MATRIX_LATEX] and plain.reading is None
    quad = run(r"x^\top A x", [M("A", 3), M("x", 3, 1)], action="gradient", var="x")
    assert quad.status is Status.OK and quad.result_text == (
        run("transpose(x)*A*x", [M("A", 3), M("x", 3, 1)], action="gradient", var="x").result_text
    )


def test_a_scalar_power_is_never_an_inverse() -> None:
    """Wrong twin: `s^{-1}` and `e^{-1}` stay powers (only a declared matrix, or a group that mentions one, is inverted)."""
    text, notes = read_matrix_text(r"s^{-1}*\operatorname{tr}(A) + e^{-1}", {"A"})
    assert text == "s^(-1)*tr(A) + e^(-1)" and "inv" not in text
    assert [n.kind for n in notes] == [NormalizationKind.MATRIX_LATEX]
    inverted, _ = read_matrix_text(r"\operatorname{tr}(A^{-1})", {"A"})
    assert inverted == "tr(inv(A))"


@pytest.mark.parametrize(
    "latex",
    [
        r"\sin(2)\operatorname{tr}(A)",  # \sin is not in the closed list
        r"\mathbf{z}^\top A x",  # a bold name that is not declared is not read
        r"\operatorname{tr}(A B^{2} C)",  # C is not declared: the product would read C as a scalar name
        r"\sum_i x_i",
        r"\log\det A B",  # which factor does \det take?
        "tr A B",
    ],
)
def test_anything_else_in_latex_keeps_the_refusal(run, latex: str) -> None:
    text, notes = read_matrix_text(latex, {"A", "B", "x"})
    if notes:  # the C case is read; the engine then refuses the undeclared C by name
        assert "C" in text
    else:
        assert text == latex
    r = run(latex, [M("A", 3), M("B", 3), M("x", 3, 1)], action="gradient", var="A")
    assert r.status is not Status.OK


def test_the_refusal_for_other_latex_is_unchanged(run) -> None:
    r = run(r"\sin(2)\log\det\Sigma", [M("Sigma", 3)], action="gradient", var="Sigma")
    assert r.status is Status.PARSE_ERROR and "plain-text syntax only" in r.message


# ------------------------------------------------------------------------------ 2: X.T and other attributes


def test_the_numpy_transpose_of_a_declared_matrix_is_read_shown_and_verified(run) -> None:
    mats = [M("A", 3), M("X", 2, 3)]
    r = run("inv(A + 2*X.T*X)*(2*X.T*X + A) = eye(3)", mats, invertible=["A"])
    assert kinds(r) == [NormalizationKind.TRANSPOSE_NOTATION] * 2  # one per X.T, each shown
    assert r.status in (Status.OK, Status.CONDITIONS_NOT_SATISFIED, Status.NOT_VERIFIED)
    g = run("x.T*A*x", [M("A", 3), M("x", 3, 1)], action="gradient", var="x")
    assert g.status is Status.OK and kinds(g) == [NormalizationKind.TRANSPOSE_NOTATION]
    assert (
        g.result_text
        == run(
            "transpose(x)*A*x", [M("A", 3), M("x", 3, 1)], action="gradient", var="x"
        ).result_text
    )


def test_a_wrong_dot_t_is_still_a_wrong_identity(run) -> None:
    """Wrong twin: `(A*B).T` is not `A.T*B.T` for these shapes (3x2 times 2x3): not an identity."""
    r = run("(A*B).T = A.T*B.T", [M("A", 3, 2), M("B", 2, 3)])
    assert r.status is Status.NOT_VERIFIED or r.status is Status.PARSE_ERROR
    ok = run("(A*B).T = B.T*A.T", [M("A", 3, 2), M("B", 2, 3)])
    assert ok.status is Status.OK


@pytest.mark.parametrize("text", ["A.shape = A", "A.I*A = eye(3)", "y.T*A = A"])
def test_any_other_attribute_is_refused_with_the_supported_spellings(run, text: str) -> None:
    r = run(text, [M("A", 3)])  # y is not declared, A.I and A.shape are not matrix syntax
    assert r.status is Status.PARSE_ERROR
    assert r.diagnostic is not None and r.diagnostic.code is InputCode.MATRIX_ATTRIBUTE_UNSUPPORTED
    assert "transpose(X)" in r.message and "inv(X)" in r.message


# ------------------------------------------------------------------------------ 3: I for the identity


def test_i_is_the_identity_only_when_one_declared_size_fits(run) -> None:
    mats = [M("A", 3), M("X", 2, 3)]  # the only square size is 3
    r = run("inv(A + X.T*X)*(A + X.T*X) = I", mats, invertible=["A"])
    assert kinds(r)[-1] is NormalizationKind.IDENTITY_SYMBOL
    last = r.reading.normalizations[-1]  # type: ignore[union-attr]
    assert (last.source, last.target) == ("I", "eye(3)")
    assert r.status in (Status.OK, Status.CONDITIONS_NOT_SATISFIED)


def test_i_is_repaired_where_the_other_size_cannot_read(run) -> None:
    """3x3 and 2x2 are declared, but `A*I` only reads for I = 3x3 (the product with eye(2) has no shape)."""
    r = run("A*I = A", [M("A", 3), M("Q", 2)])
    assert r.status is Status.OK
    assert [n.target for n in r.reading.normalizations] == ["eye(3)"]  # type: ignore[union-attr]


def test_i_is_never_guessed_when_two_sizes_fit(run) -> None:
    """Wrong twin: with 3x3 and 2x2 declared, `tr(I) = tr(I)` and `I*I = I` read for either size."""
    for text in ("I*I = I", "tr(I) = tr(I)"):
        r = run(text, [M("A", 3), M("Q", 2)])
        assert r.status is Status.PARSE_ERROR and r.reason == "identity_matrix_size", text
        assert r.diagnostic is not None and r.diagnostic.code is InputCode.IDENTITY_MATRIX_SIZE
        assert r.diagnostic.suggestions == ["eye(2)", "eye(3)"]
        assert "eye(n)" in r.message and "2 (Q)" in r.message and "3 (A)" in r.message


def test_i_with_no_square_matrix_declared_is_refused(run) -> None:
    r = run("X*I = X", [M("X", 2, 3)])
    assert r.status is Status.PARSE_ERROR and r.diagnostic is not None
    assert (
        r.diagnostic.code is InputCode.IDENTITY_MATRIX_SIZE
        and "no declared matrix is square" in r.message
    )


def test_a_declared_i_or_a_scalar_i_is_left_alone(run) -> None:
    declared = run("I*A = A", [M("A", 3), M("I", 3, structure="identity")])
    assert declared.status is Status.OK and declared.reading is None
    scalar = run("I*x = x", [M("x", 3, 1)], assumptions={"I": ["positive"]})
    assert scalar.status is Status.NOT_VERIFIED  # a scalar I, not the identity: x*I != x


def test_i_in_a_gradient_call_is_read_the_same_way(run) -> None:
    r = run("tr(A*(A + I))", [M("A", 3)], action="gradient", var="A")
    assert r.status is Status.OK and kinds(r) == [NormalizationKind.IDENTITY_SYMBOL]
    two = run("tr(I*I) + tr(A)", [M("A", 3), M("Q", 2)], action="gradient", var="A")
    assert two.status is Status.PARSE_ERROR and two.reason == "identity_matrix_size"


# ------------------------------------------------------------------------------ 4: index notation


@pytest.mark.parametrize(
    "text",
    [
        "transpose(x)*y = sum_i x_i*y_i",
        "transpose(x)*y = sum_i*x_i*y_i",
        "tr(L) = sum_j(L[j,j])",
        "tr(L) = L[0,0] + L[1,1] + L[2,2]",
        "tr(L) = L_ii",
    ],
)
def test_index_notation_is_refused_with_the_whole_matrix_spelling(run, text: str) -> None:
    r = run(text, [M("x", 3, 1), M("y", 3, 1), M("L", 3)])
    assert r.status is Status.PARSE_ERROR and r.reason == "index_notation"
    assert r.diagnostic is not None and r.diagnostic.code is InputCode.INDEX_NOTATION
    assert "transpose(x)*y" in r.message and "tr(L)" in r.message
    assert r.result_text is None


def test_a_declared_name_that_looks_indexed_is_not_index_notation(run) -> None:
    """Wrong twin: `x_i` is an ordinary name when the call declares it, and a scalar `a_i` is not a matrix index."""
    r = run("transpose(x_i)*x_i = tr(x_i*transpose(x_i))", [M("x_i", 3, 1)])
    assert r.status is Status.OK
    scalar = run("a_i*A = A*a_i", [M("A", 3)], assumptions={"a_i": ["real"]})
    assert scalar.diagnostic is None or scalar.diagnostic.code is not InputCode.INDEX_NOTATION


# ------------------------------------------------------------------------------ 5: declaring a vector, shapes


def test_an_undeclared_variable_says_how_to_declare_a_vector(run) -> None:
    r = run("transpose(x)*x", [M("x", 3, 1)], action="gradient", var="mu")
    assert r.status is Status.PARSE_ERROR and r.diagnostic is not None
    assert r.diagnostic.code is InputCode.UNDECLARED_MATRIX_NAME and r.diagnostic.symbols == ["mu"]
    assert (
        "n x 1 matrix" in r.message and '"cols": 1' in r.message and "declared here: x" in r.message
    )


def test_a_sum_of_different_shapes_names_the_shapes_and_the_vector_declaration(run) -> None:
    r = run("A + x", [M("A", 3), M("x", 3, 1)], action="gradient", var="A")
    assert r.status is Status.PARSE_ERROR and r.reason == "matrix_shapes_differ"
    assert "A is 3x3 and x is 3x1" in r.message and "cols 1" in r.message
    assert r.diagnostic is not None and r.diagnostic.code is InputCode.MATRIX_SHAPES_DIFFER
    same = run("A + B", [M("A", 3), M("B", 3)], action="gradient", var="A")
    assert same.diagnostic is None or same.diagnostic.code is not InputCode.MATRIX_SHAPES_DIFFER
