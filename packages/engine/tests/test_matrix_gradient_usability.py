"""The gradient actions, in the spellings a model writes: `m^T*A*m`, a scale factor `beta` in a product,
scalar assumptions, LaTeX and definition lists. Every accepted call is verified by the central difference of
the original function (`status ok`); every wrong twin is still refused."""

import pytest
from minerva_engine import Engine, ExpressionInput, Status
from minerva_engine.matrix import MatrixCalculusInput, MatrixDecl
from minerva_engine.matrix import mexpr as mx
from minerva_engine.matrix.transpose_notation import read_transpose
from minerva_engine.notation.models import NormalizationKind


def M(name, rows, cols=None, **flags):
    return {"name": name, "rows": rows, "cols": cols or rows, **flags}


A, m, x = M("A", 3), M("m", 3, 1), M("x", 3, 1)
X23, X32 = M("X", 2, 3), M("X", 3, 2)


@pytest.fixture(scope="module")
def run(engine: Engine):
    def go(expr, mats, var, fmt="text", assumptions=None, candidate=None, **kw):
        return engine.matrix_calculus(
            MatrixCalculusInput(
                expression=ExpressionInput(input=expr, format=fmt, assumptions=assumptions or {}),
                matrices=[MatrixDecl(**d) for d in mats],
                variable=var,
                action="gradient",
                candidate=candidate,
                **kw,
            )
        )

    return go


# ---------------------------------------------------------------------------------- 1: ^T


@pytest.mark.parametrize("spelling", ["m^T", "m^{T}", r"m^\top", r"m^{\top}", r"m^\intercal"])
def test_a_transpose_suffix_on_a_declared_vector_is_read_visibly(run, spelling) -> None:
    r = run(f"{spelling}*A*m", [A, m], "m")
    assert r.status is Status.OK
    assert r.result_text == "A*m + transpose(A)*m"  # verified by the central difference
    assert r.reading is not None
    (note,) = r.reading.normalizations
    assert note.kind is NormalizationKind.TRANSPOSE_NOTATION
    assert note.source == spelling and note.target == "transpose(m)"


def test_the_sessions_own_calls_run_and_are_verified(run) -> None:
    quadratic = run("(x - m)^T*A*(x - m)", [A, m, x], "m")
    assert quadratic.status is Status.OK
    assert quadratic.reading is not None
    assert quadratic.reading.normalizations[0].target == "transpose(x - m)"
    gram = run("tr(X^T*X)", [X32], "X")
    assert gram.status is Status.OK and gram.result_text == "2*X"
    # the same function written with transpose(...) has the same verified gradient
    same = run("transpose(x - m)*A*(x - m)", [A, m, x], "m")
    assert same.result_text == quadratic.result_text and same.reading is None


def test_an_inverse_written_as_a_braced_power_is_read(run) -> None:
    """`A^{-1}` parses as Python (a power with a set) and was refused as "unsupported syntax: Set"."""
    spd = M("A", 3, positive_definite=True)
    braced = run("x^T*A^{-1}*x", [spd, x], "x")
    plain = run("transpose(x)*inv(A)*x", [spd, x], "x")
    assert braced.status is Status.OK and braced.result_text == plain.result_text
    assert run("tr(A*{1,2})", [A], "A").status is not Status.OK  # a set is still no matrix


def test_nested_transposes_are_read_inner_first() -> None:
    text, notes = read_transpose("(A^T*B)^T", {"A", "B"})
    assert text == "transpose(transpose(A)*B)" and len(notes) == 2
    text, _ = read_transpose("inv(A)^T*b", {"A", "b"})
    assert text == "transpose(inv(A))*b"


@pytest.mark.parametrize(
    ("text", "matrices", "symbols"),
    [
        ("a^T", {"A"}, set()),  # a is not declared
        ("(a + b)^T", {"A"}, set()),  # a parenthesised expression of no matrix
        ("tr(A)^T", {"A"}, set()),  # a scalar
        ("det(A)^T", {"A"}, set()),
        ("A^2", {"A"}, set()),  # a real power
        ("A^TT", {"A"}, set()),  # not a spelling of the transpose
        ("A^T", {"A", "T"}, set()),  # T is a declared matrix: a power
        ("A^T", {"A"}, {"T"}),  # T carries assumptions: a symbol, a power
        ("2^T", {"A"}, set()),
    ],
)
def test_a_suffix_that_could_mean_something_else_is_left_alone(text, matrices, symbols) -> None:
    assert read_transpose(text, matrices, symbols) == (text, ())


def test_a_refused_transpose_says_to_write_transpose(run) -> None:
    for text in ("a^T*A*a", "(a + b)^T", "tr(A)^T"):
        r = run(text, [A, m], "m")
        assert r.status is Status.PARSE_ERROR and "write transpose(m)" in r.message, text
    declared_t = run("m^T*A*m", [A, m, M("T", 3)], "m")  # T is a matrix: m^T is a matrix power
    assert declared_t.status is Status.PARSE_ERROR


def test_a_wrong_candidate_for_a_transpose_spelling_is_still_rejected(run) -> None:
    right = run("m^T*A*m", [A, m], "m", candidate={"result": "A*m + transpose(A)*m"})
    assert right.status is Status.OK
    wrong = run("m^T*A*m", [A, m], "m", candidate={"result": "A*m"})
    assert wrong.status is Status.NOT_VERIFIED
    off = run(
        "m^T*A*m", [A, m], "m", candidate={"result": "(A + transpose(A))*m*(1000001/1000000)"}
    )
    assert off.status is Status.NOT_VERIFIED


# ---------------------------------------------------------------------------------- 2: scalar factors


def test_a_declared_one_by_one_factor_scales_a_product(run) -> None:
    beta = M("beta", 1)
    r = run("-logdet(A + beta*transpose(X)*X)", [A, X23, beta], "A", invertible=["A"])
    assert r.status is Status.OK  # verified by the central difference of the original function
    # the same function with beta undeclared (a scalar symbol) has the same derivative
    scalar = run("-logdet(A + beta*transpose(X)*X)", [A, X23], "A", invertible=["A"])
    assert scalar.status is Status.OK
    inv = run("logdet(inv(A + beta*transpose(X)*X))", [A, X23, beta], "A", invertible=["A"])
    assert inv.status is Status.OK


def test_a_scale_factor_in_front_of_a_gram_matrix_is_checked_numerically(run) -> None:
    beta = M("beta", 1)
    right = "-transpose(inv(A + beta*transpose(X)*X))"
    mats = [A, X23, beta]
    ok = run(
        "-logdet(A + beta*transpose(X)*X)", mats, "A", invertible=["A"], candidate={"result": right}
    )
    assert ok.status is Status.OK
    for wrong in (
        "transpose(inv(A + beta*transpose(X)*X))",
        "-inv(A)",
        "-2*transpose(inv(A + beta*transpose(X)*X))",
    ):
        r = run(
            "-logdet(A + beta*transpose(X)*X)",
            mats,
            "A",
            invertible=["A"],
            candidate={"result": wrong},
        )
        assert r.status is Status.NOT_VERIFIED, wrong


def test_a_genuine_shape_mismatch_is_still_refused(run) -> None:
    beta = M("beta", 1)
    for text in ("beta*X*X", "beta*transpose(X)*transpose(X)"):
        r = run(text, [X23, beta], "beta")
        assert r.status is Status.PARSE_ERROR and "shapes" in r.message, text
    with pytest.raises(mx.MatrixExprError):
        mx.parse(
            "x*y", mx.Context({"x": (3, 1), "y": (3, 1), "b": (1, 1)}, frozenset(), frozenset())
        )


def test_an_ambiguous_grouping_is_still_refused() -> None:
    ctx = mx.Context({"b": (1, 1), "c": (1, 1), "X": (2, 3), "Y": (2, 3)}, frozenset(), frozenset())
    with pytest.raises(mx.MatrixExprError):
        mx.parse("X*b*Y", ctx)  # a 1x1 between two non-conformable factors: no grouping fits at all


# ---------------------------------------------------------------------------------- 3: scalar assumptions


def test_an_undeclared_symbol_with_scalar_assumptions_is_a_scalar(run) -> None:
    r = run(
        "-logdet(A + beta*transpose(X)*X)",
        [A, X23],
        "A",
        invertible=["A"],
        assumptions={"beta": ["positive"]},
    )
    assert r.status is Status.OK


def test_a_declared_matrix_cannot_carry_scalar_assumptions_and_the_message_names_the_fix(
    run,
) -> None:
    r = run(
        "-logdet(A + beta*transpose(X)*X)",
        [A, X23, M("beta", 1)],
        "A",
        invertible=["A"],
        assumptions={"beta": ["positive"]},
    )
    assert r.status is Status.PARSE_ERROR
    assert "remove it from `matrices`" in r.message and "1x1 matrix" in r.message


# ---------------------------------------------------------------------------------- 4: LaTeX, definitions


def test_latex_is_refused_with_the_plain_text_form(run) -> None:
    r = run(r"\log\det(\Sigma)", [M("Sigma", 3)], "Sigma", fmt="latex", invertible=["Sigma"])
    assert r.status is Status.UNSUPPORTED
    assert "plain-text syntax only" in r.message and "logdet(Sigma)" in r.message
    q = run(r"\operatorname{tr}\left(A^{-1}B\right)", [A, M("B", 3)], "A", fmt="latex")
    assert (
        q.status is Status.UNSUPPORTED and "tr(A^(-1)B)" not in q.message
    )  # no half-converted hint


def test_a_latex_spelling_in_the_text_field_names_the_plain_text_syntax(run) -> None:
    r = run(r"\sin(2)\log\det(\Sigma)", [M("Sigma", 3)], "Sigma", invertible=["Sigma"])
    assert (
        r.status is Status.PARSE_ERROR and "plain-text syntax only" in r.message
    )  # \sin: outside the closed rules


@pytest.mark.parametrize("fmt", ["latex", "text"])
def test_a_definition_list_is_refused(run, fmt) -> None:
    text = r"\Sigma = A^{-1}, m = x" if fmt == "latex" else "Sigma = inv(A), m = x"
    r = run(text, [M("Sigma", 3)], "Sigma", fmt=fmt, invertible=["Sigma"])
    assert r.status is Status.PARSE_ERROR
    assert r.message.startswith("send one expression")
    assert "define Sigma and m as matrices" in r.message
    one = run("Sigma = A", [M("Sigma", 3)], "Sigma", fmt=fmt)
    assert "define Sigma as a matrix" in one.message
