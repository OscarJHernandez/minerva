"""`matrix_calculus` input fixes from the tutoring run: scalar log/exp/sqrt, LaTeX spellings of scalar groups,
bold declared names, and clearer refusals. Each acceptance has a wrong twin that must be rejected."""

import pytest
from minerva_engine import Engine, ExpressionInput, Status
from minerva_engine.matrix import MatrixCalculusInput, MatrixDecl


def M(name: str, rows: int, cols: int | None = None, **flags):
    return {"name": name, "rows": rows, "cols": cols or rows, **flags}


@pytest.fixture(scope="module")
def check(engine: Engine):
    def go(text, mats, *, action="identity", fmt="text", assumptions=None, **kw):
        return engine.matrix_calculus(
            MatrixCalculusInput(
                expression=ExpressionInput(input=text, format=fmt, assumptions=assumptions or {}),
                matrices=[MatrixDecl(**m) for m in mats],
                action=action,
                **kw,
            )
        )

    return go


S = [M("S", 2, positive_definite=True, symmetric=True)]
K = {"k": ["positive"]}


# ------------------------------------------------------------------------ scalar log, ln, exp, sqrt


def test_logdet_of_a_scaled_matrix_with_scalar_log_holds(check) -> None:
    r = check("logdet(k*S) = logdet(S) + 2*log(k)", S, assumptions=K)
    assert r.status is Status.OK and r.verification is not None and r.verification.passed
    r = check("logdet(k*S) = logdet(S) + 2*ln(k)", S, assumptions=K)
    assert r.status is Status.OK


@pytest.mark.parametrize(
    "wrong",
    [
        "logdet(k*S) = logdet(S) + log(k)",
        "logdet(k*S) = logdet(S) + 3*log(k)",
        "logdet(k*S) = logdet(S) + 2*log(k) + 1/1000000",
    ],
)
def test_wrong_log_twins_fail(check, wrong) -> None:
    r = check(wrong, S, assumptions=K)
    assert r.status is Status.NOT_VERIFIED and r.reason == "not_an_identity"


def test_exp_and_sqrt_of_scalars_in_an_identity(check) -> None:
    assert check("exp(log(k)) = k", S, assumptions=K).status is Status.OK
    assert check("sqrt(k)*sqrt(k) = k", S, assumptions=K).status is Status.OK
    assert check("sqrt(k)*sqrt(k) = k + 1", S, assumptions=K).status is Status.NOT_VERIFIED


def test_log_of_a_value_that_can_be_negative_is_skipped_never_agreement(check) -> None:
    # k has no sign: half the sampled points have log(k) outside the real domain and are skipped,
    # the rest decide, and a wrong statement is still rejected
    r = check("exp(log(k)) = k + 1", S, assumptions={"k": ["real"]})
    assert r.status is Status.NOT_VERIFIED
    # always negative: no usable point at all, so nothing is claimed
    r = check("exp(log(k)) = k", S, assumptions={"k": ["negative"]})
    assert r.status is Status.NOT_VERIFIED and r.reason == "too_few_points"


def test_log_of_a_matrix_is_refused_with_a_message(check) -> None:
    r = check("log(S) = log(S)", S)
    assert r.status is Status.PARSE_ERROR
    assert "2x2" in (r.message or "") and "logdet" in (r.message or "")


def test_log_of_a_one_by_one_expression(check) -> None:
    mats = [M("x", 2, 1), M("S", 2, positive_definite=True, symmetric=True)]
    r = check("log(transpose(x)*S*x) = log(transpose(x)*S*x)", mats)
    assert r.status in {Status.OK, Status.NOT_VERIFIED}  # x^T S x > 0 for x != 0 (sampled)
    r = check("exp(log(transpose(x)*S*x)) = transpose(x)*S*x", mats)
    assert r.status is Status.OK


# the softmax log-likelihood of ch08_problem_004 in a smaller form: two classes, one feature
SOFTMAX = (
    "y1*log(exp(w_11*x_1)/(exp(w_11*x_1)+exp(w_21*x_1)))"
    "+ y2*log(exp(w_21*x_1)/(exp(w_11*x_1)+exp(w_21*x_1)))"
)


def test_hessian_of_the_softmax_log_likelihood_runs_and_is_verified(check) -> None:
    mats = [M("w_11", 1), M("w_21", 1)]
    r = check(SOFTMAX, mats, action="hessian", variable="w_11")
    assert r.status is Status.OK, r.message
    assert r.verification is not None and r.verification.passed
    g = check(SOFTMAX, mats, action="gradient", variable="w_11")
    assert g.status is Status.OK and g.verification is not None and g.verification.passed


def test_the_full_ch08_hessian_with_undeclared_scalar_weights(check) -> None:
    e = lambda a, b: f"exp(w_{a}1*x_1+w_{a}2*x_2)"  # noqa: E731
    den = f"({e(1, 0)}+{e(2, 0)}+{e(3, 0)})"
    text = "+".join(f"y_{i}*log({e(i, 0)}/{den})" for i in (1, 2, 3))
    r = check(text, [M("w_11", 1), M("w_21", 1)], action="hessian", variable="w_11")
    assert r.status is Status.OK, r.message
    assert r.verification is not None and r.verification.passed


def test_gradient_of_log_of_a_quadratic_form_checks_against_finite_differences(check) -> None:
    mats = [M("x", 2, 1), M("S", 2, positive_definite=True, symmetric=True)]
    r = check("log(transpose(x)*S*x)", mats, action="gradient", variable="x")
    assert r.status is Status.OK and r.verification is not None and r.verification.passed
    r = check("sqrt(transpose(x)*S*x)", mats, action="gradient", variable="x")
    assert r.status is Status.OK and r.verification is not None and r.verification.passed


# ------------------------------------------------------------------------ LaTeX spellings of scalar groups


def test_operatorname_inv_with_frac_in_latex_reads_and_holds(check) -> None:
    r = check(r"\operatorname{inv}(k S) = \frac{1}{k}\operatorname{inv}(S)", S, assumptions=K)
    assert r.status is Status.OK, r.message
    assert r.reading is not None and r.reading.normalizations[0].kind.value == "matrix_latex"
    wrong = check(r"\operatorname{inv}(k S) = k\operatorname{inv}(S)", S, assumptions=K)
    assert wrong.status is Status.NOT_VERIFIED and wrong.reason == "not_an_identity"
    wrong2 = check(r"\operatorname{inv}(k S) = \frac{2}{k}\operatorname{inv}(S)", S, assumptions=K)
    assert wrong2.status is Status.NOT_VERIFIED


def test_log_det_in_latex_with_scalar_log(check) -> None:
    r = check(r"\log\det(k S) = \log\det(S) + 2\log(k)", S, assumptions=K)
    assert r.status is Status.OK, r.message
    w = check(r"\log\det(k S) = \log\det(S) + \log(k)", S, assumptions=K)
    assert w.status is Status.NOT_VERIFIED


def test_latex_hessian_with_exponentialE_and_log_left_reads(check) -> None:
    latex = (
        r"y_1\log\left(\frac{\exponentialE^{w_{11}x_1+w_{12}x_2}}"
        r"{\exponentialE^{w_{11}x_1+w_{12}x_2}+\exponentialE^{w_{21}x_1+w_{22}x_2}}\right)"
        r"+y_2\log\left(\frac{\exponentialE^{w_{21}x_1+w_{22}x_2}}"
        r"{\exponentialE^{w_{11}x_1+w_{12}x_2}+\exponentialE^{w_{21}x_1+w_{22}x_2}}\right)"
    )
    r = check(latex, [M("w_11", 1), M("w_21", 1)], action="hessian", variable="w_11")
    assert r.status is Status.OK, r.message
    assert r.verification is not None and r.verification.passed
    assert r.reading is not None


def test_unknown_latex_is_still_refused_with_the_plain_text_hint(check) -> None:
    r = check(r"\sin(k) S = S", S, assumptions=K)
    assert r.status is Status.PARSE_ERROR and "plain-text" in (r.message or "")
    r = check(r"\frac{S}{S} = S", S)  # a matrix denominator is never read
    assert r.status is Status.PARSE_ERROR


# ------------------------------------------------------------------------ bold declared names


BOLD = [
    {"name": "\\boldsymbol\\Lambda", "rows": 3, "symmetric": True},
    {"name": "\\mathbf{x}", "rows": 3, "cols": 1},
]


def test_bold_declared_names_are_read_as_the_declared_matrices(check) -> None:
    r = check(
        r"\operatorname{tr}(\boldsymbol\Lambda\,\mathbf{x}\mathbf{x}^T) = \mathbf{x}^T\boldsymbol\Lambda\mathbf{x}",
        BOLD,
    )
    assert r.status is Status.OK, r.message
    assert r.verification is not None and r.verification.passed
    assert r.reading is not None and any("Lambda" in n.target for n in r.reading.normalizations)


def test_bold_wrong_twin_fails(check) -> None:
    r = check(
        r"\operatorname{tr}(\boldsymbol\Lambda\,\mathbf{x}\mathbf{x}^T) = \mathbf{x}^T\mathbf{x}\operatorname{tr}(\boldsymbol\Lambda)",
        BOLD,
    )
    assert r.status is Status.NOT_VERIFIED and r.reason == "not_an_identity"


def test_the_plain_text_form_of_the_same_identity(check) -> None:
    mats = [M("Lambda", 3, symmetric=True), M("x", 3, 1)]
    ok = check("tr(Lambda*x*transpose(x)) = transpose(x)*Lambda*x", mats)
    assert ok.status is Status.OK
    bad = check("tr(Lambda*x*transpose(x)) = transpose(x)*x*tr(Lambda)", mats)
    assert bad.status is Status.NOT_VERIFIED


def test_a_bold_name_that_is_not_declared_is_not_read(check) -> None:
    r = check(r"\mathbf{z}^T S = S", S)
    assert r.status is Status.PARSE_ERROR


# ------------------------------------------------------------------------ shapes in a refused sum, structure hint


WOOD = [M("W", 2, 1), {"name": "Psi", "rows": 2, "cols": 2, "positive_definite": True}]


def test_a_scalar_plus_a_matrix_names_the_shapes(check) -> None:
    r = check("inv(eye(2) + transpose(W)*inv(Psi)*W) = inv(eye(2))", WOOD)
    assert r.status is Status.PARSE_ERROR
    msg = r.message or ""
    assert "2x2" in msg and "scalar" in msg and "eye(2)" in msg


def test_a_group_with_a_minus_one_power_reads_as_the_inverse(check) -> None:
    mats = [M("A", 2, symmetric=True), M("B", 2, symmetric=True)]
    r = check("(A + B)^-1 = inv(A + B)", mats, invertible=["A", "B"])
    assert r.status is Status.OK, r.message


def test_gradient_structure_refusal_suggests_symmetric_invertible(check) -> None:
    mats = [
        M("W", 3, 2),
        M("z", 2, 1),
        M("x", 3, 1),
        {"name": "Psi", "rows": 3, "cols": 3, "structure": "diagonal"},
    ]
    r = check("transpose(x - W*z)*inv(Psi)*(x - W*z)", mats, action="gradient", variable="W")
    assert r.status is Status.PARSE_ERROR
    assert "symmetric" in (r.message or "") and "invertible" in (r.message or "")
