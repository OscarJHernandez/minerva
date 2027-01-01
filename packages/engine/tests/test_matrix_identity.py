"""`matrix_calculus` action `identity`: abstract matrices with inverses, transposes and declared structure.

Each test is a failure of the tutoring benchmark (matrix algebra that ML derivations need) with its own
minimal input, and every acceptance has a wrong twin that must be rejected.
"""

import pytest
from minerva_engine import Engine, ExpressionInput, Status
from minerva_engine.matrix import MatrixCalculusInput, MatrixDecl
from minerva_engine.notation.models import InputCode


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


WOODBURY = "inv(A + U*C*V) = inv(A) - inv(A)*U*inv(inv(C) + V*inv(A)*U)*V*inv(A)"
WOODBURY_MATRICES = [M("A", 3), M("U", 3, 2), M("C", 2), M("V", 2, 3)]


# ------------------------------------------------------------------------ Woodbury and its wrong twins


def test_the_woodbury_identity_holds_for_abstract_matrices_of_declared_sizes(check) -> None:
    r = check(WOODBURY, WOODBURY_MATRICES, invertible=["A", "C"])
    assert r.status is Status.OK and r.result_kind == "identity" and not r.evaluated
    assert r.verification is not None and r.verification.passed
    assert r.verification.symbolic_zero is None  # evidence, never a proof
    assert r.equation_latex is not None and "^{-1}" in r.equation_latex


@pytest.mark.parametrize(
    "wrong",
    [
        # a sign flipped
        "inv(A + U*C*V) = inv(A) + inv(A)*U*inv(inv(C) + V*inv(A)*U)*V*inv(A)",
        # the inner inverse missing
        "inv(A + U*C*V) = inv(A) - inv(A)*U*(inv(C) + V*inv(A)*U)*V*inv(A)",
        # the correction term cut short (the V A^-1 U part of the inner inverse dropped)
        "inv(A + U*C*V) = inv(A) - inv(A)*U*inv(C)*V*inv(A)",
    ],
)
def test_a_wrong_woodbury_is_rejected(check, wrong: str) -> None:
    r = check(wrong, WOODBURY_MATRICES, invertible=["A", "C"])
    assert r.status is Status.NOT_VERIFIED and r.reason == "not_an_identity"
    assert r.result_kind is None and r.equation_latex is None


def test_a_reordered_woodbury_product_is_rejected_when_every_matrix_is_square(check) -> None:
    square = [M("A", 3), M("U", 3), M("C", 3), M("V", 3)]
    assert check(WOODBURY, square, invertible=["A", "C"]).status is Status.OK
    reordered = WOODBURY.replace("inv(A)*U*inv(inv(C)", "U*inv(A)*inv(inv(C)")
    assert check(reordered, square, invertible=["A", "C"]).status is Status.NOT_VERIFIED
    swapped = WOODBURY.replace("V*inv(A)*U)", "U*inv(A)*V)")
    assert check(swapped, square, invertible=["A", "C"]).status is Status.NOT_VERIFIED


def test_the_sign_flipped_woodbury_is_a_confirmed_disagreement_not_a_parse_error(check) -> None:
    r = check(
        WOODBURY.replace("- inv(A)*U", "+ inv(A)*U"), WOODBURY_MATRICES, invertible=["A", "C"]
    )
    assert r.status is Status.NOT_VERIFIED and r.reason == "not_an_identity"
    assert r.verification is not None and not r.verification.passed
    assert "confirmed at 80 digits" in r.message


def test_an_inverse_nobody_declared_invertible_is_refused_with_the_fix(check) -> None:
    r = check(WOODBURY, WOODBURY_MATRICES, invertible=["A"])  # C is inverted but not declared
    assert r.status is Status.CONDITIONS_NOT_SATISFIED and r.reason == "invertibility_not_declared"
    assert r.diagnostic is not None
    assert r.diagnostic.code is InputCode.INVERTIBILITY_NOT_DECLARED
    assert r.diagnostic.symbols == ["C"] and "invertible" in r.diagnostic.suggestions[0]


# ------------------------------------------------------------------------ Kalman / information form


KALMAN = "inv(inv(P) + transpose(H)*inv(R)*H) = P - P*transpose(H)*inv(H*P*transpose(H) + R)*H*P"
KALMAN_MATRICES = [
    M("P", 3, positive_definite=True),
    M("R", 2, positive_definite=True),
    M("H", 2, 3),
]


def test_the_information_and_covariance_forms_of_the_kalman_update_agree(check) -> None:
    r = check(KALMAN, KALMAN_MATRICES)
    assert (
        r.status is Status.OK and r.verification is not None and r.verification.points_agreed >= 6
    )


@pytest.mark.parametrize(
    "wrong",
    [
        KALMAN.replace("- P*transpose(H)", "+ P*transpose(H)"),  # sign
        KALMAN.replace("*inv(H*P*transpose(H) + R)", "*(H*P*transpose(H) + R)"),  # missing inverse
        # the inverse of a sum taken term by term
        "inv(inv(P) + transpose(H)*inv(R)*H) = P - P*transpose(H)*(inv(H*P*transpose(H)) + inv(R))*H*P",
    ],
)
def test_a_wrong_kalman_form_is_rejected(check, wrong: str) -> None:
    r = check(wrong, KALMAN_MATRICES)
    assert r.status is Status.NOT_VERIFIED and r.equation_latex is None


def test_a_reordered_kalman_product_is_rejected_when_every_matrix_is_square(check) -> None:
    square = [M("P", 3, positive_definite=True), M("R", 3, positive_definite=True), M("H", 3)]
    assert check(KALMAN, square).status is Status.OK
    assert check(KALMAN.replace("*H*P", "*P*H"), square).status is Status.NOT_VERIFIED
    assert (
        check(KALMAN.replace("transpose(H)*inv(R)*H)", "inv(R)*transpose(H)*H)", 1), square).status
        is Status.NOT_VERIFIED
    )


def test_the_gain_in_information_form_equals_the_gain_in_covariance_form(check) -> None:
    ok = "P*transpose(H)*inv(H*P*transpose(H) + R) = inv(inv(P) + transpose(H)*inv(R)*H)*transpose(H)*inv(R)"
    assert check(ok, KALMAN_MATRICES).status is Status.OK
    bad = ok.replace("*inv(R)", "*R")
    assert check(bad, KALMAN_MATRICES).status is Status.NOT_VERIFIED


# ------------------------------------------------------------------------ determinants and structure


EIGEN = "det(U*L*transpose(U)) = l_1*l_2*l_3"
DIAGONAL = [["l_1", "0", "0"], ["0", "l_2", "0"], ["0", "0", "l_3"]]


def test_the_determinant_of_an_orthogonal_conjugate_is_the_product_of_the_eigenvalues(
    check,
) -> None:
    r = check(EIGEN, [M("U", 3, structure="orthogonal"), {"name": "L", "entries": DIAGONAL}])
    assert r.status is Status.OK
    assert "orthogonal" in r.structure


def test_the_same_determinant_claim_fails_for_a_matrix_that_is_not_orthogonal(check) -> None:
    r = check(EIGEN, [M("U", 3), {"name": "L", "entries": DIAGONAL}])
    assert r.status is Status.NOT_VERIFIED and r.reason == "not_an_identity"


def test_the_determinant_claim_with_a_missing_eigenvalue_is_rejected(check) -> None:
    r = check(
        "det(U*L*transpose(U)) = l_1*l_2",
        [M("U", 3, structure="orthogonal"), {"name": "L", "entries": DIAGONAL}],
    )
    assert r.status is Status.NOT_VERIFIED


def test_the_matrix_determinant_lemma_with_an_identity_matrix(check) -> None:
    mats = [M("A", 3, 3), M("U", 3, 2), M("V", 2, 3)]
    lemma = "det(A + U*V) = det(A)*det(eye(2) + V*inv(A)*U)"
    assert check(lemma, mats, invertible=["A"]).status is Status.OK
    assert check(lemma.replace("inv(A)", "A"), mats, invertible=["A"]).status is Status.NOT_VERIFIED
    assert (
        check(lemma.replace("eye(2)", "2*eye(2)"), mats, invertible=["A"]).status
        is Status.NOT_VERIFIED
    )


def test_a_declared_identity_matrix_is_the_identity_and_a_generic_one_is_not(check) -> None:
    assert check("A*I = A", [M("A", 3), M("I", 3, structure="identity")]).status is Status.OK
    assert check("A*I = A", [M("A", 3), M("I", 3)]).status is Status.NOT_VERIFIED


def test_diagonal_matrices_commute_and_generic_ones_do_not(check) -> None:
    diagonal = [M("D", 3, structure="diagonal"), M("E", 3, structure="diagonal")]
    assert check("D*E = E*D", diagonal).status is Status.OK
    assert check("D*E = E*D", [M("D", 3), M("E", 3)]).status is Status.NOT_VERIFIED


def test_symmetry_is_used_only_when_declared(check) -> None:
    assert check("transpose(S) = S", [M("S", 3, symmetric=True)]).status is Status.OK
    assert check("transpose(S) = S", [M("S", 3)]).status is Status.NOT_VERIFIED


def test_a_quadratic_form_equals_its_transpose_for_a_symmetric_matrix_only(check) -> None:
    mats = [M("w", 3, 1), M("A", 3)]
    text = "transpose(w)*A*w = transpose(w)*transpose(A)*w"
    assert check(text, mats).status is Status.OK  # true for every A: a scalar is its own transpose
    cross = "transpose(w)*A = transpose(w)*transpose(A)"
    assert check(cross, mats).status is Status.NOT_VERIFIED
    assert check(cross, [M("w", 3, 1), M("A", 3, symmetric=True)]).status is Status.OK


# ------------------------------------------------------------------------ names and scalars


def test_an_undeclared_name_is_refused_because_reading_it_as_a_number_accepts_a_false_identity(
    check,
) -> None:
    r = check("S*A*S = A*S*S", [M("A", 2)])
    assert r.status is Status.PARSE_ERROR and r.reason == "undeclared_name"
    assert r.diagnostic is not None and r.diagnostic.code is InputCode.UNDECLARED_MATRIX_NAME
    assert r.diagnostic.symbols == ["S"]
    declared = check("S*A*S = A*S*S", [M("A", 2), M("S", 2)])
    assert declared.status is Status.NOT_VERIFIED  # as matrices it is false


def test_a_scalar_needs_an_assumption_and_commutes_with_every_matrix(check) -> None:
    mats = [M("W", 3, 2)]
    ok = "inv(W*transpose(W) + s*eye(3))*W = W*inv(transpose(W)*W + s*eye(2))"
    refused = check(ok, mats)
    assert refused.status is Status.PARSE_ERROR and refused.reason == "undeclared_name"
    # with s positive both matrices are invertible and the push-through identity holds
    assert check(ok, mats, assumptions={"s": ["positive"]}).status is Status.OK
    assert (
        check(ok.replace("s*eye(2)", "eye(2)"), mats, assumptions={"s": ["positive"]}).status
        is Status.NOT_VERIFIED
    )


def test_lambda_is_a_name_and_not_a_python_keyword(check) -> None:
    r = check(
        "transpose(w)*(lambda*w) = lambda*transpose(w)*w",
        [M("w", 3, 1)],
        assumptions={"lambda": ["positive"]},
    )
    assert r.status is Status.OK


def test_a_scalar_assumption_on_a_declared_matrix_is_refused_with_the_fix(check) -> None:
    r = check("A*A = A*A", [M("A", 2)], assumptions={"A": ["positive"]})
    assert r.status is Status.PARSE_ERROR and "remove" in r.message


# ------------------------------------------------------------------------ never a vacuous acceptance


def test_an_inverse_that_never_exists_is_not_counted_as_agreement(check) -> None:
    r = check("inv(A*B) = inv(A*B)", [M("A", 3, 2), M("B", 2, 3)])  # A*B is 3x3 of rank 2
    assert r.status is Status.NOT_VERIFIED and r.reason == "too_few_points"


def test_matrices_of_size_one_are_said_to_behave_as_numbers(check) -> None:
    r = check("A*B = B*A", [M("A", 1), M("B", 1)])
    assert r.status is Status.OK and any("1x1" in n for n in r.notes)


def test_shapes_that_differ_are_refused_before_sampling(check) -> None:
    r = check("A = transpose(A)", [M("A", 3, 2)])
    assert r.status is Status.PARSE_ERROR and r.reason == "shape_mismatch"


def test_exactly_one_equation_is_read(check) -> None:
    assert check("A*B", [M("A", 2), M("B", 2)]).status is Status.PARSE_ERROR
    assert check("A = B = A", [M("A", 2), M("B", 2)]).status is Status.PARSE_ERROR


def test_latex_is_refused_with_the_plain_text_form(check) -> None:
    r = check(r"A^{-1} A = I", [M("A", 2)], fmt="latex", invertible=["A"])
    assert r.status is Status.PARSE_ERROR and "plain-text" in r.message


def test_a_transpose_written_as_a_power_is_read_as_the_transpose(check) -> None:
    r = check("w^T*w = transpose(w)*w", [M("w", 3, 1)])
    assert r.status is Status.OK
    assert r.reading is not None and r.reading.normalizations


def test_a_declaration_the_entries_contradict_is_refused(check) -> None:
    r = check(
        "transpose(S) = S",
        [{"name": "S", "entries": [["1", "2"], ["3", "4"]], "symmetric": True}],
    )
    assert r.status is Status.PARSE_ERROR and r.reason == "declaration_contradicted"


def test_commuting_pairs_are_not_silently_ignored(check) -> None:
    r = check("A*B = B*A", [M("A", 2), M("B", 2)], commuting=[("A", "B")])
    assert r.status is Status.UNSUPPORTED


# ------------------------------------------------------------------------ the other actions never misread


@pytest.mark.parametrize(
    "text",
    [
        "inv(Q)*Q",  # read as the letters i n v times Q before this was refused
        "transpose(H)*H",
        r"\operatorname{inv}(Q) Q",
        "Q^{-1} Q",
        "Q^T Q",
        r"\det(Q) Q",
    ],
)
def test_inverses_and_transposes_are_refused_where_they_were_read_as_letters(
    check, text: str
) -> None:
    r = check(text, [M("Q", 2), M("H", 1, 2)], action="simplify", fmt="latex")
    assert r.status is Status.UNSUPPORTED and r.result_latex is None
    assert r.diagnostic is not None and r.diagnostic.code is InputCode.MATRIX_FUNCTION_UNSUPPORTED
    assert "identity" in r.message  # says where to send it instead


def test_a_scalar_power_in_the_exponential_actions_is_still_read(check) -> None:
    r = check(r"t^{-1} A", [M("A", 2)], action="simplify", fmt="latex")
    assert r.diagnostic is None or r.diagnostic.code is not InputCode.MATRIX_FUNCTION_UNSUPPORTED


def test_bold_letters_are_refused_with_the_plain_name(check) -> None:
    r = check(r"\mathbf{W} W", [M("W", 2)], action="simplify", fmt="latex")
    assert r.status is Status.PARSE_ERROR and "plain name" in r.message


def test_structure_is_refused_by_the_actions_that_would_ignore_it(check) -> None:
    mats = [M("Q", 3, structure="orthogonal")]
    for action, fmt, text in (("simplify", "latex", "Q Q"), ("gradient", "text", "tr(Q)")):
        r = check(text, mats, action=action, fmt=fmt, variable="Q")
        assert r.status is Status.PARSE_ERROR
        assert r.diagnostic is not None
        assert r.diagnostic.code is InputCode.MATRIX_STRUCTURE_UNSUPPORTED


@pytest.mark.parametrize("operation", ["transpose(conjugate(A))", "adjoint(A)"])
def test_real_matrix_identity_cannot_verify_complex_conjugation(check, operation) -> None:
    result = check(f"{operation} = transpose(A)", [M("A", 2, 3)])
    assert result.status is Status.UNSUPPORTED
    assert result.diagnostic.code == InputCode.MATRIX_FUNCTION_UNSUPPORTED
    assert not result.diagnostic.recoverable
    assert result.verification is None


def test_explicit_complex_entries_do_not_enable_identity_adjoint(check) -> None:
    result = check("adjoint(A) = transpose(A)", [{"name": "A", "entries": [["i", "1"]]}])
    assert result.status is Status.UNSUPPORTED
    assert "explicit complex entries" in result.message


@pytest.mark.parametrize(
    ("text", "example"),
    [
        (r"\operatorname{tr}(A)", "tr(A) = <the value you expect>"),
        (r"\det(A)", "det(A) = <the value you expect>"),
        (r"A^{-1} A", "inv(A)*A = eye(n)"),
    ],
)
def test_a_refusal_in_evaluate_gives_the_identity_call_to_send(
    check, text: str, example: str
) -> None:
    """QA after PR 312: evaluate refused the trace and determinant of an explicit matrix and the model never
    sent them to identity, so neither was checked."""
    r = check(
        text, [{"name": "A", "entries": [["1", "2"], ["3", "4"]]}], action="evaluate", fmt="latex"
    )
    assert r.diagnostic is not None and r.diagnostic.code is InputCode.MATRIX_FUNCTION_UNSUPPORTED
    assert example in r.message
    assert "does not compute" in r.message


def test_the_suggested_trace_equation_is_checked_by_identity(check) -> None:
    """The call the refusal suggests works with the same explicit matrix: a right value holds, a wrong one fails."""
    mats = [{"name": "A", "entries": [["1", "2"], ["3", "4"]]}]
    assert check("tr(A) = 5", mats).status is Status.OK
    assert check("det(A) = -2", mats).status is Status.OK
    wrong = check("det(A) = 2", mats)
    assert wrong.status is not Status.OK


def test_a_fixed_matrix_is_described_as_the_given_matrix(check) -> None:
    """Numeric entries and nothing free: one matrix, not a sample, and the wording says so (QA after PR 313)."""
    mats = [{"name": "A", "entries": [["1", "2"], ["3", "4"]]}]
    right = check("tr(A) = 5", mats)
    assert right.status is Status.OK
    assert "given matrices" in right.message and "random" not in right.message
    assert "declared sizes" not in right.method_title
    wrong = check("det(A) = 2", mats)
    assert wrong.reason == "not_an_identity"
    assert "does not hold for them" in wrong.message
    assert "special matrices" not in wrong.message


def test_entries_with_a_parameter_or_an_abstract_matrix_keep_the_sampling_wording(check) -> None:
    """A parameter in the entries or a declared-only matrix still means random samples."""
    with_parameter = check("tr(A) = 1 + a", [{"name": "A", "entries": [["1", "0"], ["0", "a"]]}])
    assert with_parameter.status is Status.OK
    assert "random real matrices" in with_parameter.message
    mixed = check(
        "tr(A*B) = tr(B*A)",
        [{"name": "A", "entries": [["1", "2"], ["3", "4"]]}, {"name": "B", "rows": 2, "cols": 2}],
    )
    assert mixed.status is Status.OK
    assert "random real matrices" in mixed.message


@pytest.mark.parametrize("unit", ["i", "I", r"\mathrm{i}", "2 i"])
def test_an_imaginary_unit_in_an_entry_is_never_sampled_as_real(check, unit: str) -> None:
    rotation = {"name": "Q", "entries": [["0", "-" + unit], [unit, "0"]]}
    r = check("Q*Q = eye(2)", [rotation])
    assert r.status is Status.UNSUPPORTED, r.message
    assert "action evaluate" in r.message and "quantum_operators" in r.message
