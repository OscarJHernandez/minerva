"""`matrix_calculus` `definitions`: blocks defined as expressions, vector quadratic forms and `^T` of declared names.

Each test comes from a tutoring failure (Gaussian conditioning checked with more than six matrices, a vector defined
from others, `W^T` written in plain text). Every acceptance has a wrong twin that must be rejected.
"""

import pytest
from minerva_engine import Engine, ExpressionInput, Status
from minerva_engine.matrix import MatrixCalculusInput, MatrixDecl
from pydantic import ValidationError


def M(name: str, rows: int, cols: int | None = None, **flags):
    return {"name": name, "rows": rows, "cols": cols or rows, **flags}


@pytest.fixture(scope="module")
def check(engine: Engine):
    def go(text, mats, *, action="identity", assumptions=None, **kw):
        return engine.matrix_calculus(
            MatrixCalculusInput(
                expression=ExpressionInput(
                    input=text, format="text", assumptions=assumptions or {}
                ),
                matrices=[MatrixDecl(**m) for m in mats],
                action=action,
                **kw,
            )
        )

    return go


BLOCKS = [
    M("W_h", 2, 3),
    M("W_v", 4, 3),
    M("Sigma_0", 3, positive_definite=True),
    M("Psi_h", 2, positive_definite=True),
    M("Psi_v", 4, positive_definite=True),
]
DEFS = {
    "Sigma_hh": "W_h*Sigma_0*W_h^T + Psi_h",
    "Sigma_hv": "W_h*Sigma_0*transpose(W_v)",
    "Sigma_vh": "W_v*Sigma_0*W_h^T",
    "Sigma_vv": "W_v*Sigma_0*W_v^T + Psi_v",
}
CONDITIONED = (
    "W_h*Sigma_0*W_h^T + Psi_h - W_h*Sigma_0*W_v^T*inv(W_v*Sigma_0*W_v^T + Psi_v)*W_v*Sigma_0*W_h^T"
)
GOOD = CONDITIONED + " = Sigma_hh - Sigma_hv*inv(Sigma_vv)*Sigma_vh"


def test_gaussian_conditioning_with_defined_blocks_passes_and_lists_the_definitions(check) -> None:
    r = check(GOOD, BLOCKS, definitions=DEFS)
    assert r.status is Status.OK and r.result_kind == "identity" and not r.evaluated
    assert (
        r.verification is not None
        and r.verification.passed
        and r.verification.symbolic_zero is None
    )
    assert {d.name for d in r.definitions if d.used} == {
        "Sigma_hh",
        "Sigma_hv",
        "Sigma_vh",
        "Sigma_vv",
    }
    assert {d.name: d.shape for d in r.definitions}["Sigma_hv"] == (2, 4)
    assert any(a.startswith("definition: Sigma_hv := ") for a in r.assumptions_used)
    assert r.reading is not None
    assert any(n.kind.value == "matrix_definition" for n in r.reading.normalizations)


@pytest.mark.parametrize(
    "wrong",
    [
        # Sigma_hv and Sigma_vh swapped (not symmetric: 2x4 against 4x2, so a shape refusal or a failure)
        GOOD.replace("Sigma_hv*inv(Sigma_vv)*Sigma_vh", "Sigma_vh*inv(Sigma_vv)*Sigma_hv"),
        # the inverse dropped
        GOOD.replace("inv(Sigma_vv)", "Sigma_vv"),
        # a sign
        GOOD.replace("Sigma_hh - Sigma_hv", "Sigma_hh + Sigma_hv"),
    ],
)
def test_a_wrong_conditioning_identity_is_rejected(check, wrong: str) -> None:
    r = check(wrong, BLOCKS, definitions=DEFS)
    assert r.status is not Status.OK and r.result_kind is None


def test_a_dropped_transpose_inside_a_definition_fails(check) -> None:
    bad = {**DEFS, "Sigma_vh": "W_v*Sigma_0*W_h"}  # not even conformable: refused as unreadable
    r = check(GOOD, BLOCKS, definitions=bad)
    assert r.status is not Status.OK
    # a square case where the dropped transpose still reads and must fail the check
    square = [M("A", 3), M("S", 3, positive_definite=True)]
    ok = check("A*S*A^T = B", [*square], definitions={"B": "A*S*transpose(A)"})
    assert ok.status is Status.OK
    twin = check("A*S*A^T = B", [*square], definitions={"B": "A*S*A"})
    assert twin.status is Status.NOT_VERIFIED and twin.reason == "not_an_identity"


def test_more_than_six_declared_matrices_work_for_identity_and_twelve_is_the_limit(check) -> None:
    mats = [M(f"A{i}", 2) for i in range(12)]
    text = (
        " + ".join(f"A{i}" for i in range(12))
        + " = "
        + " + ".join(f"A{i}" for i in reversed(range(12)))
    )
    assert check(text, mats).status is Status.OK
    with pytest.raises(ValidationError, match="at most 12"):
        check(text, [*mats, M("A12", 2)])
    with pytest.raises(ValidationError, match="at most 6"):
        check("A0", mats[:7], action="simplify")


def test_transpose_suffix_is_read_only_for_a_declared_or_defined_name(check) -> None:
    ok = check("W_h^T*W_h = transpose(W_h)*W_h", [M("W_h", 2, 3)])
    assert ok.status is Status.OK
    undeclared = check("Z^T*W_h = W_h", [M("W_h", 3)])
    assert undeclared.status is not Status.OK
    assert undeclared.reading is None or not any(
        "Z" in n.source for n in undeclared.reading.normalizations
    )
    defined = check("B^T = transpose(A*A)", [M("A", 2)], definitions={"B": "A*A"})
    assert defined.status is Status.OK


QUAD_MATS = [
    M("x", 3, 1),
    M("mu_0", 3, 1),
    M("mu_1", 3, 1),
    M("Sigma", 3, symmetric=True),
]
LOG_LIKELIHOOD_RATIO = (
    "transpose(x - mu_0)*inv(Sigma)*(x - mu_0) - transpose(x - mu_1)*inv(Sigma)*(x - mu_1)"
    " = 2*m^T*x + transpose(mu_0)*inv(Sigma)*mu_0 - transpose(mu_1)*inv(Sigma)*mu_1"
)


def test_a_vector_defined_from_others_in_a_quadratic_form_identity(check) -> None:
    defs = {"m": "inv(Sigma)*(mu_1 - mu_0)"}
    r = check(LOG_LIKELIHOOD_RATIO, QUAD_MATS, definitions=defs, invertible=["Sigma"])
    assert r.status is Status.OK
    assert [d.shape for d in r.definitions] == [(3, 1)]
    # wrong twins: a dropped symmetry declaration, a sign, a wrong definition
    asym = [*QUAD_MATS[:3], M("Sigma", 3)]
    assert (
        check(LOG_LIKELIHOOD_RATIO, asym, definitions=defs, invertible=["Sigma"]).status
        is Status.NOT_VERIFIED
    )
    flipped = {"m": "inv(Sigma)*(mu_0 - mu_1)"}
    assert (
        check(LOG_LIKELIHOOD_RATIO, QUAD_MATS, definitions=flipped, invertible=["Sigma"]).status
        is Status.NOT_VERIFIED
    )


def test_a_one_by_one_form_equals_a_scalar_function_of_a_scalar(check) -> None:
    mats = [M("x", 2, 1)]
    ok = check("transpose(x)*x = log(k)", mats, assumptions={"k": ["positive"]}, definitions={})
    assert ok.status is Status.NOT_VERIFIED  # generic x and k: not an identity
    same = check(
        "log(k) + transpose(x)*x = transpose(x)*x + log(k)", mats, assumptions={"k": ["positive"]}
    )
    assert same.status is Status.OK
    via = check(
        "q = log(k)", [M("x", 2, 1)], assumptions={"k": ["positive"]}, definitions={"q": "log(k)"}
    )
    assert via.status is Status.OK
    shifted = check(
        "q = log(2*k)", [M("x", 2, 1)], assumptions={"k": ["positive"]}, definitions={"q": "log(k)"}
    )
    assert shifted.status is Status.NOT_VERIFIED


@pytest.mark.parametrize(
    ("defs", "reason"),
    [
        ({"A": "B"}, "definition_name_clash"),  # A is declared
        ({"inv": "A"}, "definition_name_invalid"),
        ({"P": "Q", "Q": "P"}, "definition_cycle"),
        ({"P": "A*A + Z"}, None),  # undeclared name Z: refused by the identity check
        ({"P": "A = A"}, "definition_unreadable"),
        ({"P": "A*transpose(A)*C"}, "definition_unreadable"),  # not conformable
    ],
)
def test_bad_definitions_are_refused_with_a_typed_reason(check, defs, reason) -> None:
    r = check("P = P", [M("A", 2), M("C", 3)], definitions=defs)
    assert r.status is not Status.OK
    if reason is not None:
        assert r.reason == reason
        assert r.diagnostic is not None and r.diagnostic.code.value == "matrix_definition_invalid"


def test_other_actions_refuse_definitions(check) -> None:
    r = check("A", [M("A", 2)], action="simplify", definitions={"B": "A*A"})
    assert r.status is Status.UNSUPPORTED
    assert r.diagnostic is not None and r.diagnostic.code.value == "matrix_definition_invalid"


def test_a_definition_is_substituted_in_a_gradient(check) -> None:
    mats = [M("x", 3, 1), M("A", 3)]
    r = check("transpose(y)*y", [*mats], action="gradient", variable="x", definitions={"y": "A*x"})
    assert r.status is Status.OK and r.verification is not None and r.verification.passed
    assert any(a.startswith("definition: y := ") for a in r.assumptions_used)


def test_a_stationarity_equation_in_gradient_is_refused_with_what_to_send(check) -> None:
    r = check(
        "sum_i x_i*transpose(x_i) = W*S",
        [M("W", 3), M("S", 3)],
        action="gradient",
        variable="W",
    )
    assert r.status is Status.PARSE_ERROR and r.reason == "equation_not_expression"
    assert r.diagnostic is not None and r.diagnostic.code.value == "equation_not_expression"
    assert any("identity" in s for s in r.diagnostic.suggestions)
    assert r.message.startswith("send one expression")


def test_swapping_non_symmetric_blocks_fails_when_the_shapes_still_fit(check) -> None:
    mats = [M("W", 3), M("S", 3, positive_definite=True)]
    defs = {"B": "W*S", "C": "S*transpose(W)"}
    assert check("transpose(B) = C", mats, definitions=defs).status is Status.OK
    r = check("B = C", mats, definitions=defs)
    assert r.status is Status.NOT_VERIFIED and r.reason == "not_an_identity"
