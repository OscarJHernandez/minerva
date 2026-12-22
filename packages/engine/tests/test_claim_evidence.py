"""An equation the model wrote is linked to a verified result by mathematics, not by spelling.

Regression: the spherical-pendulum answer had 0 of 12 formulas with evidence although the tool had verified
every equation, because `\\ddot\\theta = \\sin\\theta\\cos\\theta\\,\\dot\\phi^2 + ...` is not printed like the engine's
form. Each wrong variant (sign, 1e-6 factor, a different conserved quantity, another name for a value) must stay
unmatched: a match is "the same statement a verified result made", never a new verification.
"""

import pytest
from minerva_engine.claim_evidence import ClaimEvidence
from minerva_engine.claims import check_claims
from minerva_engine.testing import budget_limits

V = ["theta", "phi"]
THETA = (
    r"\ddot{\theta} = \frac{\left(R \dot{\phi}^{2} \cos{\left(\theta \right)} + g\right)"
    r" \sin{\left(\theta \right)}}{R}"
)
PHI = r"\ddot{\phi} = - \frac{2 \dot{\phi} \dot{\theta}}{\tan{\left(\theta \right)}}"
EOM = (
    r"R m \left(- \frac{R \dot{\phi}^{2} \sin{\left(2 \theta \right)}}{2} + R \ddot{\theta}"
    r" - g \sin{\left(\theta \right)}\right) = 0"
)
P_PHI = r"p_{\phi} = R^{2} m \dot{\phi} \sin^{2}{\left(\theta \right)}"
ENERGY = (
    r"h = \frac{R^{2} m \dot{\phi}^{2} \sin^{2}{\left(\theta \right)}}{2}"
    r" + \frac{R^{2} m \dot{\theta}^{2}}{2} + R g m \cos{\left(\theta \right)}"
)
EVIDENCE = [
    ClaimEvidence(
        latex=THETA,
        source="r1",
        role="acceleration",
        variables=V,
        restrictions=[r"\sin\theta \neq 0"],
    ),
    ClaimEvidence(latex=PHI, source="r1", role="acceleration", variables=V),
    ClaimEvidence(latex=EOM, source="r1", role="equation_of_motion", variables=V),
    ClaimEvidence(latex=P_PHI, source="r1", role="momentum", variables=V),
    ClaimEvidence(latex=ENERGY, source="r1", role="conserved", variables=V, basis="symbolic"),
]


def run(claims: list[str], evidence: list[ClaimEvidence] = EVIDENCE):  # type: ignore[no-untyped-def]
    return check_claims(claims, {}, [], budget_limits(), evidence=evidence)


@pytest.mark.parametrize(
    ("claim", "rule"),
    [
        (
            r"\ddot\theta = \sin\theta\cos\theta\,\dot\phi^2 + \frac{g}{R}\sin\theta",
            "same_left_side",
        ),
        (r"\ddot\phi = -2\cot\theta\,\dot\theta\dot\phi", "same_left_side"),
        (r"p_\phi = mR^2\sin^2\theta\,\dot\phi", "same_left_side"),
        (
            r"E = \frac12 mR^2(\dot\theta^2+\sin^2\theta\,\dot\phi^2)+mgR\cos\theta",
            "named_quantity",
        ),
        (
            r"mR^2\ddot\theta - mR^2\sin\theta\cos\theta\,\dot\phi^2 - mgR\sin\theta = 0",
            "proportional_residual",
        ),
        (
            r"\sin\theta\cos\theta\,\dot\phi^2 + \frac{g}{R}\sin\theta = \ddot\theta",
            "same_left_side",
        ),
    ],
)
def test_equivalent_forms_of_verified_results_are_supported(claim: str, rule: str) -> None:
    (result,) = run([claim])
    assert result.status == "supported", result
    assert result.evidence_rule == rule
    assert result.evidence_source == "r1"


def test_the_restrictions_of_the_result_travel_with_the_match() -> None:
    (result,) = run([r"\ddot\theta = \sin\theta\cos\theta\,\dot\phi^2 + \frac{g}{R}\sin\theta"])
    assert result.restrictions == [r"\sin\theta \neq 0"]
    (scaled,) = run([r"mR^2\ddot\theta - mR^2\sin\theta\cos\theta\,\dot\phi^2 - mgR\sin\theta = 0"])
    assert "m \\neq 0" in scaled.restrictions and "R \\neq 0" in scaled.restrictions


def test_the_basis_is_symbolic_only_when_the_result_and_the_link_both_are() -> None:
    (energy,) = run([r"E = \frac12 mR^2(\dot\theta^2+\sin^2\theta\,\dot\phi^2)+mgR\cos\theta"])
    assert energy.evidence_basis in ("symbolic", "numeric")
    (acceleration,) = run([r"\ddot\phi = -2\cot\theta\,\dot\theta\dot\phi"])
    assert acceleration.evidence_basis == "numeric"  # the tool's own check was sampled


@pytest.mark.parametrize(
    "claim",
    [
        r"\ddot\theta = \sin\theta\cos\theta\,\dot\phi^2 - \frac{g}{R}\sin\theta",  # wrong sign
        r"\ddot\theta = 1.000001\sin\theta\cos\theta\,\dot\phi^2 + \frac{g}{R}\sin\theta",  # 1e-6
        r"\ddot\phi = -2\tan\theta\,\dot\theta\dot\phi",  # tan for cot
        r"p_\phi = mR^2\sin\theta\,\dot\phi",  # missing square
        r"E = \frac12 mR^2(\dot\theta^2+\sin^2\theta\,\dot\phi^2)-mgR\cos\theta",  # wrong sign of V
        r"E = \frac12 mR^2\dot\theta^2 + mgR\cos\theta",  # drops a term
        r"mR^2\ddot\theta - mR^2\sin\theta\cos\theta\,\dot\phi^2 + mgR\sin\theta = 0",
        r"y = 2",
        r"\theta",
    ],
)
def test_a_wrong_or_unrelated_claim_is_never_supported(claim: str) -> None:
    (result,) = run([claim])
    assert result.status != "supported", result


def test_a_new_name_for_a_value_is_not_supported_by_a_non_named_result() -> None:
    evidence = [ClaimEvidence(latex=r"x = 2", source="r1", role="")]
    assert run([r"y = 2"], evidence)[0].status != "supported"
    # a role that names quantities allows the model's own name for it
    named = [ClaimEvidence(latex=r"h = m g", source="r1", role="conserved")]
    assert run([r"W = m g"], named)[0].status == "supported"
    assert run([r"W = 2 m g"], named)[0].status != "supported"


def test_terms_moved_across_the_equals_sign_still_match() -> None:
    (result,) = run([r"\frac{g}{R}\sin\theta = \ddot\theta - \sin\theta\cos\theta\,\dot\phi^2"])
    assert result.status == "supported" and result.evidence_rule == "proportional_residual"


def test_a_true_form_multiplied_by_a_coordinate_dependent_factor_is_not_matched() -> None:
    """Known limit, pinned: the factor must not depend on the coordinates, velocities or accelerations."""
    claim = (
        r"\sin\theta\,\ddot\theta = \sin^2\theta\cos\theta\,\dot\phi^2 + \frac{g}{R}\sin^2\theta"
    )
    (result,) = run([claim])
    assert result.status != "supported"


def test_without_evidence_nothing_changes() -> None:
    (result,) = run([r"\ddot\phi = -2\cot\theta\,\dot\theta\dot\phi"], [])
    assert result.status == "unverified" and result.evidence_source is None


def test_matrices_distributions_and_sums_are_never_linked() -> None:
    evidence = [ClaimEvidence(latex=r"h = m g", source="r1", role="conserved")]
    (result,) = check_claims(
        [r"W = m g"], {}, [], budget_limits(), matrices=["m"], evidence=evidence
    )
    assert result.status == "unverified"


# -- issue #132: the model re-typed a verified constant of motion ----------------------------------------------
KEPLER_V = ["r", "theta"]
C4 = (
    r"C_{4} = G M \sin{\left(\theta \right)} - r^{3} \dot{\theta}^{2} \sin{\left(\theta \right)}"
    r" + r^{2} \dot{r} \dot{\theta} \cos{\left(\theta \right)}"
)
KEPLER_EVIDENCE = [ClaimEvidence(latex=C4, source="r2", role="conserved", variables=KEPLER_V)]


def kepler(claims: list[str], evidence: list[ClaimEvidence] = KEPLER_EVIDENCE):  # type: ignore[no-untyped-def]
    return run(claims, evidence)


def test_a_re_typed_constant_with_one_term_changed_is_reported_as_different_not_false() -> None:
    (result,) = kepler(
        [r"C_4 = G M \sin\theta - r^3\dot\theta^2\sin\theta + r^2\dot r\,\ddot\theta\cos\theta"]
    )
    assert result.status == "unverified"  # never `fails`, never `supported`
    assert result.evidence_rule == "mismatch" and result.evidence_source == "r2"
    assert "different expression" in result.detail and r"\dot{\theta} \cos" in result.detail


def test_the_same_constant_in_another_spelling_is_supported_not_a_mismatch() -> None:
    (result,) = kepler(
        [r"C_4 = r^2\dot r\dot\theta\cos\theta + G M\sin\theta - r^3\dot\theta^2\sin\theta"]
    )
    assert result.status == "supported" and result.evidence_rule == "same_left_side"


@pytest.mark.parametrize(
    "wrong",
    [
        r"C_4 = -G M \sin\theta - r^3\dot\theta^2\sin\theta + r^2\dot r\dot\theta\cos\theta",  # a sign
        r"C_4 = G M \sin\theta - r^3\dot\theta^2\sin\theta",  # a dropped term
        r"C_4 = 1.000001 (G M \sin\theta - r^3\dot\theta^2\sin\theta + r^2\dot r\dot\theta\cos\theta)",
    ],
)
def test_a_wrong_constant_is_a_mismatch_and_never_supported(wrong: str) -> None:
    (result,) = kepler([wrong])
    assert result.status == "unverified" and result.evidence_rule == "mismatch"


@pytest.mark.parametrize(
    "claim",
    [
        # the model's own name for a quantity: no mismatch with a result that has another name
        r"K = G M \sin\theta - r^3\dot\theta^2\sin\theta + r^2\dot r\,\ddot\theta\cos\theta",
        # the same name for something nobody verified (no evidence under that name)
        r"C_9 = r^2\dot\theta",
        # a relation that is not a definition of the name
        r"C_4 + 1 = r\dot r",
    ],
)
def test_only_the_tools_own_name_can_mismatch(claim: str) -> None:
    (result,) = kepler([claim])
    assert result.status != "supported"
    assert result.evidence_rule != "mismatch"


def test_evidence_without_a_role_is_never_compared_by_name() -> None:
    # results stored before roles existed (and every other tool's) cannot make a claim "different"
    plain = [ClaimEvidence(latex=C4, source="r2", role="", variables=KEPLER_V)]
    (result,) = kepler([r"C_4 = r\dot r"], plain)
    assert result.evidence_rule != "mismatch"


def test_the_models_own_name_for_a_verified_constant_still_needs_the_right_expression() -> None:
    right = r"K = G M \sin\theta - r^3\dot\theta^2\sin\theta + r^2\dot r\dot\theta\cos\theta"
    assert kepler([right])[0].evidence_rule == "named_quantity"
    for wrong in (
        right.replace("- r^3", "+ r^3"),
        right.replace(r"\cos\theta", r"\cos\theta\,(1+10^{-6})"),
        right.replace("G M ", ""),
    ):
        assert kepler([wrong])[0].status != "supported"


# --- Rule 5: a component restated by its index label (#146 part 4) --------------------------------------------
#
# Christoffel symbols of Schwarzschild in (t, r, theta, phi), exactly as the geometry tool prints its rows (issue #131's
# reply restated them). The label is compared as a kernel and its indices in order; no index symmetry is used.

SCHWARZSCHILD = [
    r"\Gamma^{t}{}_{t r} = \frac{M}{r \left(- 2 M + r\right)}",
    r"\Gamma^{r}{}_{t t} = \frac{M \left(- 2 M + r\right)}{r^{3}}",
    r"\Gamma^{r}{}_{r r} = - \frac{M}{r \left(- 2 M + r\right)}",
    r"\Gamma^{r}{}_{\theta \theta} = 2 M - r",
    r"\Gamma^{r}{}_{\phi \phi} = \left(2 M - r\right) \sin^{2}{\left(\theta \right)}",
    r"\Gamma^{\theta}{}_{r \theta} = \frac{1}{r}",
    r"\Gamma^{\theta}{}_{\phi \phi} = - \sin{\left(\theta \right)} \cos{\left(\theta \right)}",
    r"\Gamma^{\phi}{}_{r \phi} = \frac{1}{r}",
    r"\Gamma^{\phi}{}_{\theta \phi} = \cot{\left(\theta \right)}",
]
GEOMETRY_RESTRICTIONS = [r"- 2 M + r \neq 0", r"\sin{\left(\theta \right)} \neq 0"]
GAMMA_EVIDENCE = [
    ClaimEvidence(latex=row, source="r1", restrictions=GEOMETRY_RESTRICTIONS)
    for row in SCHWARZSCHILD
]
POSITIVE = {"M": ["positive"], "r": ["positive"]}


def gamma(claims: list[str], evidence: list[ClaimEvidence] = GAMMA_EVIDENCE):  # type: ignore[no-untyped-def]
    return check_claims(claims, POSITIVE, [], budget_limits(), evidence=evidence)


@pytest.mark.parametrize(
    "claim",
    [
        r"\Gamma^r_{tt} = \frac{M}{r^2}\left(1 - \frac{2M}{r}\right)",
        r"\Gamma^{r}_{tt} = \frac{M(r-2M)}{r^3}",
        r"\Gamma^t_{tr} = \frac{M}{r^2 (1 - 2M/r)}",
        r"\Gamma^{r}{}_{rr} = \frac{-M}{r(r-2M)}",
        r"\Gamma^r_{\theta\theta} = -(r - 2M)",
        r"\Gamma^r_{\phi\phi} = -r\left(1-\frac{2M}{r}\right)\sin^2\theta",
        r"\Gamma^\theta_{r\theta} = 1/r",
        r"\Gamma^{\theta}_{\phi\phi} = -\frac{1}{2}\sin(2\theta)",
        r"\Gamma^{\phi}{}_{\theta\,\phi} = \frac{\cos\theta}{\sin\theta}",
        r"\Gamma^{\phi}_{r}{}_{\phi} = \frac{1}{r}",
        r"\frac{1}{r} = \Gamma^{\phi}_{r\phi}",
        r"\Gamma^{r}\,_{tt} = \frac{M(r-2M)}{r^3}",
    ],
)
def test_a_restated_christoffel_row_with_reordered_algebra_is_supported(claim: str) -> None:
    (result,) = gamma([claim])
    assert result.status == "supported", result
    assert result.evidence_rule == "same_indexed_label"
    assert result.evidence_source == "r1"
    assert result.restrictions == GEOMETRY_RESTRICTIONS


@pytest.mark.parametrize(
    "wrong",
    [
        # a wrong index: the same value under another component, and the symmetric partner (no symmetry is used)
        r"\Gamma^t_{tt} = \frac{M(r-2M)}{r^3}",
        r"\Gamma^{\theta}_{\theta r} = \frac{1}{r}",
        r"\Gamma_{r}^{\theta}{}_{\theta} = \frac{1}{r}",
        # a wrong sign
        r"\Gamma^r_{tt} = -\frac{M(r-2M)}{r^3}",
        # a different kernel letter
        r"\gamma^r_{tt} = \frac{M(r-2M)}{r^3}",
        r"G^r_{tt} = \frac{M(r-2M)}{r^3}",
        # a 1e-6 factor
        r"\Gamma^\theta_{r\theta} = \frac{1.000001}{r}",
        # a dropped term
        r"\Gamma^r_{tt} = \frac{M}{r^2}",
    ],
)
def test_a_wrong_indexed_row_stays_unchecked_never_contradicted(wrong: str) -> None:
    (result,) = gamma([wrong])
    assert result.status == "unverified", result
    assert result.evidence_rule is None
    assert result.kind == "relation"


def test_a_wrong_value_names_the_verified_row_and_is_not_called_false() -> None:
    (result,) = gamma([r"\Gamma^r_{tt} = \frac{M}{r^2}"])
    assert "lists $" + SCHWARZSCHILD[1] + "$" in result.detail
    assert "not shown to be equivalent" in result.detail
    assert "false" not in result.detail and "contradict" not in result.detail


def test_a_label_with_no_verified_row_is_unchecked_with_a_plain_reason_not_unparsed() -> None:
    for evidence in (GAMMA_EVIDENCE, []):
        (result,) = gamma([r"\Gamma^{t}{}_{\theta\theta} = 0"], evidence)
        assert result.status == "unverified", result
        assert "no verified result in this conversation lists a component" in result.detail


def test_two_labels_are_never_compared() -> None:
    (result,) = gamma([r"\Gamma^\theta_{r\theta} = \Gamma^\phi_{r\phi}"])
    assert result.status == "unverified"
    assert "relates indexed components" in result.detail


def test_the_basis_of_an_indexed_link_is_symbolic_only_when_the_row_is() -> None:
    claim = r"\Gamma^r_{\theta\theta} = -(r - 2M)"
    (numeric,) = gamma([claim])
    assert numeric.evidence_basis == "numeric"
    symbolic = [e.model_copy(update={"basis": "symbolic"}) for e in GAMMA_EVIDENCE]
    (proved,) = gamma([claim], symbolic)
    assert proved.evidence_basis == "symbolic"


def test_an_upper_only_label_is_a_label_when_a_row_has_its_kernel() -> None:
    # Read as a power, T^{tr} and T^{rt} are both T**(t*r): the antisymmetric partner used to "match" its row.
    evidence = [ClaimEvidence(latex=r"T^{t r} = \frac{q}{r^{2}}", source="r3")]
    (same,) = gamma([r"T^{tr} = q/r^2"], evidence)
    assert same.status == "supported" and same.evidence_rule == "same_indexed_label"
    (swapped,) = gamma([r"T^{rt} = q/r^2"], evidence)
    assert swapped.status == "unverified", swapped


@pytest.mark.parametrize(
    ("claim", "status"),
    [
        (r"e^{i\pi} = -1", "holds"),  # a power, never a label without a row of that kernel
        (r"x^{2} = x \cdot x", "holds"),  # digits are not indices
    ],
)
def test_powers_are_still_checked_as_before(claim: str, status: str) -> None:
    (result,) = gamma([claim])
    assert result.status == status, result


def test_a_plain_subscripted_name_keeps_the_existing_rules() -> None:
    # `R_{t t}` is read as the symbol R_tt: rule 1 compares it, as it did before the indexed labels.
    evidence = [ClaimEvidence(latex=r"R_{t t} = 0", source="r4"), *GAMMA_EVIDENCE]
    (result,) = gamma([r"R_{tt} = 0"], evidence)
    assert result.status == "supported" and result.evidence_rule == "same_left_side"


# --- derivative and integral notation (rule 6, `operation_evidence.py`) -----------------------------------
#
# A derivative or integral a tool verified is restated in the notation of the operation. The claim is linked only
# if the operator, the variable (and order, or the bounds) and the operand are exactly the call's and the other
# sides are equivalent to its result. Every wrong variant stays unchecked, never contradicted.

from minerva_engine.operation_evidence import OperationEvidence, read_notation  # noqa: E402

GAS = {"P": ["positive"], "R": ["positive"], "T": ["positive"], "n": ["positive"]}
DERIVATIVE = OperationEvidence(
    source="r1",
    kind="derivative",
    expression_latex=r"\frac{R T n}{P}",
    variable="T",
    result_latex=r"\frac{R n}{P}",
    assumptions=GAS,
    restrictions=[r"P \neq 0"],
)
SECOND = OperationEvidence(
    source="r2",
    kind="derivative",
    expression_latex=r"x^{4}",
    variable="x",
    order=2,
    result_latex=r"12 x^{2}",
)
ANTIDERIVATIVE = OperationEvidence(
    source="r3",
    kind="integral",
    expression_latex=r"x \cos{\left(x \right)}",
    variable="x",
    result_latex=r"x \sin{\left(x \right)} + \cos{\left(x \right)}",
    basis="symbolic",
)
GAUSS = OperationEvidence(
    source="r4",
    kind="integral",
    expression_latex=r"\exp(-y^2/2)",
    variable="y",
    definite=True,
    lower_latex=r"-\infty",
    upper_latex=r"\infty",
    result_latex=r"\sqrt{2} \sqrt{\pi}",
    restrictions=[r"\text{converges}"],
)
OPERATIONS = [DERIVATIVE, SECOND, ANTIDERIVATIVE, GAUSS]


def runo(claims: list[str], operations: list[OperationEvidence] = OPERATIONS):  # type: ignore[no-untyped-def]
    return check_claims(claims, {}, [], budget_limits(), operations=operations)


@pytest.mark.parametrize(
    ("claim", "source"),
    [
        (r"\frac{d}{dT}\left(\frac{nRT}{P}\right) = \frac{nR}{P}", "r1"),
        (r"\frac{\partial}{\partial T}\left(\frac{nRT}{P}\right) = \frac{nR}{P}", "r1"),
        (r"\frac{\mathrm{d}}{\mathrm{d}T}\frac{nRT}{P} = \frac{nR}{P}", "r1"),
        (r"\dfrac{d}{dT}\left[\frac{nRT}{P}\right] = \frac{R}{P}n", "r1"),
        (r"\frac{nR}{P} = \frac{d}{dT}\left(\frac{nRT}{P}\right)", "r1"),
        (r"\frac{d}{dT}\left(\frac{R}{P} n T\right) = \frac{nR}{P}", "r1"),
        (r"\frac{d^{2}}{dx^{2}}\left(x^4\right) = 12x^2", "r2"),
        (r"\frac{\partial^2}{\partial x^2} x^4 = 12 x^2", "r2"),
        (r"\int x\cos x\,dx = x\sin x + \cos x", "r3"),
        (r"\int x\cos x\,dx = x\sin x + \cos x + C", "r3"),
        (r"\int x \cos(x) \, \mathrm{d}x = \cos x + x \sin x + K", "r3"),
        (r"\int_{-\infty}^{\infty} \exp(-y^2/2)\,dy = \sqrt{2\pi}", "r4"),
        (r"\int_{-\infty}^{\infty}\exp(-y^2/2)\,dy = \sqrt{2}\sqrt{\pi} = \sqrt{2\pi}", "r4"),
        (r"\sqrt{2\pi} = \int_{-\infty}^{\infty} \exp\left(-\frac{y^{2}}{2}\right) dy", "r4"),
    ],
)
def test_a_restated_derivative_or_integral_is_supported(claim: str, source: str) -> None:
    (result,) = runo([claim])
    assert result.status == "supported", result
    assert result.evidence_rule == "operation"
    assert result.evidence_source == source


def test_restrictions_and_the_way_the_tool_established_the_result_travel_with_the_match() -> None:
    (derivative,) = runo([r"\frac{d}{dT}\left(\frac{nRT}{P}\right) = \frac{nR}{P}"])
    assert derivative.restrictions == [r"P \neq 0"]
    assert derivative.evidence_basis == "numeric"  # the derivative check has no symbolic zero
    (definite,) = runo([r"\int_{-\infty}^{\infty} \exp(-y^2/2)\,dy = \sqrt{2\pi}"])
    assert definite.restrictions == [r"\text{converges}"]
    assert definite.evidence_basis == "numeric"


def test_it_is_proved_only_if_the_tool_check_and_the_link_were_symbolic_zeros() -> None:
    claim = r"\int x\cos x\,dx = x\sin x + \cos x + C"
    (both,) = runo([claim])
    assert both.evidence_basis == "symbolic"
    numeric_tool = ANTIDERIVATIVE.model_copy(update={"basis": "numeric"})
    (only_link,) = runo([claim], [numeric_tool])
    assert only_link.status == "supported"
    assert only_link.evidence_basis == "numeric"


@pytest.mark.parametrize(
    "claim",
    [
        # wrong right side: sign, factor, 1e-6, a dropped factor
        r"\frac{d}{dT}\left(\frac{nRT}{P}\right) = -\frac{nR}{P}",
        r"\frac{d}{dT}\left(\frac{nRT}{P}\right) = \frac{2nR}{P}",
        r"\frac{d}{dT}\left(\frac{nRT}{P}\right) = \left(1+10^{-6}\right)\frac{nR}{P}",
        r"\frac{d}{dT}\left(\frac{nRT}{P}\right) = \frac{R}{P}",
        r"\frac{d}{dT}\left(\frac{nRT}{P}\right) = \frac{nRT}{P}",
        # wrong variable
        r"\frac{d}{dP}\left(\frac{nRT}{P}\right) = \frac{nR}{P}",
        r"\frac{d}{dn}\left(\frac{nRT}{P}\right) = \frac{nR}{P}",
        # wrong expression: a different function
        r"\frac{d}{dT}\left(\frac{nRT}{P^2}\right) = \frac{nR}{P}",
        r"\frac{d}{dT}\left(\frac{nRT}{P} + T\right) = \frac{nR}{P}",
        r"\frac{d}{dT}\left(\frac{nRT^{2}}{P}\right) = \frac{nR}{P}",
        # wrong order: the verified ones are the first derivative, and for x^4 the second
        r"\frac{d^{2}}{dT^{2}}\left(\frac{nRT}{P}\right) = \frac{nR}{P}",
        r"\frac{d}{dx}\left(x^4\right) = 12x^2",
        r"\frac{d^{3}}{dx^{3}}\left(x^4\right) = 12x^2",
        r"\frac{d^{2}}{dx^{2}}\left(x^4\right) = 4x^3",
    ],
)
def test_a_wrong_derivative_stays_unchecked_never_contradicted(claim: str) -> None:
    (result,) = runo([claim])
    assert result.status == "unverified", result
    assert result.evidence_rule is None


@pytest.mark.parametrize(
    "claim",
    [
        r"\int x\cos x\,dx = x\sin x - \cos x",  # sign
        r"\int x\cos x\,dx = 2x\sin x + \cos x",
        r"\int x\cos x\,dx = \left(1+10^{-6}\right)\left(x\sin x + \cos x\right)",
        r"\int x\cos x\,dx = x\sin x + \cos x + 5",  # a numeric offset is not "the constant of integration"
        r"\int x\cos x\,dx = x\sin x + \cos x + x",  # a symbol the integrand contains is not a constant
        r"\int x\sin x\,dx = x\sin x + \cos x",  # a different integrand
        r"\int x\cos x\,dt = x\sin x + \cos x",  # a different variable
        r"\int_0^1 x\cos x\,dx = x\sin x + \cos x",  # bounds the call did not have
        r"\int_{-\infty}^{\infty}\exp(-y^2/2)\,dy = \sqrt{2\pi}\left(1+10^{-6}\right)",
        r"\int_{-\infty}^{\infty}\exp(-y^2/2)\,dy = \sqrt{2\pi} + C",  # no constant for a definite integral
        r"\int_{0}^{\infty}\exp(-y^2/2)\,dy = \sqrt{2\pi}",  # other bounds
        r"\int_{\infty}^{-\infty}\exp(-y^2/2)\,dy = \sqrt{2\pi}",  # swapped bounds
        r"\int_{-\infty}^{\infty}\exp(-y^2)\,dy = \sqrt{2\pi}",  # a different integrand
        r"\int_{-\infty}^{\infty}\exp(-y^2/2)\,dx = \sqrt{2\pi}",  # a different variable
        r"\int\exp(-y^2/2)\,dy = \sqrt{2\pi}",  # the call was definite: no bounds is another statement
    ],
)
def test_a_wrong_integral_stays_unchecked_never_contradicted(claim: str) -> None:
    (result,) = runo([claim])
    assert result.status != "supported", result
    assert result.status != "fails", result
    assert result.evidence_rule is None


def test_a_result_no_tool_verified_is_not_linked() -> None:
    claim = r"\frac{d}{dT}\left(\frac{nRT}{P}\right) = \frac{nR}{P}"
    (without,) = runo([claim], [])
    assert without.status == "unverified"
    assert without.evidence_rule is None
    (other,) = runo([claim], [SECOND, ANTIDERIVATIVE, GAUSS])
    assert other.status == "unverified"


def test_a_derivative_is_not_an_integral_of_the_same_function() -> None:
    (result,) = runo([r"\int x^4\,dx = 12x^2"])
    assert result.status != "supported"
    (reverse,) = runo([r"\frac{d}{dx}\left(x\cos x\right) = x\sin x + \cos x"])
    assert reverse.status != "supported"


@pytest.mark.parametrize(
    "claim",
    [
        r"\frac{dx}{dy} = \frac{x}{y}",  # derivative notation is never a fraction of letters
        r"\frac{d}{dT}\frac{nRT}{P} + 1 = \frac{nR}{P} + 1",  # the scope of the operator is not decided here
        r"\frac{d}{dT}\left(\frac{nRT}{P}\right) = \frac{d}{dT}\left(\frac{nRT}{P}\right)",  # both sides
        r"\frac{\partial^{2}}{\partial T\,\partial P}\left(\frac{nRT}{P}\right) = -\frac{nR}{P^{2}}",
        r"\frac{d}{dT}\left.\left(\frac{nRT}{P}\right)\right|_{T=1} = \frac{nR}{P}",  # at a point
        r"\left(\frac{\partial V}{\partial T}\right)_P = \frac{nR}{P}",  # not a closed shape
        r"V'(T) = \frac{nR}{P}",
        r"\int\int \frac{nRT}{P}\,dT\,dT = \frac{nR}{P}",
    ],
)
def test_notation_outside_the_closed_grammar_is_not_read(claim: str) -> None:
    (result,) = runo([claim])
    assert result.status != "supported", result
    assert result.status != "fails", result


def test_the_notation_reader_is_closed() -> None:
    assert read_notation(r"\frac{dx}{dy}") is None
    assert read_notation(r"\frac{d}{dx}") is None  # an operator with no operand
    assert read_notation(r"\frac{d}{dy}\left(x\right)") is not None
    assert read_notation(r"\frac{d}{\partial x} x") is None  # d and partial are not mixed
    assert read_notation(r"\frac{d^2}{dx} x") is None  # the orders must agree
    assert read_notation(r"\frac{d}{dx} -x") is None
    assert read_notation(r"\int_0 x\,dx") is None  # both bounds or none
    assert read_notation(r"\int x\,dx\,dy") is None  # another differential in the operand
    assert read_notation(r"\int x dx + \int y dy") is None
    assert read_notation(r"\int x") is None


def test_a_declared_d_or_a_matrix_is_never_read_as_an_operator() -> None:
    claim = r"\frac{d}{dT}\left(\frac{nRT}{P}\right) = \frac{nR}{P}"
    declared = check_claims(
        [claim], {"d": ["positive"]}, [], budget_limits(), operations=OPERATIONS
    )
    assert declared[0].status != "supported"
    as_matrix = check_claims(
        [claim], {}, [], budget_limits(), matrices=["P"], operations=OPERATIONS
    )
    assert as_matrix[0].status != "supported"
    d_symbol = DERIVATIVE.model_copy(update={"expression_latex": r"d T"})
    (result,) = runo([r"\frac{d}{dT}\left(dT\right) = d"], [d_symbol])
    assert result.status != "supported"


# --- A statistical-mechanics quantity restated under the tool's own name (QA 2026-12-16: a Fermi Xi with swapped signs) ---

XI = (
    r"\Xi = \left(1 + \mathrm{e}^{- \beta \left(\epsilon - \mu\right)}\right) "
    r"\left(1 + \mathrm{e}^{- \beta \left(2 \epsilon - \mu\right)}\right)"
)
XI_EVIDENCE = [ClaimEvidence(latex=XI, source="r1", role="statmech_quantity")]


def test_the_right_xi_is_supported() -> None:
    (result,) = run(
        [
            r"\Xi = (1 + \mathrm{e}^{-\beta(\epsilon-\mu)})(1 + \mathrm{e}^{-\beta(2\epsilon-\mu)})",
        ],
        XI_EVIDENCE,
    )
    assert result.status == "supported" and result.evidence_rule == "same_left_side"


@pytest.mark.parametrize(
    "wrong",
    [
        r"\Xi = (1 + \mathrm{e}^{-\beta\mu})(1 + \mathrm{e}^{\beta(\epsilon-\mu)})",  # the swapped signs of the QA reply
        r"\Xi = (1 + \mathrm{e}^{\beta(\epsilon-\mu)})(1 + \mathrm{e}^{-\beta(2\epsilon-\mu)})",
        r"\Xi = (1 + 1.000001 \mathrm{e}^{-\beta(\epsilon-\mu)})(1 + \mathrm{e}^{-\beta(2\epsilon-\mu)})",
    ],
)
def test_a_wrong_xi_is_a_mismatch_and_never_supported(wrong: str) -> None:
    (result,) = run([wrong], XI_EVIDENCE)
    assert result.status == "unverified" and result.evidence_rule == "mismatch"
    assert result.evidence_source == "r1"


def test_a_statmech_name_is_never_the_models_own_label() -> None:
    # rule 3 (the name is the model's) is for conserved quantities only: `Y = <the Xi expression>` is not linked
    (result,) = run([XI.replace(r"\Xi", "Y")], XI_EVIDENCE)
    assert result.status != "supported"


def test_plain_e_in_xi_matches_exp_and_a_wrong_sign_still_differs() -> None:
    evidence = [
        ClaimEvidence(
            latex=r"\Xi = (1 + \exp(-\beta(\epsilon-\mu)))^2",
            source="r1",
            role="statmech_quantity",
        )
    ]
    (result,) = run([r"\Xi = (1 + e^{-\beta(\epsilon-\mu)})^2"], evidence)
    assert result.evidence_rule != "mismatch"
    assert result.status == "supported"
    (wrong,) = run([r"\Xi = (1 + \exp(\beta(\epsilon-\mu)))^2"], evidence)
    assert wrong.evidence_rule == "mismatch"


def test_declared_i_remains_an_ordinary_symbol_in_mismatch() -> None:
    evidence = [ClaimEvidence(latex="U = 2 i", source="r1", role="statmech_quantity")]
    (result,) = check_claims(["U = i"], {"i": ["positive"]}, [], budget_limits(), evidence=evidence)
    assert result.evidence_rule == "mismatch"


Z_TWO_LEVELS = [
    ClaimEvidence(
        latex=r"Z = g_1 \mathrm{e}^{-\beta E_1} + g_2 \mathrm{e}^{-\beta E_2}",
        source="r1",
        role="conserved",
    )
]


def test_a_result_with_its_letters_exchanged_is_not_said_to_differ() -> None:
    (result,) = run(
        [r"Z = g_1 \mathrm{e}^{-\beta\varepsilon_1} + g_2 \mathrm{e}^{-\beta\varepsilon_2}"],
        Z_TWO_LEVELS,
    )
    assert result.status != "supported"  # which letter stands for which was not stated
    assert result.evidence_rule != "mismatch"


@pytest.mark.parametrize(
    "wrong",
    [
        r"Z = g_1 \mathrm{e}^{-\beta\varepsilon_1} - g_2 \mathrm{e}^{-\beta\varepsilon_2}",  # a sign
        r"Z = g_1 \mathrm{e}^{-\beta\varepsilon_1} + g_1 \mathrm{e}^{-\beta\varepsilon_2}",  # a weight
        r"Z = g_1 \mathrm{e}^{-\beta\varepsilon_1} + 1.000001 g_2 \mathrm{e}^{-\beta\varepsilon_2}",
        r"Z = g_1 \mathrm{e}^{-\beta E_1} + g_2 \mathrm{e}^{\beta E_2}",  # the same letters, wrong
    ],
)
def test_exchanged_letters_do_not_hide_a_wrong_result(wrong: str) -> None:
    (result,) = run([wrong], Z_TWO_LEVELS)
    assert result.status == "unverified" and result.evidence_rule == "mismatch"


MOMENTS = [
    OperationEvidence(
        source=f"r{k}",
        kind="integral",
        expression_latex=rf"x^{{{k}}} \cos{{\left(\pi x \right)}}",
        variable="x",
        definite=True,
        lower_latex="0",
        upper_latex="1",
        result_latex=r"- \frac{2}{\pi^{2}}",
        restrictions=[f"c_{k}"],
    )
    for k in (1, 2)
]


def test_a_chain_of_two_verified_integrals_with_one_value_is_supported() -> None:
    first, second = r"\int_0^1 x\cos(\pi x)\,dx", r"\int_0^1 x^2\cos(\pi x)\,dx"
    (chain,) = runo([rf"{first}={second}=-\frac{{2}}{{\pi^2}}"], MOMENTS)
    assert chain.status == "supported" and chain.evidence_source == "r1, r2"
    assert chain.restrictions == ["c_1", "c_2"]
    wrong = [
        rf"{first}={second}=\frac{{2}}{{\pi^2}}",  # sign
        rf"{first}=\int_0^1 x^3\cos(\pi x)\,dx=-\frac{{2}}{{\pi^2}}",  # one integral nobody computed
        rf"{first}={second}",  # no value: nothing a call established by itself
    ]
    for claim in wrong:
        assert runo([claim], MOMENTS)[0].status not in {"supported", "fails"}, claim


TWO_LEVEL_CARD = [
    ClaimEvidence(latex=latex, source="r1", role="statmech_quantity")
    for latex in (
        r"Z = g_{1} \mathrm{e}^{- \frac{e_{1}}{T k_{B}}} + g_{2} \mathrm{e}^{- \frac{e_{2}}{T k_{B}}}",
        r"U = \frac{e_{1} g_{1} \mathrm{e}^{\frac{e_{2}}{T k_{B}}} + e_{2} g_{2} \mathrm{e}^{\frac{e_{1}}{T k_{B}}}}"
        r"{g_{1} \mathrm{e}^{\frac{e_{2}}{T k_{B}}} + g_{2} \mathrm{e}^{\frac{e_{1}}{T k_{B}}}}",
        r"S = k_{B} \left(\log{\left(g_{1} \mathrm{e}^{- \frac{e_{1}}{T k_{B}}} + g_{2} \mathrm{e}^{- \frac{e_{2}}{T k_{B}}}\right)}"
        r" + \frac{e_{1} g_{1} \mathrm{e}^{\frac{e_{2}}{T k_{B}}} + e_{2} g_{2} \mathrm{e}^{\frac{e_{1}}{T k_{B}}}}"
        r"{T k_{B} \left(g_{1} \mathrm{e}^{\frac{e_{2}}{T k_{B}}} + g_{2} \mathrm{e}^{\frac{e_{1}}{T k_{B}}}\right)}\right)",
    )
]


@pytest.mark.parametrize(
    ("right", "wrong"),
    [
        (
            r"Z = g_1 e^{-\varepsilon_1/kT} + g_2 e^{-\varepsilon_2/kT}",
            r"Z = g_1 e^{-\varepsilon_1/kT} - g_2 e^{-\varepsilon_2/kT}",
        ),
        (r"S = k_B(\ln Z + U/kT)", r"S = k_B(\ln Z - U/kT)"),
        (r"S = k_B \ln Z + \frac{U}{T}", r"S = k_B \ln Z + \frac{2U}{T}"),
    ],
)
def test_a_relation_between_the_cards_own_quantities_is_not_a_conflict(
    right: str, wrong: str
) -> None:
    """Re-test of p10: S = k(ln Z + U/kT) was marked as conflicting with the card that shows S, Z and U."""
    assert run([r"k = k_B", right], TWO_LEVEL_CARD)[1].evidence_rule != "mismatch"
    assert run([r"k = k_B", wrong], TWO_LEVEL_CARD)[1].evidence_rule == "mismatch"


# The frequency row of a verified `perturbation_series` (van der Pol, order 2) as the tool prints it.
FREQUENCY = [
    ClaimEvidence(
        latex=r"\omega = 1 + \epsilon^{2} \left(- \frac{1}{16}\right) + O(\epsilon^{3})",
        source="r1",
    )
]


@pytest.mark.parametrize(
    "claim",
    [
        r"\omega = 1 - \frac{\epsilon^2}{16} + O(\epsilon^3)",
        r"\omega = 1 - \frac{1}{16}\epsilon^2 + \mathcal{O}\left(\epsilon^3\right)",
    ],
)
def test_a_truncated_expansion_restated_with_its_remainder_is_supported(claim: str) -> None:
    [found] = run([claim], FREQUENCY)
    assert found.status == "supported" and found.evidence_source == "r1"
    assert found.evidence_basis == "numeric"


@pytest.mark.parametrize(
    "claim",
    [
        r"\omega = 1 + \frac{\epsilon^2}{16} + O(\epsilon^3)",  # a sign
        r"\omega = 1 - \frac{\epsilon^2}{16.0001} + O(\epsilon^3)",  # a small factor
        r"\omega = 1 - \frac{\epsilon}{16} + O(\epsilon^3)",  # the wrong order
        r"\omega = 1 - \frac{\epsilon^2}{16} + O(\epsilon^4)",  # a remainder nobody established
        r"\omega = 1 + O(\epsilon^3)",  # a dropped term
        r"\Omega = 1 - \frac{\epsilon^2}{16} + O(\epsilon^3)",  # another quantity
    ],
)
def test_a_changed_truncated_expansion_stays_unchecked(claim: str) -> None:
    [found] = run([claim], FREQUENCY)
    assert found.status == "unverified"
