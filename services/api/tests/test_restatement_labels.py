"""Checked named card rows keep the quantity, representation and approximation type."""

import pytest
from minerva_api.agent.loop import claim_evidence
from minerva_api.agent.segments import normalize
from minerva_api.agent.tools import ToolContext, execute
from minerva_engine import Engine
from minerva_engine.claims import check_claims
from minerva_engine.models import Limits
from minerva_engine.testing import budget_limits
from minerva_knowledge import KnowledgeBase


@pytest.fixture(scope="module")
def ctx():
    return ToolContext(engine=Engine(budget_limits()), kb=KnowledgeBase.load())


def check(output, good, *wrong):
    assert output.status == "ok" and output.evidence.accepted
    verified = claim_evidence(
        [],
        [dict(status="ok", verified_latex=output.known_latex, formula_roles=output.formula_roles)],
    )
    checks = check_claims([good, *wrong], {}, [], Limits(), evidence=verified)
    assert checks[0].status == "supported", checks
    for result in checks[1:]:
        assert result.status != "supported" and result.evidence_rule != "mismatch"


def test_rearranged_counterterm(ctx):
    out = execute(
        "dirac_algebra",
        dict(
            action="counterterm",
            signature="+---",
            interaction=r"-\frac{\lambda}{4!}\phi^4",
            loop_dimension="4-2eps",
            masses=["m"],
            scalars=["lambda", "m"],
            scheme="MSbar",
        ),
        ctx,
    )
    good = r"\delta m^2=\frac{m^2\lambda}{32\pi^2}(\ln(4\pi)-\gamma_E+\frac{1}{\epsilon})"
    check(out, good, good.replace("32", "16"), good.replace("m^2=", r"\lambda="))


def test_pv_restated_and_definitions_excluded(ctx):
    out = execute(
        "dirac_algebra",
        dict(
            action="passarino_veltman",
            signature="+---",
            clifford="+",
            masses=["m0", "m1"],
            scalars=["m0", "m1"],
            momentum_squared="2",
        ),
        ctx,
    )
    assert out.status == "ok", out.for_model
    assert len(out.known_latex) == 3
    assert all(f.startswith("B_") for f in out.known_latex)
    row = next(f for f in out.known_latex if f.startswith("B_1 "))
    assert normalize(row) == normalize(
        row.replace(r"\left(", r"\,(").replace(r"\right)", ")").replace("^{2}", "^2")
    )


def test_lie_rearranged_and_conjugate(ctx):
    out = execute("lie_algebra", dict(action="irrep", algebra="su(3)", irreps=["3"]), ctx)
    check(out, "C₂(3)=8/6", "C₂(3)=8/3", "C₂(8)=8/6")
    product = execute(
        "lie_algebra", dict(action="tensor_product", algebra="su(3)", irreps=["8", "8"]), ctx
    )
    known = {normalize(eq) for eq in product.known_latex}
    eq = "8 ⊗ 8 = 27 ⊕ 10 ⊕ 10̄ ⊕ 2·8 ⊕ 1"
    assert normalize(eq) in known
    assert normalize(eq[:-4]) not in known
    assert normalize(eq.replace("10̄", "10")) not in known
    assert normalize(eq.replace("2·8", "28")) not in known
    assert normalize("Ξ₁₂ = μ") == normalize(r"\Xi_{12}=\mu")


def test_sommerfeld_approximation_is_not_an_identity(ctx):
    out = execute(
        "statistical_mechanics",
        dict(
            action="approximate",
            system=dict(
                kind="density_of_states",
                variable="En",
                density="A*En**(1/2)",
                lower="0",
                upper="oo",
            ),
            assumptions={"A": ["positive"], "n": ["positive"]},
            method="sommerfeld",
            gas_statistics="fermi",
            degeneracy="1",
            number_density="n",
            order=2,
        ),
        ctx,
    )
    good = r"\mu(T)\approx E_F\left[1-\frac{\pi^2}{12}\left(\frac{k_B T}{E_F}\right)^2\right]"
    check(
        out,
        good,
        good.replace("12", "6"),
        good.replace(r"\approx", "="),
        good.replace("mu(T)", "mu(V)"),
    )


def test_bose_critical_temperature_preserves_zeta_argument_and_power(ctx):
    out = execute(
        "statistical_mechanics",
        dict(
            action="approximate",
            system=dict(
                kind="density_of_states",
                variable="En",
                density="A*En**(1/2)",
                lower="0",
                upper="oo",
            ),
            assumptions={"A": ["positive"], "n": ["positive"]},
            method="bec",
            gas_statistics="bose",
            degeneracy="1",
            number_density="n",
        ),
        ctx,
    )
    good = r"T_c = \frac{2^{2/3}\, n^{2/3}}{\pi^{1/3} A^{2/3} k_B\, \zeta(3/2)^{2/3}}."
    check(
        out,
        good,
        good.replace("3/2", "5/2"),
        good.replace("(3/2)^{2/3}", "(3/2)^{1/3}"),
        good.replace(r"\zeta(3/2)^{2/3}", "Z"),
    )
