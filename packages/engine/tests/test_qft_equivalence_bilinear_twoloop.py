"""equivalent, bilinear and two_loop actions of dirac_algebra: pins, wrong twins, refusals."""

import pytest
from minerva_engine.qft.dirac_algebra import DiracAlgebraInput, dirac_algebra

EQ = {"action": "equivalent", "signature": "+---", "clifford": "+", "dimension": "4"}
G4 = r"\gamma^\mu\gamma^\nu\gamma^\rho\gamma^\sigma\gamma_\mu"


def run(**kw: object):  # type: ignore[no-untyped-def]
    return dirac_algebra(DiracAlgebraInput(**kw))  # type: ignore[arg-type]


def test_equivalent_pin_and_wrong_twins() -> None:
    ok = run(**EQ, expression=G4, other=r"-2\gamma^\sigma\gamma^\rho\gamma^\nu")
    assert ok.status == "ok" and ok.message.startswith("equal")
    for wrong in (r"2\gamma^\sigma\gamma^\rho\gamma^\nu", r"-2\gamma^\rho\gamma^\sigma\gamma^\nu"):
        r = run(**EQ, expression=G4, other=wrong)
        assert r.status == "ok" and r.message.startswith("not equal")
        assert any(x.label == "Witness" for x in r.rows)


def test_equivalent_numeric_indices_and_refusals() -> None:
    assert run(**EQ, expression=r"\gamma^1\gamma^2", other=r"-\gamma^2\gamma^1").message.startswith(
        "equal"
    )
    assert run(**EQ, expression=r"\gamma^1\gamma^2", other=r"\gamma^2\gamma^1").message.startswith(
        "not equal"
    )
    assert run(**EQ, expression=r"\gamma^\mu", other=r"\gamma^\nu").status != "ok"
    missing = run(action="equivalent", dimension="4", expression=r"\gamma^1", other=r"\gamma^1")
    assert missing.status != "ok"


BIL = {
    "action": "bilinear",
    "signature": "+---",
    "clifford": "+",
    "momenta": ["p_f", "p_i"],
    "scalars": ["m"],
    "electron_mass": "m",
    "definitions": ["q = p_f - p_i", "P = p_f + p_i"],
}
VEC = r"\bar{u}(p_f)\gamma^\mu u(p_i)"


def _gordon(sign: str) -> str:
    return rf"\bar{{u}}(p_f)\left[\frac{{P^\mu}}{{2m}} {sign} i\sigma^{{\mu\nu}}\frac{{q_\nu}}{{2m}}\right]u(p_i)"


def _axial(s1: str, s2: str) -> str:
    return (
        rf"\bar{{u}}(p_f)\left[{s1}\frac{{q^\mu}}{{2m}}\gamma^5 {s2} "
        rf"i\sigma^{{\mu\nu}}\frac{{P_\nu}}{{2m}}\gamma^5\right]u(p_i)"
    )


def test_vector_gordon_sign_pin() -> None:
    assert run(**BIL, expression=VEC, other=_gordon("+")).message.startswith("holds")
    bad = run(**BIL, expression=VEC, other=_gordon("-"))
    assert bad.status == "ok" and bad.message.startswith("fails")
    assert any(x.label == "Witness" for x in bad.rows)


def test_axial_gordon_sign_pin() -> None:
    left = r"\bar{u}(p_f)\gamma^\mu\gamma^5 u(p_i)"
    assert run(**BIL, expression=left, other=_axial("+", "+")).message.startswith("holds")
    assert run(**BIL, expression=left, other=_axial("+", "-")).message.startswith("fails")
    assert run(**BIL, expression=left, other=_axial("-", "+")).message.startswith("fails")


def test_bilinear_needs_mass_and_conventions() -> None:
    no_mass = {k: v for k, v in BIL.items() if k != "electron_mass"}
    assert run(**no_mass, expression=VEC, other=_gordon("+")).status != "ok"
    no_conv = {k: v for k, v in BIL.items() if k not in ("signature", "clifford")}
    assert run(**no_conv, expression=VEC, other=_gordon("+")).status != "ok"


TL = {"action": "two_loop", "signature": "+---", "loop_dimension": "4-2eps", "scalars": ["m", "Q2"]}


def test_massless_sunset_single_pole() -> None:
    r = run(**TL, two_loop_kind="sunset", momentum_squared="-3")
    assert r.status == "ok"
    assert all(c.passed for c in r.checks)
    exp = next(x for x in r.rows if x.label.startswith("Expansion"))
    assert "epsilon^{2}" not in exp.latex and "\\epsilon}" in exp.latex.replace(
        "\\varepsilon", "\\epsilon}"
    )


def test_vacuum_tadpole_bubble_products() -> None:
    assert run(**TL, two_loop_kind="vacuum", masses=["m", "0", "0"]).status == "ok"
    assert run(**TL, two_loop_kind="tadpole_product", masses=["m", "2"]).status == "ok"
    assert run(**TL, two_loop_kind="bubble_product", momentum_squared="-Q2").status == "ok"


@pytest.mark.parametrize(
    "kw",
    [
        {"two_loop_kind": "sunset", "momentum_squared": "3"},
        {"two_loop_kind": "sunset", "momentum_squared": "-3", "masses": ["m", "0", "0"]},
        {"two_loop_kind": "vacuum", "masses": ["m", "m", "0"]},
        {"two_loop_kind": "tadpole_product", "masses": ["0", "2"]},
    ],
)
def test_two_loop_refusals(kw: dict[str, object]) -> None:
    assert run(**TL, **kw).status != "ok"


def test_the_spinor_mass_is_declared_by_electron_mass_but_other_names_are_not() -> None:
    """QA 2026-12-16: `m` missing from scalars was refused four times; now `electron_mass` declares it, and a
    different undeclared name in the formula is still refused with the way to declare it."""
    no_scalars = {**BIL, "scalars": []}
    ok = run(**no_scalars, expression=VEC, other=_gordon("+"))
    assert ok.status == "ok" and ok.message.startswith("holds")
    wrong = run(**no_scalars, expression=VEC, other=_gordon("+").replace("2m", "2M"))
    assert wrong.status != "ok"
    assert "`scalars`" in wrong.message
    assert wrong.diagnostic is not None and wrong.diagnostic.recoverable
    assert wrong.diagnostic.symbols == ["M"]


CONTRACTED = (
    r"\gamma^\mu\slashed{p}\slashed{q}\gamma_\mu + \slashed{p}\slashed{q} - \slashed{q}\slashed{p}"
)


@pytest.mark.parametrize("dot", [r"4p\cdot q", r"4 p \cdot q", r"4\,q\cdot p"])
def test_equivalent_reads_the_scalar_product_of_two_declared_momenta(dot: str) -> None:
    """QA re-test: `p\\cdot q` was refused as unread notation. Between two declared momenta it is their
    scalar product in the user's metric, evaluated from the same momenta as the slashes."""
    kw = {**EQ, "momenta": ["p", "q"], "expression": CONTRACTED}
    ok = run(**kw, other=rf"{dot} + \slashed{{p}}\slashed{{q}} - \slashed{{q}}\slashed{{p}}")
    assert ok.status == "ok" and ok.message.startswith("equal"), ok.message
    # wrong twin: 2 p.q instead of 4 p.q
    bad = run(
        **kw,
        other=rf"{dot.replace('4', '2')} + \slashed{{p}}\slashed{{q}} - \slashed{{q}}\slashed{{p}}",
    )
    assert bad.status == "ok" and bad.message.startswith("not equal")
    assert any(x.label == "Witness" for x in bad.rows)


def test_the_scalar_product_follows_the_users_signature() -> None:
    """With -+++ and {gamma, gamma} = -2g, pslash qslash + qslash pslash = -2 p.q in that metric."""
    kw = {
        **EQ,
        "signature": "-+++",
        "clifford": "-",
        "momenta": ["p", "q'"],
        "expression": r"\slashed{p}\slashed{q'} + \slashed{q'}\slashed{p}",
    }
    assert run(**kw, other=r"-2 p\cdot q'").message.startswith("equal")
    assert run(**kw, other=r"2 p\cdot q'").message.startswith("not equal")


def test_a_cdot_between_names_that_are_not_both_momenta_is_not_a_scalar_product() -> None:
    r = run(
        **EQ,
        momenta=["p"],
        scalars=["m"],
        expression=r"m \cdot \slashed{p}",
        other=r"\slashed{p} m",
    )
    assert r.message.startswith("equal"), r.message
    refused = run(**EQ, momenta=["p"], expression=r"p\cdot k", other=r"\gamma^1")
    assert refused.status != "ok"
