"""``bilinear_decompose`` and the accepted spellings of ``bilinear`` (sigma as a commutator, primed momenta)."""

from __future__ import annotations

import pytest
from minerva_engine.qft.dirac_algebra import DiracAlgebraInput, dirac_algebra

BASE = {
    "signature": "+---",
    "clifford": "+",
    "momenta": ["p_f", "p_i"],
    "electron_mass": "m",  # not repeated in scalars: it is declared by being the mass
    "definitions": ["q = p_f - p_i", "P = p_f + p_i"],
}
V = r"\bar{u}(p_f)\gamma^\mu u(p_i)"
A = r"\bar{u}(p_f)\gamma^\mu\gamma^5 u(p_i)"
VEC = [
    r"\bar{u}(p_f)\frac{P^\mu}{2m}u(p_i)",
    r"\bar{u}(p_f)\frac{i\sigma^{\mu\nu}q_\nu}{2m}u(p_i)",
]
AX = [
    r"\bar{u}(p_f)\frac{q^\mu\gamma^5}{2m}u(p_i)",
    r"\bar{u}(p_f)\frac{i\sigma^{\mu\nu}P_\nu\gamma^5}{2m}u(p_i)",
]


def run(action: str, **kw: object):  # type: ignore[no-untyped-def]
    return dirac_algebra(DiracAlgebraInput(action=action, **{**BASE, **kw}))  # type: ignore[arg-type]


def coefs(report) -> list[str]:  # type: ignore[no-untyped-def]
    return [r.latex.split("= ")[1] for r in report.rows if r.label.startswith("Coefficient")]


def test_vector_gordon_decomposes_with_unit_coefficients() -> None:
    r = run("bilinear_decompose", expression=V, structures=VEC)
    assert r.status == "ok", r.message
    assert coefs(r) == ["1", "1"]
    assert all(c.passed for c in r.checks) and len(r.checks) == 2
    assert any("q = p_f - p_i" in c for c in r.conditions)


def test_axial_gordon_decomposes() -> None:
    r = run("bilinear_decompose", expression=A, structures=AX)
    assert r.status == "ok", r.message
    assert coefs(r) == ["1", "1"]


def test_a_wrong_sign_convention_for_q_changes_the_coefficient_it_reports() -> None:
    r = run(
        "bilinear_decompose",
        expression=V,
        structures=VEC,
        definitions=["q = p_i - p_f", "P = p_f + p_i"],
    )
    assert r.status == "ok"
    assert coefs(r) == ["1", "-1"]  # never silently the textbook +1


def test_a_basis_without_a_solution_is_no_fit_and_shows_nothing() -> None:
    r = run("bilinear_decompose", expression=V, structures=VEC[:1])
    assert r.status != "ok" and "no_fit" in r.message
    assert not r.rows
    r2 = run("bilinear_decompose", expression=A, structures=VEC)
    assert r2.status != "ok" and "no_fit" in r2.message


def test_dependent_structures_are_refused() -> None:
    r = run(
        "bilinear_decompose", expression=V, structures=[VEC[0], VEC[0].replace("2m", "4m"), VEC[1]]
    )
    assert r.status != "ok" and "structures_dependent" in r.message


def test_decompose_needs_structures_and_conventions() -> None:
    assert run("bilinear_decompose", expression=V).status != "ok"
    assert run("bilinear_decompose", expression=V, structures=VEC, signature=None).status != "ok"


GORDON = {
    "action": "bilinear",
    **BASE,
}


def test_sigma_as_a_commutator_and_a_primed_momentum_are_read() -> None:
    kw = {"momenta": ["p_prime", "p"], "definitions": ["q = p_prime - p", "P = p_prime + p"]}
    left = r"\bar{u}(p')\gamma^\mu u(p)"

    def check(sigma_term: str):  # type: ignore[no-untyped-def]
        return dirac_algebra(
            DiracAlgebraInput(
                **{**GORDON, **kw},  # type: ignore[arg-type]
                expression=left,
                other=rf"\bar{{u}}(p')\left[\frac{{P^\mu}}{{2m}} + {sigma_term}\frac{{q_\nu}}{{2m}}\right]u(p)",
            )
        )

    # i * sigma with sigma = (i/2)[gamma^mu, gamma^nu]: the textbook identity
    ok = check(r"i\,\frac{i}{2}[\gamma^\mu,\gamma^\nu]")
    assert ok.status == "ok" and ok.message.startswith("holds"), ok.message
    # the commutator spelling is sigma itself, so without the extra i this is a different statement: a verdict
    bad = check(r"\frac{i}{2}[\gamma^\mu,\gamma^\nu]")
    assert bad.status == "ok" and bad.message.startswith("fails")


def test_a_prime_written_as_a_superscript_is_read() -> None:
    r = dirac_algebra(
        DiracAlgebraInput(
            **{
                **GORDON,
                "momenta": ["p_prime", "p"],
                "definitions": ["q = p_prime - p", "P = p_prime + p"],
            },  # type: ignore[arg-type]
            expression=r"\bar{u}(p^{\prime})\gamma^\mu u(p)",
            other=r"\bar{u}(p_prime)\left[\frac{P^\mu}{2m} + i\sigma^{\mu\nu}\frac{q_\nu}{2m}\right]u(p)",
        )
    )
    assert r.status == "ok" and r.message.startswith("holds"), r.message


def test_the_mass_need_not_be_listed_in_scalars() -> None:
    r = dirac_algebra(
        DiracAlgebraInput(
            **GORDON,  # type: ignore[arg-type]
            expression=V,
            other=r"\bar{u}(p_f)\left[\frac{P^\mu}{2m} + i\sigma^{\mu\nu}\frac{q_\nu}{2m}\right]u(p_i)",
        )
    )
    assert r.status == "ok" and r.message.startswith("holds"), r.message


def _gordon_with(mark: str, kw: dict[str, object], sign: str):  # type: ignore[no-untyped-def]
    return dirac_algebra(
        DiracAlgebraInput(
            **{**GORDON, **kw},  # type: ignore[arg-type]
            expression=rf"\bar{{u}}({mark})\gamma^\mu u(p)",
            other=rf"\bar{{u}}({mark})\left[\frac{{P^\mu}}{{2m}} {sign} i\sigma^{{\mu\nu}}"
            rf"\frac{{q_\nu}}{{2m}}\right]u(p)",
        )
    )


@pytest.mark.parametrize(
    ("declared", "mark"), [("p'", "p'"), (r"p^{\prime}", "p'"), ("p''", "p''")]
)
def test_a_primed_momentum_may_be_declared_with_its_prime(declared: str, mark: str) -> None:
    """QA re-test: `momenta: ["p'", "p"]` was refused by the schema although the reader reads `p'` in the
    expression. A declared `p'` (one or two primes, or `p^{\\prime}`) is the reader's `p_prime`."""
    kw: dict[str, object] = {
        "momenta": [declared, "p"],
        "definitions": [f"q = {mark} - p", f"P = {mark} + p"],
    }
    ok = _gordon_with(mark, kw, "+")
    assert ok.status == "ok" and ok.message.startswith("holds"), ok.message
    wrong = _gordon_with(mark, kw, "-")
    assert wrong.status == "ok" and wrong.message.startswith("fails")
    dec = dirac_algebra(
        DiracAlgebraInput(
            action="bilinear_decompose",
            **{**BASE, **kw},  # type: ignore[arg-type]
            expression=rf"\bar{{u}}({mark})\gamma^\mu u(p)",
            structures=[
                rf"\bar{{u}}({mark})\frac{{P^\mu}}{{2m}}u(p)",
                rf"\bar{{u}}({mark})\frac{{i\sigma^{{\mu\nu}}q_\nu}}{{2m}}u(p)",
            ],
        )
    )
    assert dec.status == "ok", dec.message
    assert coefs(dec) == ["1", "1"]


def test_one_and_two_primes_are_different_momenta() -> None:
    kw = {"momenta": ["p''", "p'"], "definitions": ["q = p'' - p'", "P = p'' + p'"]}
    r = dirac_algebra(
        DiracAlgebraInput(
            **{**GORDON, **kw},  # type: ignore[arg-type]
            expression=r"\bar{u}(p'')\gamma^\mu u(p')",
            other=r"\bar{u}(p'')\left[\frac{P^\mu}{2m} + i\sigma^{\mu\nu}\frac{q_\nu}{2m}\right]u(p')",
        )
    )
    assert r.status == "ok" and r.message.startswith("holds"), r.message
