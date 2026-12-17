"""``dirac_algebra`` action ``counterterm``: one-loop MS and MS-bar counterterms of a real scalar phi^4 theory.

Expected values are derived by hand (see the module docstring): delta m^2 = lambda m^2 / (32 pi^2 eps),
delta lambda = 3 lambda^2 / (32 pi^2 eps), delta Z = 0 for L_int = -(lambda/4!) phi^4 at d = 4 - 2 eps.
"""

from __future__ import annotations

import pytest
from minerva_engine.models import Status
from minerva_engine.qft import counterterm as ct
from minerva_engine.qft.dirac_algebra import DiracAlgebraInput, dirac_algebra


def run(**over):  # type: ignore[no-untyped-def]
    base = {
        "action": "counterterm",
        "signature": "+---",
        "loop_dimension": "4-2eps",
        "scheme": "MS",
        "interaction": r"-\frac{\lambda}{4!}\phi^4",
        "scalars": ["lambda", "m"],
        "masses": ["m"],
    }
    return dirac_algebra(DiracAlgebraInput(**{**base, **over}))


def latex(report, label: str) -> str:  # type: ignore[no-untyped-def]
    return next(r.latex for r in report.rows if r.label.startswith(label))


def test_ms_counterterms_keep_the_loop_factor() -> None:
    report = run()
    assert report.status is Status.OK and all(c.passed for c in report.checks)
    assert (
        latex(report, "Mass")
        == r"\delta m^2 = \frac{\lambda m^{2}}{32 \pi^{2}}\,\frac{1}{\epsilon}"
    )
    assert latex(report, "Coupling") == (
        r"\delta \lambda = \frac{3 \lambda^{2}}{32 \pi^{2}}\,\frac{1}{\epsilon}"
    )
    assert latex(report, "Field") == r"\delta Z = 0"


def test_msbar_adds_the_euler_constant_and_ln_4pi() -> None:
    report = run(scheme="MSbar")
    assert report.status is Status.OK
    assert r"\gamma_E + \ln(4\pi)" in latex(report, "Mass")
    assert "32 \\pi^{2}" in latex(report, "Mass")


def test_another_normalisation_scales_the_counterterms() -> None:
    # L_int = -(lambda/4) phi^4 has g = 6 lambda: delta m^2 = 3 lambda m^2/(16 pi^2 eps), delta lambda = 18 lambda^2/(32 pi^2 eps)
    report = run(interaction=r"-\frac{\lambda}{4}\phi^4")
    assert report.status is Status.OK
    assert (
        latex(report, "Mass")
        == r"\delta m^2 = \frac{3 \lambda m^{2}}{16 \pi^{2}}\,\frac{1}{\epsilon}"
    )
    assert latex(report, "Coupling") == (
        r"\delta \lambda = \frac{9 \lambda^{2}}{16 \pi^{2}}\,\frac{1}{\epsilon}"
    )


@pytest.mark.parametrize("missing", ["scheme", "interaction", "loop_dimension", "signature"])
def test_a_missing_choice_is_a_question_not_a_default(missing: str) -> None:
    report = run(**{missing: None})
    assert report.status is Status.PARSE_ERROR and missing in report.message


def test_unsupported_interactions_are_refused() -> None:
    assert run(interaction=r"-\frac{\lambda}{3!}\phi^3").status is not Status.OK
    assert run(interaction=r"-\frac{\lambda^2}{4!}\phi^4").status is not Status.OK
    assert run(loop_dimension="d").status is not Status.OK


# --- wrong twins: each plausible mistake must make the result not_verified, never a shown formula -----------------


def test_a_dropped_loop_factor_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ct, "_LOOP", 1)
    report = run()
    assert report.status is Status.NOT_VERIFIED and not report.rows


def test_a_factor_two_in_the_symmetry_factor_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ct, "_symmetry", lambda condition: 1)
    report = run()
    assert report.status is Status.NOT_VERIFIED and not report.rows


def test_one_bubble_instead_of_three_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    real = ct._enumerate

    def one_bubble(text: str, coupling: str, external: int, order: int) -> list[str]:
        rows = real(text, coupling, external, order)
        return rows[:1] if external == 4 else rows

    monkeypatch.setattr(ct, "_enumerate", one_bubble)
    report = run()
    assert report.status is Status.NOT_VERIFIED and not report.rows
