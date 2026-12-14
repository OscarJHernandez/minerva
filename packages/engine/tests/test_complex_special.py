"""Special functions in the complex plane, and the value of f at a point (issue #306). Reference values come from
outside the code under test: mpmath at high precision, and constants known in closed form."""

import math

import mpmath as mp
import numpy as np
import pytest
import sympy as sp
from minerva_engine import ComplexPlaneInput, Engine, Status
from minerva_engine.complex_plane import special
from minerva_engine.testing import budget_limits

LIMITS = budget_limits(max_concurrency=2)


@pytest.fixture(scope="module")
def engine() -> Engine:
    return Engine(LIMITS)


def value_at(engine, expression, point, **extra):
    return engine.complex_plane(
        ComplexPlaneInput(action="value", expression=expression, point=point, **extra)
    )


def val(r) -> complex:
    assert r.status is Status.OK, (r.reason, r.message)
    return complex(r.value_re, r.value_im)


def picture(engine, expression, re, im, **extra):
    return engine.complex_plane(
        ComplexPlaneInput(
            action="picture", expression=expression, window={"re": re, "im": im}, **extra
        )
    )


# ---------------------------------------------------------------------------------- values


def test_zeta_of_two_is_pi_squared_over_six(engine):
    r = value_at(engine, "zeta(z)", "2")
    assert val(r) == pytest.approx(math.pi**2 / 6, rel=1e-13)
    assert r.value_digits == (30, 60)
    assert "30 and at 60" in r.check.message


def test_latex_spellings_of_zeta(engine):
    expected = float(mp.zeta(3))
    assert val(value_at(engine, "\\operatorname{zeta}(z)", "3", format="latex")) == pytest.approx(
        expected
    )
    assert val(value_at(engine, "\\zeta(z)", "3", format="latex")) == pytest.approx(expected)


def test_zeta_stays_the_greek_letter_when_it_is_used_plainly(engine):
    r = value_at(engine, "\\zeta(z) + \\zeta", "3", format="latex")
    assert r.status is not Status.OK
    # outside the complex-plane operation nothing changed: zeta is not read as the function
    from minerva_engine.errors import ParseError
    from minerva_engine.textparse import parse_text

    with pytest.raises(ParseError):
        parse_text("zeta(x)", limits=LIMITS)


def test_a_subscripted_zeta_is_never_the_function(engine):
    r = value_at(engine, "\\zeta_1(z)", "3", format="latex")
    assert r.status is not Status.OK


@pytest.mark.parametrize(
    "expression, point, reference",
    [
        ("zeta(z, 2)", "3", mp.zeta(3, 2)),
        ("dirichlet_eta(z)", "1", mp.log(2)),
        ("polylog(2, z)", "0.5", mp.polylog(2, 0.5)),
        ("digamma(z)", "1", -mp.euler),
        ("airyai(z)", "0", mp.airyai(0)),
        ("airybi(z)", "1", mp.airybi(1)),
        ("lambertw(z)", "1", mp.lambertw(1)),
        ("lambertw(z)", "-0.3", mp.lambertw(-0.3)),
        ("gamma(z)", "0.5", mp.sqrt(mp.pi)),
    ],
)
def test_values_against_mpmath(engine, expression, point, reference):
    assert val(value_at(engine, expression, point)) == pytest.approx(complex(reference), rel=1e-12)


@pytest.mark.parametrize(
    "expression, point",
    [
        ("zeta(z)", "1"),  # the pole
        ("1/(z-1)", "1"),
        ("gamma(z)", "-1"),
        ("sqrt(z)", "-1"),  # on the principal cut
        ("sqrt(z)", "0"),  # the branch point
        ("lambertw(z)", "-1"),  # on the cut of W0 (real axis below -1/e)
    ],
)
def test_no_value_at_a_pole_a_cut_or_a_branch_point(engine, expression, point):
    r = value_at(engine, expression, point)
    assert r.status is not Status.OK
    assert r.value_re is None and r.value_im is None
    assert r.message


def test_the_value_has_no_exact_form_and_no_latex_result(engine):
    r = value_at(engine, "zeta(z)", "2")
    assert r.result_latex is None


def test_a_point_is_required(engine):
    r = engine.complex_plane(ComplexPlaneInput(action="value", expression="zeta(z)"))
    assert r.status is not Status.OK


# ---------------------------------------------------------------------- the fast evaluators


@pytest.mark.parametrize(
    "re_range, im_range", [((-20, 20), (-5, 30)), ((0.5, 3), (-50, 50)), ((-3, 0.5), (-10, 10))]
)
def test_numpy_zeta_agrees_with_mpmath(re_range, im_range):
    rng = np.random.default_rng(7)
    s = rng.uniform(*re_range, 40) + 1j * rng.uniform(*im_range, 40)
    got = special.NP["_s_zeta"](s)
    for z, g in zip(s, got, strict=True):
        ref = complex(mp.zeta(mp.mpc(z)))
        assert abs(g - ref) <= 1e-10 * max(1.0, abs(ref))


def test_numpy_hurwitz_and_eta_agree_with_mpmath():
    rng = np.random.default_rng(3)
    s = rng.uniform(1.5, 6, 20) + 1j * rng.uniform(-20, 20, 20)
    a = np.full(20, 1.7)
    hur = special.NP["_s_zeta"](s, a)
    eta = special.NP["_s_eta"](s)
    for k in range(20):
        mp.mp.dps = 30
        assert abs(hur[k] - complex(mp.zeta(mp.mpc(s[k]), 1.7))) < 1e-9
        assert abs(eta[k] - complex(mp.altzeta(mp.mpc(s[k])))) < 1e-9


def test_outside_the_accurate_domain_the_fast_path_declines():
    with pytest.raises(special.NoFastPath):
        special.NP["_s_zeta"](np.array([0.5 + 900j]))


# --------------------------------------------------------------------------------- pictures


def test_a_zeta_picture_marks_the_pole_and_the_zeros_as_located_numerically(engine):
    r = picture(engine, "zeta(z)", [-20, 20], [-5, 30])
    assert r.status is Status.OK, (r.reason, r.message)
    assert r.grid is not None and r.grid.width == 160
    poles = [p for p in r.points if p.kind == "pole"]
    assert [(p.re, p.im) for p in poles] == [(1.0, 0.0)]
    zeros = {(round(p.re, 3), round(p.im, 3)): p for p in r.points if p.kind == "zero"}
    assert (-2.0, 0.0) in zeros  # the trivial zero
    nontrivial = [k for k in zeros if abs(k[0] - 0.5) < 1e-3]
    assert any(
        abs(k[1] - 14.1347) < 1e-3 for k in nontrivial
    )  # a known first zero, from the literature
    for key, p in zeros.items():
        if key[0] == 0.5:
            assert "located numerically" in p.confirmed_by
            assert "not an exact value" in p.confirmed_by


def test_the_trivial_zeros_are_not_called_numerical(engine):
    r = picture(engine, "zeta(z)", [-5, 5], [-5, 5])
    z = [p for p in r.points if p.kind == "zero" and round(p.re) == -2]
    assert z and "located numerically" not in z[0].confirmed_by


def test_a_picture_the_fast_path_cannot_do_is_refused_not_partial(engine):
    r = picture(engine, "polylog(2, z)", [-3, 3], [-3, 3], resolution=160)
    assert r.status is Status.RESOURCE_LIMIT
    assert r.grid is None


def test_gamma_picture_runs_on_the_fast_path(engine):
    r = picture(engine, "gamma(z)", [-4, 4], [-3, 3])
    assert r.status is Status.OK and r.grid is not None


# ------------------------------------------------------------------- residues and contours


def test_the_residue_of_zeta_at_one_is_one(engine):
    r = engine.complex_plane(ComplexPlaneInput(action="residue", expression="zeta(z)", point="1"))
    assert r.status is Status.OK, (r.reason, r.message)
    assert r.residue_latex == "1"


def test_a_small_circle_round_one_integrates_to_two_pi_i(engine):
    r = engine.complex_plane(
        ComplexPlaneInput(
            action="integrate",
            expression="zeta(z)",
            contour={"kind": "circle", "center": "1", "radius": "0.5"},
        )
    )
    assert r.status is Status.OK, (r.reason, r.message)
    assert complex(r.quadrature.value_re, r.quadrature.value_im) == pytest.approx(
        2j * math.pi, rel=1e-8
    )


def test_a_circle_round_a_trivial_zero_has_nothing_inside(engine):
    r = engine.complex_plane(
        ComplexPlaneInput(
            action="integrate",
            expression="zeta(z)",
            contour={"kind": "circle", "center": "-3", "radius": "0.4"},
        )
    )
    assert r.status is Status.OK
    assert abs(complex(r.quadrature.value_re, r.quadrature.value_im)) < 1e-8


def test_the_digamma_pole_at_minus_one_has_residue_minus_one(engine):
    r = engine.complex_plane(
        ComplexPlaneInput(
            action="integrate",
            expression="digamma(z)",
            contour={"kind": "circle", "center": "-1", "radius": "0.3"},
        )
    )
    assert complex(r.quadrature.value_re, r.quadrature.value_im) == pytest.approx(
        -2j * math.pi, rel=1e-8
    )


ZETA_PRIME_2 = complex(mp.zeta(2, 1, 1))  # mpmath's derivative of zeta at 2, -0.93754825431584...


@pytest.mark.parametrize("action", ["integrate", "residue"])
def test_a_residue_sympy_cannot_evaluate_falls_back_to_the_small_circle(engine, action):
    """zeta(z)/(z-2)^2 at 2: SymPy's exact residue is Subs(Derivative(zeta)), which has no number.

    It used to raise a TypeError (internal error). Now the small-circle value is used, labelled as such."""
    extra = (
        {"contour": {"kind": "circle", "center": "2", "radius": "0.5"}}
        if action == "integrate"
        else {"point": "2"}
    )
    r = engine.complex_plane(
        ComplexPlaneInput(action=action, expression="zeta(z)/(z-2)^2", **extra)
    )
    assert r.status is Status.OK, (r.reason, r.message)
    if action == "integrate":
        value = complex(r.quadrature.value_re, r.quadrature.value_im)
        assert value == pytest.approx(2j * math.pi * ZETA_PRIME_2, rel=1e-8)
        assert value != pytest.approx(-2j * math.pi * ZETA_PRIME_2, rel=1e-3)  # wrong twin: sign
    else:
        assert "Subs" not in (r.residue_latex or "")
        assert "small-circle" in r.model_dump_json()


def test_lambert_w_contours_are_refused_as_multivalued(engine):
    r = engine.complex_plane(
        ComplexPlaneInput(
            action="integrate",
            expression="lambertw(z)",
            contour={"kind": "circle", "center": "1", "radius": "0.5"},
        )
    )
    assert r.status is not Status.OK
    assert r.reason == "multivalued_function"


def test_lambert_w_picture_is_drawn_on_the_principal_branch(engine):
    r = picture(engine, "lambertw(z)", [-3, 3], [-3, 3])
    assert r.status is Status.OK
    assert any("branch" in n.lower() for n in r.notes)


def test_a_point_sent_as_a_pair_of_digit_texts_keeps_every_digit(engine):
    """The workbench sends a typed literal as `[re, im]` texts: the same value as the text form."""
    digits = "14.134725141734693790"
    pair = val(value_at(engine, "zeta(z)", ["0.5", digits]))
    text = val(value_at(engine, "zeta(z)", f"0.5+{digits}*I"))
    assert abs(pair - text) < 1e-30 and abs(pair) < 1e-18


@pytest.mark.parametrize(
    ("text", "latex"),
    [
        ("zeta(z)", False),
        ("polylog(2, z)", False),
        ("eta(z)", False),
        ("\\zeta(z)", True),
        ("\\zeta\\left(z\\right)", True),
        ("\\operatorname{zeta}(z)", True),
        ("\\operatorname{digamma}(z)", True),
    ],
)
def test_a_special_function_outside_complex_plane_is_refused_never_a_product(text, latex):
    """Live QA: `\\zeta(z)` sent to differentiate came back as the letter zeta times z (derivative "zeta")."""
    from minerva_engine.errors import ParseError
    from minerva_engine.latexparse import parse_latex
    from minerva_engine.notation.models import InputCode
    from minerva_engine.textparse import parse_text

    with pytest.raises(ParseError) as caught:
        (parse_latex if latex else parse_text)(text)
    assert caught.value.code is InputCode.SPECIAL_FUNCTION_NOT_READ_HERE
    assert "complex_plane" in str(caught.value)


def test_zeta_as_a_plain_letter_keeps_its_meaning():
    """A damping ratio: zeta used plainly somewhere in the formula, or never applied, is the symbol."""
    from minerva_engine.latexparse import parse_latex

    z = sp.Symbol("zeta")
    x = sp.Symbol("x")
    assert parse_latex("\\zeta(1-\\zeta^2)") == z * (1 - z**2)
    assert parse_latex("2\\zeta x") == 2 * z * x


def test_a_point_with_many_digits_keeps_every_digit(engine):
    """Live QA: the first zeta zero typed to 20 digits gave 1e-16 (the decimal was read through a binary float)."""
    digits = "14.134725141734693790"
    r = value_at(engine, "zeta(z)", f"0.5+{digits}*I")
    with mp.workdps(60):
        reference = mp.zeta(mp.mpc("0.5", digits))
    got = val(r)
    assert abs(got - complex(reference)) < 1e-30
    assert abs(got) < 1e-18  # the 17-digit reading gave |f| ~ 1e-15
    # the same point as an exact fraction gives the same value
    same = val(value_at(engine, "zeta(z)", "1/2+14134725141734693790/10**18*I"))
    assert abs(same - got) < 1e-30
