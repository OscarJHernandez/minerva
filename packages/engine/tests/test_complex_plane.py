"""Complex-plane pictures, contours, contour integrals and residues (issue #306). Every expected value here is
written by hand from a textbook (Cauchy's residue theorem), never read from the code under test."""

import base64
import math

import pytest
from minerva_engine import ComplexPlaneInput, Engine, Status
from minerva_engine.complex_plane.contours import build_contour, winding_number
from minerva_engine.complex_plane.core import read_function
from minerva_engine.complex_plane.models import ContourSpec
from minerva_engine.complex_plane.residues import check_residue
from minerva_engine.testing import budget_limits

LIMITS = budget_limits(max_concurrency=2)


@pytest.fixture(scope="module")
def engine() -> Engine:
    return Engine(LIMITS)


def integrate(engine, expression, contour, **extra):
    return engine.complex_plane(
        ComplexPlaneInput(action="integrate", expression=expression, contour=contour, **extra)
    )


def circle(centre, radius, **extra):
    return {"kind": "circle", "center": centre, "radius": radius, **extra}


def value(r):
    assert r.status is Status.OK, (r.reason, r.message)
    assert r.quadrature is not None
    return complex(r.quadrature.value_re, r.quadrature.value_im)


# ------------------------------------------------------------------- contour integrals by the residue theorem


def test_both_poles_inside_cancel(engine):
    r = integrate(engine, "1/(z**2+1)", circle("0", 2))
    assert abs(value(r)) < 1e-12
    assert r.evidence == "symbolic_residues" and r.result_latex == "0"
    assert {w.n for w in r.winding} == {1}


def test_one_pole_inside_is_pi(engine):
    r = integrate(engine, "1/(z**2+1)", circle("I", 1))
    assert abs(value(r) - math.pi) < 1e-12
    assert r.result_latex == r"\pi"


def test_higher_order_pole(engine):
    r = integrate(engine, "exp(z)/z**3", circle("0", 1))
    assert abs(value(r) - 1j * math.pi) < 1e-12  # 2 pi i * (1/2)
    assert r.agree is True


def test_clockwise_negates(engine):
    ccw = value(integrate(engine, "exp(z)/z**3", circle("0", 1)))
    cw = value(integrate(engine, "exp(z)/z**3", circle("0", 1, orientation="cw")))
    assert abs(cw + ccw) < 1e-12
    assert abs(cw + 1j * math.pi) < 1e-12


def test_residue_sign_and_factor_are_not_swapped(engine):
    # res_{z=i} 1/(z^2+1) = -i/2, so 2 pi i * (-i/2) = +pi: a sign slip would give -pi, a missing 2 pi i gives -i/2
    r = integrate(engine, "1/(z**2+1)", circle("I", 1))
    assert value(r).real > 3.0
    term = r.residue_sum.terms[0]
    assert abs(complex(term.residue_re, term.residue_im) - (-0.5j)) < 1e-12


def test_bromwich_closed_to_the_left(engine):
    r = integrate(
        engine, "exp(z)/(z-1)", {"kind": "bromwich", "c": 2, "height": 50, "close": "left"}
    )
    assert abs(value(r) - 2j * math.pi * math.e) < 1e-9


def test_keyhole_with_branch_cut_on_the_positive_axis(engine):
    # the textbook keyhole: z^(-1/2)/(1+z) with arg z in (0, 2 pi); the only pole is -1, z^(-1/2) = -i there
    r = integrate(
        engine,
        "z**(-1/2)/(1+z)",
        {"kind": "keyhole", "radius": 3, "eps": 0.1, "gap": 0.01, "cut_angle": 0},
        branch_cuts={"pow": "2*pi"},
    )
    assert abs(value(r) - 2 * math.pi) < 1e-6
    assert r.evidence == "numerical_estimate"  # a branch inside: two quadrature rules, not residues


def test_hankel_contour_gives_two_pi_i_for_exp_over_z(engine):
    r = integrate(
        engine, "exp(z)/z", {"kind": "hankel", "eps": 0.2, "length": 20, "cut_angle": math.pi}
    )
    assert abs(value(r) - 2j * math.pi) < 1e-6
    assert r.truncation is not None and r.truncation.radius > 0  # reported, never a bound


@pytest.mark.parametrize(
    "contour, expected",
    [
        ({"kind": "rectangle", "re_lo": -2, "re_hi": 2, "im_lo": -0.5, "im_hi": 2}, math.pi),
        ({"kind": "semicircle", "center": "0", "radius": 2, "half": "upper"}, math.pi),
        (
            {
                "kind": "indented_semicircle",
                "center": "0",
                "radius": 2,
                "half": "upper",
                "indents": [{"at": 0, "eps": 0.1}],
                "side": "over",
            },
            math.pi,
        ),
        (
            {"kind": "polygon", "points": ["-2-2*I", "2-2*I", "2+2*I", "-2+2*I"], "closed": True},
            0.0,
        ),
        ({"kind": "parametric", "z_of_t": "2*exp(I*t)", "t_lo": 0, "t_hi": 2 * math.pi}, 0.0),
        ({"kind": "wedge", "radius": 2, "angle": 1.0}, 0.0),
    ],
)
def test_every_closed_contour_kind_integrates(engine, contour, expected):
    r = integrate(engine, "1/(z**2+1)", contour)
    assert abs(value(r) - expected) < 1e-9
    assert r.evidence == "symbolic_residues"


def test_open_path_is_an_estimate_not_a_symbolic_value(engine):
    r = integrate(engine, "exp(z)", {"kind": "polygon", "points": ["0", "1+I"], "closed": False})
    expected = complex(math.e * math.cos(1), math.e * math.sin(1)) - 1  # exp(1+i) - 1
    assert abs(value(r) - expected) < 1e-9
    assert r.evidence == "numerical_estimate" and r.result_latex is None


def test_essential_singularity_is_labelled_and_never_symbolic(engine):
    r = integrate(engine, "exp(1/z)", circle("0", 1))
    assert abs(value(r) - 2j * math.pi) < 1e-9  # the Laurent coefficient of 1/z is 1
    assert any(p.kind == "essential" for p in r.points)
    assert r.evidence != "symbolic_residues"


# ------------------------------------------------------------------------------------------- refusals


def test_pole_on_the_path_is_refused(engine):
    r = integrate(engine, "1/(z**2+1)", circle("0", 1))  # the circle passes through i and -i
    assert r.status is Status.UNSUPPORTED and r.reason == "contour_through_pole"
    assert r.quadrature is None and r.result_latex is None
    assert {f.kind for f in r.flags} == {"passes_through_pole"}


def test_sqrt_branch_cut_crossing_is_refused(engine):
    r = integrate(engine, "sqrt(z)", circle("0", 1))
    assert r.status is Status.UNSUPPORTED and r.reason == "crosses_branch_cut"
    assert any(f.kind == "crosses_cut" for f in r.flags)
    assert r.quadrature is None


def test_log_branch_cut_crossing_is_refused(engine):
    r = integrate(engine, "log(z)", circle("-1", 0.5))
    assert r.status is Status.UNSUPPORTED and r.reason == "crosses_branch_cut"


def test_missing_contour_is_asked_for(engine):
    r = engine.complex_plane(ComplexPlaneInput(action="integrate", expression="1/z"))
    assert r.status is Status.PARSE_ERROR and r.reason == "contour_missing"


def test_a_contour_number_is_never_filled_in(engine):
    r = integrate(engine, "1/z", {"kind": "circle", "center": "0"})
    assert r.status is Status.PARSE_ERROR and r.reason == "contour_invalid"


def test_non_analytic_function_is_refused(engine):
    r = integrate(engine, "conjugate(z)", circle("0", 1))
    assert r.status is not Status.OK
    assert r.quadrature is None


# ------------------------------------------------------------------------------------------- residues


def residue(engine, expression, point, **extra):
    return engine.complex_plane(
        ComplexPlaneInput(action="residue", expression=expression, point=point, **extra)
    )


@pytest.mark.parametrize(
    "expression, point, order, res",
    [
        ("1/(z**2+1)", "I", 1, -0.5j),
        ("exp(z)/z**3", "0", 3, 0.5),
        ("tan(z)", "pi/2", 1, -1.0),
        ("1/(z**2*(z-1))", "0", 2, -1.0),
    ],
)
def test_residues_against_hand_values(engine, expression, point, order, res):
    r = residue(engine, expression, point)
    assert r.status is Status.OK, (r.reason, r.message)
    assert r.order == order
    assert abs(complex(r.residue_re, r.residue_im) - res) < 1e-12
    assert r.check is not None and r.check.agree is True


def test_removable_point_has_zero_residue(engine):
    r = residue(engine, "sin(z)/z", "0")
    assert r.status is Status.OK and r.order == "regular"
    assert abs(complex(r.residue_re, r.residue_im)) < 1e-12


def test_essential_residue_is_labelled(engine):
    r = residue(engine, "exp(1/z)", "0", laurent_order=3)
    assert r.status is Status.OK and r.order == "essential"
    assert abs(complex(r.residue_re, r.residue_im) - 1) < 1e-9
    assert {t.power for t in r.laurent} == {-3, -2, -1}


def test_laurent_terms_of_a_third_order_pole(engine):
    r = residue(engine, "exp(z)/z**3", "0", laurent_order=3)
    assert [t.power for t in r.laurent] == [-3, -2, -1]
    assert [t.coefficient_latex for t in r.laurent] == ["1", "1", r"\frac{1}{2}"]


def test_branch_point_has_no_residue(engine):
    r = residue(engine, "sqrt(z)", "0")
    assert r.status is Status.UNSUPPORTED and r.reason == "residue_unverified"


def test_check_residue_rejects_a_wrong_claim():
    setup = read_function(ComplexPlaneInput(action="residue", expression="1/(z**2+1)"), LIMITS)
    right = -0.5j
    assert check_residue(setup.fn, 1j, right, 0.2)[0] is True
    assert (
        check_residue(setup.fn, 1j, right + 1e-6, 0.2)[0] is False
    )  # an error of 1e-6 is rejected
    assert check_residue(setup.fn, 1j, -right, 0.2)[0] is False  # the sign
    assert check_residue(setup.fn, 1j, right * 2j * math.pi, 0.2)[0] is False  # a stray 2 pi i


# ------------------------------------------------------------------------------------ contours and winding


def build(**spec):
    return build_contour(ContourSpec(**spec), LIMITS, "text")


@pytest.mark.parametrize(
    "spec, inside, outside",
    [
        ({"kind": "circle", "center": "0", "radius": 2}, 1, 3),
        ({"kind": "rectangle", "re_lo": -1, "re_hi": 1, "im_lo": -1, "im_hi": 1}, 0.5, 2),
        ({"kind": "polygon", "points": ["0", "4", "4+4*I", "4*I"], "closed": True}, 1 + 1j, -1),
        ({"kind": "semicircle", "center": "0", "radius": 2, "half": "upper"}, 1j, -1j),
        ({"kind": "wedge", "radius": 3, "angle": 1.0}, 1 + 0.5j, -1),
        ({"kind": "parametric", "z_of_t": "2*exp(I*t)", "t_lo": 0, "t_hi": 2 * math.pi}, 0, 5),
    ],
)
def test_winding_inside_and_outside(spec, inside, outside):
    c = build(**spec)
    assert c.closed
    assert winding_number(c, complex(inside)) == 1
    assert winding_number(c, complex(outside)) == 0
    if spec["kind"] in ("polygon", "parametric"):
        return  # the direction of these is the order the user gave the points or the parameter in
    cw = build(**spec, orientation="cw")
    assert winding_number(cw, complex(inside)) == -1


def test_bromwich_keyhole_and_dogbone_build():
    assert build(kind="bromwich", c=1, height=10, close="left").closed
    assert not build(kind="bromwich", c=1, height=10, close="none").closed
    key = build(kind="keyhole", radius=3, eps=0.1, gap=0.01, cut_angle=0)
    assert key.closed
    assert winding_number(key, -1.5 + 0j) == 1  # on the far side of the cut from the gap
    assert winding_number(key, 5.0 + 0j) == 0
    dog = build(kind="dogbone", a=0, b=3, eps=0.1, gap=0.02)
    assert dog.closed
    assert winding_number(dog, 5 + 0j) == 0


def test_hankel_is_open():
    h = build(kind="hankel", eps=0.2, length=20, cut_angle=math.pi)
    assert not h.closed


def test_winding_of_a_given_point_is_reported(engine):
    r = engine.complex_plane(
        ComplexPlaneInput(action="contour", contour=circle("0", 2), winding_points=["1", "3", "-I"])
    )
    assert r.status is Status.OK
    assert sorted(w.n for w in r.winding) == [0, 1, 1]
    assert r.closed is True and r.path and r.arrows


# ----------------------------------------------------------------------------------------------- pictures


def decode(b64):
    return base64.b64decode(b64)


def picture(engine, expression, re, im, **extra):
    r = engine.complex_plane(
        ComplexPlaneInput(
            action="picture", expression=expression, window={"re": re, "im": im}, **extra
        )
    )
    assert r.status is Status.OK, (r.reason, r.message)
    return r


def test_picture_grid_shape_and_encoding(engine):
    r = picture(engine, "z", [-1, 1], [-1, 1], resolution=64)
    g = r.grid
    assert (g.width, g.height) == (64, 64)
    phase, mag, undef = decode(g.phase_b64), decode(g.magnitude_b64), decode(g.undefined_b64)
    assert len(phase) == len(mag) == len(undef) == 64 * 64
    assert sum(undef) == 0
    # row 0 is the top. The cell centre nearest 1 + 0i has argument ~0: byte (0 + pi) / 2 pi * 255 = 127.5
    assert abs(phase[32 * 64 + 63] - 127.5) <= 8
    assert mag[32 * 64 + 32] < mag[0]  # f = z is smallest near the origin
    assert "atan" in g.magnitude_rule


def test_picture_finds_the_poles_of_one_over_z_squared_plus_one(engine):
    r = picture(engine, "1/(z**2+1)", [-3, 3], [-3, 3])
    poles = sorted((round(p.re, 6), round(p.im, 6), p.order) for p in r.points if p.kind == "pole")
    assert poles == [(0.0, -1.0, 1), (0.0, 1.0, 1)]


def test_picture_finds_the_poles_and_zeros_of_tan(engine):
    r = picture(engine, "tan(z)", [-5, 5], [-2, 2])
    poles = sorted(round(p.re, 3) for p in r.points if p.kind == "pole")
    assert poles == [
        round(x, 3) for x in (-3 * math.pi / 2, -math.pi / 2, math.pi / 2, 3 * math.pi / 2)
    ]
    zeros = sorted(round(p.re, 3) for p in r.points if p.kind == "zero")
    assert zeros == [round(-math.pi, 3), 0.0, round(math.pi, 3)]


def test_removable_singularity_is_not_marked(engine):
    r = picture(engine, "sin(z)/z", [-2, 2], [-2, 2])
    assert not [p for p in r.points if p.kind == "pole"]
    assert any("removable" in n for n in r.notes)


def test_essential_singularity_is_marked_as_essential_in_a_picture(engine):
    r = picture(engine, "exp(1/z)", [-2, 2], [-2, 2])
    assert [p.kind for p in r.points] == ["essential"]


def test_cuts_and_branch_points_are_drawn(engine):
    r = picture(engine, "sqrt(z)+log(z-1)", [-2, 2], [-2, 2])
    branch = {(round(p.re, 6), round(p.im, 6)) for p in r.points if p.kind == "branch_point"}
    assert branch == {(0.0, 0.0), (1.0, 0.0)}
    assert len(r.cuts) == 2
    assert all(abs(c.to[1]) < 1e-9 and c.to[0] <= -2 + 1e-9 for c in r.cuts)


def test_picture_needs_a_window(engine):
    r = engine.complex_plane(ComplexPlaneInput(action="picture", expression="z"))
    assert r.status is Status.PARSE_ERROR and r.reason == "window_missing"
