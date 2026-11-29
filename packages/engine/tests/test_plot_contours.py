"""Contours of the bivariate Normal (issue #235, part 3). Every expected value is written by hand from the
chi-squared (2 degrees of freedom) law: Q <= c encloses probability 1 - exp(-c/2), so c_p = -2 ln(1 - p), the
density on that ellipse is (1 - p) / (2 pi sqrt(det S)) and the half-axes are sqrt(c_p lambda_i). Wrong twins are
injected in process (monkeypatch) and each must give `not_verified` with nothing drawn."""

import math

import numpy as np
import pytest
from minerva_engine import Engine, PlotInput, Status
from minerva_engine.plot import contour as C
from minerva_engine.plot.models import PlotContourIn
from minerva_engine.testing import budget_limits

I2 = [["1", "0"], ["0", "1"]]
S21 = [["2", "1"], ["1", "2"]]


def request(cov=I2, probs=("0.5", "0.9"), mean=("0", "0"), **kw):
    return PlotContourIn(mean=list(mean), covariance=cov, probabilities=list(probs), **kw)


def direct(**kw):
    """In process, so a monkeypatched construction is the one under test."""
    return C.plot_contours(request(**kw), budget_limits())


def nothing_drawn(r) -> None:
    assert r.status is Status.NOT_VERIFIED and r.reason == "verification_failed", r.message
    assert not r.contours and r.contour_view is None


@pytest.fixture(scope="module")
def engine() -> Engine:
    return Engine(budget_limits(max_concurrency=2))


def c_of(p: float) -> float:
    return -2.0 * math.log(1.0 - p)


# ----------------------------------------------------------------------------------------- results


def test_isotropic_contours_are_circles_of_radius_sqrt_c_sigma(engine) -> None:
    sigma = 3.0
    r = engine.plot(
        PlotInput(contour=request([["9", "0"], ["0", "9"]], ("0.5", "0.9", "0.99"), ("1", "-2")))
    )
    assert r.status is Status.OK, r.message
    assert [c.probability for c in r.contours] == [0.5, 0.9, 0.99]
    for contour in r.contours:
        radius = math.sqrt(c_of(contour.probability)) * sigma
        assert contour.c == pytest.approx(c_of(contour.probability), rel=1e-12)
        assert contour.level == pytest.approx(
            (1 - contour.probability) / (2 * math.pi * 9.0), rel=1e-12
        )
        for x, y in contour.polyline:
            assert math.hypot(x - 1, y + 2) == pytest.approx(radius, rel=1e-12)
        assert contour.polyline[0] == contour.polyline[-1] and len(contour.polyline) == 257
        assert [a.half_length for a in contour.axes] == pytest.approx([radius, radius])
    # the radius for p = 1/2 and S = I is sqrt(2 ln 2), by hand
    unit = engine.plot(PlotInput(contour=request(I2, ("1/2",))))
    assert unit.contours[0].axes[0].half_length == pytest.approx(math.sqrt(2 * math.log(2)))


def test_a_correlated_ellipse_lies_along_the_eigenvector_of_the_larger_eigenvalue(engine) -> None:
    # S = [[2, 1], [1, 2]]: eigenvalues 3 (along (1, 1)/sqrt 2) and 1 (along (1, -1)/sqrt 2)
    r = engine.plot(PlotInput(contour=request(S21, ("0.5", "0.9"))))
    assert r.status is Status.OK, r.message
    for contour in r.contours:
        major, minor = contour.axes
        assert major.half_length == pytest.approx(math.sqrt(3 * contour.c), rel=1e-12)
        assert minor.half_length == pytest.approx(math.sqrt(contour.c), rel=1e-12)
        assert major.direction == pytest.approx((1 / math.sqrt(2), 1 / math.sqrt(2)))
        assert minor.direction == pytest.approx((1 / math.sqrt(2), -1 / math.sqrt(2)))
        # the farthest vertex is on the major axis, at the major half-length
        far = max(math.hypot(x, y) for x, y in contour.polyline)
        assert far == pytest.approx(major.half_length, rel=1e-12)
        x, y = max(contour.polyline, key=lambda p: math.hypot(*p))
        assert abs(x - y) < 1e-9
        # the bounding box of the ellipse: sqrt(c S_11) = sqrt(2c) in both directions
        assert max(x for x, _ in contour.polyline) == pytest.approx(
            math.sqrt(2 * contour.c), rel=1e-3
        )
    view = r.contour_view
    assert view is not None and all(c.passed for c in view.checks)
    assert {c.kind for c in view.checks} == {"vertices", "enclosed_probability", "grid"}


def test_the_enclosed_probability_holds_for_a_very_eccentric_ellipse(engine) -> None:
    r = engine.plot(
        PlotInput(contour=request([["10000", "99.9"], ["99.9", "1"]], ("0.5", "0.999999")))
    )
    assert r.status is Status.OK, r.message
    check = next(c for c in r.contour_view.checks if c.kind == "enclosed_probability")
    assert check.passed and check.worst < 1e-7


def test_the_grid_is_the_density_with_its_maximum_at_the_mean(engine) -> None:
    r = engine.plot(PlotInput(contour=request(S21, ("0.5",), ("0", "0"))))
    g = r.contour_view.grid
    assert len(g.x) == len(g.y) == 81 and len(g.values) == 81 and len(g.values[0]) == 81
    # the window is the largest contour's box with a margin, and the mean is its centre cell
    assert g.values[40][40] == g.max_value
    det = 3.0
    inv = np.array([[2, -1], [-1, 2]]) / det
    for j, i in ((40, 40), (3, 70), (60, 12)):
        v = np.array([g.x[i], g.y[j]])
        expected = math.exp(-0.5 * v @ inv @ v) / (2 * math.pi * math.sqrt(det))
        assert g.values[j][i] == pytest.approx(expected, rel=1e-12)
    assert r.contour_view.window_chosen_by_engine
    expected_half = 1.15 * math.sqrt(2 * c_of(0.5))
    assert r.contour_view.x_upper == pytest.approx(expected_half, rel=1e-12)


def test_a_window_the_user_gives_is_used_as_it_is(engine) -> None:
    w = {"x": {"lower": "-1", "upper": "5"}, "y": {"lower": "-2", "upper": "2"}}
    r = engine.plot(PlotInput(contour=request(S21, ("0.5",), window=w)))
    v = r.contour_view
    assert (v.x_lower, v.x_upper, v.y_lower, v.y_upper) == (-1, 5, -2, 2)
    assert not v.window_chosen_by_engine and all(c.passed for c in v.checks)


def test_the_probabilities_are_exact_rationals_or_decimals(engine) -> None:
    a = engine.plot(PlotInput(contour=request(I2, ("1/2",))))
    b = engine.plot(PlotInput(contour=request(I2, ("0.5",))))
    assert a.contours[0].c == b.contours[0].c == pytest.approx(2 * math.log(2))


# ----------------------------------------------------------------------------------------- wrong twins


def test_a_covariance_without_its_off_diagonal_term_is_not_drawn(monkeypatch) -> None:
    right = C._ellipse
    monkeypatch.setattr(C, "_ellipse", lambda mu, s, c: right(mu, np.diag(np.diag(s)), c))
    nothing_drawn(direct(cov=S21))


def test_swapped_half_lengths_are_not_drawn(monkeypatch) -> None:
    right = C._ellipse

    def swapped(mu, s, c):
        _poly, axes = right(mu, s, c)
        # the polyline's two half-lengths exchanged: stretch the minor and shrink the major
        lengths = [a.half_length for a in axes][::-1]
        dirs = np.array([a.direction for a in axes])
        t = np.linspace(0, 2 * math.pi, C.VERTICES, endpoint=False)
        pts = (
            mu
            + lengths[0] * np.cos(t)[:, None] * dirs[0]
            + lengths[1] * np.sin(t)[:, None] * dirs[1]
        )
        out = [(float(x), float(y)) for x, y in pts]
        return [*out, out[0]], axes

    monkeypatch.setattr(C, "_ellipse", swapped)
    nothing_drawn(direct(cov=S21))


def test_c_without_the_factor_two_is_not_drawn(monkeypatch) -> None:
    monkeypatch.setattr(C, "_c_of", lambda p: -math.log(1.0 - p))
    # the level and c disagree with the probability the ellipse was asked to enclose
    nothing_drawn(direct(cov=S21))


def test_a_scale_error_of_one_in_a_million_is_not_drawn(monkeypatch) -> None:
    right = C._ellipse

    def scaled(mu, s, c):
        poly, axes = right(mu, s, c)
        pts = [(mu[0] + (x - mu[0]) * 1.000001, mu[1] + (y - mu[1]) * 1.000001) for x, y in poly]
        return pts, axes

    monkeypatch.setattr(C, "_ellipse", scaled)
    nothing_drawn(direct(cov=S21))


def test_a_wrong_grid_is_not_drawn(monkeypatch) -> None:
    right = C._grid_values
    monkeypatch.setattr(C, "_grid_values", lambda mu, s, xs, ys: right(mu, s, xs, ys) * 1.000001)
    nothing_drawn(direct(cov=S21))


def test_a_grid_whose_peak_is_elsewhere_is_not_drawn(monkeypatch) -> None:
    right = C._grid_values
    monkeypatch.setattr(
        C, "_grid_values", lambda mu, s, xs, ys: right(mu + np.array([1.0, 0.0]), s, xs, ys)
    )
    nothing_drawn(direct(cov=S21))


def test_the_probability_check_alone_catches_a_polyline_of_the_wrong_size(monkeypatch) -> None:
    """The vertex check is made blind, so the quadrature check has to decide on its own."""
    right = C._ellipse

    def scaled(mu, s, c):
        poly, axes = right(mu, s, c)
        return [(mu[0] + (x - mu[0]) * 1.001, mu[1] + (y - mu[1]) * 1.001) for x, y in poly], axes

    monkeypatch.setattr(C, "_ellipse", scaled)
    monkeypatch.setattr(
        C,
        "_check_vertices",
        lambda *a: C.ContourCheck(kind="vertices", method="blind", passed=True),
    )
    r = direct(cov=S21)
    nothing_drawn(r)
    assert "enclosed probability" in r.message


# ----------------------------------------------------------------------------------------- refusals


@pytest.mark.parametrize(
    ("kw", "reason"),
    [
        ({"probs": ()}, "probability_missing"),
        ({"probs": ("0",)}, "probability_invalid"),
        ({"probs": ("1",)}, "probability_invalid"),
        ({"probs": ("1.5",)}, "probability_invalid"),
        ({"probs": ("-1/2",)}, "probability_invalid"),
        ({"probs": ("0.5", "1/2")}, "probability_invalid"),
        ({"probs": ("q",)}, "not_numeric"),
        ({"probs": tuple(f"0.{k}" for k in range(1, 8))}, "too_many_contours"),
        ({"mean": ("m", "0")}, "not_numeric"),
        ({"cov": [["s", "0"], ["0", "1"]]}, "not_numeric"),
        ({"cov": [["1", "1"], ["1", "1"]]}, "singular_covariance"),
        ({"cov": [["1", "2"], ["2", "1"]]}, "not_positive_definite"),
        ({"cov": [["-1", "0"], ["0", "-1"]]}, "not_positive_definite"),
        ({"cov": [["2", "1"], ["0", "2"]]}, "not_symmetric"),
        ({"cov": [["1"]], "mean": ("0",)}, "dimension_unsupported"),
        ({"cov": [["1", "0"], ["0", "1e-12"]]}, "singular_covariance"),
        (
            {"window": {"x": {"lower": "1", "upper": "0"}, "y": {"lower": "0", "upper": "1"}}},
            "window_invalid",
        ),
    ],
)
def test_refusals(kw, reason) -> None:
    r = direct(**kw)
    assert r.status is not Status.OK and r.reason == reason, (r.reason, r.message)
    assert not r.contours and r.contour_view is None


def test_a_request_has_curves_or_a_contour_not_both_and_not_neither() -> None:
    with pytest.raises(ValueError):
        PlotInput()
    with pytest.raises(ValueError):
        PlotInput(contour=request(), curves=[{"expression": "x", "variable": "x"}])
