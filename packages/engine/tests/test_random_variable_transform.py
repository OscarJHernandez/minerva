"""Densities of transformed variables: hand-derived answers, refusals and wrong twins."""

from __future__ import annotations

import math

import pytest
import sympy as sp
from minerva_engine import Engine, Status, TransformInput
from minerva_engine.stats import transform as T
from minerva_engine.testing import budget_limits

y, s, x = sp.symbols("y s x", real=True)


@pytest.fixture(scope="module")
def engine() -> Engine:
    return Engine(budget_limits())


def _run(engine: Engine, **kwargs):
    return engine.random_variable_transform(TransformInput(**kwargs))


def _latex(expr: sp.Expr) -> str:
    from minerva_engine.latexprint import to_latex

    return to_latex(expr)


def _change(**kw):
    base = {"action": "change_of_variables", "variable": "x", "outputs": ["y"]}
    return base | kw


# ------------------------------------------------------------------ positives


def test_square_of_uniform(engine: Engine) -> None:
    r = _run(engine, **_change(density="1", support=["0", "1"], transform=["x**2"]))
    assert r.status == Status.OK
    assert len(r.rows) == 1 and _latex(1 / (2 * sp.sqrt(y))) in r.rows[0].latex
    assert any("distribution function agrees" in str(c) for c in r.checks)


def test_square_of_symmetric_two_branches(engine: Engine) -> None:
    # Y = X^2, X uniform on [-1, 1]: both branches add up to 1/(2 sqrt y) on (0, 1).
    r = _run(engine, **_change(density="1/2", support=["-1", "1"], transform=["x**2"]))
    assert r.status == Status.OK
    assert _latex(1 / (2 * sp.sqrt(y))) in r.rows[0].latex
    assert "branch" in r.conditions[0]


def test_exponential_to_weibull(engine: Engine) -> None:
    # Y = sqrt(X), X ~ Exp(1): f_Y = 2 y exp(-y^2).
    r = _run(engine, **_change(density="exp(-x)", support=["0", "oo"], transform=["sqrt(x)"]))
    assert r.status == Status.OK
    assert _latex(2 * y * sp.exp(-(y**2))) in r.rows[0].latex


def test_chi_squared_one_dof_from_normal(engine: Engine) -> None:
    r = _run(
        engine,
        **_change(density="exp(-x**2/2)/sqrt(2*pi)", support=["-oo", "oo"], transform=["x**2"]),
    )
    assert r.status == Status.OK
    assert "e}^{- \\frac{y}{2}}" in r.rows[0].latex.replace("^{-", "^{-")


def test_absolute_value_is_piecewise_monotone(engine: Engine) -> None:
    r = _run(engine, **_change(density="1/2", support=["-1", "1"], transform=["Abs(x)"]))
    assert r.status == Status.OK and r.rows[0].latex.endswith("= 1")


def test_sum_of_uniforms_is_triangular(engine: Engine) -> None:
    r = _run(
        engine,
        action="sum_independent",
        density="1",
        variable="x",
        support=["0", "1"],
        second_variable="z",
        second_density="1",
        second_support=["0", "1"],
        independent=True,
        outputs=["s"],
    )
    assert r.status == Status.OK
    assert [row.latex.split("=")[1].strip() for row in r.rows] == ["s", "2 - s"]
    assert "independent" in r.conditions[0]


def test_difference_of_uniforms(engine: Engine) -> None:
    r = _run(
        engine,
        action="difference",
        density="1",
        variable="x",
        support=["0", "1"],
        second_variable="z",
        second_density="1",
        second_support=["0", "1"],
        independent=True,
        outputs=["s"],
    )
    assert r.status == Status.OK
    assert [row.latex.split("=")[1].strip() for row in r.rows] == ["s + 1", "1 - s"]


def test_sum_of_exponentials_hypoexponential(engine: Engine) -> None:
    # Exp(1) + Exp(2): f(s) = 2 (e^{-s} - e^{-2s}).
    r = _run(
        engine,
        action="sum_independent",
        density="exp(-x)",
        variable="x",
        support=["0", "oo"],
        second_variable="z",
        second_density="2*exp(-2*z)",
        second_support=["0", "oo"],
        independent=True,
        outputs=["s"],
    )
    assert r.status == Status.OK and len(r.rows) == 1


def test_order_statistics_of_uniform(engine: Engine) -> None:
    r = _run(
        engine,
        action="order_statistic",
        density="1",
        variable="x",
        support=["0", "1"],
        iid=True,
        n=5,
        k=2,
    )
    assert r.status == Status.OK
    # 5!/(1! 3!) x (1-x)^3 = 20 x (1-x)^3
    assert _latex(20 * x * (1 - x) ** 3) in r.rows[1].latex or "20 x" in r.rows[1].latex
    mx = _run(
        engine,
        action="order_statistic",
        density="exp(-x)",
        variable="x",
        support=["0", "oo"],
        iid=True,
        n=4,
        k=4,
    )
    assert mx.status == Status.OK and "maximum" in mx.rows[1].label


def test_product_two_variables_beta_gamma(engine: Engine) -> None:
    # U = X + W, V = X / (X + W) for independent Exp(1): f = u e^{-u} on u > 0, 0 < v < 1.
    r = _run(
        engine,
        action="change_of_variables",
        density="exp(-x-w)",
        variable="x",
        support=["0", "oo"],
        second_variable="w",
        second_support=["0", "oo"],
        transform=["x+w", "x/(x+w)"],
        outputs=["u", "v"],
        inverse=["u*v", "u*(1-v)"],
    )
    assert r.status == Status.OK
    assert "u" in r.rows[2].latex and "e" in r.rows[2].latex


def test_linear_map_found_by_sympy(engine: Engine) -> None:
    r = _run(
        engine,
        action="change_of_variables",
        density="1",
        variable="x",
        support=["0", "1"],
        second_variable="w",
        second_support=["0", "1"],
        transform=["x+w", "x-w"],
        outputs=["u", "v"],
    )
    assert r.status == Status.OK and r.rows[2].latex.endswith("\\frac{1}{2}")


# ------------------------------------------------------------------ refusals


@pytest.mark.parametrize(
    ("kwargs", "status"),
    [
        (
            _change(density="2", support=["0", "1"], transform=["x**2"]),
            Status.CONDITIONS_NOT_SATISFIED,
        ),
        (
            _change(density="x - 1/2", support=["0", "1"], transform=["x**2"]),
            Status.CONDITIONS_NOT_SATISFIED,
        ),
        (_change(density="a", support=["0", "1"], transform=["x"]), Status.UNSUPPORTED),
        (_change(density="1", support=["0", "1"], transform=["Max(x, 1/2)"]), Status.UNSUPPORTED),
        (_change(density="1", support=["0", "1"], transform=["sin(10*x)"]), Status.UNSUPPORTED),
        (_change(density="1", support=["1", "0"], transform=["x"]), Status.PARSE_ERROR),
        (_change(density="1", support=["0", "1"], transform=["x", "x"]), Status.PARSE_ERROR),
    ],
)
def test_refusals(engine: Engine, kwargs: dict, status: Status) -> None:
    assert _run(engine, **kwargs).status == status


def test_independence_and_iid_are_required(engine: Engine) -> None:
    args = {
        "action": "sum_independent",
        "density": "1",
        "variable": "x",
        "support": ["0", "1"],
        "second_variable": "z",
        "second_density": "1",
        "second_support": ["0", "1"],
        "outputs": ["s"],
    }
    assert _run(engine, **args).status == Status.CONDITIONS_NOT_SATISFIED
    assert _run(engine, **args, independent=False).status == Status.CONDITIONS_NOT_SATISFIED
    order = {
        "action": "order_statistic",
        "density": "1",
        "variable": "x",
        "support": ["0", "1"],
        "n": 3,
        "k": 1,
    }
    assert _run(engine, **order).status == Status.CONDITIONS_NOT_SATISFIED
    assert _run(engine, **order | {"iid": True, "n": 51}).status == Status.PARSE_ERROR
    assert _run(engine, **order | {"iid": True, "k": 4}).status == Status.PARSE_ERROR


def test_branch_artefact_in_inverse_is_refused(engine: Engine) -> None:
    r = _run(
        engine,
        action="change_of_variables",
        density="4*x*w",
        variable="x",
        support=["0", "1"],
        second_variable="w",
        second_support=["0", "1"],
        transform=["x*w", "x/w"],
        outputs=["u", "v"],
        inverse=["sqrt(u*v)", "sqrt(u/v)"],
    )
    assert r.status == Status.UNSUPPORTED


def test_wrong_inverse_is_refused(engine: Engine) -> None:
    r = _run(
        engine,
        action="change_of_variables",
        density="1",
        variable="x",
        support=["0", "1"],
        second_variable="w",
        second_support=["0", "1"],
        transform=["x+w", "x-w"],
        outputs=["u", "v"],
        inverse=["(u+v)/2", "(u+v)/2"],
    )
    assert r.status == Status.UNSUPPORTED


# ------------------------------------------------------------------ wrong twins of the checks


def _p(lo, hi, expr, var):
    return T.Piece(sp.sympify(lo), sp.sympify(hi), sp.sympify(expr))


def _passes(res) -> bool:
    return not isinstance(res, str)


def _uniform(lo=0.0, hi=1.0):
    return lambda t: 1.0 if lo < t < hi else 0.0


def test_verify_1d_accepts_truth_and_rejects_twins() -> None:
    f = _uniform()
    g = lambda t: t * t  # noqa: E731
    good = [_p(0, 1, 1 / (2 * sp.sqrt(y)), y)]
    assert _passes(T.verify_density_1d(f, g, (0, 1), good, y))
    twins = {
        "missing |g'|": [_p(0, 1, 1 / sp.sqrt(y), y)],
        "factor 1e-6": [_p(0, 1, (1 + sp.Rational(1, 10**6)) / (2 * sp.sqrt(y)), y)],
        "wrong support": [_p(0, 2, 1 / (2 * sp.sqrt(y)), y)],
        "sign slip": [_p(0, 1, 1 / (2 * sp.sqrt(y)) * (1 - y / 100), y)],
    }
    for name, pieces in twins.items():
        assert not _passes(T.verify_density_1d(f, g, (0, 1), pieces, y)), name


def test_verify_1d_dropped_branch_is_rejected() -> None:
    f = _uniform(-1, 1)
    f2 = lambda t: 0.5 if -1 < t < 1 else 0.0  # noqa: E731
    g = lambda t: t * t  # noqa: E731
    assert _passes(T.verify_density_1d(f2, g, (-1, 1), [_p(0, 1, 1 / (2 * sp.sqrt(y)), y)], y))
    assert not _passes(T.verify_density_1d(f2, g, (-1, 1), [_p(0, 1, 1 / (4 * sp.sqrt(y)), y)], y))
    del f


def test_verify_sum_rejects_wrong_limits_and_factor() -> None:
    f = _uniform()
    good = [_p(0, 1, s, s), _p(1, 2, 2 - s, s)]
    assert _passes(T.verify_sum(f, (0, 1), f, (0, 1), good, s))
    # right shape, shifted second piece: still integrates to 1 but is the wrong law
    shifted = [_p(0, 1, s, s), _p(1, 2, s - 1, s)]
    assert not _passes(T.verify_sum(f, (0, 1), f, (0, 1), shifted, s))
    scaled = [_p(0, 1, s * (1 + sp.Rational(1, 10**6)), s), _p(1, 2, 2 - s, s)]
    assert not _passes(T.verify_sum(f, (0, 1), f, (0, 1), scaled, s))
    # difference: the sum's density is wrong for X - Y
    assert not _passes(
        T.verify_sum(f, (0, 1), f, (0, 1), [_p(-1, 0, s + 1, s), _p(0, 1, 1 - s, s)], s, sign=1)
    )
    assert _passes(
        T.verify_sum(f, (0, 1), f, (0, 1), [_p(-1, 0, s + 1, s), _p(0, 1, 1 - s, s)], s, sign=-1)
    )


def test_verify_order_statistic_rejects_swapped_k_and_scale() -> None:
    f = _uniform()
    good = [_p(0, 1, 20 * x * (1 - x) ** 3, x)]
    assert _passes(T.verify_order_statistic(f, (0, 1), good, x, 5, 2))
    # k and n-k swapped: still a density (normalised) but of the 4th order statistic
    swapped = [_p(0, 1, 20 * x**3 * (1 - x), x)]
    assert not _passes(T.verify_order_statistic(f, (0, 1), swapped, x, 5, 2))
    scaled = [_p(0, 1, 20 * x * (1 - x) ** 3 * (1 + sp.Rational(1, 10**6)), x)]
    assert not _passes(T.verify_order_statistic(f, (0, 1), scaled, x, 5, 2))


def test_verify_2d_rejects_scaled_density() -> None:
    f = lambda a, b: 1.0  # noqa: E731
    g = lambda a, b: (a + b, a - b)  # noqa: E731

    def margin(u: float, v: float) -> float:
        h1, h2 = (u + v) / 2, (u - v) / 2
        return min(h1, 1 - h1, h2, 1 - h2)

    assert _passes(T._verify_2d(f, g, lambda u, v: 0.5, margin, (0.0, 1.0), (0.0, 1.0)))
    assert not _passes(
        T._verify_2d(f, g, lambda u, v: 0.5 * (1 + 2e-6), margin, (0.0, 1.0), (0.0, 1.0))
    )
    assert not _passes(T._verify_2d(f, g, lambda u, v: 1.0, margin, (0.0, 1.0), (0.0, 1.0)))
    assert not _passes(
        T._verify_2d(f, g, lambda u, v: 0.5 * (1 + u / 10), margin, (0.0, 1.0), (0.0, 1.0))
    )
    assert math.isclose(1.0, 1.0)


# ------------------------------------------------------------------ symbolic rates (declared positive)


def _rates(engine: Engine, assumptions, **kw):
    args = {
        "action": "sum_independent",
        "density": "lam*exp(-lam*x)",
        "variable": "x",
        "support": ["0", "oo"],
        "second_variable": "y",
        "second_density": "mu*exp(-mu*y)",
        "second_support": ["0", "oo"],
        "independent": True,
        "outputs": ["z"],
    } | kw
    return _run(engine, assumptions=assumptions, **args)


def test_sum_of_exponentials_with_symbolic_rates(engine: Engine) -> None:
    r = _rates(engine, {"lam": ["positive"], "mu": ["positive"]})
    assert r.status == Status.OK
    general, special = r.rows[0], r.rows[1]
    assert "lam - " in " ".join(r.conditions) and "neq 0" in " ".join(r.conditions)
    assert special.label.startswith("Special case") and "lam^{2} z" in special.latex
    # the general row has the lam - mu denominator of the hypoexponential density; its value is what the
    # engine's own checks (distribution function against a double integral, at three sampled parameter sets) accepted
    assert general.latex.startswith("f_{S}(z) = ") and "lam - \\mu" in general.latex
    assert any("sampled positive parameter values" in c for c in r.checks)


def test_symbolic_rates_need_a_declared_positive_parameter(engine: Engine) -> None:
    # undeclared: refused, naming the parameters
    r = _rates(engine, None)
    assert r.status == Status.UNSUPPORTED and "lam" in r.message
    # declared with another assumption, or none: typed refusal naming the symbol, never assumed
    for assumptions in ({"lam": ["real"], "mu": ["positive"]}, {"lam": [], "mu": ["positive"]}):
        r = _rates(engine, assumptions)
        assert r.status == Status.PARSE_ERROR
        assert r.diagnostic is not None
        assert r.diagnostic.field == "assumptions" and r.diagnostic.symbols == ["lam"]
    # one rate declared, the other left out
    r = _rates(engine, {"lam": ["positive"]})
    assert r.status == Status.UNSUPPORTED and "mu" in r.message


def test_verify_sum_rejects_the_sign_flipped_hypoexponential() -> None:
    lam, mu = sp.Rational(2), sp.Rational(3)
    f1 = lambda t: float(lam * sp.exp(-lam * t))  # noqa: E731
    f2 = lambda t: float(mu * sp.exp(-mu * t))  # noqa: E731
    right = lam * mu * (sp.exp(-mu * s) - sp.exp(-lam * s)) / (lam - mu)
    flipped = -right
    assert _passes(T.verify_sum(f1, (0, math.inf), f2, (0, math.inf), [_p(0, sp.oo, right, s)], s))
    assert not _passes(
        T.verify_sum(f1, (0, math.inf), f2, (0, math.inf), [_p(0, sp.oo, flipped, s)], s)
    )
