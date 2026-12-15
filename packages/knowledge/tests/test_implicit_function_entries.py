"""Implicit function entries: every stated formula is checked independently (sympy, mpmath), with wrong twins."""

import mpmath
import pytest
import sympy as sp
from minerva_knowledge import KnowledgeBase, SearchQuery

x, y, z, c, a = sp.symbols("x y z c a", real=True)
P, V, T, n, R = sp.symbols("P V T n R", positive=True)

IDS = [
    "implicit_function_theorem",
    "second_derivative",
    "vector_form",
    "inverse_function_theorem",
    "triple_product_rule",
    "reciprocal_rule",
    "circle_example",
    "folium_of_descartes",
    "root_sensitivity",
]


def _first(f: sp.Expr) -> sp.Expr:
    return -sp.diff(f, x) / sp.diff(f, y)


def _second(f: sp.Expr, sign: int = 1) -> sp.Expr:
    fx, fy = sp.diff(f, x), sp.diff(f, y)
    num = (
        sp.diff(f, x, 2) * fy**2 - 2 * sign * sp.diff(f, x, y) * fx * fy + sp.diff(f, y, 2) * fx**2
    )
    return -num / fy**3


def test_entries_exist_and_are_stated(kb: KnowledgeBase) -> None:
    for name in IDS:
        e = kb.get(f"method.implicit.{name}")
        assert e is not None
        assert e.verification == "stated" and e.rule is None and e.check is None


def test_first_derivative_on_explicit_branch() -> None:
    f = x**2 + y**2 - 1
    g = sp.sqrt(1 - x**2)
    assert sp.simplify(_first(f).subs(y, g) - sp.diff(g, x)) == 0
    assert sp.simplify(_second(f).subs(y, g) - sp.diff(g, x, 2)) == 0
    assert sp.simplify(_second(f) - (-1 / y**3 * (x**2 + y**2))) == 0  # = -1/y^3 on the circle


@pytest.mark.parametrize(
    "f", [x**3 + y**3 - 3 * x * y, sp.exp(x * y) + y - x - 2, x**2 * y + sp.sin(y) - x]
)
def test_first_and_second_against_idiff(f: sp.Expr) -> None:
    d1 = sp.idiff(f, y, x)
    d2 = sp.idiff(f, y, x, 2)
    assert sp.simplify(_first(f) - d1) == 0
    assert sp.simplify(_second(f) - d2) == 0


def test_wrong_twins_of_first_and_second() -> None:
    f = x**3 + y**3 - 3 * x * y
    plus = sp.diff(f, x) / sp.diff(f, y)  # wrong sign
    assert sp.simplify(plus - sp.idiff(f, y, x)) != 0
    assert sp.simplify(_second(f, sign=-1) - sp.idiff(f, y, x, 2)) != 0  # +2 F_xy ... is wrong


def test_vector_form_2x2_against_explicit_solution() -> None:
    # F(x, y1, y2) = (y1 + y2 - x^2, y1*y2 - x) with the branch y1 > y2 solved explicitly
    y1, y2 = sp.symbols("y1 y2")
    F = sp.Matrix([y1 + y2 - x**2, y1 * y2 - x])
    Dy = F.jacobian([y1, y2])
    Dx = F.jacobian([x])
    formula = -Dy.inv() * Dx
    root = sp.sqrt(x**4 - 4 * x)
    g = sp.Matrix([(x**2 + root) / 2, (x**2 - root) / 2])
    pt = {x: 3}
    explicit = g.diff(x).subs(pt)
    form = formula.subs({y1: g[0], y2: g[1]}).subs(pt)
    assert sp.simplify(explicit - form) == sp.zeros(2, 1)
    wrong = (Dy.inv() * Dx).subs({y1: g[0], y2: g[1]}).subs(pt)
    assert sp.simplify(explicit - wrong) != sp.zeros(2, 1)


def test_inverse_function_theorem_and_reciprocal() -> None:
    u, v = sp.symbols("u v")
    f = sp.Matrix([u**3 + v, u + v**3])
    Df = f.jacobian([u, v])
    pt = {u: 1, v: 2}
    # inverse by numerical perturbation of the explicit system at f(pt)
    target = [float(e) for e in f.subs(pt)]
    h = mpmath.mpf("1e-12")
    mpmath.mp.dps = 40

    def solve(w1: mpmath.mpf, w2: mpmath.mpf) -> list[mpmath.mpf]:
        sol = mpmath.findroot(lambda p, q: (p**3 + q - w1, p + q**3 - w2), (1, 2))
        return [sol[0], sol[1]]

    base = [mpmath.mpf(t) for t in target]
    col = [
        (a_ - b_) / (2 * h)
        for a_, b_ in zip(solve(base[0] + h, base[1]), solve(base[0] - h, base[1]), strict=True)
    ]
    inv = Df.subs(pt).inv()
    assert abs(col[0] - mpmath.mpf(inv[0, 0].p) / inv[0, 0].q) < 1e-8
    assert abs(col[1] - mpmath.mpf(inv[1, 0].p) / inv[1, 0].q) < 1e-8
    # reciprocal rule on F(x, y, z) = x*y + z^2 - y^3
    F = x * y + z**2 - y**3
    dxdy = -sp.diff(F, y) / sp.diff(F, x)
    dydx = -sp.diff(F, x) / sp.diff(F, y)
    assert sp.simplify(dxdy * dydx - 1) == 0


def test_triple_product_rule() -> None:
    F = P * V - n * R * T
    dpdv = -sp.diff(F, V) / sp.diff(F, P)
    dvdt = -sp.diff(F, T) / sp.diff(F, V)
    dtdp = -sp.diff(F, P) / sp.diff(F, T)
    assert sp.simplify(dpdv * dvdt * dtdp) == -1
    # explicit ideal gas partials agree with the implicit ones
    assert sp.simplify(sp.diff(n * R * T / V, V) - dpdv.subs(P, n * R * T / V)) == 0
    # a linear relation with random coefficients
    k1, k2, k3 = sp.Rational(3), sp.Rational(-5, 2), sp.Rational(7, 3)
    L = k1 * x + k2 * y + k3 * z
    prod = (
        (-sp.diff(L, y) / sp.diff(L, x))
        * (-sp.diff(L, z) / sp.diff(L, y))
        * (-sp.diff(L, x) / sp.diff(L, z))
    )
    assert prod == -1
    assert -prod != -1  # the +1 version fails


def test_circle_and_folium() -> None:
    circle = x**2 + y**2 - 1
    assert sp.simplify(_first(circle) + x / y) == 0
    folium = x**3 + y**3 - 3 * a * x * y
    claimed = (a * y - x**2) / (y**2 - a * x)
    assert sp.simplify(_first(folium) - claimed) == 0
    assert sp.simplify(sp.idiff(folium, y, x) - claimed) == 0
    assert sp.diff(folium, x).subs({x: 0, y: 0}) == 0 and sp.diff(folium, y).subs({x: 0, y: 0}) == 0
    assert sp.simplify(_first(folium) + claimed) != 0


def test_root_sensitivity() -> None:
    p = x**2 - c
    r = sp.sqrt(c)
    formula = -sp.diff(p, c) / sp.diff(p, x)
    assert sp.simplify(formula.subs(x, r) - sp.diff(r, c)) == 0
    # cubic with a numeric root, by central difference at 40 digits
    mpmath.mp.dps = 40
    cubic = sp.lambdify((x, c), x**3 - 2 * x + c * x**2 - 5, "mpmath")
    c0 = mpmath.mpf("0.5")
    root = mpmath.findroot(lambda t: cubic(t, c0), 2)
    h = mpmath.mpf("1e-15")
    num = (
        mpmath.findroot(lambda t: cubic(t, c0 + h), root)
        - mpmath.findroot(lambda t: cubic(t, c0 - h), root)
    ) / (2 * h)
    q = x**3 - 2 * x + c * x**2 - 5
    pred = (-sp.diff(q, c) / sp.diff(q, x)).subs({x: sp.Float(str(root), 40), c: sp.Rational(1, 2)})
    assert abs(num - mpmath.mpf(str(pred))) < 1e-15
    assert abs(num + mpmath.mpf(str(pred))) > 1e-3  # wrong sign fails
    # repeated root: x^2 - c at c = 0 has dp/dx = 0
    assert sp.diff(p, x).subs(x, 0) == 0


@pytest.mark.parametrize(
    ("query", "name"),
    [
        ("implicit function theorem", "implicit_function_theorem"),
        ("implicit differentiation", "implicit_function_theorem"),
        ("inverse function theorem", "inverse_function_theorem"),
        ("triple product rule", "triple_product_rule"),
        ("cyclic relation partial derivatives", "triple_product_rule"),
        ("folium of Descartes", "folium_of_descartes"),
        ("derivative of a root with respect to a coefficient", "root_sensitivity"),
    ],
)
def test_retrieval(kb: KnowledgeBase, query: str, name: str) -> None:
    ids = [e.id for e in kb.search(SearchQuery(text=query))]
    assert f"method.implicit.{name}" in ids
