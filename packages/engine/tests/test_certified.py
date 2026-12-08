"""Certified point enclosures (Arb balls, `certified.py`): evidence that a value lies in a ball at an exact point.

Reference values are hand-written constants, never produced by the code under test:
  e      = 2.71828182845904523536028747135266249775724709369995...   OEIS A001113
  pi     = 3.14159265358979323846264338327950288419716939937510...   OEIS A000796
  sqrt 2 = 1.41421356237309504880168872420969807856967187537694...   OEIS A002193
  ln 2   = 0.69314718055994530941723212145817656807550013436025...   OEIS A002162
(also DLMF 4.2.11 for e, 4.4.? for ln 2 as a constant of the logarithm). mpmath at 100 digits is a second, independent check.
"""

from __future__ import annotations

import sys
from decimal import Decimal, localcontext

import mpmath
import pytest
import sympy as sp
from adversarial.corpus import CASES
from minerva_engine import certified
from minerva_engine.certified import (
    CertifiedEnclosure,
    certify_differs,
    certify_nonzero,
    certify_sign,
    enclose,
    exact_rational,
)
from minerva_engine.counterexample import Budget, find_counterexample

x = sp.Symbol("x")

ORACLE = {
    "e": (
        sp.E,
        "2.71828182845904523536028747135266249775724709369995",
    ),
    "pi": (
        sp.pi,
        "3.14159265358979323846264338327950288419716939937510",
    ),
    "sqrt2": (
        sp.sqrt(2),
        "1.41421356237309504880168872420969807856967187537694",
    ),
    "ln2": (
        sp.log(2),
        "0.69314718055994530941723212145817656807550013436025",
    ),
}


def contains(result: CertifiedEnclosure, value: str, slack: str = "0") -> bool:
    with localcontext() as ctx:
        ctx.prec = 200
        assert result.midpoint is not None and result.radius is not None
        gap = abs(Decimal(result.midpoint) - Decimal(value))
        return gap <= Decimal(result.radius) + Decimal(slack)


@pytest.mark.parametrize("bits", [64, 128, 256, 512])
@pytest.mark.parametrize("name", sorted(ORACLE))
def test_enclosures_contain_the_hand_written_reference_values(name: str, bits: int) -> None:
    expr, text = ORACLE[name]
    got = enclose(expr, {}, prec_start=bits, prec_max=bits)
    assert got.scope == "point" and got.evidence_class == "certified_enclosure"
    assert got.precision_bits == bits
    assert contains(got, text, slack="1e-50")  # the oracle string is 50 digits long
    # second, independent oracle: mpmath at 100 digits
    with mpmath.workdps(100):
        reference = {"e": mpmath.e, "pi": mpmath.pi, "sqrt2": mpmath.sqrt(2), "ln2": mpmath.log(2)}[
            name
        ]
        assert contains(got, mpmath.nstr(reference, 90), slack="1e-50")


def test_the_ball_gets_tighter_with_precision() -> None:
    radii = [Decimal(enclose(sp.pi, {}, prec_start=b, prec_max=b).radius or "1") for b in (64, 256)]
    assert radii[1] < radii[0] / Decimal("1e30")


def test_sin_pi_is_inconclusive_never_equal() -> None:
    zero = sp.sin(sp.pi, evaluate=False)  # SymPy would fold sin(pi) to the exact 0 on its own
    got = certify_nonzero(zero, {})
    assert got.status == "inconclusive" and got.reason == "ball_contains_zero"
    assert not got.excludes_zero and got.sign is None and got.precision_capped
    differs = certify_differs(zero, sp.Integer(0), {})
    assert differs.status == "inconclusive"
    assert differs.status != "certified"


def test_a_near_cancellation_entered_as_exact_rationals_is_certified_nonzero() -> None:
    tiny = sp.Rational("1e-30")
    got = certify_differs(1 + tiny, sp.Integer(1), {})
    assert got.status == "certified" and got.excludes_zero and got.sign == "positive"
    assert (got.precision_bits or 0) >= 128  # 64 bits cannot see 1e-30; the precision doubled
    with localcontext() as ctx:
        ctx.prec = 80
        assert abs(Decimal(got.midpoint or "0") - Decimal("1e-30")) <= Decimal(got.radius or "1")


def test_floats_and_decimals_are_read_as_the_exact_decimal_rational() -> None:
    assert exact_rational(0.1) == sp.Rational(1, 10)
    assert exact_rational("0.1") == sp.Rational(1, 10)
    assert exact_rational(sp.Float("0.1")) == sp.Rational(1, 10)
    assert exact_rational("1e-30") == sp.Rational(1, 10**30)
    # 0.1 + 0.2 - 0.3 is exactly zero as decimals (and not zero as binary floats)
    got = certify_nonzero(
        sp.Symbol("a") + sp.Symbol("b") - sp.Symbol("c"), {"a": 0.1, "b": 0.2, "c": 0.3}
    )
    assert got.status == "inconclusive" and got.reason == "ball_contains_zero"
    assert got.point == {"a": "1/10", "b": "1/5", "c": "3/10"}


def test_a_negative_real_argument_of_log_is_refused_not_evaluated() -> None:
    got = enclose(sp.log(x), {"x": -1})
    assert got.status != "certified" and got.reason == "branch_cut"
    assert got.midpoint is None
    on_axis = enclose(sp.log(x), {"x": 0})
    assert on_axis.reason == "branch_cut"
    assert enclose(sp.log(x), {"x": 2}).status == "certified"
    # a point off the real axis is fine: principal branch, away from the cut
    assert enclose(sp.log(x), {"x": sp.Rational(-1) + sp.I}).status == "certified"


def test_sqrt_of_a_ball_straddling_zero_is_not_certified() -> None:
    inner = sp.sin(sp.pi, evaluate=False)  # a ball around 0, not the exact 0
    got = enclose(sp.sqrt(inner), {})
    assert got.status != "certified" and got.reason == "branch_cut"
    # an exact negative real base lies ON the cut: refused too
    assert enclose(sp.sqrt(x), {"x": -4}).reason == "branch_cut"
    assert enclose(sp.sqrt(x), {"x": 4}).status == "certified"
    assert enclose(x ** sp.Rational(1, 3), {"x": -8}).reason == "branch_cut"


@pytest.mark.parametrize(
    "expr",
    [sp.Abs(x), sp.sign(x), sp.Piecewise((x, x > 0), (0, True)), sp.floor(x), sp.Heaviside(x)],
)
def test_functions_outside_the_whitelist_are_refused(expr: sp.Expr) -> None:
    got = certify_nonzero(expr, {"x": 1})
    assert got.status == "unsupported" and got.reason == "unsupported_function"


def test_user_functions_and_free_symbols_are_refused() -> None:
    assert certify_nonzero(sp.Function("f")(x), {"x": 1}).reason == "unsupported_function"
    assert certify_nonzero(x + sp.Symbol("y"), {"x": 1}).reason == "free_symbol"


def test_a_pole_inside_the_ball_is_not_certified() -> None:
    assert enclose(1 / x, {"x": 0}).reason == "not_finite"
    assert enclose(sp.tan(x), {"x": sp.pi / 2}).status != "certified"


def test_a_value_near_a_pole_is_certified() -> None:
    got = enclose(1 / (x**2 + sp.Rational(1, 10**6)), {"x": 0})
    assert got.status == "certified" and got.sign == "positive"
    assert contains(got, "1000000", slack="1e-9")


@pytest.mark.parametrize(
    ("expr", "value"),
    [
        (sp.sin(x) ** 2 + sp.cos(x) ** 2, "1"),
        (sp.atan(x), "0.7853981633974483096156608458198757210492923498437764552437361480"),  # pi/4
        (sp.erf(x), "0.84270079294971486934122063508260925929606699796630290845994106"),  # DLMF 7.2
        (
            sp.gamma(x + sp.Rational(1, 2)),
            "0.886226925452758013649083741670572591398774728061193564106903894",
        ),  # sqrt(pi)/2 = Gamma(3/2)
        (sp.tanh(x) * sp.cosh(x) - sp.sinh(x), "0"),
    ],
)
def test_whitelisted_functions_enclose_their_values_at_x_equal_one(
    expr: sp.Expr, value: str
) -> None:
    got = enclose(expr, {"x": 1})
    assert got.status in ("certified", "not_verified")
    assert contains(got, value, slack="1e-40") or (value == "0" and contains(got, "0"))


def test_the_precision_cap_is_not_verified_never_certified() -> None:
    unevaluated = sp.Add(
        1, sp.Rational(1, 10**30), -1, evaluate=False
    )  # SymPy would fold it to 1/10**30
    got = enclose(unevaluated, {}, prec_start=64, prec_max=64)
    # the ball at 64 bits has radius ~1e-19, far above 2**-40 of 1e-30 relative: the cap is hit
    assert got.status == "not_verified" and got.reason == "precision_cap"
    assert got.precision_capped
    capped = certify_differs(1 + sp.Rational(1, 10**30), sp.Integer(1), {}, prec_max=64)
    assert capped.status == "inconclusive" and capped.precision_capped


def test_the_clock_is_a_typed_resource_limit() -> None:
    got = certify_nonzero(sp.pi, {}, deadline=0.0)  # a deadline in the past
    assert got.status == "resource_limit" and got.reason == "timeout"


def test_the_global_precision_is_restored_after_every_outcome() -> None:
    import flint

    before = flint.ctx.prec
    certify_nonzero(sp.pi, {})
    enclose(sp.sin(sp.pi, evaluate=False), {})  # cap reached
    enclose(sp.log(x), {"x": -1})  # refused inside the lowering
    certify_nonzero(sp.pi, {}, deadline=0.0)
    assert flint.ctx.prec == before
    with pytest.raises(RuntimeError), certified._precision(flint, 999):
        assert flint.ctx.prec == 999
        raise RuntimeError
    assert flint.ctx.prec == before


def test_a_missing_backend_is_unsupported_everywhere(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "flint", None)  # `import flint` now raises ImportError
    assert not certified.backend_available()
    for result in (
        enclose(sp.pi, {}),
        certify_nonzero(sp.pi, {}),
        certify_sign(sp.pi, {}),
        certify_differs(sp.pi, sp.Integer(3), {}),
    ):
        assert result.status == "unsupported" and result.reason == "certified_backend_missing"
        assert not result.excludes_zero
    assert certified.witness_enclosure(sp.pi, sp.Integer(3), {}, mpmath_says_differ=True) is None


def test_a_missing_backend_changes_no_existing_verdict(monkeypatch: pytest.MonkeyPatch) -> None:
    a, b = x**2, x**2 + 1
    with_backend = find_counterexample(a, b, budget=Budget(points=20, seconds=2.0))
    monkeypatch.setitem(sys.modules, "flint", None)
    without = find_counterexample(a, b, budget=Budget(points=20, seconds=2.0))
    assert with_backend.counterexample is not None and without.counterexample is not None
    assert with_backend.counterexample.certified is not None
    assert without.counterexample.certified is None
    assert with_backend.counterexample.substitution == without.counterexample.substitution
    assert with_backend.counterexample.residual == without.counterexample.residual


# --- ground types ---------------------------------------------------------------------------------------
def test_sympy_ground_types_are_pinned_to_python_in_this_process() -> None:
    from sympy.external.gmpy import GROUND_TYPES

    assert GROUND_TYPES == "python"


def test_sympy_ground_types_are_pinned_to_python_in_the_sandbox_child() -> None:
    """A child of the sandbox's forkserver (which preloads SymPy before any engine module runs)."""
    from minerva_engine import sandbox

    ctx = sandbox._context()
    parent, child = ctx.Pipe(duplex=False)
    process = ctx.Process(target=certified.report_ground_types, args=(child,))
    process.start()
    child.close()
    assert parent.poll(60)
    assert parent.recv() == "python"
    process.join(30)


def test_every_entry_point_pins_sympy_before_it_can_import_sympy() -> None:
    """QA F4: SymPy picks `flint` ground types when python-flint is installed and SymPy is imported first. An entry
    point (a script, the API, a package) must set the pin, or import a Minerva package that does, before `sympy`."""
    import ast
    import pathlib

    root = pathlib.Path(__file__).resolve().parents[3]
    minerva = ("minerva_engine", "minerva_api", "minerva_knowledge")
    sources = sorted((root / "scripts").glob("*.py"))
    sources += [root / "services/api/src/minerva_api/__init__.py", root / "conftest.py"]
    for path in sources:
        for node in ast.parse(path.read_text()).body:
            text = ast.unparse(node)
            if "SYMPY_GROUND_TYPES" in text:
                break
            names = (
                [a.name for a in node.names]
                if isinstance(node, ast.Import)
                else [node.module or ""]
                if isinstance(node, ast.ImportFrom)
                else []
            )
            assert not any(n == "sympy" or n.startswith("sympy.") for n in names), (
                f"{path.name} imports sympy before the ground types are pinned"
            )
            if any(n.startswith(minerva) for n in names):
                break


# --- evidence on witnesses ------------------------------------------------------------------------------
def test_a_false_identity_witness_carries_a_point_scoped_enclosure() -> None:
    found = find_counterexample(
        x**2, x**2 + 1, budget=Budget(points=20, seconds=2.0)
    ).counterexample
    assert found is not None and found.certified is not None
    c = found.certified
    assert c.scope == "point" and c.status == "certified" and c.excludes_zero
    assert c.wording == "certified at these points"
    assert c.quantity == "lhs - rhs" and c.sign == "negative"  # x^2 - (x^2 + 1) = -1
    assert not c.backend_disagreement
    assert contains(c, "-1", slack="1e-30")


def test_the_adversarial_corpus_false_identities_carry_enclosures_and_true_ones_never() -> None:
    carried = 0
    for case in CASES:
        found = find_counterexample(case.a, case.b, budget=Budget(points=24, seconds=1.0))
        if case.truth == "identity":
            if found.counterexample is not None:  # an open defect row: nothing to attach to it
                assert case.defect, case.id
            continue
        cx = found.counterexample
        if cx is None or cx.certified is None:
            continue
        carried += 1
        assert cx.certified.scope == "point" and cx.certified.status == "certified", case.id
        assert cx.certified.excludes_zero and not cx.certified.backend_disagreement, case.id
    assert (
        carried >= 5
    )  # many corpus rows are outside the whitelist (Abs, Piecewise, ...): they carry none


def test_a_true_identity_never_gets_a_certified_enclosure() -> None:
    # the sides are equal everywhere: any ball around the difference contains 0
    got = certify_differs(sp.sin(x) ** 2 + sp.cos(x) ** 2, sp.Integer(1), {"x": sp.Rational(3, 7)})
    assert got.status == "inconclusive" and not got.excludes_zero


def test_backend_disagreement_is_recorded_and_the_verdict_is_kept(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """mpmath rejects a screened point as cancellation, Arb's ball excludes 0: recorded, the point stays skipped."""
    import minerva_engine.counterexample as module

    monkeypatch.setattr(module, "_confirmed", lambda a, b, values: None)
    searched = find_counterexample(x, x + 1, budget=Budget(points=10, seconds=2.0))
    assert searched.counterexample is None  # the existing (safe) verdict: nothing confirmed
    assert searched.backend_disagreements >= 1
    assert searched.disagreement is not None and searched.disagreement.backend_disagreement
    assert searched.disagreement.status == "certified"


def test_arb_exact_zero_against_a_mpmath_difference_is_a_disagreement() -> None:
    got = certified.witness_enclosure(x - x, sp.Integer(0), {"x": 3}, mpmath_says_differ=True)
    # x - x is the exact zero for Arb; mpmath claimed a difference: recorded, nothing certified
    assert got is not None and got.backend_disagreement and got.status == "inconclusive"
    assert (
        certified.witness_enclosure(x - x, sp.Integer(0), {"x": 3}, mpmath_says_differ=False)
        is None
    )


def test_the_evidence_class_cannot_be_given_another_scope() -> None:
    with pytest.raises(ValueError, match="scope"):
        CertifiedEnclosure(status="certified", scope="box")  # type: ignore[arg-type]
