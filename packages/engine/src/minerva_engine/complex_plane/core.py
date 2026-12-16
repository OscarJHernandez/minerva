"""Shared parts of the complex-plane operation: reading numbers and the function, the branch-aware evaluators,
and the singular points (candidates proposed by SymPy, confirmed by sampling small circles)."""

from __future__ import annotations

import cmath
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import mpmath as mp
import numpy as np
import sympy as sp

from ..errors import MinervaMathError
from ..latexprint import to_latex
from ..models import ExpressionInput, Limits, Status
from ..ops import parse_expression
from . import special
from .models import ComplexPlaneInput, ComplexReason, Pt, SingularPoint

DPS = 30
BRANCH_KEYS = ("log", "sqrt", "pow")

_INVERSE = (
    sp.asin,
    sp.acos,
    sp.atan,
    sp.acot,
    sp.asec,
    sp.acsc,
    sp.asinh,
    sp.acosh,
    sp.atanh,
    sp.acoth,
    sp.asech,
    sp.acsch,
)
_NONANALYTIC = (
    sp.Abs,
    sp.re,
    sp.im,
    sp.conjugate,
    sp.arg,
    sp.sign,
    sp.Piecewise,
    sp.floor,
    sp.ceiling,
    sp.Heaviside,
    sp.DiracDelta,
)

CLOG = sp.Function("_clog")
CSQRT = sp.Function("_csqrt")
CPOW = sp.Function("_cpow")


class Refusal(MinervaMathError):
    def __init__(self, status: Status, reason: ComplexReason, message: str) -> None:
        super().__init__(message)
        self.status, self.reason = status, reason


# ---------------------------------------------------------------------------------------- numbers


def _expr(text: str, limits: Limits, what: str, reason: ComplexReason) -> sp.Expr:
    try:
        value = parse_expression(ExpressionInput(input=text, format="text"), limits)
    except MinervaMathError as exc:
        raise Refusal(Status.PARSE_ERROR, reason, f"{what}: {exc}") from exc
    if value.free_symbols and {s.name for s in value.free_symbols} == {"i"}:
        # A point, bound or radius is a number, so its one letter `i` can only be the imaginary unit
        # (text syntax spells it `I`; QA 2026-12-16 found `i` refused while `I` was read).
        value = value.subs({s: sp.I for s in value.free_symbols})
    if value.free_symbols:
        raise Refusal(Status.PARSE_ERROR, reason, f"{what} must be a number, not {text!r}")
    return value


def real_number(
    text: str, limits: Limits, what: str, reason: ComplexReason = "contour_invalid"
) -> mp.mpf:
    value = _expr(str(text), limits, what, reason)
    if not value.is_real or not value.is_finite:
        raise Refusal(Status.PARSE_ERROR, reason, f"{what} must be a finite real number")
    with mp.workdps(DPS):
        return mp.mpf(sp.N(value, DPS + 5).__str__())


def complex_number(
    pt: Pt, limits: Limits, what: str, reason: ComplexReason = "contour_invalid"
) -> mp.mpc:
    """`[re, im]` or a complex text such as `1 + 2*I`."""
    if isinstance(pt, list):
        if len(pt) != 2:
            raise Refusal(Status.PARSE_ERROR, reason, f"{what} must be [re, im]")
        re, im = (real_number(p, limits, what, reason) for p in pt)
        return mp.mpc(re, im)
    value = _expr(pt, limits, what, reason)
    with mp.workdps(DPS):
        z = sp.N(value, DPS + 5)
        return mp.mpc(mp.mpf(str(sp.re(z))), mp.mpf(str(sp.im(z))))


# ---------------------------------------------------------------------------------------- the function


def _arg_in(w: Any, top: Any) -> Any:
    """arg w in (top - 2 pi, top]: the principal branch for top = pi."""
    a = mp.arg(w)
    k = mp.ceil((a - top) / (2 * mp.pi))
    return a - 2 * mp.pi * k


def clog_mp(w: Any, top: Any) -> Any:
    w = mp.mpc(w)
    if w == 0:
        raise ZeroDivisionError("log of 0")
    return mp.log(abs(w)) + 1j * _arg_in(w, top)


def _np_arg_in(w: np.ndarray, top: float) -> np.ndarray:
    a = np.angle(w)
    k = np.ceil((a - top) / (2 * np.pi))
    return np.asarray(a - 2 * np.pi * k)


def clog_np(w: np.ndarray, top: float) -> np.ndarray:
    w = np.asarray(w, dtype=complex)
    return np.log(np.abs(w)) + 1j * _np_arg_in(w, top)


def _branchify(expr: sp.Expr, var: sp.Symbol) -> sp.Expr:
    def is_branch(node: sp.Basic) -> bool:
        if isinstance(node, sp.log):
            return bool(node.args[0].has(var))
        return isinstance(node, sp.Pow) and node.base.has(var) and not node.exp.is_Integer

    def rep(node: sp.Basic) -> sp.Basic:
        if isinstance(node, sp.log):
            return CLOG(node.args[0])
        if node.exp == sp.Rational(1, 2):
            return CSQRT(node.base)
        return CPOW(node.base, node.exp)

    return expr.replace(is_branch, rep)


@dataclass
class Fn:
    """f(z) as the user's tree with the branches of log, sqrt and non-integer powers made explicit."""

    expr: sp.Expr
    var: sp.Symbol
    tops: dict[str, mp.mpf]
    mp_f: Callable[[Any], Any] = field(init=False)
    np_f: Callable[[np.ndarray], np.ndarray] | None = field(init=False)
    args_mp: list[tuple[str, Callable[[Any], Any]]] = field(init=False)
    nodes_mp: list[tuple[Callable[[Any], Any], sp.Expr | None]] = field(init=False)
    cut_notes: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        tree = _branchify(self.expr, self.var)
        t = {k: self.tops[k] for k in BRANCH_KEYS}
        tf = {k: float(v) for k, v in t.items()}

        def pow_mp(w: Any, e: Any) -> Any:
            return mp.exp(e * clog_mp(w, t["pow"]))

        names_mp = {
            "_clog": lambda w: clog_mp(w, t["log"]),
            "_csqrt": lambda w: mp.exp(clog_mp(w, t["sqrt"]) / 2),
            "_cpow": pow_mp,
            **special.MP,
        }
        names_np = {
            "_clog": lambda w: clog_np(w, tf["log"]),
            "_csqrt": lambda w: np.exp(clog_np(w, tf["sqrt"]) / 2),
            "_cpow": lambda w, e: np.exp(e * clog_np(w, tf["pow"])),
            **special.NP,
        }
        tree = special.specialise(tree)
        self.mp_f = sp.lambdify(self.var, tree, modules=[names_mp, "mpmath"])
        try:
            self.np_f = sp.lambdify(self.var, tree, modules=[names_np, "numpy"])
        except Exception:
            self.np_f = None
        self.args_mp = []
        self.nodes_mp = []
        for node in sp.preorder_traversal(self.expr):
            key = branch_key(node, self.var)
            if key is not None:
                base = node.args[0] if isinstance(node, sp.log) else node.base
                base_fn = sp.lambdify(self.var, base, modules=["mpmath"])
                self.args_mp.append((key, base_fn))
                self.nodes_mp.append((base_fn, None if isinstance(node, sp.log) else node.exp))

    def __call__(self, z: Any) -> Any:
        return mp.mpc(self.mp_f(mp.mpc(z)))

    def grid(self, z: np.ndarray) -> np.ndarray | None:
        """f at every point of an array (float precision), or None if this tree has no numpy form."""
        if self.np_f is None:
            return None
        try:
            with np.errstate(all="ignore"):
                out = np.asarray(self.np_f(z), dtype=complex)
        except (
            NameError,
            TypeError,
            ValueError,
            AttributeError,
            OverflowError,
            special.NoFastPath,
        ):
            return None
        return np.broadcast_to(out, z.shape).copy() if out.shape != z.shape else out


def cut_rays(setup: Setup) -> tuple[list[tuple[complex, complex, str, sp.Basic]], bool]:
    """The cuts of log, sqrt and non-integer powers of an affine argument a z + b, as (branch point, direction of the
    ray, key, node), and whether some branched node has a non-affine argument (its cut is not a ray, so not listed)."""
    rays: list[tuple[complex, complex, str, sp.Basic]] = []
    seen: set[tuple[float, float, str]] = set()
    other = False
    for node in sp.preorder_traversal(setup.expr):
        key = branch_key(node, setup.var)
        if key is None:
            continue
        base = node.args[0] if isinstance(node, sp.log) else node.base
        a = sp.diff(base, setup.var)
        b = base.subs(setup.var, 0)
        if a.free_symbols or b.free_symbols or a == 0 or sp.diff(a, setup.var) != 0:
            other = True
            continue
        ac, bc = complex(sp.N(a)), complex(sp.N(b))
        z0 = -bc / ac
        tag = (round(z0.real, 9), round(z0.imag, 9), key)
        if tag in seen:
            continue
        seen.add(tag)
        top = float(setup.fn.tops[key])
        rays.append((z0, cmath.exp(1j * top) / ac, key, node))
    return rays, other


def branch_key(node: sp.Basic, var: sp.Symbol) -> str | None:
    if isinstance(node, sp.log) and node.args[0].has(var):
        return "log"
    if isinstance(node, sp.Pow) and node.base.has(var) and not node.exp.is_Integer:
        return "sqrt" if node.exp == sp.Rational(1, 2) else "pow"
    return None


@dataclass
class Setup:
    """The parsed function, its variable and the user's branch choices."""

    expr: sp.Expr
    var: sp.Symbol
    fn: Fn
    latex: str
    meromorphic: bool
    branched: bool
    notes: list[str]


def read_function(data: ComplexPlaneInput, limits: Limits) -> Setup:
    if not data.expression:
        raise Refusal(Status.PARSE_ERROR, "parse_error", "give the function f(z) to work with")
    assumptions = {k: v for k, v in data.assumptions.items() if k != data.variable}
    try:
        expr = parse_expression(
            ExpressionInput(input=data.expression, format=data.format, assumptions=assumptions),
            limits,
            special_functions=True,
        )
    except MinervaMathError as exc:
        raise Refusal(Status.PARSE_ERROR, "parse_error", str(exc)) from exc
    values = {
        name: _expr(v, limits, f"the value of {name}", "not_numeric")
        for name, v in data.parameters.items()
    }
    symbols = {s.name: s for s in expr.free_symbols if isinstance(s, sp.Symbol)}
    expr = expr.subs(
        {symbols[n]: v for n, v in values.items() if n in symbols and n != data.variable}
    )
    left = sorted(
        s.name for s in expr.free_symbols if isinstance(s, sp.Symbol) and s.name != data.variable
    )
    if left:
        hint = (
            "; the Riemann zeta function is zeta(z) in text and \\operatorname{zeta}(z) in LaTeX (a bare \\zeta used "
            "as a letter anywhere in the formula stays a letter)"
            if "zeta" in left
            else ""
        )
        raise Refusal(
            Status.PARSE_ERROR,
            "not_numeric",
            f"give a number for {', '.join(left)}: only {data.variable} may stay a symbol{hint}",
        )
    var = next(
        (s for s in expr.free_symbols if isinstance(s, sp.Symbol) and s.name == data.variable),
        sp.Symbol(data.variable),
    )
    tops: dict[str, mp.mpf] = {k: mp.pi for k in BRANCH_KEYS}
    notes: list[str] = []
    for key, text in data.branch_cuts.items():
        if key not in BRANCH_KEYS:
            raise Refusal(
                Status.PARSE_ERROR,
                "branch_cut_invalid",
                f"branch_cuts takes log, sqrt and pow, not {key!r}",
            )
        tops[key] = real_number(text, limits, f"the cut angle of {key}", "branch_cut_invalid")
    for key in BRANCH_KEYS:
        if expr.has(var) and any(branch_key(n, var) == key for n in sp.preorder_traversal(expr)):
            top = tops[key]
            if key in data.branch_cuts and abs(top - mp.pi) > 1e-12:
                notes.append(
                    f"branch of {key}: the argument is taken in ({float(top - 2 * mp.pi):.4g}, "
                    f"{float(top):.4g}], so the cut is the ray at angle {float(top):.4g} (the user's choice)"
                )
            else:
                notes.append(
                    f"principal branch of {key} (cut along the negative real axis of its argument)"
                )
    nodes = list(sp.preorder_traversal(expr))
    inverse = [type(n).__name__ for n in nodes if isinstance(n, _INVERSE) and n.has(var)]
    nonanalytic = [type(n).__name__ for n in nodes if isinstance(n, _NONANALYTIC) and n.has(var)]
    special_multi = special.multivalued_special(expr, var)
    branched = any(branch_key(n, var) for n in nodes)
    return Setup(
        expr=expr,
        var=var,
        fn=Fn(expr, var, tops, cut_notes=notes),
        latex=to_latex(expr),
        meromorphic=not (inverse or nonanalytic or branched or special_multi),
        branched=branched or bool(inverse) or bool(special_multi),
        notes=[
            *notes,
            *(
                f"{n} is not an analytic function of z: only a picture is made"
                for n in nonanalytic[:1]
            ),
            *(
                f"{n}: only its principal branch is used; its cuts are not drawn"
                for n in inverse[:1]
            ),
            *(
                f"{n}: only its principal branch is used; its cuts are not drawn and not tracked"
                for n in special_multi[:1]
            ),
        ],
    )


def require_analytic(setup: Setup, data: ComplexPlaneInput) -> None:
    nodes = list(sp.preorder_traversal(setup.expr))
    if any(isinstance(n, _NONANALYTIC) and n.has(setup.var) for n in nodes):
        raise Refusal(
            Status.UNSUPPORTED,
            "not_analytic",
            "the function is not analytic in z (|z|, Re, Im, conjugate, sign...): contour integrals and residues are not computed",
        )
    if special.multivalued_special(setup.expr, setup.var):
        raise Refusal(
            Status.UNSUPPORTED,
            "multivalued_function",
            "Lambert W, a polylog in its argument and a Hurwitz zeta in its shift are multivalued: their branch cuts are not tracked, so no contour integral or residue is computed (a picture and a value on the principal branch are)",
        )
    if any(isinstance(n, _INVERSE) and n.has(setup.var) for n in nodes):
        raise Refusal(
            Status.UNSUPPORTED,
            "multivalued_function",
            "inverse trigonometric and hyperbolic functions are multivalued: their branch cuts are not tracked, so no contour integral is computed (log, sqrt and powers are)",
        )


# ------------------------------------------------------------------------------- singular points

Box = tuple[float, float, float, float]  # re_lo, re_hi, im_lo, im_hi
Exact = tuple[complex, sp.Expr]  # a point as a number and as SymPy's exact value


@dataclass
class Found:
    """A confirmed singular point with its exact value (for residues)."""

    point: SingularPoint
    z: complex
    exact: sp.Expr


def _in_box(z: complex, box: Box) -> bool:
    return box[0] - 1e-12 <= z.real <= box[1] + 1e-12 and box[2] - 1e-12 <= z.imag <= box[3] + 1e-12


def _trig_to_ratio(expr: sp.Expr) -> sp.Expr:
    ratios: dict[type, Callable[[sp.Expr], sp.Expr]] = {
        sp.tan: lambda a: sp.sin(a) / sp.cos(a),
        sp.cot: lambda a: sp.cos(a) / sp.sin(a),
        sp.sec: lambda a: 1 / sp.cos(a),
        sp.csc: lambda a: 1 / sp.sin(a),
        sp.tanh: lambda a: sp.sinh(a) / sp.cosh(a),
        sp.coth: lambda a: sp.cosh(a) / sp.sinh(a),
        sp.sech: lambda a: 1 / sp.cosh(a),
        sp.csch: lambda a: 1 / sp.sinh(a),
    }
    return expr.replace(lambda n: type(n) in ratios, lambda n: ratios[type(n)](n.args[0]))


def _flatten(solution: Any, box: Box, out: list[Exact], cap: int = 400) -> bool:
    """Points of a SymPy solution set inside the box; False if the set could not be listed."""
    if solution is sp.S.EmptySet:
        return True
    if isinstance(solution, sp.FiniteSet):
        for item in solution:
            try:
                z = complex(sp.N(item, 25))
            except (TypeError, ValueError):
                return False
            if math.isfinite(z.real) and math.isfinite(z.imag) and _in_box(z, box):
                out.append((z, item))
        return True
    if isinstance(solution, sp.Union):
        return all(_flatten(a, box, out, cap) for a in solution.args)
    if isinstance(solution, sp.ImageSet):
        lam = solution.lamda
        if solution.base_sets[0] != sp.S.Integers or len(lam.variables) != 1:
            return False
        n = lam.variables[0]
        a = sp.diff(lam.expr, n)
        b = lam.expr.subs(n, 0)
        if a.free_symbols or b.free_symbols or a == 0 or sp.diff(a, n) != 0:
            return False
        ac, bc = complex(sp.N(a)), complex(sp.N(b))
        centre = complex((box[0] + box[1]) / 2, (box[2] + box[3]) / 2)
        n0 = round(((centre - bc) * ac.conjugate()).real / abs(ac) ** 2)
        diameter = math.hypot(box[1] - box[0], box[3] - box[2])
        reach = int(diameter / abs(ac)) + 3
        if 2 * reach > cap:
            return False
        for k in range(n0 - reach, n0 + reach + 1):
            z = ac * k + bc
            if _in_box(z, box):
                out.append((z, lam.expr.subs(n, k)))
        return True
    return False


def _solve_zero(target: sp.Expr, var: sp.Symbol, box: Box) -> tuple[list[Exact], bool]:
    out: list[Exact] = []
    try:
        solution = sp.solveset(target, var, sp.S.Complexes)
    except Exception:
        return out, False
    return out, _flatten(solution, box, out)


@dataclass
class Candidates:
    poles: list[Exact] = field(default_factory=list)  # zeros of denominators
    zeros: list[Exact] = field(default_factory=list)
    numeric_zeros: list[Exact] = field(
        default_factory=list
    )  # located by a root finder, not solved for
    branch: list[Exact] = field(default_factory=list)
    complete: bool = (
        True  # every pole and branch point set could be listed: the list is then all there is
    )
    zeros_complete: bool = True


def _dedupe(points: list[Exact], tol: float = 1e-9) -> list[Exact]:
    out: list[Exact] = []
    for p in points:
        if all(abs(p[0] - q[0]) > tol * max(1.0, abs(p[0])) for q in out):
            out.append(p)
    return out


def _zeta_zeros(node: sp.Basic, var: sp.Symbol, box: Box, found: Candidates) -> None:
    """Zeros of zeta(a z + b) in the box: the trivial ones s = -2k (exact), and the non-trivial ones on the critical
    line, located numerically (mpmath's root finder). Whether a point is a zero of f is still decided by `confirm`."""
    aff = special.affine(node.args[0], var)
    found.zeros_complete = False  # zeros off the critical line, if any, are not searched for
    if aff is None:
        return
    a, b = aff
    a_exact = sp.diff(node.args[0], var)
    b_exact = node.args[0].subs(var, 0)
    corners = [a * complex(x, y) + b for x in box[:2] for y in box[2:]]
    min_re = min(c.real for c in corners)
    max_im = max(abs(c.imag) for c in corners)
    for k in range(1, special.TRIVIAL_ZEROS_CAP + 1):
        if -2 * k < min_re - 1e-9:
            break
        z = (-2 * k - b) / a
        if _in_box(z, box):
            found.zeros.append((z, (sp.Integer(-2 * k) - b_exact) / a_exact))
    for rho in special.zeta_critical_zeros(max_im + 1e-9):
        z = (rho - b) / a
        if _in_box(z, box):
            found.numeric_zeros.append(
                (z, sp.Float(f"{z.real:.15g}", 15) + sp.I * sp.Float(f"{z.imag:.15g}", 15))
            )


def candidates(setup: Setup, box: Box, *, zeros: bool = True) -> Candidates:
    expr, var = setup.expr, setup.var
    found = Candidates()
    if not expr.has(var):
        return found
    if sp.count_ops(expr) > 400:
        found.complete = False
        return found
    ex = _trig_to_ratio(expr)
    seen: set[str] = set()
    targets: list[tuple[sp.Expr, list[Exact]]] = []
    for node in sp.preorder_traversal(ex):
        if isinstance(node, sp.Add | sp.Mul | sp.Pow) and node.has(var):
            try:
                d = sp.denom(sp.together(node))
            except Exception:  # noqa: S112
                continue
            if d != 1 and d.has(var) and sp.srepr(d) not in seen and len(seen) < 40:
                seen.add(sp.srepr(d))
                targets.append((d, found.poles))
        if isinstance(node, sp.gamma) and node.has(var):
            targets.extend((node.args[0] + k, found.poles) for k in range(40))
        if isinstance(node, sp.polygamma) and node.args[1].has(var):
            targets.extend((node.args[1] + k, found.poles) for k in range(40))
        if isinstance(node, sp.zeta) and node.args[0].has(var):
            targets.append((node.args[0] - 1, found.poles))  # the one pole of zeta, at s = 1
            if zeros and len(node.args) == 1:
                _zeta_zeros(node, var, box, found)
            elif zeros:
                found.zeros_complete = False
    for node in sp.preorder_traversal(expr):
        if branch_key(node, var) is not None:
            base = node.args[0] if isinstance(node, sp.log) else node.base
            targets.append((base, found.branch))
    if zeros:
        try:
            numer = sp.numer(sp.together(ex))
        except Exception:
            numer = sp.Integer(1)
        if numer.has(var):
            targets.append((numer, found.zeros))
    for target, bucket in targets:
        points, complete = _solve_zero(target, var, box)
        bucket.extend(points)
        if bucket is found.zeros:
            found.zeros_complete = complete
        else:
            found.complete = found.complete and complete
    found.poles = _dedupe(found.poles)
    found.zeros = _dedupe(found.zeros)
    found.numeric_zeros = _dedupe(found.numeric_zeros)
    found.branch = _dedupe(found.branch)
    return found


def _ring(fn: Fn, p: complex, r: float, n: int = 16) -> float | None:
    """ln of the largest |f| on the circle of radius r about p (a logarithm, so e^(1/r) cannot overflow)."""
    best = -float("inf")
    with mp.workdps(DPS):
        for j in range(n):
            z = mp.mpc(p) + r * mp.expj(2 * mp.pi * (j + 0.37) / n)
            try:
                v = abs(fn(z))
            except (ZeroDivisionError, ValueError, OverflowError, TypeError):
                return None
            if not mp.isfinite(v) or v == 0:
                return None
            best = max(best, float(mp.log(v)))
    return best


def _monodromy(fn: Fn, p: complex, r: float, n: int = 720) -> bool:
    """Does one of the function's branched parts change value once round the circle? That is when its base winds
    round zero a number of times that is not a whole multiple of the part's period (log: any winding)."""
    angles = 2 * math.pi * (np.arange(n + 1)) / n
    pts = p + r * np.exp(1j * angles)
    for base_fn, exponent in fn.nodes_mp:
        try:
            with mp.workdps(DPS):
                vals = np.array([complex(base_fn(mp.mpc(z))) for z in pts])
        except (ZeroDivisionError, ValueError, OverflowError, TypeError):
            continue
        if not np.all(np.isfinite(vals)) or np.any(vals == 0):
            continue
        turns = float(np.sum(np.angle(vals[1:] / vals[:-1]))) / (2 * math.pi)
        wind = round(turns)
        if abs(turns - wind) > 0.2 or wind == 0:
            continue
        if exponent is None:
            return True
        q = sp.nsimplify(exponent * wind)
        if not q.is_Integer:
            return True
    return False


def confirm(fn: Fn, p: complex, scale: float, *, branch: bool) -> SingularPoint | None:
    """Label a candidate only if sampling confirms it: |f| grows like r^-m, shrinks like r^m, grows faster than any
    power (essential), or the branch jumps once around it. Anything else is not marked."""
    if branch and _monodromy(fn, p, scale / 4):
        return SingularPoint(
            kind="branch_point",
            re=p.real,
            im=p.imag,
            confirmed_by="a branched part of the function changes value once round a small circle (a cut ends here)",
        )
    radii = [scale / 4**k for k in range(4)]
    rings = [_ring(fn, p, r) for r in radii]
    logs = [m for m in rings if m is not None]
    if len(logs) < 4:
        return None
    # |f| ~ r^e on a circle of radius r: e = ln(M_{k+1} / M_k) / ln(r_{k+1} / r_k)
    expo = [(logs[k + 1] - logs[k]) / math.log(0.25) for k in range(3)]
    m = round(expo[-1])
    steady = abs(expo[1] - expo[2]) < 0.05 and abs(expo[-1] - m) < 0.03
    where = f"radii {radii[0]:.3g} to {radii[-1]:.3g}"
    if steady and -12 <= m <= -1:
        return SingularPoint(
            kind="pole",
            re=p.real,
            im=p.imag,
            order=-m,
            confirmed_by=f"|f| grows like r^{m} at {where} (measured exponent {expo[-1]:.3f})",
        )
    if steady and 1 <= m <= 12:
        return SingularPoint(
            kind="zero",
            re=p.real,
            im=p.imag,
            order=m,
            confirmed_by=f"|f| shrinks like r^{m} at {where} (measured exponent {expo[-1]:.3f})",
        )
    if expo[0] > expo[1] > expo[2] and expo[2] < expo[0] - 0.4 and expo[2] < -2:
        return SingularPoint(
            kind="essential",
            re=p.real,
            im=p.imag,
            confirmed_by="|f| grows faster than any power of 1/r (measured exponents "
            + ", ".join(f"{e:.2f}" for e in expo)
            + "): an essential singularity, not a pole",
        )
    return None


def singular_points(
    setup: Setup, box: Box, *, zeros: bool = True, deadline: float | None = None
) -> tuple[list[Found], bool, list[str]]:
    """Confirmed singular points inside the box; whether the candidate list is complete; plain notes."""
    found = candidates(setup, box, zeros=zeros)
    everything = [(p, "pole") for p in found.poles]
    everything += [(p, "zero") for p in found.zeros]
    everything += [(p, "numeric_zero") for p in found.numeric_zeros]
    everything += [(p, "branch") for p in found.branch]
    numbers = [p[0] for p, _ in everything]
    span = max(box[1] - box[0], box[3] - box[2], 1e-9)
    notes: list[str] = []
    unconfirmed: list[tuple[complex, str]] = []
    out: list[Found] = []
    complete = found.complete
    for (z, exact), origin in everything:
        if deadline is not None and time.monotonic() > deadline:
            complete = False
            notes.append("stopped at the time limit: points beyond these were not examined")
            break
        if any(abs(z - f.z) <= 1e-9 * max(1.0, abs(z)) for f in out):
            continue
        others = [abs(z - q) for q in numbers if abs(z - q) > 1e-9 * max(1.0, abs(z))]
        scale = min(0.02 * span, 0.05 * max(1.0, abs(z)))
        if others:
            scale = min(scale, 0.25 * min(others))
        point = None
        # a function that varies on a scale shorter than the circles (zeta far from the real axis, a large gamma
        # argument) needs smaller ones for the same test: the criterion is unchanged, only the radii shrink
        for shrink in (1.0, 0.25, 0.0625):
            try:
                point = confirm(setup.fn, z, scale * shrink, branch=origin == "branch")
            except (ZeroDivisionError, ValueError, OverflowError):
                point = None
            if point is not None or origin == "branch":
                break
        if point is None:
            if origin == "pole":
                unconfirmed.append(
                    (
                        z,
                        f"the denominator vanishes at {z.real:.4g}{z.imag:+.4g}i but f is not confirmed to blow up there, so it is not marked (a removable singularity looks like this)",
                    )
                )
            continue
        point.latex = to_latex(exact)
        if origin == "numeric_zero":
            point.confirmed_by = (
                "located numerically (a root of the function found by a root finder, "
                "not an exact value), then " + point.confirmed_by
            )
        out.append(Found(point, z, exact))
    notes += [
        text
        for q, text in unconfirmed
        if not any(abs(q - f.z) <= 1e-9 * max(1.0, abs(q)) for f in out)
    ]
    return out, complete, notes
