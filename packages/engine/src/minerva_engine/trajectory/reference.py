"""`reference`: a motion between the same ends, found numerically from the user's path, for comparison only.

The two-point problem is solved by `variational.stationary` (a discretised action and collocation of the equations,
with a separate stationarity test). Its initial velocity then has to reach the other end when the equations of
motion are integrated, together with the linearised equations: where their solutions that start at zero can vanish
again, the ends are conjugate and "the" motion between them does not exist or is not unique.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import mpmath as mp
import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp

from ..clock import TimeUp, stop_at
from ..errors import MinervaMathError
from ..hamiltonian import check_legendre
from ..lagrangian import derive_expr
from ..models import Status
from ..variational import stationary
from ..variational.models import EndpointCondition, StationaryPath, TrialPath, VariationInput
from ..variational.numerics import _to_mp
from .action import Units, problem_of
from .reading import Path, Refused, System, _solve_momenta, numbers

REACH = 1e-6  # the integrated motion must reach the end to this (relative)
CONJUGATE = (
    1e-5  # smallest singular value of dq(t)/dq_dot(0), relative to its largest on the interval
)


@dataclass
class Reference:
    path: StationaryPath | None = None
    both_methods: bool = False
    conjugate: float | None = None  # an interior time at which neighbouring motions meet again
    convex: bool = False  # the kinetic part is positive definite along it
    from_path: bool = True
    reason: str = ""
    notes: list[str] = field(default_factory=list)
    lengths: list[float] = field(default_factory=list)  # the unit each coordinate was solved in


def lagrangian_of(s: System) -> tuple[sp.Expr | None, str]:
    """L of the system; for a Hamiltonian its Legendre transform, checked numerically."""
    if s.kind == "L":
        return s.function, ""
    if s.momenta is None:
        try:
            s.momenta = _solve_momenta(s, "the system")
        except Refused:  # it names a path; here only the fact matters
            return (
                None,
                "the momenta of this Hamiltonian are not unique functions of the velocities",
            )
    swap = dict(zip(s.p, s.momenta, strict=True))
    L = sp.Add(*(p * v for p, v in zip(s.p, s.qd, strict=True))) - s.function
    L = sp.expand(L.xreplace(swap))
    values = {k: mp.mpmathify(sp.N(v, 40)) for k, v in s.values.items()}
    checked, agreed = check_legendre(L, s.function, s.q, s.qd, s.p, s.t, values)
    if checked < 4 or agreed != checked:
        return None, "the Lagrangian of this Hamiltonian did not pass its numerical check"
    return L, ""


def _ends(s: System, path: Path) -> list[tuple[sp.Expr, sp.Expr]] | None:
    assert s.lower is not None and s.upper is not None  # noqa: S101
    out = []
    for x in path.q:
        x = x.xreplace(numbers(s, [x]))
        pair = []
        for end in (s.lower, s.upper):
            v = sp.N(x.subs(s.t, end.xreplace(numbers(s, [end]))), 40)
            if not v.is_number or v.has(sp.zoo, sp.nan, sp.oo) or v.is_real is False:
                return None
            pair.append(v)
        out.append((pair[0], pair[1]))
    return out


def _in_user_units(s: System, units: Units, found: StationaryPath) -> StationaryPath:
    """What was found, in the user's own units."""
    time, unit = float(units.t), {q.name: float(u) for q, u in zip(s.q, units.q, strict=True)}
    rows = found.samples
    return found.model_copy(
        update={
            "action": mp.nstr(mp.mpf(found.action) * _to_mp(units.action), 20),
            "action_quadrature_error": found.action_quadrature_error * float(units.action),
            "samples": rows.model_copy(
                update={
                    "t": [u * time for u in rows.t],
                    "values": {n: [v * unit[n] for v in x] for n, x in rows.values.items()},
                    "slopes": {n: [v * unit[n] / time for v in x] for n, x in rows.slopes.items()},
                }
            ),
        }
    )


def find(s: System, path: Path, deadline: float) -> Reference:
    try:
        with stop_at(deadline):
            L, reason = lagrangian_of(s)
            if L is None:
                return Reference(reason=reason)
            units = Units.of(s, path)
            ref = _find(units.system(s, L), units.path(s, path), deadline)
            ref.lengths = [float(u) for u in units.q]
            if ref.path is not None:
                ref.path = _in_user_units(s, units, ref.path)
            if ref.conjugate is not None:
                ref.conjugate *= float(units.t)
            return ref
    except TimeUp:
        return Reference(reason="it was not found in the time available")
    except MinervaMathError as exc:
        return Reference(reason=str(exc))
    except (ArithmeticError, TypeError, ValueError, np.linalg.LinAlgError):
        return Reference(reason="the two-point problem could not be evaluated numerically")


def _find(s: System, path: Path, deadline: float) -> Reference:
    ends = _ends(s, path)
    if ends is None:
        return Reference(reason="the ends of the path are not finite real numbers")
    problem = problem_of(s, s.function)
    names = [q.name for q in s.q]
    for i, (a, b) in enumerate(ends):
        ends_here: tuple[tuple[Literal["lower", "upper"], sp.Expr], ...] = (
            ("lower", a),
            ("upper", b),
        )
        for end, v in ends_here:
            problem.conditions[(end, i, 0)] = EndpointCondition(
                function=names[i],
                order=0,
                end=end,
                kind="fixed",
                value=mp.nstr(mp.mpf(str(v)), 30, min_fixed=-40, max_fixed=40),
            )
    guess = [x.xreplace(numbers(s, [x])) for x in path.q]
    ref = Reference(from_path=not path.nonsmooth)
    attempts: list[list[TrialPath]] = [[]]
    if ref.from_path:
        attempts.insert(
            0, [TrialPath(analytic={n: str(g) for n, g in zip(names, guess, strict=True)})]
        )
    report = None
    for paths in attempts:
        data = VariationInput(
            integrand="0", functions=names, variable=s.t.name, paths=paths, format="text"
        )
        try:
            report = stationary.solve(problem, data, deadline)
        except MinervaMathError:
            if not paths:
                raise
            report = None
        ref.from_path = bool(paths)
        if report is not None and report.status is Status.OK:
            break
    if report is None or report.status is not Status.OK or report.solution is None:
        ref.reason = (
            "no motion between these ends was confirmed from this starting path; nothing is claimed about "
            "whether one exists"
        )
        return ref
    if report.solution.distinct_paths:
        ref.notes.append("The two methods ended at different motions; the first one is used.")
    found = report.solution.paths[0]
    ref.both_methods = report.solution.confirmed_by_both
    reached, conjugate, at_end, ref.convex = _shoot(s, found, ends)
    if at_end:
        ref.reason = (
            "the ends are conjugate points of this system (motions that leave the start with different "
            "velocities meet again at the end), so the motion between them is not unique or does not exist"
        )
    elif not reached:
        ref.reason = "the motion found did not reach the other end when the equations of motion were integrated"
    else:
        ref.path, ref.conjugate = found, conjugate
    return ref


def _shoot(
    s: System, found: StationaryPath, ends: list[tuple[sp.Expr, sp.Expr]]
) -> tuple[bool, float | None, bool, bool]:
    """(reaches the end, first interior conjugate time, conjugate at the end, positive definite mass matrix)."""
    n, t = s.n, s.t
    L = s.function.xreplace(numbers(s, [s.function]))
    d = derive_expr(L, [q.name for q in s.q], t.name, q=s.q, qd=s.qd, t=t)
    if not d.solution:
        raise ValueError("the accelerations are not determined")
    acceleration = sp.Matrix([d.solution[a] for a in d.qdd])
    state = [*s.q, *s.qd]
    f = sp.lambdify([t, *state], [*acceleration], modules="numpy")
    jac = sp.lambdify([t, *state], acceleration.jacobian(state), modules="numpy")
    mass = sp.lambdify([t, *state], sp.hessian(L, s.qd), modules="numpy")

    def rhs(u: float, y: Any) -> Any:
        x, tangent = y[: 2 * n], y[2 * n :].reshape(2 * n, n)
        a = np.asarray(f(u, *x), dtype=float)
        j = np.asarray(jac(u, *x), dtype=float).reshape(n, 2 * n)
        return np.concatenate([x[n:], a, np.vstack([tangent[n:], j @ tangent]).ravel()])

    t0, t1 = found.samples.t[0], found.samples.t[-1]
    names = [q.name for q in s.q]
    start = [float(a) for a, _ in ends] + [found.samples.slopes[name][0] for name in names]
    tangent = np.vstack([np.zeros((n, n)), np.eye(n)])
    run = solve_ivp(
        rhs,
        (t0, t1),
        np.concatenate([start, tangent.ravel()]),
        method="DOP853",
        rtol=1e-11,
        atol=1e-12,
        dense_output=True,
    )
    if not run.success:
        return False, None, False, False
    times = np.linspace(t0, t1, 2001)
    states = run.sol(times)
    blocks = states[2 * n :].T.reshape(-1, 2 * n, n)[:, :n, :]
    small = np.linalg.svd(blocks, compute_uv=False)[:, -1]
    size = np.abs(blocks).max()
    positive = all(
        np.all(np.linalg.eigvalsh(np.asarray(mass(u, *states[: 2 * n, k]), dtype=float)) > 0)
        for k, u in list(enumerate(times))[::100]
    )
    if small[-1] <= CONJUGATE * size:
        return True, None, True, bool(positive)
    target = np.array([float(b) for _, b in ends])
    # The slope is known to about 1e-9; the linearised motion says how far that can move the end.
    allowed = REACH * (1 + np.abs(states[:n]).max()) + 1e-7 * size
    reached = bool(np.abs(states[:n, -1] - target).max() <= allowed)
    return reached, _first_zero(run.sol, times, blocks, small, size, n), False, bool(positive)


def _first_zero(sol: Any, times: Any, blocks: Any, small: Any, size: float, n: int) -> float | None:
    signs = np.sign(np.linalg.det(blocks))
    for k in range(2, len(times) - 1):
        if signs[k] * signs[k - 1] < 0 or (small[k] < small[k - 1] and small[k] <= small[k + 1]):
            fine = np.linspace(times[k - 1], times[k + 1], 401)
            around = sol(fine)[2 * n :].T.reshape(-1, 2 * n, n)[:, :n, :]
            dip = np.linalg.svd(around, compute_uv=False)[:, -1]
            if signs[k] * signs[k - 1] < 0 or dip.min() <= CONJUGATE * size:
                return float(fine[int(dip.argmin())])
    return None


def distance(s: System, path: Path, found: StationaryPath) -> list[tuple[float, float]]:
    """The largest |x(t) - x_ref(t)| of each coordinate over the sampled times, and the largest |x| of the two."""
    out = []
    for q, x in zip(s.q, path.q, strict=True):
        f = sp.lambdify([s.t], x.xreplace(numbers(s, [x])), modules="mpmath")
        there = found.samples.values[q.name]
        here = [float(mp.re(f(mp.mpf(u)))) for u in found.samples.t]
        gap = max(abs(u - v) for u, v in zip(here, there, strict=True))
        out.append((gap, max(abs(v) for v in (*here, *there))))
    return out
