"""Action values of user-supplied trial paths, with independent quadrature and honest error figures.

A smooth path with a finite integrand is integrated here; a path with corners, an integrand that is infinite at
some point and a fast oscillation go through `pathvalue`.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import mpmath as mp
import sympy as sp

from ..errors import LimitError, MinervaMathError, ParseError, UnsupportedInput
from ..models import Status
from ..nonsmooth import is_nonsmooth
from .models import (
    Diagnostics,
    Evaluation,
    PathCondition,
    TrialPath,
    TrialResult,
    VariationInput,
    VariationReport,
)
from .numeric_setup import path_expressions, path_field, path_values, prepare
from .numerics import JetField, Numerics, _to_mp
from .paths import AnalyticField, SampledField, numeric_value
from .pathvalue import InfiniteAction, NoValue, is_resolved, path_action
from .quadrature import Integral, integrate, integrate_breaks
from .setup import Problem

AGREE_REL = mp.mpf("1e-8")  # the quadrature rules must agree to this (relative to max(1, |value|))


def action_of(
    num: Numerics, field: JetField, *, breaks: list[mp.mpf] | None = None
) -> tuple[Any, Any, Integral]:
    """(total, endpoint terms, integral) for one path; the integral carries the rule disagreement."""
    problem = num.problem
    lagrangian = num.compile(problem.lagrangian)

    def f(s: mp.mpf) -> Any:
        value = lagrangian(num.jet_values(s, field))
        if not mp.isfinite(value):
            raise LimitError("the integrand is not finite on the interval")
        return value

    try:
        integral = (
            integrate_breaks(f, breaks)
            if breaks is not None
            else integrate(f, num.lower, num.upper)
        )
    except (ZeroDivisionError, ValueError, OverflowError) as exc:
        raise LimitError("the integrand could not be evaluated on the whole interval") from exc
    endpoint: Any = mp.mpf(0)
    for term, point in ((problem.lower_term, num.lower), (problem.upper_term, num.upper)):
        if term != 0:
            endpoint += num.compile(term)(num.jet_values(point, field))
    return integral.value + endpoint, endpoint, integral


def _show(value: Any, error: Any = 0) -> str:
    """15 digits, or as many as an estimated error leaves meaningful."""
    digits = 15
    if error and value:
        digits = min(15, max(6, int(-mp.log10(abs(error / value)))))
    return str(mp.nstr(value, digits))


def conditions_of(
    problem: Problem, num: Numerics, ends: tuple[list[list[Any]], list[list[Any]]], fmt: str
) -> list[PathCondition]:
    """The declared fixed conditions against the path; a derivative that is infinite there is never met."""
    out: list[PathCondition] = []
    for (end, i, j), cond in sorted(problem.conditions.items()):
        if cond.kind != "fixed" or cond.value is None:
            continue
        required = _to_mp(numeric_value(problem, cond.value, fmt))
        row = (ends[0] if end == "lower" else ends[1])[i]
        if j >= len(row):
            continue
        found = row[j]
        met = found is not None and abs(found - required) <= mp.mpf("1e-9") * (1 + abs(required))
        out.append(
            PathCondition(
                function=problem.jets.names[i],
                order=j,
                end=end,
                required=_show(required),
                found="infinite" if found is None else _show(found),
                met=bool(met),
            )
        )
    return out


@dataclass
class _Run:
    total: Any
    endpoint: Any
    integral: Integral
    ends: tuple[list[list[Any]], list[list[Any]]]
    notes: list[str]


def _smooth_run(
    num: Numerics, exprs: list[sp.Expr], values: dict[sp.Symbol, sp.Expr], depth: int
) -> _Run | None:
    """The direct route for a smooth path; None when it does not apply (nothing is concluded from that)."""
    problem = num.problem
    if is_nonsmooth(exprs):
        return None
    if not is_resolved(num, exprs, values):
        return None
    mapping = {s: _to_mp(v) for s, v in values.items()}
    try:
        path = AnalyticField(problem, exprs, mapping, depth=depth, lower=num.lower, upper=num.upper)
        total, endpoint, integral = action_of(num, path)
        ends = (path.at(num.lower), path.at(num.upper))
    except (LimitError, ParseError, ArithmeticError, ValueError, TypeError):
        return None
    if integral.error > AGREE_REL * max(1, abs(integral.value)):
        return None
    if mp.im(total) != 0 and all(v.is_real for v in values.values()):
        return None
    return _Run(total, endpoint, integral, ends, [])


def _split_run(
    num: Numerics,
    exprs: list[sp.Expr],
    values: dict[sp.Symbol, sp.Expr],
    tick: Callable[[], None],
) -> _Run:
    problem = num.problem
    t = problem.variable
    exact = [e.xreplace(values) for e in exprs]
    if any(e.has(sp.zoo, sp.nan, sp.oo, -sp.oo) for e in exact):
        raise UnsupportedInput("the path is not defined for these values (it divides by zero)")
    lower, upper = problem.lower.xreplace(values), problem.upper.xreplace(values)
    got = path_action(num, exact, values, lower, upper, tick)
    endpoint: Any = mp.mpf(0)
    for term, point, row in (
        (problem.lower_term, num.lower, got.ends[0]),
        (problem.upper_term, num.upper, got.ends[1]),
    ):
        if term == 0:
            continue
        jets = {
            u: v
            for i, vals in enumerate(row)
            for u, v in zip(problem.jets.u[i], vals, strict=False)
        }
        if any(jets.get(s, 0) is None for s in term.free_symbols):
            raise UnsupportedInput(
                f"the endpoint term uses a derivative that is infinite at {t} = {_show(point)}"
            )
        endpoint += num.compile(term)({t: point, **num.params, **jets})
    return _Run(got.integral.value + endpoint, endpoint, got.integral, got.ends, got.notes)


def evaluate(problem: Problem, data: VariationInput, deadline: float) -> VariationReport:
    if not data.paths:
        raise ParseError("give at least one trial path")
    if data.sweep is not None and (len(data.paths) != 1 or data.paths[0].sampled):
        raise ParseError("a sweep needs exactly one analytic path")
    names = set(problem.jets.names)
    parsed: list[list[sp.Expr] | None] = []
    for path in data.paths:
        if path.sampled:
            if path.analytic:
                raise UnsupportedInput("a path is either all analytic or all sampled")
            if set(path.sampled) != names:
                raise ParseError("a path must give every unknown function exactly once")
            parsed.append(None)
        else:
            parsed.append(path_expressions(problem, path, data.format))
    own = frozenset(s.name for exprs in parsed if exprs for e in exprs for s in e.free_symbols) - {
        problem.variable.name
    }
    num = prepare(problem, data, seed=20260401, of_paths=own)
    depth = max(problem.jets.orders)

    def tick() -> None:
        if time.monotonic() > deadline:
            raise LimitError("the action was not evaluated to its tolerance in the time available")

    runs: list[tuple[TrialPath, list[sp.Expr] | None, str, tuple[str, str] | None]] = []
    if data.sweep is not None:
        for source in data.sweep.values:
            runs.append(
                (
                    data.paths[0],
                    parsed[0],
                    f"{data.sweep.name} = {source}",
                    (data.sweep.name, source),
                )
            )
    else:
        runs = [
            (p, e, p.label or f"path {n + 1}", None)
            for n, (p, e) in enumerate(zip(data.paths, parsed, strict=True))
        ]

    trials: list[TrialResult] = []
    totals: list[Any] = []
    notes: list[str] = []
    undecided: list[str] = []
    infinite: list[str] = []
    refused: list[MinervaMathError] = []
    for path, exprs, label, sweep in runs:
        half = None
        prefix = f"{label}: " if len(runs) > 1 else ""
        try:
            if exprs is None:
                sampled, _ = path_field(num, problem, path, data, depth=depth)
                assert isinstance(sampled, SampledField)  # noqa: S101 - built from samples
                total, endpoint, integral = action_of(num, sampled, breaks=_breaks(sampled, num))
                run = _Run(
                    total, endpoint, integral, (sampled.at(num.lower), sampled.at(num.upper)), []
                )
                half = _half_data(num, problem, path, data, depth, total)
            else:
                swept = (
                    None
                    if sweep is None
                    else (sweep[0], numeric_value(problem, sweep[1], data.format))
                )
                values = path_values(problem, exprs, data, swept)
                run = _smooth_run(num, exprs, values, depth) or _split_run(num, exprs, values, tick)
        except InfiniteAction as exc:
            infinite.append(prefix + str(exc))
            continue
        except NoValue as exc:
            undecided.append(prefix + str(exc))
            continue
        except (UnsupportedInput, LimitError) as exc:
            refused.append(type(exc)(prefix + str(exc)))
            continue
        if run.integral.error > AGREE_REL * max(1, abs(run.integral.value)):
            undecided.append(prefix + "the independent quadrature rules did not agree")
            continue
        notes += [prefix + n for n in run.notes]
        totals.append(run.total)
        trials.append(
            TrialResult(
                label=label,
                parameter_value=None if sweep is None else sweep[1],
                action=_show(run.total, run.integral.error),
                integral=_show(run.integral.value, run.integral.error),
                endpoint_terms=_show(run.endpoint),
                quadrature_error=float(run.integral.error),
                route="sampled" if exprs is None else "analytic",
                conditions=conditions_of(problem, num, run.ends, data.format),
                half_data_difference=half,
            )
        )
    without = [f"{str(e).rstrip('.')}." for e in (*undecided, *refused)] + infinite
    if not trials:
        if refused and len(refused) == len(runs):
            raise type(refused[0])("; ".join(map(str, refused))) from None
        shown = "No action value is shown: " if undecided else ""
        return VariationReport(
            status=Status.NOT_VERIFIED, action="evaluate", message=shown + " ".join(without)
        )
    notes += [f"{text} It has no value and is not in the comparison." for text in without]
    ordering = None
    if len(trials) >= 2 and all(abs(mp.im(v)) < mp.mpf("1e-20") for v in totals):
        order = sorted(range(len(trials)), key=lambda n: mp.re(totals[n]))
        ordering = [trials[n].label for n in order]
    if len(trials) >= 2 and any(not c.met for t in trials for c in t.conditions):
        notes.append(
            "Some paths do not satisfy the declared fixed conditions, so these values do not "
            "compare like with like."
        )
    if any(t.conditions == [] for t in trials) and not problem.conditions:
        notes.append("No endpoint conditions were declared, so none were checked.")
    return VariationReport(
        status=Status.OK,
        action="evaluate",
        evaluation=Evaluation(
            lower=_show(num.lower),
            upper=_show(num.upper),
            parameters={p.name: _show(v) for p, v in num.params.items()}
            | {
                n: _show(_to_mp(numeric_value(problem, data.values[n], data.format)))
                for n in sorted(own)
                if n in data.values
            },
            trials=trials,
            ordering=ordering,
            notes=notes,
        ),
        message="Action evaluated "
        + (f"for {len(trials)} of {len(runs)} paths " if without else "")
        + "by two independent quadrature rules.",
        diagnostics=Diagnostics(stages=len(trials)),
    )


def _breaks(field: SampledField, num: Numerics) -> list[mp.mpf]:
    points = {num.lower, num.upper}
    for piece in field.pieces:
        points.update(mp.mpf(t) for t in piece.t if num.lower < t < num.upper)
    return sorted(points)


def _half_data(
    num: Numerics, problem: Problem, path: TrialPath, data: VariationInput, depth: int, full: Any
) -> float | None:
    """S from every second sample: how much the answer moves when the data are halved (a measurement)."""
    from .models import SampledFunction

    halved: dict[str, SampledFunction] = {}
    for name, fn in path.sampled.items():
        if len(fn.t) < 8:
            return None
        keep = list(range(0, len(fn.t), 2))
        if keep[-1] != len(fn.t) - 1:
            keep.append(len(fn.t) - 1)
        halved[name] = SampledFunction(
            t=[fn.t[k] for k in keep],
            values=[fn.values[k] for k in keep],
            slopes=None if fn.slopes is None else [fn.slopes[k] for k in keep],
        )
    try:
        field, _ = path_field(num, problem, TrialPath(sampled=halved), data, depth=depth)
    except (ParseError, UnsupportedInput):
        return None
    assert isinstance(field, SampledField)  # noqa: S101 - constructed from sampled data above
    total, _, _ = action_of(num, field, breaks=_breaks(field, num))
    return float(abs(total - full))


def check_action(
    integrand: Callable[[mp.mpf], Any],
    lower: Any,
    upper: Any,
    claimed: Any,
    *,
    rel_tol: Any = AGREE_REL,
) -> bool:
    """True if `claimed` equals ∫ integrand to `rel_tol` by two independent rules that also agree."""
    integral = integrate(integrand, lower, upper)
    scale = max(1, abs(integral.value))
    return bool(
        integral.error <= rel_tol * scale and abs(claimed - integral.value) <= rel_tol * scale
    )
