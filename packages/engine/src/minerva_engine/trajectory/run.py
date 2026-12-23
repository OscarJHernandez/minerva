"""`check_trajectory`: does the user's path solve the equations of motion, and what is its energy and its action?

Every row is shown only after a second route agreed with it: residuals and energy against central differences of the
user's own L or H (`residuals.Differences`), actions by two quadratures. A path that fails is an answer (status ok),
not an error. The tool never proposes a path and never writes the true motion down.
"""

from __future__ import annotations

import itertools
import math
import re
import time as clock_time
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import mpmath as mp
import sympy as sp

from .. import nonsmooth as ns
from ..clock import TimeUp
from ..errors import MinervaMathError, UnsupportedInput, diagnostic_of, refuse_value_for_euler
from ..field_report import FieldToolCheck, FieldToolReport, FieldToolRow
from ..models import Limits, Status
from ..notation.models import InputCode
from ..variational.action import _show
from . import action, reference
from .action import ActionValue
from .models import TrajectoryInput
from .reading import Path, Refused, System, missing, numbers, read_path, read_system, show
from .residuals import (
    Equation,
    as_positive,
    decide,
    energy,
    equations,
    judge,
    routes_agree,
    simplified,
    window,
)

LONG = 160  # operations above which a formula is not written out
STATIONARY = (
    "A path that solves the equations of motion makes the action stationary among paths with the same ends. That "
    "need not be its smallest value: another path can have a smaller action, for example over a long time."
)


@dataclass
class Outcome:
    path: Path
    rows: list[FieldToolRow] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    solves: bool | None = None  # None: not decided
    only_at_values: bool = False  # false for general parameters, true at the numbers
    at_values: bool = False  # checked at the numbers only (a path with corners)
    positive: list[str] = field(default_factory=list)  # solves them if these are positive
    failing: list[str] = field(default_factory=list)
    checked: bool | None = None  # the two routes agreed
    unfinished: bool = False
    act: ActionValue | None = None

    @property
    def sentence(self) -> str:
        name = self.path.label
        if self.unfinished:
            return f"{name}: the check did not finish in the time available."
        if self.checked is False:
            return (
                f"{name}: the two independent routes did not agree, so nothing is shown about it."
            )
        if self.solves is None:
            return f"{name}: whether it solves the equations of motion was not decided."
        if self.solves:
            how = f" for positive {', '.join(self.positive)}" if self.positive else ""
            if self.only_at_values:
                how = f" at the given numbers{how} (not for general parameters)"
            elif self.at_values:
                how = f" at the given numbers{how} (it was checked only there)"
            return f"{name} solves the equations of motion{how}."
        return f"{name} does not solve the equations of motion: {', '.join(self.failing)}."


def check_trajectory(data: TrajectoryInput, limits: Limits) -> FieldToolReport:
    started = clock_time.monotonic()
    try:
        return _run(data, limits, started + 0.85 * limits.timeout_seconds)
    except TimeUp:
        return FieldToolReport(
            status=Status.RESOURCE_LIMIT,
            message="The path was not checked within the time limit. Fewer paths, or numbers in place of symbols, "
            "are cheaper.",
        )
    except Refused as exc:
        return FieldToolReport(status=exc.status, message=exc.message, diagnostic=exc.diagnostic)
    except MinervaMathError as exc:
        from ..ops import _failure

        status, message = _failure(exc)
        reserved = getattr(exc, "code", None) == InputCode.RESERVED_NAME
        return FieldToolReport(
            status=status,
            message=message,
            diagnostic=diagnostic_of(exc, "values") if reserved else None,
        )


def _labels(data: TrajectoryInput) -> list[str]:
    given = [" ".join(p.label.split()) for p in data.paths]
    labels = [
        g or ("The path" if len(given) == 1 else f"Path {k + 1}") for k, g in enumerate(given)
    ]
    if len(set(labels)) != len(labels):
        labels = [f"{x} ({k + 1})" for k, x in enumerate(labels)]
    return labels


def _run(data: TrajectoryInput, limits: Limits, deadline: float) -> FieldToolReport:
    refuse_value_for_euler(data.values)
    s = read_system(data, limits)
    paths = [read_path(s, p, name) for p, name in zip(data.paths, _labels(data), strict=True)]
    known = {
        x.name
        for e in (s.function, *(e for p in paths for e in p.exprs), s.lower, s.upper)
        if e is not None
        for x in e.free_symbols
    }
    unused = sorted(set(s.values) - known)
    if unused:
        raise Refused(
            Status.PARSE_ERROR,
            f"A number is given for {', '.join(unused)}, which neither the system nor a path contains "
            f"(they contain {', '.join(sorted(known))}).",
            InputCode.INPUT_NOT_ACCEPTED,
            "values",
            unused,
        )
    outcomes = [Outcome(p, notes=list(p.notes)) for p in paths]
    for k, out in enumerate(outcomes):
        share = clock_time.monotonic() + (deadline - clock_time.monotonic()) * 0.75 / (
            len(outcomes) - k
        )
        try:
            _judge(s, out, share)
        except TimeUp:
            out.unfinished, out.solves, out.rows = True, None, []
    _rows_of_paths(s, outcomes)

    notes = s.notes + [n for out in outcomes for n in out.notes]
    ref: reference.Reference | None = None
    same: bool | None = None
    if s.lower is not None and s.upper is not None:
        _rows_of_ends(s, outcomes)
        same = _same_ends(s, paths) if len(paths) > 1 else True
        for out in outcomes:
            out.act = action.number(s, out.path, deadline)
        if data.reference:
            ref = _reference(s, outcomes, same, deadline, notes)
        for k, out in enumerate(outcomes):
            assert out.act is not None  # noqa: S101 - set just above
            left = deadline - clock_time.monotonic()
            if left > 0.3:
                action.closed_form(s, out.path, out.act, left / (len(outcomes) - k), deadline)
        _rows_of_actions(s, outcomes, notes)
    elif data.reference:
        notes.append(
            "No comparison with a true path: it needs the start and end time and a number for every parameter."
        )
    rows = [r for out in outcomes for r in out.rows]
    if s.lower is not None:
        rows += _comparison(s, outcomes, same, notes)
    if ref is not None and ref.path is not None:
        rows += _reference_rows(s, outcomes, ref, notes)
    return _report(s, outcomes, rows, notes, ref)


# --- equations of motion ----------------------------------------------------------------------------
def _name(s: System, k: int) -> str:
    """What the k-th equation is called in a sentence."""
    if s.kind == "L":
        return f"the Euler-Lagrange equation of {s.q[k].name}"
    q, p = s.q[k // 2].name, s.p[k // 2].name
    return f"{q}' = dH/d{p}" if k % 2 == 0 else f"{p}' = -dH/d{q}"


_FRACTION = re.compile(r"\\frac\{(\d+)\}\{(\d+)\}")


def _decimal(match: re.Match[str]) -> str:
    """A long fraction that ends as a decimal, written so: 911/(2 10^33) is `4.555 \\times 10^{-31}`, exactly."""
    top, bottom = int(match[1]), int(match[2])
    rest, places = bottom, 0
    while rest % 10 == 0:
        rest, places = rest // 10, places + 1
    while rest % 2 == 0 or rest % 5 == 0:  # one more digit for each factor 2 or 5 left over
        by = 2 if rest % 2 == 0 else 5
        rest, top, places = rest // by, top * (10 // by), places + 1
    if rest != 1 or max(len(match[1]), len(match[2])) < 7:
        return match[0]
    digits = str(top).rstrip("0")
    power = len(str(top)) - 1 - places
    head = digits[0] + (f".{digits[1:]}" if digits[1:] else "")
    if -4 <= power <= 0:
        return "0." + "0" * (-power - 1) + digits if power else head
    return rf"{head} \times 10^{{{power}}}"


def _formula(s: System, expr: sp.Expr) -> str | None:
    return _FRACTION.sub(_decimal, show(s, expr)) if sp.count_ops(expr) <= LONG else None


def _judge(s: System, out: Outcome, deadline: float, at_numbers: Path | None = None) -> None:
    path = at_numbers or out.path
    if path.nonsmooth:
        _judge_pieces(s, out, deadline)
        return
    eqs = equations(s, path)
    for eq in eqs:
        judge(s, path, eq, deadline)
    h = energy(s, path)
    positive = any(eq.positive_only for eq in eqs)
    if positive:  # the path solves the equations on that domain only: so is its energy written
        h = as_positive([h], s.t)[0][0]
    h = simplified(h, deadline)
    out.checked = routes_agree(s, path, eqs, h)
    if out.checked is None and window(s) and not missing(s, [s.function, *path.exprs]):
        # The path may exist only for the user's numbers and times (`sqrt(R^2 - t^2)`): both routes there.
        out.checked = routes_agree(s, path, eqs, h, window(s))
    if not out.checked:
        needs = missing(s, [s.function, *path.exprs])
        if (
            s.values and not needs
        ):  # nothing holds in general (`|p|`): the whole check at the numbers
            _judge(_at_numbers(s), out, deadline, _path_at_numbers(s, path))
            out.at_values = bool(out.solves)
            return
        out.checked = False
        return
    _verdict(s, out, eqs)
    for k, eq in enumerate(eqs):
        out.rows += _equation_rows(s, path.label, _name(s, k), eq)
    out.rows.append(_energy_row(s, path.label, h, deadline, positive))


def _path_at_numbers(s: System, path: Path) -> Path:
    given = numbers(s, path.exprs)
    return replace(
        path, q=[e.xreplace(given) for e in path.q], p=[e.xreplace(given) for e in path.p]
    )


def _at_numbers(s: System) -> System:
    """The system with the user's numbers put in."""
    given = numbers(s, [s.function])
    return replace(
        s,
        function=s.function.xreplace(given),
        euler=[e.xreplace(given) for e in s.euler],
        values={},
    )


def _verdict(s: System, out: Outcome, eqs: Sequence[Equation]) -> None:
    general = [eq.verdict == "zero" for eq in eqs]
    there = [eq.verdict == "zero" or eq.at_values == "zero" for eq in eqs]
    out.failing = [_name(s, k) for k, ok in enumerate(there) if not ok]
    if all(there):
        out.solves, out.only_at_values = True, not all(general)
        out.positive = sorted({n for eq in eqs for n in (*eq.positive_only, *eq.positive_there)})
    elif any(eq.verdict == "nonzero" and eq.at_values in (None, "nonzero") for eq in eqs):
        out.solves = False
        out.failing = [
            f"{_name(s, k)} is not satisfied"
            for k, eq in enumerate(eqs)
            if eq.verdict == "nonzero" and eq.at_values != "zero"
        ]


def _equation_rows(s: System, label: str, name: str, eq: Equation) -> list[FieldToolRow]:
    title = f"{label}: {name}"
    if eq.verdict == "zero":
        how = "satisfied: exactly zero" if eq.symbolic else "satisfied: zero at sampled points"
        if eq.positive_only:
            how += (
                f", for positive {', '.join(eq.positive_only)} (not declared) "
                "wherever the roots in it are real"
            )
        return [FieldToolRow(label=title, latex=f"{eq.left} = 0", condition=how)]
    if eq.verdict == "undecided":
        return [FieldToolRow(label=title, latex=eq.left, condition="not decided")]
    text = _formula(s, eq.shown)
    how = "not satisfied"
    if eq.at_values == "zero":
        how = "satisfied at the given numbers"
        if eq.positive_there:
            how += f" for positive {', '.join(eq.positive_there)} (not declared)"
        how += ", not for general parameters"
    elif eq.relative is not None:
        how += f"; at the given numbers up to {eq.relative:.2g} of the largest term on the interval"
    if text is None:
        how += " (the remainder is too long to write out)"
    rows = [
        FieldToolRow(
            label=title,
            latex=f"{eq.left} = {text}" if text is not None else rf"{eq.left} \neq 0",
            condition=how,
        )
    ]
    for factor in eq.condition:
        shown = _formula(s, factor)
        if shown is not None:
            rows.append(FieldToolRow(label=f"{title} would hold if", latex=f"{shown} = 0"))
    return rows


def _energy_row(
    s: System, label: str, h: sp.Expr, deadline: float, positive: bool = False
) -> FieldToolRow:
    slope = sp.diff(h, s.t)
    parts = sp.Add.make_args(sp.expand(slope))
    kept = slope == 0 or decide(slope, parts, s.t, real_roots=positive) == "zero"
    if kept and s.t in h.free_symbols:  # constant, but not written so
        for at in (sp.Integer(0), sp.Integer(1)):
            value = simplified(h.subs(s.t, at), deadline)
            if (
                not value.has(sp.zoo, sp.nan, sp.oo)
                and decide(h - value, [h, value], s.t, real_roots=positive) == "zero"
            ):
                h = value
                break
    how = "constant" if kept else f"changes with {s.t.name}"
    given = numbers(s, [slope])
    if not kept and given and not missing(s, [slope]):
        there = slope.xreplace(given)
        if decide(there, sp.Add.make_args(sp.expand(there)), s.t, window(s)) == "zero":
            how = "constant at the given numbers, not for general parameters"
    symbol = "H" if s.kind == "H" else "E"
    text = _formula(s, h)
    return FieldToolRow(
        label=f"{label}: {'H' if s.kind == 'H' else 'energy'} along it",
        latex=f"{symbol} = {text}" if text is not None else f"{symbol}({show(s, s.t)})",
        condition=how + ("" if text is not None else " (too long to write out)"),
    )


def _judge_pieces(s: System, out: Outcome, deadline: float) -> None:
    """A path with corners: every smooth piece on its own interval, and the momentum across each corner."""
    path, label = out.path, out.path.label
    needs = missing(s, [s.function, *path.exprs, *(e for e in (s.lower, s.upper) if e is not None)])
    if s.lower is None or s.upper is None or needs:
        wanted = (["the start and end time"] if s.lower is None else []) + needs
        out.notes.append(
            f"{label} has pieces or corners, so it is checked piece by piece with numbers: give "
            f"{', '.join(wanted)}."
        )
        out.checked = None
        return
    given = numbers(s, [s.function, *path.exprs, s.lower, s.upper])
    exprs = [e.xreplace(given) for e in path.exprs]
    lower, upper = s.lower.xreplace(given), s.upper.xreplace(given)
    pieces = ns.split(exprs, s.t, lower, upper)
    if not ns.agrees_with_original(exprs, pieces, s.t):
        raise UnsupportedInput(f"{label} could not be split into smooth pieces")
    jump = ns.jumps(pieces, s.t)
    if jump is not None and jump[1] < s.n:
        out.solves = False  # decided by the path alone: no equation was compared
        out.failing = [
            f"{s.q[jump[1]].name} is not continuous at {s.t.name} = {ns.shown(jump[0])}, so it is not a motion"
        ]
        return
    fixed = replace(
        s, function=s.function.xreplace(given), euler=[e.xreplace(given) for e in s.euler]
    )
    failing: list[str] = []
    undecided = False
    out.checked = True
    for piece in pieces:
        part = Path(label, list(piece.exprs[: s.n]), list(piece.exprs[s.n :]))
        here = f"{label}, {s.t.name} from {ns.shown(piece.lower)} to {ns.shown(piece.upper)}"
        on = (ns.number(piece.lower), ns.number(piece.upper))
        eqs = equations(fixed, part)
        for eq in eqs:
            eq.verdict = decide(eq.residual, eq.terms, s.t, on)
            eq.shown = simplified(eq.residual, deadline) if eq.verdict != "zero" else sp.Integer(0)
            eq.symbolic = eq.verdict == "zero" and simplified(eq.residual, deadline) == 0
        h = simplified(energy(fixed, part), deadline)
        if not routes_agree(fixed, part, eqs, h, on):
            out.checked, out.rows = False, []
            return
        for k, eq in enumerate(eqs):
            out.rows += _equation_rows(s, here, _name(s, k), eq)
            if eq.verdict == "nonzero":
                failing.append(
                    f"{_name(s, k)} is not satisfied from {ns.shown(piece.lower)} to {ns.shown(piece.upper)}"
                )
            undecided = undecided or eq.verdict == "undecided"
        out.rows.append(_energy_row(s, here, h, deadline))
    failing += _impulses(fixed, pieces)
    out.failing = failing
    out.solves = False if failing else None if undecided else True
    out.at_values = bool(out.solves and given)


def _impulses(s: System, pieces: Sequence[ns.Piece]) -> list[str]:
    """Corners at which a momentum jumps: no force of the system does that, so the equations fail there."""

    def momenta(piece: ns.Piece) -> list[sp.Expr]:
        if s.kind == "H":
            return list(piece.exprs[s.n :])
        q = list(piece.exprs)
        along = dict(zip([*s.q, *s.qd], [*q, *(sp.diff(x, s.t) for x in q)], strict=True))
        return [sp.diff(s.function, v).xreplace(along) for v in s.qd]

    out = []
    for left, right in itertools.pairwise(pieces):
        for q, a, b in zip(s.q, momenta(left), momenta(right), strict=True):
            before = ns.limit_at(a, s.t, left.upper, left.lower)
            after = ns.limit_at(b, s.t, right.lower, right.upper)
            if before is None or after is None:
                out.append(
                    f"the momentum of {q.name} has no finite value at {s.t.name} = {ns.shown(left.upper)}"
                )
            elif ns.differs(before, after, a, b, left, right, s.t, mp.mpf(10) ** -15):
                out.append(
                    f"the momentum of {q.name} jumps from {mp.nstr(before, 6)} to {mp.nstr(after, 6)} at the "
                    f"corner {s.t.name} = {ns.shown(left.upper)}"
                )
    return out


# --- rows about the paths, their ends and actions ---------------------------------------------------
def _rows_of_paths(s: System, outcomes: Sequence[Outcome]) -> None:
    t = show(s, s.t)
    for out in outcomes:
        path = out.path
        out.rows.insert(
            0,
            FieldToolRow(
                label=f"{path.label}, as read",
                latex=r",\quad ".join(
                    f"{show(s, x)}({t}) = {show(s, e)}"
                    for x, e in zip([*s.q, *s.p], path.exprs, strict=False)
                ),
                condition="the momenta were not given: they are solved from q' = dH/dp"
                if path.solved
                else None,
            ),
        )


def _at(s: System, x: sp.Expr, end: sp.Expr) -> sp.Expr | None:
    try:
        v = x.subs(s.t, end)
    except (TypeError, ValueError):
        return None
    return None if v.has(sp.zoo, sp.nan, sp.oo) else sp.sympify(v)


def _rows_of_ends(s: System, outcomes: Sequence[Outcome]) -> None:
    assert s.lower is not None and s.upper is not None  # noqa: S101
    for out in outcomes:
        parts = []
        for x, e in zip(s.q, out.path.q, strict=True):
            for end in (s.lower, s.upper):
                e_there = e.xreplace(numbers(s, [e, end])) if out.path.nonsmooth else e
                v = _at(s, e_there, end.xreplace(numbers(s, [end])) if out.path.nonsmooth else end)
                text = None if v is None else _formula(s, v)
                if text is None:
                    out.notes.append(
                        f"{out.path.label}: {x.name} has no plain value at {s.t.name} = {show(s, end)}."
                    )
                else:
                    parts.append(f"{show(s, x)}({show(s, end)}) = {text}")
        if parts:
            out.rows.append(
                FieldToolRow(label=f"{out.path.label}: ends", latex=r",\quad ".join(parts))
            )


def _same_ends(s: System, paths: Sequence[Path]) -> bool | None:
    """Whether every path has the q ends of the first; None when that depends on numbers not given."""
    assert s.lower is not None and s.upper is not None  # noqa: S101
    result: bool | None = True
    first = paths[0]
    for other in paths[1:]:
        for a, b in zip(first.q, other.q, strict=True):
            for end in (s.lower, s.upper):
                full = not missing(s, [a, b, end])
                given = numbers(s, [a, b, end]) if full else {}
                u, v = (_at(s, e.xreplace(given), end.xreplace(given)) for e in (a, b))
                if u is None or v is None:
                    result = None
                    continue
                verdict = decide(u - v, [u, v], s.t)
                if verdict == "nonzero":
                    return False if full or not (u - v).free_symbols else None
                if verdict == "undecided":
                    result = None
    return result


def _rows_of_actions(s: System, outcomes: Sequence[Outcome], notes: list[str]) -> None:
    assert s.lower is not None and s.upper is not None  # noqa: S101
    f = show(s, s.t)
    lower, upper = show(s, s.lower), show(s, s.upper)
    body = "L" if s.kind == "L" else r"\left(\sum p\,\dot{q} - H\right)"
    integral = rf"\int_{{{lower}}}^{{{upper}}} {body}\,d{f}"
    needs: set[str] = set()
    for out in outcomes:
        act = out.act
        assert act is not None  # noqa: S101
        notes += [f"{out.path.label}: {n}" for n in act.notes]
        if act.closed is not None:
            unless = [f"{show(s, e)} \\neq 0" for e in act.unless]
            out.rows.append(
                FieldToolRow(
                    label=f"{out.path.label}: action",
                    latex=f"S = {integral} = {show(s, act.closed)}",
                    condition="agrees with quadrature"
                    + (f"; for ${', '.join(unless)}$" if unless else ""),
                )
            )
        if act.value is not None and (act.closed is None or act.closed.free_symbols):
            out.rows.append(
                FieldToolRow(
                    label=f"{out.path.label}: action at the given numbers",
                    latex=rf"S = {integral} \approx {_value(act.value, act.error)}",
                    condition="two independent quadratures agree",
                )
            )
        if act.reason:
            notes.append(f"{out.path.label}: no action is shown: {act.reason.rstrip('.')}.")
        elif act.needs and act.closed is None:
            needs |= set(act.needs)
    if needs:
        notes.append(
            f"The action needs a number for {', '.join(sorted(needs))}; no formula for it was confirmed."
        )


def _comparison(
    s: System, outcomes: Sequence[Outcome], same: bool | None, notes: list[str]
) -> list[FieldToolRow]:
    if len(outcomes) < 2:
        return []
    acts = [out.act for out in outcomes]
    have = [a is not None and (a.value is not None or a.closed is not None) for a in acts]
    if any(have):
        if same is False:
            notes.append(
                "The paths do not share both ends, so their actions are not compared with each other."
            )
        elif same is None:
            notes.append(
                "Whether the paths share both ends depends on symbols without a number, so their actions are not compared."
            )
    base = next((k for k, out in enumerate(outcomes) if out.solves and have[k]), None)
    if same and base is None and any(have):
        notes.append("None of the paths solves the equations, so no action difference is shown.")
    rows = []
    for k, out in enumerate(outcomes):
        a = acts[k]
        parts = []
        if a is not None and a.value is not None:
            exact = a.closed is not None and a.closed.xreplace(numbers(s, [a.closed])) == 0
            parts.append("S = 0" if exact else rf"S \approx {_value(a.value, a.error)}")
        elif a is not None and a.closed is not None:
            parts.append(f"S = {show(s, a.closed)}")
        if same and base is not None and k != base:
            b = acts[base]
            assert a is not None and b is not None  # noqa: S101
            if a.value is not None and b.value is not None:
                gap, blur = a.value - b.value, a.error + b.error + mp.mpf(10) ** -14 * abs(b.value)
                parts.append(
                    rf"\Delta S \approx {_power_of_ten(_show(gap, blur))}"
                    if abs(gap) > 10 * blur
                    else r"\Delta S \approx 0"
                )
            elif a.closed is not None and b.closed is not None:
                parts.append(rf"\Delta S = {show(s, sp.factor(sp.simplify(a.closed - b.closed)))}")
        verdict = {True: "solves the equations", False: "does not solve them", None: "not decided"}[
            out.solves
        ]
        if base is not None and k == base and same:
            verdict += r"; $\Delta S$ is measured from this path"
        rows.append(
            FieldToolRow(
                label=f"Comparison: {out.path.label}",
                latex=r",\quad ".join(parts) or r"S\ \text{not shown}",
                condition=verdict,
            )
        )
    return rows


# --- a motion found numerically ---------------------------------------------------------------------
def _reference(
    s: System,
    outcomes: Sequence[Outcome],
    same: bool | None,
    deadline: float,
    notes: list[str],
) -> reference.Reference | None:
    assert s.lower is not None and s.upper is not None  # noqa: S101
    needs = missing(s, [s.function, s.lower, s.upper, *(e for out in outcomes for e in out.path.q)])
    if needs:
        notes.append(
            f"No comparison with a true path: it is found numerically and needs a number for {', '.join(needs)}."
        )
        return None
    if not same:
        notes.append(
            "No comparison with a true path: the paths do not all have the same ends, so there is no one motion to "
            "compare them with."
        )
        return None
    guess = next((o.path for o in outcomes if not o.path.nonsmooth), outcomes[0].path)
    ref = reference.find(s, guess, deadline)
    if ref.path is None:
        notes.append(f"No comparison with a true path: {ref.reason}.")
        return ref
    notes += ref.notes
    where = f"from {guess.label}" if ref.from_path else "from the straight line between the ends"
    notes.append(
        f"The motion compared with was found numerically, starting {where}; there may be others between the same ends."
        + ("" if ref.both_methods else " Only one of the two methods confirmed it.")
    )
    if ref.conjugate is not None:
        notes.append(
            f"That motion passes a conjugate point near {s.t.name} = {ref.conjugate:.6g}"
            + (
                ": its action is stationary, and nearby paths with the same ends have a smaller one."
                if ref.convex
                else "."
            )
        )
    return ref


def _value(value: Any, error: Any) -> str:
    """The digits its error allows; a value inside its own error is 0."""
    return "0" if abs(value) <= 10 * error or value == 0 else _power_of_ten(_show(value, error))


def _power_of_ten(text: str) -> str:
    """`1.2e-31` as LaTeX."""
    head, _, power = text.partition("e")
    return rf"{head} \times 10^{{{int(power)}}}" if power else head


def _sci(x: Any) -> str:
    """Three digits, as LaTeX: 1.2e-05 is `1.2 \\times 10^{-5}`."""
    return _power_of_ten(f"{float(x):.3g}")


def _reference_rows(
    s: System, outcomes: Sequence[Outcome], ref: reference.Reference, notes: list[str]
) -> list[FieldToolRow]:
    assert ref.path is not None  # noqa: S101
    total = mp.mpf(ref.path.action)
    # Differences are judged against the size of the paths and of the terms of the action, in whatever units.
    size = max(o.act.size or mp.mpf(0) for o in outcomes if o.act is not None)
    error = mp.mpf(ref.path.action_quadrature_error) + mp.mpf(10) ** -15 * size
    rows = [
        FieldToolRow(
            label="Motion found numerically: action",
            latex=rf"S_{{\mathrm{{num}}}} \approx {_value(total, error)}",
            condition="found from this starting path; confirmed by integrating the equations of motion",
        )
    ]
    gaps = [reference.distance(s, out.path, ref.path) for out in outcomes]
    small = []  # below this, for each coordinate, a gap is not told apart from none: 1e-6 of the size of the paths
    for k, unit in enumerate(ref.lengths):
        longest = max(1e-12 * unit, *(gap[k][1] for gap in gaps))
        small.append(math.ceil(math.log10(longest) - 1e-9) - 6)
    for out, gap in zip(outcomes, gaps, strict=True):
        parts = [
            rf"\max|{show(s, q)} - {show(s, q)}_{{\mathrm{{num}}}}| "
            + (rf"\approx {_sci(g)}" if g > 10.0**n else rf"< 10^{{{n}}}")
            for q, (g, _), n in zip(s.q, gap, small, strict=True)
        ]
        a = out.act
        if a is not None and a.value is not None:
            more = a.value - total
            blur = 10 * (a.error + error) + mp.mpf(10) ** -9 * max(size, abs(total))
            parts.append(
                r"S - S_{\mathrm{num}} "
                + (rf"\approx {_sci(more)}" if abs(more) > blur else r"\approx 0")
            )
        rows.append(
            FieldToolRow(
                label=f"{out.path.label} against it",
                latex=r",\quad ".join(parts),
            )
        )
    return rows


def _report(
    s: System,
    outcomes: Sequence[Outcome],
    rows: list[FieldToolRow],
    notes: list[str],
    ref: reference.Reference | None,
) -> FieldToolReport:
    checks: list[str | FieldToolCheck] = [
        FieldToolCheck(
            name=f"{out.path.label}: equations and energy agree with central differences of "
            f"{'L' if s.kind == 'L' else 'H'} along the path",
            passed=out.checked,
        )
        for out in outcomes
        if out.checked is not None
    ]
    message = " ".join(out.sentence for out in outcomes)
    several = len([o for o in outcomes if o.act and (o.act.value is not None or o.act.closed)]) > 1
    if several or ref is not None:
        notes = [*notes, STATIONARY]
    if any(out.checked is False for out in outcomes):
        status = Status.NOT_VERIFIED
        bad = tuple(o.path.label for o in outcomes if o.checked is False)
        rows = [
            r for r in rows if not any(r.label.startswith((b, f"Comparison: {b}")) for b in bad)
        ]
    elif all(out.solves is None for out in outcomes):
        status = (
            Status.RESOURCE_LIMIT
            if all(o.unfinished for o in outcomes)
            else Status.NOT_VERIFIED
            if any(o.checked for o in outcomes)
            else Status.UNSUPPORTED
        )
    else:
        status = Status.OK
    return FieldToolReport(
        status=status,
        message=message,
        rows=rows,
        checks=checks,
        conditions=list(dict.fromkeys(notes)),
    )
