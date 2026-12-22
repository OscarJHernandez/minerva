"""Reading the system and the paths of `check_trajectory`: nothing is renamed, completed or given a default silently."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

import sympy as sp

from ..errors import MinervaMathError, ParseError
from ..hamiltonian import _solve_unique
from ..lagrangian import Derivation, DerivationError, derive, reject_equation
from ..latexparse import parse_latex
from ..latexprint import to_latex
from ..models import Limits, Status
from ..nonsmooth import is_nonsmooth
from ..notation.derivatives import join_spaced_keywords, resolve_derivatives
from ..notation.models import InputCode, InputDiagnostic
from ..notation.names import clean_name, near_misses
from ..notation.syntax import choose_syntax
from ..notation.time_symbol import time_clash, time_clash_message
from ..textparse import parse_text
from .models import TrajectoryInput, UserPath

_LEFT_SIDE = re.compile(r"^\s*([^=()<>]+?)\s*(?:(?:\\left)?\(\s*([^()=]+?)\s*(?:\\right)?\)\s*)?=")
_BARE_PI = re.compile(r"(?<![A-Za-z_])pi(?![A-Za-z_])")
_INFINITE = re.compile(r"\\infty(?![A-Za-z])|∞|^\s*[+-]?\s*(?:oo|inf|infinity)\s*$", re.IGNORECASE)


class Refused(Exception):
    """The input cannot be used as it is; the message says what to send."""

    def __init__(
        self,
        status: Status,
        message: str,
        code: InputCode | None = None,
        field_name: str | None = None,
        symbols: Sequence[str] = (),
        suggestions: Sequence[str] = (),
        diagnostic: InputDiagnostic | None = None,
    ) -> None:
        super().__init__(message)
        self.status, self.message = status, message
        self.diagnostic = diagnostic
        if code is not None:
            self.diagnostic = InputDiagnostic(
                code=code,
                field=field_name,
                symbols=list(symbols)[:8],
                suggestions=list(suggestions)[:4],
                recoverable=True,
            )


@dataclass
class System:
    """A Lagrangian or a Hamiltonian with its variables; every expression uses these very symbols."""

    kind: Literal["L", "H"]
    function: sp.Expr
    q: list[sp.Symbol]
    qd: list[sp.Symbol]
    qdd: list[sp.Symbol]
    p: list[sp.Symbol]
    t: sp.Symbol
    assumptions: dict[str, list[str]]
    limits: Limits
    fmt: Literal["auto", "latex", "text"]
    euler: list[sp.Expr] = field(default_factory=list)  # d/dt dL/dqdot - dL/dq, expanded
    lower: sp.Expr | None = None
    upper: sp.Expr | None = None
    values: dict[str, sp.Expr] = field(default_factory=dict)
    # The momenta as functions of q, qdot, t (from qdot = dH/dp), once a path needed them.
    momenta: list[sp.Expr] | None = None

    @property
    def n(self) -> int:
        return len(self.q)

    @property
    def variables(self) -> set[sp.Symbol]:
        return {*self.q, *self.qd, *self.qdd, *self.p}

    def bind(self, expr: sp.Expr) -> sp.Expr:
        """`expr` on this system's symbols: one name is one symbol whatever assumptions a parser gave it."""
        known = {s.name: s for s in (*self.q, *self.qd, *self.qdd, *self.p, self.t)}
        return expr.xreplace({s: known[s.name] for s in expr.free_symbols if s.name in known})


@dataclass
class Path:
    label: str
    q: list[sp.Expr]
    p: list[sp.Expr]  # empty for a Lagrangian
    solved: bool = False  # p was found from qdot = dH/dp, not given
    notes: list[str] = field(default_factory=list)

    @property
    def exprs(self) -> list[sp.Expr]:
        return [*self.q, *self.p]

    @property
    def nonsmooth(self) -> bool:
        return is_nonsmooth(self.exprs)


def _syntax(source: str, fmt: str) -> str:
    if fmt != "auto":
        return fmt
    # `pi/4` without a backslash is the constant, never the product of p and i that LaTeX would read.
    return "text" if _BARE_PI.search(source) and "\\" not in source else choose_syntax(source)


def _parse(
    source: str,
    fmt: str,
    assumptions: dict[str, list[str]],
    limits: Limits,
    where: str,
    *,
    piecewise: bool = False,
    field_name: str = "paths",
) -> sp.Expr:
    try:
        if _syntax(source, fmt) == "text":
            return parse_text(source, assumptions, limits, allow_piecewise=piecewise)
        return parse_latex(
            source,
            assumptions,
            limits,
            reject_bare_symbol_calls=True,
            allow_piecewise=piecewise,
        )
    except ParseError as exc:
        raise Refused(
            Status.PARSE_ERROR, f"{where}: {exc}", diagnostic=exc.diagnostic(field_name)
        ) from exc
    except MinervaMathError as exc:
        from ..ops import _failure

        status, message = _failure(exc)
        raise Refused(status, f"{where}: {message}") from exc


def _number(name: str, source: str, limits: Limits) -> sp.Expr:
    value = _parse(source, "auto", {}, limits, f"the value of {name}", field_name="values")
    if not value.is_number or value.is_real is False or value.has(sp.oo, sp.zoo, sp.nan):
        raise Refused(
            Status.PARSE_ERROR,
            f"The value of {name} must be a real number; `{source}` is not one (give units outside the call).",
            InputCode.INPUT_NOT_ACCEPTED,
            "values",
            [name],
        )
    return value


def read_system(data: TrajectoryInput, limits: Limits) -> System:
    if (data.lagrangian is None) == (data.hamiltonian is None):
        raise Refused(
            Status.PARSE_ERROR,
            "Give the system once: either its lagrangian or its hamiltonian.",
            InputCode.MISSING_ARGUMENT if data.lagrangian is None else InputCode.INPUT_NOT_ACCEPTED,
            "lagrangian",
        )
    names = [clean_name(c) for c in data.coordinates]
    time = clean_name(data.time)
    assumptions = {clean_name(k): list(v) for k, v in data.assumptions.items()}

    def real(*which: str) -> None:
        for name in which:
            assumptions.setdefault(name, ["real"])

    real(time)
    for name in names:
        real(name, f"{name}_dot", f"{name}_ddot")
    bounds: list[sp.Expr | None] = []
    for end, source in (("lower", data.lower), ("upper", data.upper)):
        if source is None:
            bounds.append(None)
            continue
        if _INFINITE.search(source):
            raise Refused(
                Status.UNSUPPORTED,
                "The time interval must be finite: give a finite lower and upper time.",
                InputCode.INPUT_NOT_ACCEPTED,
                end,
            )
        found = _parse(
            source, data.format, assumptions, limits, f"the {end} time", field_name=end
        ).free_symbols
        if time in {s.name for s in found}:
            raise Refused(
                Status.PARSE_ERROR,
                f"The {end} time must not contain {time} itself: name the end differently.",
                InputCode.INPUT_NOT_ACCEPTED,
                end,
                [time],
            )
        real(*(s.name for s in found))
        bounds.append(
            _parse(source, data.format, assumptions, limits, f"the {end} time", field_name=end)
        )
    if (bounds[0] is None) != (bounds[1] is None):
        raise Refused(
            Status.PARSE_ERROR,
            "Give both ends of the time interval, or neither.",
            InputCode.MISSING_ARGUMENT,
            "upper" if bounds[1] is None else "lower",
        )
    if data.lagrangian is not None:
        system = _lagrangian(data, names, time, assumptions, limits)
    else:
        system = _hamiltonian(data, names, time, assumptions, limits)
    system.lower, system.upper = bounds
    system.values = {
        clean_name(k): _number(clean_name(k), v, limits) for k, v in data.values.items()
    }
    for name, value in system.values.items():
        symbol = sp.Symbol(name, **{a: True for a in assumptions.get(name, [])})
        bad = (
            (symbol.is_positive and not value > 0)
            or (symbol.is_negative and not value < 0)
            or (symbol.is_nonnegative and not value >= 0)
            or (symbol.is_nonzero and value == 0)
        )
        if bad:
            raise Refused(
                Status.PARSE_ERROR,
                f"The value of {name} contradicts what was declared about it.",
                InputCode.INPUT_NOT_ACCEPTED,
                "values",
                [name],
            )
    if system.lower is not None and system.upper is not None:
        a, b = (e.xreplace(numbers(system, [e])) for e in (system.lower, system.upper))
        if a.is_number and b.is_number and not bool(a < b):
            raise Refused(
                Status.PARSE_ERROR,
                "The lower time must be smaller than the upper time.",
                InputCode.INPUT_NOT_ACCEPTED,
                "lower",
            )
    return system


def _lagrangian(
    data: TrajectoryInput,
    names: list[str],
    time: str,
    assumptions: dict[str, list[str]],
    limits: Limits,
) -> System:
    source = str(data.lagrangian)
    if data.momenta:
        raise Refused(
            Status.PARSE_ERROR,
            "Momenta belong to a Hamiltonian; for a Lagrangian give the paths of the coordinates only.",
            InputCode.INPUT_NOT_ACCEPTED,
            "momenta",
        )
    syntax: Literal["latex", "text"] = "text" if _syntax(source, data.format) == "text" else "latex"

    def run(coordinates: list[str]) -> Derivation:
        try:
            return derive(source, coordinates, time, assumptions, limits, syntax)
        except DerivationError as exc:
            raise Refused(exc.status, exc.message, diagnostic=exc.diagnostic) from exc

    d = run(names)
    if d.coordinates != names:  # `x1` read as the `x_1` of the formula: real like any coordinate
        for name in d.coordinates:
            for spelt in (name, f"{name}_dot", f"{name}_ddot"):
                assumptions.setdefault(spelt, ["real"])
        d = run(d.coordinates)
    s = _symbols("L", d.lagrangian, d.coordinates, [], time, assumptions, limits, data.format)
    s.euler = [s.bind(e) for e in d.euler_raw]
    return s


def _symbols(
    kind: Literal["L", "H"],
    function: sp.Expr,
    names: list[str],
    momenta: list[str],
    time: str,
    assumptions: dict[str, list[str]],
    limits: Limits,
    fmt: Literal["auto", "latex", "text"],
) -> System:
    def symbol(name: str) -> sp.Symbol:
        return sp.Symbol(name, **{a: True for a in assumptions.get(name, [])})

    s = System(
        kind=kind,
        function=function,
        q=[symbol(n) for n in names],
        qd=[symbol(f"{n}_dot") for n in names],
        qdd=[symbol(f"{n}_ddot") for n in names],
        p=[symbol(n) for n in momenta],
        t=symbol(time),
        assumptions=assumptions,
        limits=limits,
        fmt=fmt,
    )
    s.function = s.bind(function)
    return s


def _proposed_momenta(names: list[str], found: set[str]) -> list[str]:
    """Names in H that look like the momenta of the coordinates, for the refusal only (never used)."""
    out = [c for c in (f"p_{n}" for n in names) if c in found]
    if not out and len(names) == 1 and "p" in found:
        out = ["p"]
    return out if len(out) == len(names) else []


def _hamiltonian(
    data: TrajectoryInput,
    names: list[str],
    time: str,
    assumptions: dict[str, list[str]],
    limits: Limits,
) -> System:
    source = str(data.hamiltonian)
    momenta = [clean_name(p) for p in data.momenta]
    for name in momenta:
        assumptions.setdefault(name, ["real"])
    try:
        reject_equation(source, "Hamiltonian")
    except DerivationError as exc:
        raise Refused(exc.status, exc.message, diagnostic=exc.diagnostic) from exc
    H = _parse(source, data.format, assumptions, limits, "Hamiltonian", field_name="hamiltonian")
    found = {s.name for s in H.free_symbols}
    if len(momenta) != len(names):
        proposed = _proposed_momenta(names, found)
        raise Refused(
            Status.PARSE_ERROR,
            "Name the momentum of each coordinate (`momenta`, in the order of `coordinates`), as H spells it."
            + (
                f" H contains {', '.join(proposed)}: if the user means "
                + ("these" if len(proposed) > 1 else "this")
                + " as the momenta, send them."
                if proposed
                else ""
            ),
            InputCode.MISSING_ARGUMENT,
            "momenta",
            names,
            proposed,
        )
    if len({*names, *momenta}) != 2 * len(names):
        raise Refused(
            Status.PARSE_ERROR,
            "Coordinates and momenta must all have different names.",
            InputCode.INPUT_NOT_ACCEPTED,
            "momenta",
        )
    clash = time_clash(names, time, also_used=momenta, source=source)
    if clash is not None:
        raise Refused(Status.PARSE_ERROR, time_clash_message(clash), diagnostic=clash)
    velocities = sorted(n for n in found if re.sub(r"_d+ot$", "", n) in names and n not in names)
    if velocities:
        raise Refused(
            Status.PARSE_ERROR,
            f"A Hamiltonian is a function of coordinates, momenta and time; this one contains {velocities[0]}.",
            InputCode.INPUT_NOT_ACCEPTED,
            "hamiltonian",
            velocities,
        )
    for name in momenta:
        if name not in found:
            raise Refused(
                Status.PARSE_ERROR,
                f"The momentum {name} does not appear in the Hamiltonian as read "
                f"(symbols: {', '.join(sorted(found)) or 'none'}).",
                InputCode.DECLARED_NAME_ABSENT,
                "momenta",
                [name],
                near_misses(name, found) or _proposed_momenta(names, found),
            )
    for name in names:
        close = [] if name in found else near_misses(name, found)
        if close:
            raise Refused(
                Status.PARSE_ERROR,
                f"The coordinate {name} does not appear in the Hamiltonian; {' or '.join(close)} does.",
                InputCode.DECLARED_NAME_ABSENT,
                "coordinates",
                [name],
                close,
            )
    return _symbols("H", H, names, momenta, time, assumptions, limits, data.format)


# --- paths ----------------------------------------------------------------------------------------
def _right_side(source: str, name: str, time: str, label: str) -> str:
    """The function itself: `x(t) = f` for the coordinate x is f; any other equation is refused."""
    match = _LEFT_SIDE.match(source)
    if (
        match
        and clean_name(match.group(1)) == name
        and (match.group(2) is None or clean_name(match.group(2)) == time)
    ):
        source = source[match.end() :]
    if re.search(
        r"(?<![<>!])=", re.sub(r"\\begin\{cases\}.*?\\end\{cases\}", "", source, flags=re.S)
    ):
        raise Refused(
            Status.PARSE_ERROR,
            f"{label}: send {name} as a function of {time} (the part after `=`), not an equation.",
            InputCode.EQUATION_NOT_EXPRESSION,
            "paths",
            [name],
        )
    return source


def _match(given: dict[str, str], names: list[str], label: str, what: str) -> dict[str, str]:
    """The user's keys on the system's names: exact, or the one spelling that differs in an underscore."""
    out: dict[str, str] = {}
    for key, source in given.items():
        name = clean_name(key)
        if name not in names:
            close = [n for n in names if near_misses(name, [n])]
            if len(close) != 1:
                raise Refused(
                    Status.PARSE_ERROR,
                    f"{label}: {name} is not one of the {what} {', '.join(names)}.",
                    InputCode.INPUT_NOT_ACCEPTED,
                    "paths",
                    [name],
                    names,
                )
            name = close[0]
        out[name] = source
    return out


def read_path(s: System, given: UserPath, label: str) -> Path:
    t = s.t.name
    names = [q.name for q in s.q]
    q_text = _match(given.q, names, label, "coordinates")
    absent = [n for n in names if n not in q_text]
    if absent:
        raise Refused(
            Status.PARSE_ERROR,
            f"{label} does not say what {', '.join(absent)} does: a path gives every coordinate as a "
            f"function of {t}. Ask the user.",
            InputCode.MISSING_ARGUMENT,
            "paths",
            absent,
        )
    path = Path(label, [], [])
    for name in names:
        source = _right_side(q_text[name], name, t, label)
        expr = s.bind(
            _parse(source, s.fmt, s.assumptions, s.limits, f"{label}, {name}", piecewise=True)
        )
        _function_of_time(s, expr, label, name)
        if s.t not in expr.free_symbols:
            path.notes.append(f"{label}: {name} is constant in {t} as written.")
        path.q.append(expr)
    if s.kind == "L":
        if given.p:
            raise Refused(
                Status.PARSE_ERROR,
                f"{label} gives momenta, but the system is a Lagrangian: leave them out.",
                InputCode.INPUT_NOT_ACCEPTED,
                "paths",
            )
        return path
    _momenta(s, given, path)
    return path


def _function_of_time(s: System, expr: sp.Expr, label: str, name: str) -> None:
    dots = {
        f"{q.name}{suffix}" for q in s.q for suffix in ("_dot", "_ddot")
    }  # a spelling the parser leaves as a symbol
    inside = sorted(x.name for x in expr.free_symbols if x in s.variables or x.name in dots)
    if inside:
        raise Refused(
            Status.PARSE_ERROR,
            f"{label}: {name} contains {', '.join(inside)}, which is itself unknown along the path. Give "
            f"{name} as a function of {s.t.name} and constants only.",
            InputCode.INPUT_NOT_ACCEPTED,
            "paths",
            inside,
        )


def _momenta(s: System, given: UserPath, path: Path) -> None:
    label, t = path.label, s.t
    names = [p.name for p in s.p]
    velocities = [sp.diff(x, t) for x in path.q]
    along = dict(zip([*s.q, *s.qd], [*path.q, *velocities], strict=True))
    if given.p:
        p_text = _match(given.p, names, label, "momenta")
        absent = [n for n in names if n not in p_text]
        if absent:
            raise Refused(
                Status.PARSE_ERROR,
                f"{label} gives some momenta but not {', '.join(absent)}: give all of them, or none (they "
                "then follow from the path of the coordinates).",
                InputCode.MISSING_ARGUMENT,
                "paths",
                absent,
            )
        coordinates = [q.name for q in s.q]
        for name in names:
            source = _right_side(p_text[name], name, t.name, label)
            if _syntax(source, s.fmt) == "text":
                source, _ = join_spaced_keywords(source, coordinates)
            raw = _parse(source, s.fmt, s.assumptions, s.limits, f"{label}, {name}", piecewise=True)
            try:
                raw = resolve_derivatives(raw, coordinates, t.name, s.assumptions).expr
            except ParseError as exc:
                raise Refused(
                    Status.PARSE_ERROR,
                    f"{label}, {name}: {exc}",
                    diagnostic=exc.diagnostic("paths"),
                ) from exc
            expr = s.bind(raw)
            if expr.free_symbols & set(along):
                path.notes.append(
                    f"{label}: {name} was read with the coordinates and velocities of the same path put in."
                )
                expr = expr.xreplace(along)
            _function_of_time(s, expr, label, name)
            path.p.append(expr)
        return
    if s.momenta is None:
        s.momenta = _solve_momenta(s, label)
    path.p = [e.xreplace(along) for e in s.momenta]
    path.solved = True


def _solve_momenta(s: System, label: str) -> list[sp.Expr]:
    solved = _solve_unique(
        [v - sp.diff(s.function, p) for v, p in zip(s.qd, s.p, strict=True)], list(s.p)
    )
    if solved is None:
        raise Refused(
            Status.PARSE_ERROR,
            f"{label} gives no momenta, and the velocity equations of this Hamiltonian do not fix them "
            f"uniquely: give {', '.join(p.name for p in s.p)} as functions of {s.t.name}.",
            InputCode.MISSING_ARGUMENT,
            "paths",
            [p.name for p in s.p],
        )
    return [solved[p] for p in s.p]


# --- numbers --------------------------------------------------------------------------------------
def numbers(s: System, exprs: Sequence[sp.Expr]) -> dict[sp.Symbol, sp.Expr]:
    """The user's exact numbers for the symbols of `exprs`."""
    free: set[sp.Symbol] = set().union(*(e.free_symbols for e in exprs))
    return {x: s.values[x.name] for x in free - s.variables - {s.t} if x.name in s.values}


def missing(s: System, exprs: Sequence[sp.Expr]) -> list[str]:
    free: set[sp.Symbol] = set().union(*(e.free_symbols for e in exprs))
    return sorted(x.name for x in free - s.variables - {s.t} if x.name not in s.values)


def show(s: System, expr: sp.Expr) -> str:
    names = {}
    for q, v, a in zip(s.q, s.qd, s.qdd, strict=True):
        base = to_latex(q)
        names[v], names[a] = rf"\dot{{{base}}}", rf"\ddot{{{base}}}"
    return str(to_latex(expr, symbol_names=names))
