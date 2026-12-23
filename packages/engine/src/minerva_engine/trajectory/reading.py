"""Reading the system and the paths of `check_trajectory`: nothing is renamed, completed or given a default silently."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import mpmath as mp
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
_LETTER = r"(?:\\[A-Za-z]+|[^\W\d_])(?:_(?:\{[^{}]*\}|\\[A-Za-z]+|\w))?"  # one name in LaTeX: a letter or a command
_WORD = r"[^\W\d]\w*"  # one name in text syntax
_DOTTED = rf"\\d?dot\s*(?:\{{\s*{_LETTER}\s*\}}(?:_(?:\{{[^{{}}]*\}}|\w))?|{_LETTER})"
_PRIMED = re.compile(rf"(?P<name>{_LETTER}|{_WORD})\s*(?:\^\{{?\s*\\prime\s*\}}?|')")
_LEIBNIZ = re.compile(
    r"\\[dt]?frac\s*\{\s*(?:d|\\mathrm\{d\})(?P<two>\^\{?2\}?)?\s*(?P<name>\\?[^{}^/]+?(?:_\{[^{}]*\})?)\s*\}\s*"
    r"\{\s*(?:d|\\mathrm\{d\})\s*(?P<by>[^{}^]+?)\s*(?:\^\{?2\}?)?\s*\}"
)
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
    notes: list[str] = field(default_factory=list)  # how the system was read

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


def _of_time(source: str, names: Sequence[str], time: str, syntax: str) -> tuple[str, list[str]]:
    """`x(t)`, `\\dot{x}(t)` for a declared coordinate or momentum and the time are `x`, `\\dot{x}`; what was read so.

    Nothing else is touched: `f(t)`, `x(0)` and `x(s)` go to the parser, which refuses or multiplies as ever.
    """
    applied = re.compile(
        rf"(?P<whole>{_DOTTED}|{_LETTER if syntax == 'latex' else _WORD})"
        r"\s*(?:\\left)?\(\s*(?P<time>[^()]*?)\s*(?:\\right)?\)"
    )
    read: list[str] = []

    def plain(match: re.Match[str]) -> str:
        found = clean_name(re.sub(r"\\d?dot", "", match["whole"]))
        if clean_name(match["time"]) != time or not {
            found,
            re.sub(r"_?d{1,2}ot$", "", found),
        } & set(names):
            return match[0]
        read.append(match[0])
        return match["whole"]

    return applied.sub(plain, source), list(dict.fromkeys(read))


def _refuse_other_derivatives(source: str, names: Sequence[str], time: str) -> None:
    """`\\frac{dx}{dt}` and `x'` for a declared coordinate: which spelling is read here."""
    found = [
        (m[0], m["name"], bool(m["two"]))
        for m in _LEIBNIZ.finditer(source)
        if clean_name(m["by"]) == time
    ]
    found += [(m[0], m["name"], False) for m in _PRIMED.finditer(source)]
    for text, name, twice in found:
        if clean_name(name) in names:
            dotted = rf"\{'ddot' if twice else 'dot'}{{{name.strip()}}}"
            raise Refused(
                Status.PARSE_ERROR,
                f"Write the velocity of {clean_name(name)} as {dotted} (in text syntax "
                f"{clean_name(name)}_{'ddot' if twice else 'dot'}): `{text}` is not read here.",
                InputCode.PRIME_NOTATION
                if "'" in text or "prime" in text
                else InputCode.DERIVATIVE_NOTATION_NOT_READ,
                "lagrangian",
                [text],
                [dotted],
            )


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
    _refuse_other_derivatives(source, names, time)
    source, applied = _of_time(source, names, time, syntax)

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
    s.notes = _read_as(applied, "Lagrangian", time)
    return s


def _read_as(applied: Sequence[str], what: str, time: str) -> list[str]:
    if not applied:
        return []
    return [f"{', '.join(applied)} in the {what}: read as the variable itself at time {time}."]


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
    source, applied = _of_time(source, [*names, *momenta], time, _syntax(source, data.format))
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
    s = _symbols("H", H, names, momenta, time, assumptions, limits, data.format)
    s.notes = _read_as(applied, "Hamiltonian", time)
    return s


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


def _function_name(key: str, time: str) -> str:
    """The name in a key such as `\\theta(t)`: the time of the system in brackets says nothing more."""
    match = re.fullmatch(r"\s*(.+?)\s*(?:\\left)?\(\s*([^()]*?)\s*(?:\\right)?\)\s*", key, re.S)
    return clean_name(match[1] if match and clean_name(match[2]) == time else key)


def _match(
    given: dict[str, str], names: list[str], label: str, what: str, time: str
) -> dict[str, str]:
    """The user's keys on the system's names: exact, or the one spelling that differs in an underscore."""
    out: dict[str, str] = {}
    for key, source in given.items():
        name = _function_name(key, time)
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
        if name in out:
            raise Refused(
                Status.PARSE_ERROR,
                f"{label} gives {name} twice, spelt differently: give it once.",
                InputCode.INPUT_NOT_ACCEPTED,
                "paths",
                [name],
            )
        out[name] = source
    return out


def read_path(s: System, given: UserPath, label: str) -> Path:
    t = s.t.name
    names = [q.name for q in s.q]
    q_text = _match(given.q, names, label, "coordinates", t)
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
    if "i" not in s.values and "i" not in s.assumptions and _i_in_exponent(expr):
        raise Refused(
            Status.PARSE_ERROR,
            f"{label}: `i` in an exponent of {name} is read as a plain symbol. If it is the imaginary unit, write "
            r"\mathrm{i} (I in text syntax); if it is a symbol of the problem, declare it in the assumptions.",
            InputCode.AMBIGUOUS_NOTATION,
            "paths",
            ["i"],
            [r"\mathrm{i}"],
        )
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


def _i_in_exponent(expr: sp.Expr) -> bool:
    exponents = [e.exp for e in expr.atoms(sp.Pow, sp.exp)]
    return any(x.name == "i" for e in exponents for x in e.free_symbols)


def _momenta(s: System, given: UserPath, path: Path) -> None:
    label, t = path.label, s.t
    names = [p.name for p in s.p]
    velocities = [sp.diff(x, t) for x in path.q]
    along = dict(zip([*s.q, *s.qd], [*path.q, *velocities], strict=True))
    if given.p:
        p_text = _match(given.p, names, label, "momenta", t.name)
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
            source, _ = _of_time(source, [*coordinates, *names], t.name, _syntax(source, s.fmt))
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
        s.momenta = _solve_momenta(s)
    if s.momenta is None:
        path.p = _real_momenta(s, path, along)
        path.solved = True
        return
    path.p = [e.xreplace(along) for e in s.momenta]
    path.solved = True


def _solve_momenta(s: System) -> list[sp.Expr] | None:
    solved = _solve_unique(
        [v - sp.diff(s.function, p) for v, p in zip(s.qd, s.p, strict=True)], list(s.p)
    )
    return None if solved is None else [solved[p] for p in s.p]


ROOT_POINTS = 12  # times (and parameters) at which the velocity equation must have one real root
ROOT_DIGITS = 60
SAME_ROOT = mp.mpf(10) ** -30


def _real_momenta(s: System, path: Path, along: dict[sp.Symbol, sp.Expr]) -> list[sp.Expr]:
    """The momenta where the velocity equations have several solutions but, along this path, one that is real."""
    found = []
    for v, p in zip(s.qd, s.p, strict=True):
        equation = (v - sp.diff(s.function, p)).xreplace(along)
        root = None if path.nonsmooth else _one_real_root(s, equation, p)
        if root is None:
            raise Refused(
                Status.PARSE_ERROR,
                f"{path.label} gives no momenta, and the velocity equations of this Hamiltonian do not fix them "
                "uniquely on it (several real solutions, or one that changes its form along the path): give "
                f"{', '.join(p.name for p in s.p)} as functions of {s.t.name}.",
                InputCode.MISSING_ARGUMENT,
                "paths",
                [p.name for p in s.p],
            )
        found.append(root)
        path.notes.append(
            f"{path.label}: {p.name} was not given. The velocity equation has several solutions; at the sampled "
            f"points one is real, {p.name} = {root}, and it was used."
        )
    return found


def _one_real_root(s: System, equation: sp.Expr, p: sp.Symbol) -> sp.Expr | None:
    """The solution for `p` that is the only real root at every sample point, or None. Undeclared constants are
    taken positive; the user's numbers and interval are used."""
    from .residuals import as_positive, points, window

    if equation.free_symbols & {*s.p} != {p} or not equation.is_polynomial(p):
        return None
    given = numbers(s, [equation])
    (positive,), names = as_positive([equation], s.t)
    try:
        candidates = [c for c in sp.solve(positive, p) if p not in c.free_symbols]
    except NotImplementedError:
        return None
    given = {
        sp.Symbol(x.name, positive=True) if x.name in names else x: v for x, v in given.items()
    }
    unknown = sorted((positive.free_symbols | {s.t}) - {p, *given}, key=lambda x: x.name)
    coefficients = sp.Poly(positive.xreplace(given), p).all_coeffs()
    f = sp.lambdify(unknown, coefficients, modules="mpmath")
    trials = [sp.lambdify(unknown, c.xreplace(given), modules="mpmath") for c in candidates]
    alive, used = list(range(len(candidates))), 0
    with mp.workdps(ROOT_DIGITS):
        for at in points(set(unknown), s.t, window(s), 20261224):
            row = [at[x] for x in unknown]
            try:
                roots = mp.polyroots([mp.mpf(v) for v in f(*row)], maxsteps=200, extraprec=400)
            except (ArithmeticError, TypeError, ValueError, mp.NoConvergence):
                continue
            real = [mp.re(r) for r in roots if abs(mp.im(r)) <= SAME_ROOT * (1 + abs(r))]
            if len(real) != 1:
                return None
            alive = [k for k in alive if _equals(trials[k], row, real[0])]
            used += 1
            if used == ROOT_POINTS:
                break
    if used < ROOT_POINTS or len(alive) != 1:
        return None
    return candidates[alive[0]].xreplace(
        {sp.Symbol(x.name, positive=True): x for x in equation.free_symbols if x.name in names}
    )


def _equals(f: Any, row: list[Any], root: Any) -> bool:
    try:
        return bool(abs(f(*row) - root) <= SAME_ROOT * (1 + abs(root)))
    except (ArithmeticError, TypeError, ValueError):
        return False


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
