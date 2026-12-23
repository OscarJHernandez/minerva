"""Turning the user's numbers into a `Numerics` object: parameter values, definitions, paths."""

from __future__ import annotations

from typing import Any

import sympy as sp

from ..errors import MinervaMathError, ParseError, UnsupportedInput
from ..latexparse import parse_latex
from ..textparse import parse_text
from .models import TrialPath, VariationInput
from .numerics import JetField, Numerics, _to_mp
from .paths import AnalyticField, SampledField, numeric_value, parse_in_variable, to_sympy
from .setup import Problem


class MissingValues(MinervaMathError):
    """The user has not supplied something a numerical action needs (never guessed)."""


def prepare(
    problem: Problem, data: VariationInput, seed: int, *, of_paths: frozenset[str] = frozenset()
) -> Numerics:
    """`of_paths`: symbols only the user's paths use; `values` may hold them (`path_symbols`)."""
    values: dict[sp.Symbol, Any] = {}
    missing: list[str] = []
    known = {p.name for p in problem.parameters}
    for name in data.values:
        if name not in known | of_paths and (data.sweep is None or name != data.sweep.name):
            raise ParseError(f"{name!r} is not a parameter of this functional")
    for p in problem.parameters:
        source = data.values.get(p.name)
        if source is None:
            missing.append(p.name)
            continue
        number = numeric_value(problem, source, data.format)
        if number.is_real is False and "real" in problem.assumptions.get(p.name, []):
            raise ParseError(f"{p.name} is declared real but its value is not")
        values[p] = _to_mp(number)

    definitions: dict[Any, sp.Lambda] = {}
    for name, args in problem.given.items():
        source = data.definitions.get(name)
        if source is None:
            missing.append(f"a definition of {name}({', '.join(args)})")
            continue
        definitions[sp.Function(name, real=True)] = _definition(
            problem, name, args, source, data, values
        )
    unknown = set(data.definitions) - set(problem.given)
    if unknown:
        raise ParseError(f"{sorted(unknown)[0]!r} is not a declared given function")
    if missing:
        raise MissingValues(_needed(data, missing))
    return Numerics(problem, seed, values=values, definitions=definitions)


def _definition(
    problem: Problem,
    name: str,
    args: tuple[str, ...],
    source: str,
    data: VariationInput,
    values: dict[sp.Symbol, Any],
) -> sp.Lambda:
    assumptions = {k: list(v) for k, v in problem.assumptions.items()}
    for a in args:
        assumptions[a] = ["real"]
    kwargs: dict[str, Any] = {"assumptions": assumptions, "limits": problem.limits}
    expr = sp.sympify(
        parse_text(source, **kwargs) if data.format == "text" else parse_latex(source, **kwargs)
    )
    symbols = tuple(sp.Symbol(a, real=True) for a in args)
    extra = expr.free_symbols - set(symbols)
    names = {p.name for p in problem.parameters}
    stray = sorted(s.name for s in extra if s.name not in names)
    if stray:
        raise ParseError(f"the definition of {name} uses {stray[0]!r}, which is not a parameter")
    named = {p.name: to_sympy(v) for p, v in values.items()}
    expr = expr.xreplace({s: named[s.name] for s in extra if s.name in named})
    return sp.Lambda(symbols, expr)


def path_expressions(problem: Problem, path: TrialPath, fmt: str) -> list[sp.Expr]:
    """The user's analytic path, one expression per unknown function, pieces allowed."""
    names = problem.jets.names
    absent = [n for n in names if n not in path.analytic]
    if absent:
        raise ParseError(f"the path does not give {', '.join(absent)}: a path needs every function")
    stray = sorted(set(path.analytic) - set(names))
    if stray:
        raise ParseError(f"{stray[0]!r} is not one of the unknown functions")
    out = [parse_in_variable(problem, path.analytic[n], fmt, piecewise=True) for n in names]
    for name, expr in zip(names, out, strict=True):
        other = sorted(s.name for s in expr.free_symbols if s.name in names)
        if other:
            raise ParseError(
                f"the path of {name} must be written in {problem.variable}, not in {other[0]}"
            )
    return out


def path_values(
    problem: Problem, exprs: list[sp.Expr], data: VariationInput, sweep: tuple[str, sp.Expr] | None
) -> dict[sp.Symbol, sp.Expr]:
    """An exact number for every parameter of the functional and every symbol of the path."""
    symbols: set[sp.Symbol] = set(problem.parameters)
    for e in exprs:
        symbols |= e.free_symbols - {problem.variable}
    out: dict[sp.Symbol, sp.Expr] = {}
    missing: set[str] = set()
    for symbol in sorted(symbols, key=lambda s: s.name):
        if sweep is not None and symbol.name == sweep[0]:
            out[symbol] = sweep[1]
        elif symbol.name in data.values:
            out[symbol] = numeric_value(problem, data.values[symbol.name], data.format)
        else:
            missing.add(symbol.name)
    if missing:
        raise MissingValues(_needed(data, sorted(missing)))
    return out


def _needed(data: VariationInput, names: list[str]) -> str:
    """What to supply. ``a`` and ``b`` stand for bounds the caller left out, not for parameters."""
    absent = {
        name: side
        for side, name, given in (("lower", "a", data.lower), ("upper", "b", data.upper))
        if given is None and name in names
    }
    rest = [n for n in names if n not in absent]
    parts = []
    if absent:
        parts.append(f"The interval is not given: give {' and '.join(absent.values())}.")
    if rest:
        parts.append("Numerical values are needed for: " + ", ".join(rest))
    return " ".join(parts)


def path_field(
    num: Numerics,
    problem: Problem,
    path: TrialPath,
    data: VariationInput,
    *,
    depth: int,
    sweep_value: Any = None,
) -> tuple[JetField, str]:
    names = problem.jets.names
    given = set(path.analytic) | set(path.sampled)
    if given != set(names) or set(path.analytic) & set(path.sampled):
        raise ParseError("a path must give every unknown function exactly once")
    if path.analytic and path.sampled:
        raise UnsupportedInput("a path is either all analytic or all sampled")
    if path.sampled:
        field = SampledField(
            [path.sampled[n] for n in names],
            depth,
            [max(problem.jets.orders[i], 0) for i in range(len(names))],
            float(num.lower),
            float(num.upper),
        )
        return field, "sampled"
    named: dict[str, Any] = {p.name: v for p, v in num.params.items()}
    if data.sweep is not None and sweep_value is not None:
        named[data.sweep.name] = sweep_value
    exprs = [parse_in_variable(problem, path.analytic[n], data.format) for n in names]
    mapping: dict[sp.Symbol, Any] = {}
    for expr in exprs:
        for symbol in expr.free_symbols:
            if symbol.name in named:
                mapping[symbol] = named[symbol.name]
    return (
        AnalyticField(problem, exprs, mapping, depth=depth, lower=num.lower, upper=num.upper),
        "analytic",
    )
