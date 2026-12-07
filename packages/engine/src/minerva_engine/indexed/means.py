"""`\\bar{x}` as the sample mean of the data `x`, only when the caller declared it.

The parsers read `\\bar{x}` (with sums) as the plain symbol `x_bar`: nothing is guessed. A caller that was TOLD
`x` is a sample mean (`sample_means=["x"]`) replaces that symbol here by `(1/n) * sum x[k]` over the range of
the sums in the expression that run over `x`. The rule is closed: there must be at least one sum over `x`, and
all of them must have the same first and last index; otherwise the mean has no unique range and the input is
refused (`sample_mean_range`), never guessed.
"""

from __future__ import annotations

import sympy as sp

from ..errors import ParseError
from ..notation.models import InputCode

BAR_SUFFIX = "_bar"


def barred_names(*exprs: sp.Basic) -> list[str]:
    """The data names `x` whose `\\bar{x}` (the symbol `x_bar`) occurs, sorted."""
    return sorted(
        {
            s.name[: -len(BAR_SUFFIX)]
            for e in exprs
            for s in e.free_symbols
            if isinstance(s, sp.Symbol) and s.name.endswith(BAR_SUFFIX) and len(s.name) > 4
        }
    )


def _ranges(base: str, exprs: tuple[sp.Basic, ...]) -> set[tuple[sp.Expr, sp.Expr]]:
    found: set[tuple[sp.Expr, sp.Expr]] = set()
    for e in exprs:
        for node in e.atoms(sp.Sum):
            if any(i.base.label.name == base for i in node.function.atoms(sp.Indexed)):
                for _, lower, upper in node.limits:
                    found.add((lower, upper))
    return found


def resolve_sample_means(exprs: list[sp.Expr], declared: list[str]) -> list[sp.Expr]:
    """Replace `x_bar` by the sample mean of `x` for every declared `x`; the others stay plain symbols."""
    if not declared:
        return exprs
    present = set(barred_names(*exprs))
    out = list(exprs)
    for name in sorted(set(declared)):
        if name not in present:
            continue
        ranges = _ranges(name, tuple(exprs))
        if len(ranges) != 1:
            raise ParseError(
                f"\\bar{{{name}}} was declared the sample mean of {name}, but "
                + (
                    f"no sum over {name}_i is written, so there is no range to average over"
                    if not ranges
                    else f"the sums over {name}_i do not all have the same range"
                )
                + ": write the mean as (1/n) \\sum_i "
                + f"{name}_i, or keep \\bar{{{name}}} a plain symbol by not declaring it",
                code=InputCode.SAMPLE_MEAN_RANGE,
                symbols=[f"\\bar{{{name}}}"],
                recoverable=True,
            )
        ((lower, upper),) = ranges
        bar = next(
            s for e in exprs for s in e.free_symbols if getattr(s, "name", "") == name + BAR_SUFFIX
        )
        base = next(i.base for e in exprs for i in e.atoms(sp.Indexed) if i.base.label.name == name)
        taken = {s.name for e in exprs for s in e.free_symbols if isinstance(s, sp.Symbol)}
        taken |= {v.name for e in exprs for n in e.atoms(sp.Sum) for v in n.variables}
        index = sp.Symbol(next(f"k{m}" for m in range(100) if f"k{m}" not in taken), integer=True)
        mean = sp.Sum(base[index], (index, lower, upper)) / (upper - lower + 1)
        out = [e.xreplace({bar: mean}) for e in out]
    return out


def undeclared_means(exprs: list[sp.Expr], declared: list[str]) -> list[str]:
    """Names whose `\\bar` stayed a plain symbol (said in a failed check, so the reader can declare it)."""
    return [n for n in barred_names(*exprs) if n not in set(declared)]
