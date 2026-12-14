"""Places a verified `complex_plane` result names are parameters of that call, not definitions (issue #306).

A pole, a zero, the point of a residue and the centre and radius of a circular contour are inputs and findings of a
tool call. The model restates them in prose (`z = 0` is the pole, `|z| = 1` the contour), and the claim checker used to
learn `z = 0` as a definition of the symbol `z`, which then "contradicted" `|z| = 1` in the same reply. This is the
analogue of the series centre (`claim_evidence.SeriesIndex.location`): an equation that only restates one of these
places is neither learned nor tested against. Nothing else is read here: `z = 5` when no result names 5 is a
definition as before, and nothing is ever linked or called verified through this record.
"""

from __future__ import annotations

import sympy as sp
from pydantic import BaseModel, Field

from .claim_evidence import _parse
from .models import Limits

_TOL = 1e-9
MAX_PLACES = 64


class PointEvidence(BaseModel):
    """The places a verified call named, as numbers: built by the tool from the engine's own result."""

    source: str = ""
    variable: str = "z"
    # [re, im] of each pole, zero, branch point, winding point and residue point
    points: list[list[float]] = Field(default_factory=list, max_length=MAX_PLACES)
    # [centre re, centre im, radius] of each circular contour
    circles: list[list[float]] = Field(default_factory=list, max_length=MAX_PLACES)


def _close(a: complex, b: complex) -> bool:
    return abs(a - b) <= _TOL * max(1.0, abs(a), abs(b))


def _number(expr: sp.Expr) -> complex | None:
    try:
        if not expr.is_number:
            return None
        return complex(sp.N(expr, 20))
    except Exception:
        return None


class PointIndex:
    """The `variable = place` and `|variable - centre| = radius` statements of verified calls."""

    def __init__(self, items: list[PointEvidence], limits: Limits) -> None:
        self.items = items
        self.limits = limits

    def location(self, sides: list[str]) -> PointEvidence | None:
        """The record whose place this equation restates, if any, and nothing else."""
        if len(sides) != 2 or not self.items:
            return None
        for item in self.items:
            parsed = [_parse(side, {}, self.limits) for side in sides]
            if parsed[0] is None or parsed[1] is None:
                continue
            for one, other in (parsed, parsed[::-1]):
                if self._is_place(item, one, other):
                    return item
        return None

    @staticmethod
    def _is_place(item: PointEvidence, one: sp.Expr, other: sp.Expr) -> bool:
        value = _number(other)
        if value is None:
            return False
        var = sp.Symbol(item.variable)
        if one == var:
            return any(_close(value, complex(p[0], p[1])) for p in item.points if len(p) == 2)
        if isinstance(one, sp.Abs) and abs(value.imag) <= _TOL:
            centre = _number(sp.simplify(var - one.args[0]))
            if centre is None or var in sp.simplify(var - one.args[0]).free_symbols:
                return False
            return any(
                len(c) == 3 and _close(centre, complex(c[0], c[1])) and _close(value.real, c[2])
                for c in item.circles
            )
        return False


__all__ = ["PointEvidence", "PointIndex"]
