"""The user's own perturbation coefficients against the checked ones, without showing the right values.

The series is computed and checked as for any other call. If a check fails nothing is compared. Otherwise every claim
gets one verdict (agrees or differs) and the rows of the computation are dropped.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import sympy as sp

from ..field_report import FieldToolCheck, FieldToolReport, FieldToolRow
from ..latexprint import to_latex
from ..models import Status
from .common import HBAR, Outcome, refuse

AGREES = "agrees"
DIFFERS = "differs"
_DECIMAL = re.compile(
    r"^\s*[-+]?(?P<whole>\d*)(?:\.(?P<part>\d*))?(?:[eE](?P<exp>[-+]?\d+)|\s*\*\s*10\^\(?(?P<power>-?\d+)\)?)?\s*$"
)


@dataclass
class Reference:
    """What the computation established: each energy order has one value per branch; `state` is (order, level, unit)."""

    level: int
    energies: dict[int, list[Any]]
    state: Callable[[int, int, bool], Any] | None
    samples: list[dict[sp.Symbol, sp.Expr]]
    user_values: dict[sp.Symbol, sp.Expr]
    relative: float = 1e-25  # 1e-8 where the reference is itself a floating-point number
    absolute: float = 0.0


def claim_order(claims: dict[str, str]) -> int:
    return max(int(name[1]) for name in claims)


def _tolerance(text: str, reference: Reference, size: float) -> float:
    tolerance = reference.relative * size + reference.absolute
    digits = _last_digit(text)
    return tolerance if digits is None else max(tolerance, 0.5000001 * 10.0**digits)


def _last_digit(text: str) -> int | None:
    """The power of ten of the last digit of a rounded decimal; None for an exact number or expression.

    An integer is exact, and so is a decimal zero: 0.00 is not an agreement with a small nonzero coefficient.
    """
    decimal = _DECIMAL.match(text)
    if decimal is None or not re.search(
        r"[1-9]", (decimal["whole"] or "") + (decimal["part"] or "")
    ):
        return None
    exponent = decimal["exp"] or decimal["power"]
    if decimal["part"] is None and exponent is None:
        return None
    return int(exponent or 0) - len(decimal["part"] or "")


def _same(text: str, claimed: sp.Expr, right: Any, reference: Reference) -> bool:
    difference = sp.sympify(claimed) - sp.sympify(right)
    if difference == 0:
        return True
    for values in reference.samples or [{}]:
        size = abs(complex(sp.N(sp.sympify(right).subs(values), 30)))
        gap = sp.N(difference.subs(values), 60)
        if not float(abs(gap)) <= _tolerance(text, reference, size):
            return False
    return True


def _verdict(
    name: str,
    text: str,
    claimed: list[sp.Expr],
    pieces: list[str],
    reference: Reference,
    unit: bool,
) -> tuple[str, str]:
    order = int(name[1])
    if name.startswith("E"):
        remaining = list(reference.energies[order])
        depends = any(HBAR in sp.sympify(x).free_symbols for x in remaining)
    else:
        if reference.state is None:
            raise refuse(
                "claim_unsupported",
                "state coefficients of a degenerate level are not compared: its zeroth-order states come from the calculation",
                Status.UNSUPPORTED,
            )
        level = int(name.split("_")[1])
        remaining = [reference.state(order, level, unit)]
        depends = HBAR in sp.sympify(remaining[0]).free_symbols
    # A claim without hbar where the checked coefficient has one is in units with hbar = 1, and says so.
    units = (
        depends
        and HBAR not in reference.user_values
        and not any(HBAR in c.free_symbols for c in claimed)
        and any(c != 0 for c in claimed)
    )

    def right(value: Any) -> Any:
        return sp.sympify(value).subs(HBAR, 1) if units else value

    remaining = [right(x) for x in remaining]
    if len(claimed) > len(remaining):
        return DIFFERS, "there are more values than branches"
    for piece, value in zip(pieces, claimed, strict=True):
        match = next((r for r in remaining if _same(piece, value, r, reference)), None)
        if match is None:
            if name.startswith("c") and reference.state is not None:
                other = right(reference.state(order, int(name.split("_")[1]), not unit))
                if _same(piece, value, other, reference):
                    here, there = ("unit", "intermediate") if unit else ("intermediate", "unit")
                    return (
                        DIFFERS,
                        f"not the coefficient in {here} normalization, but it is the one in {there} normalization",
                    )
            return DIFFERS, "it does not match the checked coefficient (which is not shown)" + (
                ", nor does it in units with hbar = 1: write hbar in yours, or give its value in `values`"
                if units
                else ""
            )
        remaining.remove(match)
    digits = any(_last_digit(p) is not None for p in pieces)
    note = "to the digits given" if digits else "checked numerically"
    if units:
        note += ", in units with hbar = 1 (the coefficient depends on hbar and yours does not)"
    if remaining and name.startswith("E"):
        note += f"; {len(remaining)} more branch(es) not listed"
    return AGREES, note


def compare(
    claims: dict[str, str],
    outcome: Outcome,
    read: Callable[[str], sp.Expr],
    unit: bool,
    basis_note: str,
) -> FieldToolReport:
    reference = outcome.reference
    if not isinstance(reference, Reference):
        raise refuse("claim_unsupported", "claims are not compared here", Status.UNSUPPORTED)
    rows = []
    for name, text in claims.items():
        pieces = [p.strip() for p in text.split(",")] if name.startswith("E") else [text]
        claimed = [
            read(p).subs(reference.user_values) if reference.user_values else read(p)
            for p in pieces
        ]
        verdict, why = _verdict(name, text, claimed, pieces, reference, unit)
        order, level = name[1], name.split("_")[1] if "_" in name else ""
        label = (
            f"Your E_{{{reference.level}}}^{{({order})}}"
            if name.startswith("E")
            else f"Your c_{{{level}}}^{{({order})}}"
        )
        rows.append(
            FieldToolRow(
                label=label,
                latex=",\\; ".join(to_latex(read(p)) for p in pieces),
                condition=f"{verdict}: {why}",
            )
        )
    total = len(outcome.checks)
    return FieldToolReport(
        status=Status.OK,
        message="Your coefficients were compared with an independently checked series. The right values are not shown.",
        rows=rows,
        checks=[
            FieldToolCheck(
                name=f"The series used for the comparison passed its {total} checks against the exact eigenproblem",
                passed=True,
            )
        ],
        conditions=[
            basis_note,
            "State coefficients refer to "
            + ("unit norm" if unit else "intermediate normalization <n|psi> = 1")
            + " with a real positive overlap with the unperturbed state.",
        ],
    )


def verdict_of(report: FieldToolReport) -> str | None:
    """`confirmed` or `differs` for a report of `compare` (read by the chat's claim guard)."""
    verdicts = [
        (r.condition or "").split(":")[0] for r in report.rows if r.label.startswith("Your ")
    ]
    if report.status is not Status.OK or not verdicts:
        return None
    return "differs" if DIFFERS in verdicts else "confirmed"
