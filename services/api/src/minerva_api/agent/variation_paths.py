"""Paths the user gives to `variation`: their action (`evaluate`), or whether they satisfy the Euler-Lagrange
equations (`first`, `first_integrals`).

The paths, the bounds and the parameter values are the user's. The model may pass them on; whatever no message of
the user states is labelled "assumed by the assistant" on the card and in the tool text (a label, never a refusal;
a path the user put into words is labelled too, because the formula is then the assistant's reading of it).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field

from .choice import delegation_active
from .stated_math import states_formula, states_number

if TYPE_CHECKING:
    from .tools import ToolContext, VariationArgs

MAX_PATH = 400


class VariationPathArg(BaseModel):
    label: str | None = Field(default=None, max_length=40, description="The user's name for it.")
    analytic: dict[str, str] = Field(
        min_length=1,
        max_length=4,
        description="Every unknown function as LaTeX in the independent variable, as the USER gave it: "
        '{"x": "t^{3/4}"}, {"x": "\\\\cos t", "y": "\\\\sin t"}. |t-1/3|, \\min(t, 1/2) and '
        "\\begin{cases} t & t < 1/2 \\\\ 1-t & \\text{otherwise} \\end{cases} are read. Never invent one.",
    )


def takes_paths(args: VariationArgs) -> bool:
    return args.action == "evaluate" or (
        args.action in ("first", "first_integrals") and bool(args.paths)
    )


def path_payload(args: VariationArgs) -> dict[str, Any]:
    """`values` and `paths` for the engine; empty for every action the model's numbers have no part in."""
    if not takes_paths(args):
        return {"values": {}, "paths": []}
    return {
        "values": {k: str(v) for k, v in args.values.items()},
        "paths": [p.model_dump() for p in args.paths],
    }


def path_provenance(args: VariationArgs, ctx: ToolContext) -> tuple[str, list[str]]:
    """`user`, `assistant` or `assistant_delegated`, and the bounds, values and paths no user message states."""
    if not takes_paths(args) or ctx.user_messages is None:
        return "user", []
    numbers = [(f"{k} = {v}", str(v)) for k, v in args.values.items()]
    numbers += [
        (f"{name} bound {b}", b) for name, b in (("lower", args.lower), ("upper", args.upper)) if b
    ]
    paths = [
        (f"{name}({args.variable}) = {expr}", expr)
        for p in args.paths
        for name, expr in p.analytic.items()
    ]
    if delegation_active(ctx.user_messages):
        return "assistant_delegated", [shown for shown, _ in numbers + paths]
    mine = [shown for shown, text in numbers if not states_number(text, ctx.user_messages)]
    mine += [shown for shown, text in paths if not states_formula(text, ctx.user_messages)]
    return ("assistant" if mine else "user"), list(dict.fromkeys(mine))


def provenance_label(who: str, mine: Sequence[str]) -> str | None:
    """The line the card shows; the generic note for the model is `tools._provenance_note`."""
    if who == "user":
        return None
    shown = "; ".join(mine[:12]) + (" ..." if len(mine) > 12 else "")
    if who == "assistant_delegated":
        return f"Chosen by the assistant at your request: {shown}."
    return f"Assumed by the assistant (no message of yours states it in this form): {shown}."
