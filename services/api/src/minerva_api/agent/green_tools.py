"""Agent tool `green_function`: the Green's function of a linear second-order operator.

The operator's coefficients, the ends of the interval and each boundary condition (or the starting point of the
causal problem) are the USER's: the schema has no default for any of them and the engine refuses a missing one. A
Green's function is shown only if independent numerical checks pass (quadrature of u = int G f ds satisfies L u = f and
the boundary conditions, the jump of dG/dx at x = s is 1/a2(s), symmetry for a self-adjoint operator); a homogeneous
problem with a nontrivial solution has none and is refused. Nothing here is a proof, and nothing is numbered or
referenceable: the function has two branches and the convention (L G = delta) is part of its meaning.
"""

from __future__ import annotations

from typing import Literal

from minerva_engine.ode.green import GreenFunctionInput
from pydantic.json_schema import SkipJsonSchema

from .field_tools import _output
from .tools import ToolContext, ToolOutput


class GreenFunctionArgs(GreenFunctionInput):
    """Arguments of `green_function`. Every field is the user's: ask, never invent."""

    format: SkipJsonSchema[Literal["latex", "text"]] = "latex"


def run_green_function(args: GreenFunctionArgs, ctx: ToolContext) -> ToolOutput:
    request = GreenFunctionInput(**args.model_dump())
    result = ctx.engine.green_function(request)
    output = _output("green_function", "Green's function", result)
    output.card.data["original_request"] = args.model_dump(mode="json")
    if result.status.value != "ok":
        output.for_model += (
            "\nNothing was verified for this call: do not state a Green's function yourself."
            + (f"\nreason={result.reason}" if result.reason else "")
        )
    else:
        output.for_model += "\nSay it was checked numerically against quadrature, never proved. The convention is L G = delta(x - s)."
    return output
