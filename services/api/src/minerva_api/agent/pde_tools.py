"""Agent tool `pde`: Green's functions of the heat, wave and Laplace equations, separation of variables, and linear
first-order equations by characteristics.

Every choice that shapes the answer is the USER's: the equation, the dimension, the domain, the boundary condition, the
sign convention (L G = delta or -delta), the form of the wave operator, the coefficients, the sizes, the number of
terms of a series and the initial or boundary data. The schema has no default for any of them and the engine refuses
a missing one. A result is shown only if independent numerical checks pass; nothing here is a proof, and nothing is
numbered or referenceable: a Green's function means nothing without its convention.
"""

from __future__ import annotations

from typing import Literal

from minerva_engine.pde.models import PdeInput
from pydantic.json_schema import SkipJsonSchema

from .field_tools import _output
from .tools import ToolContext, ToolOutput


class PdeArgs(PdeInput):
    """Arguments of `pde`. Every field is the user's: ask, never invent."""

    format: SkipJsonSchema[Literal["latex", "text"]] = "latex"


TITLES = {
    "green": "Green's function of a PDE",
    "separate": "Separation of variables",
    "characteristics": "Method of characteristics",
}


def run_pde(args: PdeArgs, ctx: ToolContext) -> ToolOutput:
    request = PdeInput(**args.model_dump())
    result = ctx.engine.pde(request)
    output = _output("pde", TITLES[args.action], result)
    output.card.data["original_request"] = args.model_dump(mode="json")
    if result.status.value != "ok":
        output.for_model += (
            "\nNothing was verified for this call: do not state a Green's function or a solution yourself."
            + (f"\nreason={result.reason}" if result.reason else "")
        )
        return output
    if result.convention:
        output.for_model += f"\nConvention: ${result.convention}$"
    for line in result.measured:
        output.for_model += f"\nMeasured (not a bound): {line}"
    output.for_model += (
        "\nSay it was checked numerically, never proved, and state the convention with the result."
    )
    return output
