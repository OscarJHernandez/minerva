"""The action of a functional along paths the user gives: the arguments of `variation` action `evaluate`.

The paths, the bounds and the parameter values are the user's. The model may pass them on; whatever no message of
the user states is labelled "assumed by the assistant" on the card and in the tool text (a label, never a refusal;
a path the user put into words is labelled too, because the formula is then the assistant's reading of it).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field

from .choice import delegation_active, numbers_in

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


def path_payload(args: VariationArgs) -> dict[str, Any]:
    """`values` and `paths` for the engine; empty for every action the model's numbers have no part in."""
    if args.action != "evaluate":
        return {"values": {}, "paths": []}
    return {
        "values": {k: str(v) for k, v in args.values.items()},
        "paths": [p.model_dump() for p in args.paths],
    }


_ATOM = re.compile(r"\(\s*([A-Za-z0-9_.]+)\s*\)")
_WORDS = (("Min", "min"), ("Max", "max"), ("\u2212", "-"), ("π", "pi"), ("√", "sqrt"), ("·", "*"))


def _plain(text: str) -> str:
    """One spelling for `\\sqrt{t}`, `sqrt(t)` and `\\sqrt t`, `t^{2}` and `t**2`; word breaks are kept."""
    for noise in ("\\left", "\\right", "\\,", "\\;", "\\!", "\\cdot", "$"):
        text = text.replace(noise, " ")
    text = re.sub(r"\\[dt]?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}", r"(\1)/(\2)", text)
    text = re.sub(r"\\[dt]?frac\s*(\d)\s*(\d)", r"\1/\2", text)
    for a, b in _WORDS:
        text = text.replace(a, b)
    text = text.replace("**", "^").replace("*", " ").replace("\\", " ")
    text = text.replace("{", "(").replace("}", ")")
    before = None
    while before != text:
        before, text = text, _ATOM.sub(r" \1 ", text)
    return text


_JOINS = set("^/+-(")


def _states(entry: str, messages: Sequence[str]) -> bool:
    """`entry` stands in a message as a whole expression, not as a part of a longer one."""
    needle = re.sub(r"\s+", "", _plain(entry))
    if not needle:
        return True
    pattern = re.compile(r"\s*".join(re.escape(c) for c in needle))
    for message in messages:
        for match in pattern.finditer(message):
            before, after = message[: match.start()], message[match.end() :]
            if (before[-1:].isalnum() and needle[0].isalnum()) or before.rstrip()[-1:] in set(
                "^/+-"
            ):
                continue
            if (after[:1].isalnum() and needle[-1].isalnum()) or after.lstrip()[:1] in _JOINS:
                continue
            return True
    return False


def path_provenance(args: VariationArgs, ctx: ToolContext) -> tuple[str, list[str]]:
    """`user`, `assistant` or `assistant_delegated`, and the bounds, values and paths no user message states."""
    if args.action != "evaluate" or ctx.user_messages is None:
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
    plain = [_plain(m) for m in ctx.user_messages]
    known = [n for m in ctx.user_messages for n in numbers_in(m)]

    def number_stated(text: str) -> bool:
        found = numbers_in(text)
        if len(found) == 1 and re.fullmatch(r"\s*[-+]?[\d./eE+-]+\s*", text):
            return any(abs(found[0] - n) <= 1e-12 * max(1.0, abs(n)) for n in known)
        return _states(text, plain)

    mine = [shown for shown, text in numbers if not number_stated(text)]
    mine += [shown for shown, text in paths if not _states(text, plain)]
    return ("assistant" if mine else "user"), list(dict.fromkeys(mine))


def provenance_label(who: str, mine: Sequence[str]) -> str | None:
    """The line the card shows; the generic note for the model is `tools._provenance_note`."""
    if who == "user":
        return None
    shown = "; ".join(mine[:12]) + (" ..." if len(mine) > 12 else "")
    if who == "assistant_delegated":
        return f"Chosen by the assistant at your request: {shown}."
    return f"Assumed by the assistant (no message of yours states it in this form): {shown}."
