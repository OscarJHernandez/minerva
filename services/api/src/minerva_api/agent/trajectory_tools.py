"""Chat access to `check_trajectory`: the user's paths put into their Lagrangian or Hamiltonian.

The paths, the momenta, the end times and the numbers are the USER's; whatever no message of theirs states is
labelled on the card and in the tool text (as for the paths of `variation`), never refused.
"""

from __future__ import annotations

from minerva_engine import Status
from minerva_engine.field_report import FieldToolReport
from minerva_engine.trajectory import TrajectoryInput

from .choice import delegation_active
from .field_tools import _output
from .stated_math import states_formula, states_number
from .tools import ToolContext, ToolOutput, _provenance_note
from .variation_paths import provenance_label

# Rows that restate the user's path, or name a condition the user may impose: quoted, never marked verified.
_QUOTED = (", as read", ": ends", " would hold if")
FAILED_NOTE = "Say which equation fails and show its remainder. Do not write the right path unless the user asks for it."
QUOTED_REASON = "the user's path or a condition on it, not a verified result"


def path_provenance(args: TrajectoryInput, ctx: ToolContext) -> tuple[str, list[str]]:
    """`user`, `assistant` or `assistant_delegated`, and the paths, end times and numbers no user message states."""
    messages = ctx.user_messages
    if messages is None:  # outside a chat turn everything is the caller's own
        return "user", []
    numbers = [(f"{k} = {v}", v) for k, v in args.values.items()]
    numbers += [
        (f"{name} time {end}", end)
        for name, end in (("start", args.lower), ("end", args.upper))
        if end
    ]
    formulas = [
        (f"{name}({args.time}) = {text}", text)
        for path in args.paths
        for name, text in (*path.q.items(), *path.p.items())
    ]
    if delegation_active(messages):
        mine = [shown for shown, _ in numbers + formulas]
        return "assistant_delegated", list(dict.fromkeys(mine))
    mine = [shown for shown, text in numbers if not states_number(text, messages)]
    mine += [shown for shown, text in formulas if not states_formula(text, messages)]
    return ("assistant" if mine else "user"), list(dict.fromkeys(mine))


def run_check_trajectory(args: TrajectoryInput, ctx: ToolContext) -> ToolOutput:
    report: FieldToolReport = ctx.engine.check_trajectory(args)
    who, mine = path_provenance(args, ctx)
    if label := provenance_label(who, mine):
        report.conditions.insert(0, label)
    output = _output("check_trajectory", "Your path in the equations of motion", report)
    if report.status is Status.OK:
        verdicts = [c.passed for c in report.checks if not isinstance(c, str)]
        if all(verdicts):  # a path with a jump has no check, and no equation or energy row either
            output.known_latex = [
                r.latex for r in report.rows if "=" in r.latex and not r.label.endswith(_QUOTED)
            ]
    output.quoted_latex = [
        (r.latex, QUOTED_REASON) for r in report.rows if r.label.endswith(_QUOTED)
    ]
    if " does not solve " in report.message:
        output.for_model += f"\n{FAILED_NOTE}"
    if note := _provenance_note(who, mine):
        output.for_model += f"\n{note}"
    return output
