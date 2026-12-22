"""The second look: before a reply is shown, the model reads its own draft once more with what the server found in it.

The findings are computed here and in the claim checker, never by a model: equations of the draft that contradict a
checked result, numbers that nearly repeat a tool's number (a copying slip), a checked result the draft does not
state, and a draft that calculates although no tool checked anything. The model then keeps the draft (`KEEP`), calls a
tool, or writes the reply again. The server decides nothing about the mathematics here, and whatever is shown goes
through the same claim check as every reply.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Sequence

from .events import TraceStep
from .segments import normalize, split_segments

KEEP = "KEEP"
# Less than this left in the turn: the draft is shown as it is.
MIN_SECONDS = 100.0
# The second look may reason for this long before it writes or calls a tool; then the draft is shown.
MAX_THINKING_SECONDS = 90.0
MAX_FINDINGS = 4
CLAIM_SECONDS = 20.0  # for the claim check of the draft

_KEEP = re.compile(r"^\W*KEEP\b", re.IGNORECASE)
_SAYS_FINE = re.compile(
    r"\b(?:draft|reply|answer)\s+(?:is|was|looks|stands)\s+(?:already\s+)?(?:correct|right|fine|good|accurate|as)\b",
    re.IGNORECASE,
)
_RELATION = re.compile(r"=|<|>|\\(?:le|ge|leq|geq|neq|approx|sim|simeq|to|propto)\b")
_DECIMAL = re.compile(r"(?<![\w.])\d+\.\d+(?![\w.]*\d)")


def wants_look(draft: str) -> bool:
    """A draft that states a relation or a decimal number; a plain question or explanation is shown at once."""
    if _DECIMAL.search(draft):
        return True
    return any(s.type != "text" and _RELATION.search(s.value) for s in split_segments(draft, set()))


def keeps(reply: str) -> bool:
    """The model's answer to the second look says that the draft stands."""
    text = reply.strip()
    return bool(_KEEP.match(text)) or (len(text) < 200 and bool(_SAYS_FINE.search(text)))


def _accepted(trace: Sequence[TraceStep]) -> list[TraceStep]:
    return [t for t in trace if not t.repeated and t.evidence is not None and t.evidence.accepted]


def _agree(short: str, other: float) -> bool:
    """`short` is `other` rounded or cut to the decimals it is written with."""
    places = len(short.partition(".")[2])
    return abs(float(short) - abs(other)) < 10.0**-places * 1.0001


def number_slips(draft: str, trace: Sequence[TraceStep], given: Collection[str] = ()) -> list[str]:
    """Decimals of the draft within 3% of a decimal an accepted tool result printed, but not equal to it when
    rounded, and not in any other tool text or user message. At least three digits: `0.5` near `0.51` says nothing."""
    known = {x for t in trace for x in _DECIMAL.findall(t.for_model)}
    known |= {x for text in given for x in _DECIMAL.findall(text)}
    checked = {x for t in _accepted(trace) for x in _DECIMAL.findall(t.for_model)}
    slips: list[str] = []
    for number in dict.fromkeys(_DECIMAL.findall(draft)):
        value = float(number)
        if len(number.replace(".", "").lstrip("0")) < 3 or value == 0:
            continue
        if any(_agree(number, float(k)) or _agree(k, value) for k in known):
            continue
        near = min(checked, key=lambda k: abs(float(k) - value), default=None)
        if near is not None and abs(float(near) - value) < 0.03 * value:
            slips.append(f"the draft says {number}, the tool result says {near}")
    return slips


def unstated_result(draft: str, trace: Sequence[TraceStep]) -> str | None:
    """The last accepted result, when nothing of it is in the draft."""
    accepted = _accepted(trace)
    if not accepted or not accepted[-1].verified_latex:
        return None
    text = normalize(draft)
    formulas = [f for f in accepted[-1].verified_latex if len(f) <= 200]
    if not formulas or any(normalize(f) in text for f in formulas):
        return None
    sides = [f.rsplit("=", 1)[-1] for f in formulas]
    if any(normalize(side).strip() in text for side in sides):
        return None
    return formulas[-1]


def findings(
    draft: str,
    trace: Sequence[TraceStep],
    contradicted: Sequence[str],
    given: Collection[str] = (),
) -> list[str]:
    found = [
        f"The equation ${latex}$ in the draft disagrees with a checked result or fails."
        for latex in contradicted
    ]
    found += [
        f"A number may be copied wrongly: {slip}." for slip in number_slips(draft, trace, given)
    ]
    if not _accepted(trace):
        found.append(
            "No tool checked any calculation of this turn. Call the tool that covers the decisive step."
        )
    elif (missing := unstated_result(draft, trace)) is not None:
        found.append(f"The last checked result, ${missing}$, is not stated in the draft.")
    return found[:MAX_FINDINGS]


def notice(found: Sequence[str]) -> str:
    """The fixed request of the second look, with what the server found."""
    listed = "".join(f"\n- {f}" for f in found)
    return (
        "[Minerva] The user has not seen your draft yet. Compare it once with the user's message:\n"
        "1. Does it answer every part that was asked, for the quantity, units and conditions that were given?\n"
        "2. Do the method and formula fit those conditions (dependence, replacement, which quantities are known, "
        "boundary and initial conditions, signs)?\n"
        "3. If the user stated a result or a step, does the draft say plainly whether it is right, and where it fails?\n"
        "4. Was any count, sum or number worked out by hand? Then check it with a tool now."
        + (f"\nFound by the server:{listed}" if found else "")
        + f"\nIf nothing is wrong, answer with the single word {KEEP}. If something needs checking, call the tool. "
        "If something is wrong, write the complete corrected reply for the user, without mentioning a draft or this "
        "check. Do not add solutions or topics the user did not ask for."
    )
