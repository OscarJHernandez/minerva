"""The second look: before a reply is shown, the model reads its own draft once more with what the server found in it.

The findings are computed here and in the claim checker, never by a model: equations of the draft that contradict a
checked result, numbers that nearly repeat a tool's number (a copying slip), a checked result the draft does not
state, and a draft that calculates although no tool checked anything. The model then keeps the draft (`KEEP`), calls a
tool, or writes the reply again. The server decides nothing about the mathematics here, and whatever is shown goes
through the same claim check as every reply.

What is shown after the look is one closed rule (`settle`): the draft stands, a complete new reply replaces it, or a
correction that only talks about the draft is added below it.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Iterator, Sequence
from decimal import ROUND_DOWN, ROUND_HALF_UP, Decimal
from fractions import Fraction
from typing import NamedTuple

from .events import TraceStep
from .segments import normalize, split_segments

KEEP = "KEEP"
# Less than this left in the turn: the draft is shown as it is.
MIN_SECONDS = 100.0
# The second look may reason for this long before it writes or calls a tool; then it is asked for its conclusion.
MAX_THINKING_SECONDS = 150.0
MAX_FINDINGS = 4
# The independent reading of the question may take this long and is cut at this many characters.
SETUP_SECONDS = 90.0
MAX_SETUP = 1_500
# A look cut while reasoning, or ended by a limit, is asked for its conclusion when this much time is left,
# the turn's grace time included.
CONCLUDE_SECONDS = 60.0
ENDING = 400  # characters at the end of a draft where a question back to the user stands
CLAIM_SECONDS = 20.0  # for the claim check of the draft
# A reply with less than this share of the draft's length cannot be the complete corrected reply.
FRAGMENT_SHARE = 1 / 3
# A reply that talks about the draft and is still this long, with this share of the draft's formulas, is the draft
# written again: it replaces the draft, or the user reads the same answer twice.
REWRITE_SHARE = 0.6
MIN_SLIP_DIGITS = 4  # significant digits of a draft number before it can be called a copying slip

# KEEP as an answer: it opens the first line as a word of its own, or it ends a line.
_KEEP = re.compile(r"\A\W*KEEP\b(?=\W*$|\s*[.,;:!])|\bKEEP\b\W*?$", re.MULTILINE)
_SAYS_FINE = re.compile(
    r"\b(?:draft|reply|answer|response|rest|everything(?:\s+else)?)\s+(?:is|was|looks|stands|seems)\s+"
    r"(?:(?:already|all|mostly|otherwise|nearly|almost)\s+)?(?:correct|right|fine|good|accurate)\b"
    r"|\b(?:only|one|single|small|minor)\s+(?:error|mistake|slip|problem|issue|correction|change)\b",
    re.IGNORECASE,
)
# An opening that reports on the draft, which the user never saw, up to the reply it announces.
_ABOUT_DRAFT = re.compile(
    r"\A(?=[^\n]*\bdraft\b)[^\n]{0,400}?\b(?:corrected|revised|complete)\s+(?:reply|answer|version)\W*:\W*?\s+",
    re.IGNORECASE,
)
# "The draft is wrong: <what holds instead>": only what follows is for the user.
_DRAFT_VERDICT = re.compile(
    r"\A\W*(?:the|my|this)\s+(?:\w+\s+)?draft\s+(?:is|was)\s+(?:\w+\s+)?(?:wrong|incorrect)\s*:\W*?\s+(?=\S)",
    re.IGNORECASE,
)
# "One correction to the draft: ..." as the opening of a complete new reply.
_ONE_CORRECTION = re.compile(
    r"\A\W*(?:there\s+(?:is|was)\s+|i\s+(?:found|made|have)\s+)?(?:only\s+)?(?:one|a|an|a\s+single)\s+(?:single\s+|small\s+|minor\s+)?"
    r"(?:error|mistake|slip|problem|issue|correction|change)\b[^:.\n]{0,60}[:.]\W*?\s+(?=\S)",
    re.IGNORECASE,
)
_THE_DRAFT = re.compile(r"\b(t)(?:he|his)\s+(?:\w+\s+)?draft\b(?!\s+of\b)", re.IGNORECASE)
# "My earlier draft said the sum; that was wrong." and ", with one correction to my earlier wording": a report on text
# the user never saw.
_MY_DRAFT = re.compile(
    r"(?<=[.!?:*])[ ]+(?:my|the)\s+(?:earlier|previous|first|initial|original)\s+draft\b[^.\n]*(?:\.(?=\d)[^.\n]*)*\.(?=\s|\Z)",
    re.IGNORECASE,
)
_MY_WORDING = re.compile(
    r",?\s+(?:with|after)\s+(?:one|a)\s+(?:\w+\s+)?(?:(?:correction|change|fix)\s+to|(?:part|point)\s+(?:of|in))\s+my\s+"
    r"(?:earlier|previous|first|initial|original)\s+(?:wording|draft)\b(?:\s+(?:needing|that\s+needs)\s+(?:a\s+)?\w+)?",
    re.IGNORECASE,
)
_EXCEPT = re.compile(r"\b(?:except|but|up\s+to|until)\b", re.IGNORECASE)
_RELATION = re.compile(r"=|<|>|\\(?:le|ge|leq|geq|neq|approx|sim|simeq|to|propto)\b")
_SCRIPT = re.compile(r"[_^]\s*(?:\{[^{}]*\}|\\?\w)")
_SHORT_FRACTION = re.compile(r"\\[dt]?frac\s*(\{\d+\}|\d)\s*(\{\d+\}|\d)")
_SLASH_FRACTION = re.compile(r"(?<![\w.}/])(\d+)/(\d+)(?![\w./])")
_SIDES = re.compile(r"=|\\approx\b|\\simeq\b")
_VALUE = re.compile(r"-?(?:\\frac\{?\d+\}?\{?\d+\}?|\d+(?:\.\d+)?)")
_PROSE_NUMBER = re.compile(r"(?<![\w.])(?!100\s*\\?%)\d+(?:\.\d+)?(?![\w.]*\d)")
_NUMBER = re.compile(
    r"(?<![\w.,])(?P<int>\d{1,3}(?:\{?,\}?\d{3})+|\d+)\.(?P<frac>\d+)"
    r"(?:[eE](?P<exp>[+-]?\d+)|\s*(?:\\times|\\cdot|\u00d7|\*)\s*10\s*(?:\^|\*\*)\s*[{(]?\s*(?P<ten>[+-]?\d+))?"
    r"(?![\w.]*\d)(?P<percent>\s*(?:\\?%|per\s?cent\b))?"
)
_DECIMAL_COMMA = re.compile(r"(?<![\w.,])(\d+),(\d+)(?![\w.,]*\d)")
_NEGATIVE = re.compile(r"(?:^|[\s=(\[{,:$&])[-\u2212]\Z")
_SIGN_IN_WORDS = re.compile(
    r"\b(?:minus|negative|magnitude|absolute|modulus|decreas\w*|loss)\b|\|", re.IGNORECASE
)


SETUP_REQUEST = (
    "[Minerva] Do not solve anything yet and do not call a tool. Read the user's last message again and set the problem up "
    "in at most 150 words, for every part they ask:\n"
    "1. The quantity asked for, and in which form or units.\n"
    "2. What is given, and what each condition implies (dependence, replacement, known or estimated quantities, "
    "boundary and initial conditions, which quantity is held fixed).\n"
    "3. The relation that applies, and why the most tempting other one does not.\n"
    "4. One property a right answer must have (a sign, a limit, a range, a total).\n"
    "5. Each result or belief the user states as their own, quoted, and whether it holds as far as you can see."
)

# What a tool answered when it needed something only the user can state.
_PREMISE_STATUSES = frozenset({"conditions_not_satisfied", "unsupported", "not_verified"})
_PREMISE_CODES = re.compile(
    r"independence_not_declared|assumptions?_insufficient|premise|conditions_not_satisfied|missing_argument"
    r"|convention_missing|domain_missing",
    re.IGNORECASE,
)

CONDITIONAL_REQUEST = (
    "[Minerva] The user has not seen your draft yet. It only asks them back, because something was not stated. Do not leave "
    "them with a question alone. If the problem has a usual reading, answer it now under that reading: name the assumption "
    "first and say it is yours, not theirs, pass it to the tool as a premise if the tool takes one, give the result as "
    '"if ..., then ...", and end by asking whether the assumption holds. Never invent a number, an initial condition or data. '
    "If two readings give different results, say what each gives. If nothing can be said without the user's choice, answer "
    f"with the single word {KEEP}."
)


# The same when the missing premise is one only the user may state to a tool (`user_only_premise`): no tools are offered.
CONDITIONAL_IN_WORDS = (
    "[Minerva] The user has not seen your draft yet. It only asks them back, because independence was not stated. Do not "
    "leave them with a question alone. Only they can state independence, so no tool is used for it: work out in words what "
    "follows if it holds. Name the assumption first and say it is yours, not theirs and not checked by a tool, give the "
    'result as "if the observations are independent, then ...", and end by asking whether that holds. Never invent a '
    f"number or data. If nothing can be said without the user's choice, answer with the single word {KEEP}."
)
_USER_ONLY = re.compile(r"independence_not_declared", re.IGNORECASE)


def user_only_premise(trace: Sequence[TraceStep]) -> bool:
    """A tool refused because independence was not stated. A tool call that sets it would present the model's guess as
    the user's word, so the conditional answer is given without tools."""
    return any(_USER_ONLY.search(t.for_model) for t in trace if not t.repeated)


# A question about what the user meant, and not an offer or a rhetorical question.
_ASKS_MEANING = re.compile(
    r"\bdid you mean\b|\bdo you mean\b|\bwhich (?:one )?(?:did|do) you (?:mean|intend)\b"
    r"|\bwhich (?:reading|interpretation|meaning|convention|version)\b"
    r"|\b(?:could|can|would) you (?:please )?(?:clarify|confirm|specify)\b|\bplease (?:clarify|confirm|specify)\b"
    r"|\bshould I (?:take|assume|read|treat)\b|\bbefore I (?:start|compute|calculate|go on|continue|proceed)\b",
    re.IGNORECASE,
)


CONCLUDE_REQUEST = (
    "[Minerva] No more tool calls. Say now what your check of the draft found, from the tool results above and your own "
    "working. If something in the draft is wrong, write the complete corrected reply for the user, and say which step no "
    "tool checked. Call a statement of the user wrong only if a tool result or a complete step of your working shows it. "
    f"If you found no definite error, answer with the single word {KEEP}."
)


# Below the tool results of a second look: the reply written after them comes several messages after the request that
# said the draft is unseen ("I should not have implied that ...").
AFTER_CHECK = (
    "[Minerva] The user has still not seen your draft. When the check is done, write the complete reply to their message as "
    "if it were your first: no mention of a draft, of earlier wording or of what you should have said, and nothing taken "
    f"back that they never read. If the check found the draft right, answer with the single word {KEEP}."
)


def conclude_request(reasoning: str) -> str:
    """The end of a second look that was stopped while it reasoned, with the request to say what it found. The findings
    come first, in a line of their own (`without_findings`): asked for the reply alone, a model without reasoning
    copied the draft's verdict beside reasoning that had overturned it."""
    return (
        "[Minerva] Your check of the draft was stopped before you wrote anything. This is the end of your own reasoning; "
        f"nothing in it was checked by a tool:\n<reasoning>\n{reasoning.strip()}\n</reasoning>\n"
        "Do not go on reasoning. Answer in exactly this form:\n"
        "Found: one line with the results and the verdict your reasoning reached for the user's question, and whether the "
        "draft's answer says the same. The user does not see this line.\n"
        f"Reply: the single word {KEEP} if the draft says the same, or if the reasoning found no definite error or did not "
        "settle the question. Otherwise the complete corrected reply for the user: it opens with the verdict you found, not "
        "the draft's, gives the numbers you found, drops every statement of the draft that does not fit them, and says "
        "which step no tool checked."
    )


_FOUND = re.compile(r"\A[\W_]*Found[\W_]*:", re.IGNORECASE)
_REPLY = re.compile(r"^[*_# ]*Reply[*_ ]*:[*_ ]*", re.IGNORECASE | re.MULTILINE)


def without_findings(text: str) -> str:
    """The reply of an answer to `conclude_request`: what follows `Reply:`, or what follows the `Found:` line. Empty
    when only findings were written, and then the draft stands."""
    if not _FOUND.match(text):
        return _REPLY.sub("", text, count=1) if _REPLY.match(text) else text
    if start := _REPLY.search(text):
        return text[start.end() :].strip()
    return text.strip().partition("\n")[2].strip()


# An ending that hands the work back: "Which do you want?", "say the word", "confirm the premise and I can run it".
_LEAVES_CHOICE = re.compile(
    r"\bwhich (?:\w+ ){0,3}(?:do|would|did) you (?:want|like|prefer|mean)\b|\b(?:do you )?want me to\b"
    r"|\bwould you like me to\b|\bsay the word\b|\bif you (?:want|confirm|tell me)\b|\blet me know (?:which|if|whether)\b"
    r"|\bshall I\b",
    re.IGNORECASE,
)


def leaves_the_choice(draft: str) -> bool:
    return bool(_LEAVES_CHOICE.search(draft[-ENDING:]))


def asks_back(draft: str, trace: Sequence[TraceStep]) -> bool:
    """The draft asks the user something and no tool result of the turn was accepted, and either a tool refused for
    want of a premise or no tool ran and the draft ends by asking what the user meant. A choice only the user may
    make (`needs_user_choice`) stays a question."""
    ran = [t for t in trace if not t.repeated]
    if "?" not in draft or _accepted(ran) or any(t.status == "needs_user_choice" for t in ran):
        return False
    if not ran:
        return bool(_ASKS_MEANING.search(draft[-ENDING:]))
    return any(
        t.status in _PREMISE_STATUSES and _PREMISE_CODES.search(f"{t.status} {t.for_model}")
        for t in ran
    )


def wants_look(draft: str) -> bool:
    """A draft that states mathematics (a decimal, or a formula with a relation, a fraction or a number that is
    not only an index or exponent); a plain question or explanation is shown at once."""
    if _NUMBER.search(draft):
        return True
    return any(
        s.type != "text"
        and (
            _RELATION.search(s.value)
            or "frac" in s.value
            or re.search(r"\d", _SCRIPT.sub("", s.value))
        )
        for s in split_segments(draft, set())
    )


def keeps(reply: str) -> bool:
    """The model answered `KEEP`: the word in capitals opens its first line or ends a line."""
    return bool(_KEEP.search(reply.strip()))


def _adds_mathematics(reply: str, draft: str) -> bool:
    """A formula of the reply, or a number in its prose, that the draft does not have. One digit in prose is a
    count or a list marker ("1. Yes."), not a result."""
    have = normalize(_fractions(draft))
    prose: list[str] = []
    for segment in split_segments(reply, set()):
        if segment.type == "text":
            prose += _PROSE_NUMBER.findall(segment.value)
        elif normalize(_fractions(segment.value)) not in have:
            return True
    return any(len(n) > 1 and not _states(n, draft) for n in prose)


def _for_the_user(text: str, draft: str, name: str) -> str:
    """Without words about a draft, which the user never saw. When the draft itself speaks of one, the word is the
    user's and stays."""
    if re.search(r"\bdraft\b", draft, re.IGNORECASE):
        return text
    text = _MY_WORDING.sub("", _MY_DRAFT.sub("", text))
    cut = _DRAFT_VERDICT.sub("", text)
    if cut != text:
        text = cut[0].upper() + cut[1:]
    return _THE_DRAFT.sub(lambda m: name[0].upper() + name[1:] if m[1] == "T" else name, text)


def _formulas(text: str) -> set[str]:
    return {normalize(_fractions(s.value)) for s in split_segments(text, set()) if s.type != "text"}


def _written_again(text: str, draft: str) -> bool:
    """The reply repeats most of the draft, so it is the whole answer and not a remark about it."""
    had = _formulas(draft)
    return (
        len(text) >= REWRITE_SHARE * len(draft)
        and bool(had)
        and len(had & _formulas(text)) >= REWRITE_SHARE * len(had)
    )


def _without_report(text: str) -> str:
    """A complete reply without an opening paragraph that only reports a correction: dropped when the rest states
    every formula of it, otherwise kept without the words about the draft."""
    opening, _, rest = text.partition("\n\n")
    cut = _ONE_CORRECTION.sub("", opening)
    if cut == opening or not wants_look(rest):
        return text
    if _formulas(opening) <= _formulas(rest):
        return rest.lstrip()
    return f"{cut[0].upper()}{cut[1:]}\n\n{rest.lstrip()}"


def settle(reply: str, draft: str) -> str | None:
    """What to show after the look instead of the draft, or None when the draft stands.

    - `KEEP`, or a reply without mathematics the draft lacks: the draft stands. Two exceptions: "fine except ..."
      is added below the draft, and a rewrite of comparable length (it may only leave something out) replaces it.
    - A correction that is about the draft (it calls the draft otherwise right, or names its one error), has its
      number in plain words only, or is under a third of the draft's length: added below the draft. Not when it also
      writes most of the draft again (`_written_again`): then it is the new reply.
    - Anything else is the complete new reply, without an opening that reports on the draft. Neither the word `KEEP` nor
      "the draft" is shown.
    """
    if keeps(reply):
        return None
    text = re.sub(rf"\b{KEEP}\b", "Keep", reply.strip())
    again = _written_again(text, draft)
    about = bool(_SAYS_FINE.search(text)) and not again
    fragment = about or len(text) < FRAGMENT_SHARE * len(draft) or not wants_look(text)
    if not fragment:
        text = _without_report(text) if again else text
        rest = _ABOUT_DRAFT.sub("", text)
        return _for_the_user(rest if wants_look(rest) else text, draft, "my first attempt")
    if _adds_mathematics(text, draft) or (about and _EXCEPT.search(text)):
        return f"{draft.rstrip()}\n\n{_for_the_user(text, draft, 'the answer above')}"
    return None


def _accepted(trace: Sequence[TraceStep]) -> list[TraceStep]:
    return [t for t in trace if not t.repeated and t.evidence is not None and t.evidence.accepted]


class _Number(NamedTuple):
    text: str  # the decimal as written, without exponent
    value: Decimal  # its size; the last digit written gives its precision
    negative: bool
    percent: bool


def _numbers(text: str) -> Iterator[_Number]:
    for m in _NUMBER.finditer(text):
        whole = re.sub(r"\D", "", m["int"])
        value = Decimal(f"{whole}.{m['frac']}E{m['exp'] or m['ten'] or 0}")
        written = text[m.start("int") : m.end("frac")]
        sign = bool(_NEGATIVE.search(text[: m.start()]))
        yield _Number(written, value, sign, m["percent"] is not None)


def _given_numbers(text: str) -> Iterator[_Number]:
    """The numbers of a user message, where `0,35` may be a decimal comma."""
    yield from _numbers(text)
    yield from _numbers(_DECIMAL_COMMA.sub(r"\1.\2", text))


def _readings(number: _Number) -> list[Decimal]:
    return [number.value, number.value.scaleb(-2)] if number.percent else [number.value]


def _rounds_to(long: Decimal, short: Decimal) -> bool:
    """`short` is `long`, or `long` rounded or cut to the decimals `short` is written with (never the reverse:
    a user's `0.5` does not vouch for `0.4321`)."""
    if long == short:
        return True
    if int(long.as_tuple().exponent) > int(short.as_tuple().exponent):
        return False
    return abs(long - short) < Decimal(1).scaleb(int(short.as_tuple().exponent))


def _digits(value: Decimal, count: int, rounding: str) -> tuple[str, int]:
    """The first `count` significant digits and the power of ten of the first."""
    unit = Decimal(1).scaleb(value.adjusted() - count + 1)
    cut = value.quantize(unit, rounding=rounding)
    return "".join(map(str, cut.as_tuple().digits))[:count], cut.adjusted()


def _one_slip(a: str, b: str) -> bool:
    """Two digit strings that differ in one digit, or in the order of two neighbours."""
    at = [i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y]
    if len(at) == 1:
        return True
    return len(at) == 2 and at[1] == at[0] + 1 and a[at[0]] == b[at[1]] and a[at[1]] == b[at[0]]


def _is_slip(number: _Number, tool: _Number) -> bool:
    """The draft's number has the shape of a miscopied tool number: one digit changed, two neighbours swapped, or
    the same digits at another power of ten. A number that is merely close is another number."""
    count = len(number.value.as_tuple().digits)
    if len(tool.value.as_tuple().digits) < count:
        return False
    for reading in _readings(number):
        mine, power = _digits(reading, count, ROUND_DOWN)
        for rounding in (ROUND_HALF_UP, ROUND_DOWN):
            theirs, tool_power = _digits(tool.value, count, rounding)
            if mine == theirs if power != tool_power else _one_slip(mine, theirs):
                return True
    return False


def number_slips(draft: str, trace: Sequence[TraceStep], given: Collection[str] = ()) -> list[str]:
    """Decimals of the draft that look like a tool's number copied wrongly (`_is_slip`, or its minus sign lost).

    A number that any tool text or user message has, exactly or with more digits, is not one; nor is a number
    with fewer than four significant digits, or a round one."""
    known = [n for t in trace for n in _numbers(t.for_model)]
    known += [n for text in given for n in _given_numbers(text)]
    checked = [n for t in _accepted(trace) for n in _numbers(t.for_model) if n.value]
    stated = list(_numbers(draft))
    right = [n for n in stated if any(_rounds_to(k.value, r) for k in known for r in _readings(n))]
    # The same digits stated correctly elsewhere in the draft: a change of unit, not a slip.
    right_digits = {"".join(map(str, n.value.as_tuple().digits)).rstrip("0") for n in right}
    slips: dict[str, str] = {}
    for number in stated:
        digits = "".join(map(str, number.value.as_tuple().digits))
        if len(digits) < MIN_SLIP_DIGITS or len(digits.rstrip("0")) < 3 or number.text in slips:
            continue
        if number in right:
            same = [k for k in known if any(_rounds_to(k.value, r) for r in _readings(number))]
            lost = all(k.negative for k in same) and not number.negative
            if not lost or _SIGN_IN_WORDS.search(draft):
                continue
            near = next((k for k in checked if k in same), None)
        elif digits.rstrip("0") in right_digits:
            continue
        else:
            near = next((k for k in checked if _is_slip(number, k)), None)
        if near is not None:
            sign = "-" if near.negative else ""
            slips[number.text] = (
                f"the draft says {number.text}, the tool result says {sign}{_written(near)}"
            )
    return list(slips.values())


def _written(number: _Number) -> str:
    power = number.value.adjusted() - Decimal(re.sub(r"[^\d.]", "", number.text)).adjusted()
    return f"{number.text}e{power}" if power else number.text


def _fractions(latex: str) -> str:
    """`\\frac16`, `\\tfrac{1}{6}` and `1/6` written one way."""
    text = _SHORT_FRACTION.sub(
        lambda m: rf"\frac{{{m[1].strip('{}')}}}{{{m[2].strip('{}')}}}", latex
    )
    return _SLASH_FRACTION.sub(r"\\frac{\1}{\2}", text)


def _states(value: str, draft: str) -> bool:
    """The draft has this number, written the same way or as a rounding with at least two digits."""
    parts = [int(d) for d in re.findall(r"\d+", value)]
    if "frac" in value:
        if len(parts) != 2 or not parts[1]:
            return False
        ratio = Fraction(*parts)
        exact = Decimal(ratio.numerator) / Decimal(ratio.denominator)
    else:
        exact = Decimal(value.lstrip("-"))
        if re.search(rf"(?<![\d.]){re.escape(value.lstrip('-'))}(?!\d|\.\d)", draft):
            return True
    return any(
        len(n.value.as_tuple().digits) > 1 and _rounds_to(exact, r)
        for n in _numbers(draft)
        for r in _readings(n)
    )


_SIDE_CONDITION = re.compile(
    r"\\neq?(?![A-Za-z])"
)  # `m \neq 0`: where a result holds, not the result
# Tools that answer whether a statement holds: the equation they checked is a question, not a result to report.
_CHECKS = frozenset({"check_identity", "check_inequality", "check_equation_step"})


def unstated_result(draft: str, trace: Sequence[TraceStep]) -> str | None:
    """The last accepted result, when nothing of it is in the draft: not the formula, not its last side, and not
    a side that is a plain number (`P = \\frac{1}{6} \\approx 0.1667` is stated by either number)."""
    accepted = [t for t in _accepted(trace) if t.name not in _CHECKS]
    if not accepted or not accepted[-1].verified_latex:
        return None
    text = normalize(_fractions(draft))
    formulas = [
        f for f in accepted[-1].verified_latex if len(f) <= 200 and not _SIDE_CONDITION.search(f)
    ]
    if not formulas:
        return None
    for formula in formulas:
        if normalize(_fractions(formula)) in text:
            return None
        sides = [normalize(_fractions(side)).strip() for side in _SIDES.split(formula)]
        if sides[-1] in text:
            return None
        if any(_VALUE.fullmatch(side) and (side in text or _states(side, draft)) for side in sides):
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
    if leaves_the_choice(draft):
        found.append(
            "The draft ends by asking the user what to do next. If that stands in place of something they asked for, work "
            "it out now from what they have given and state the result."
        )
    return found[:MAX_FINDINGS]


def notice(found: Sequence[str], setup: str = "") -> str:
    """The fixed request of the second look, with what the server found and an independent reading of the question."""
    listed = "".join(f"\n- {f}" for f in found)
    return (
        "[Minerva] The user has not seen your draft yet. Compare it once with the user's message:\n"
        "1. Does it answer every part that was asked, for the quantity, units and conditions that were given? If your own "
        "working reached a simpler or more direct answer to the question than the draft gives, that is a gap: test it with a "
        "tool and give it. The quantity the user first asked about is never an extra topic: a tail, a bound or a step "
        "on the way to it does not stand in for it.\n"
        "2. Do the method and formula fit those conditions (dependence, replacement, which quantities are known, "
        "boundary and initial conditions, signs)?\n"
        "3. If the user stated a result, a step or a belief, does the draft say plainly whether it is right, and where it "
        "fails? A draft that gives the right numbers and is silent about it is not finished: add the verdict. Call it wrong only if a tool result or a complete derivation shows it.\n"
        "4. Was any count, sum or number worked out by hand? Then check it with a tool now.\n"
        "   A tool that evaluated a formula did not check that it is the right formula. For a formula you set up yourself, "
        "test the set-up too: probabilities must add up to 1, each term must have the right units or range, the data given "
        "must come back out of it, and it must agree with the one used earlier in this conversation.\n"
        "5. Compare every result the draft states with the tool results and with your own earlier working: is it the "
        "quantity asked for (not its square, its inverse or a shifted version), with the same sign, order of entries and "
        "convention, and can all its statements hold together?"
        + (f"\nFound by the server:{listed}" if found else "")
        + (
            "\nA separate reading of the question, made without the draft. It was not checked either:\n"
            f"<setup>\n{setup}\n</setup>\nWhere it and the draft differ, work out from the user's words which one is "
            "right, and test it with a tool or with the property it names."
            if setup
            else ""
        )
        + f"\nIf nothing is wrong, answer with the single word {KEEP}. If something needs checking, call the tool. "
        "If something is wrong, write the complete corrected reply for the user, without mentioning a draft or this "
        "check. Do not add solutions or topics the user did not ask for."
    )
