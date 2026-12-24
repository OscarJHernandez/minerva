"""Replies that say a result was checked when no tool in the conversation checked anything, or call a claimed value
true that a tool of the turn compared and did not confirm.

A closed word list over the reply's own prose (formulas are not read). The loop appends an evidence note to flagged replies.
The matched words are never logged (a count goes to `debug.unbacked_verification_claims`
and to `AgentCompleted`). A sentence counts once. A negation earlier in the same sentence ("not verified",
"could not be cross-checked", "without checking") means the reply is saying the opposite, so it is not counted.
General advice ("you can cross-check by ...", "a second method is to ...") claims nothing about this result either.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from fractions import Fraction
from itertools import pairwise
from typing import Any

from minerva_engine.notation.names import read_command_name
from minerva_engine.notation.transport import clean_transport, localize_symbols

from .segments import split_segments
from .stated_math import definitions, numeric_values, same_formula

_CLAIM = re.compile(
    r"""\b(?:
        verified
        | independent(?:ly)?\s+(?:second\s+)?(?:computation|computed|check(?:ed)?|verif\w+|calculat\w+|confirm\w+|derive[ds]?)
        | second\s+(?:independent\s+)?(?:computation|calculation|check|method)
        | cross-?\s?check(?:ed|s)?
        | double-?\s?check(?:ed|s)?
        | confirmed\s+(?:numerically|symbolically|independently)
        | (?:numerically|symbolically|independently)\s+(?:confirmed|verified|checked)
        | checked\s+(?:numerically|symbolically|independently)
        | (?:symbolic|numeric(?:al)?)\s+confirmation
    )\b""",
    re.IGNORECASE | re.VERBOSE,
)
_NEGATION = re.compile(
    r"\b(?:not|no|never|cannot|without|nothing|neither|nor|none|unable|fail(?:s|ed)?\s+to|hasn't|haven't|"
    r"wasn't|weren't|isn't|aren't|didn't|doesn't|don't|can't|couldn't|won't|yet\s+to)\b|n't\b",
    re.IGNORECASE,
)
_SENTENCE = re.compile(r"(?<=[.!?:;])\s+|\n+")


# Wording about a check that was not made, or not by the assistant: an infinitive, a possibility, a condition, an
# instruction, a definition or a question ("a second method is to ...", "you can cross-check", "once verified").
# Only the words between the cue and the check are read, so a later affirmative claim in the sentence still counts.
_FILLER = (
    r"(?:(?:be|been|have|get|also|then|always|first|still|just|often|only|now|simply|easily|use|try|apply|run|do|make|"
    r"perform|compare|check|it|them|by|with|via|through|a|an|the|some|any|your|result|answer|value|numerical|symbolic|"
    r"tool|good|simple|\w+ly)\s+){0,7}"
)
_START = r"^[\s*_#>\-\d.)]*(?:(?:and|or|then|next|finally|also|first|second|alternatively),?\s+)*"
_NOT_MADE = re.compile(
    rf"""(?:
        \b(?:to|can|could|may|might|should|would|must|will|shall|let's|let\s+us|how|if|whether|unless)\s+{_FILLER}
        | \b(?:once|until|before|when|whenever|after)\s+(?:it\s+is\s+|it's\s+|this\s+is\s+)?{_FILLER}
        | \b(?:if|whether|unless)\s+(?:\w+\s+){{1,3}}(?:is|are|was|were|has|have)\s+{_FILLER}
        | \byou(?:'ve|\s+have)?\s+{_FILLER}
        | \b(?:want|like|prefer|need)\s+{_FILLER}
        | {_START}(?:use|try|apply|run|do|perform|make|compare|check|get|look\s+for|ask\s+for)\s+{_FILLER}
        | {_START}if\b.*\b(?:is|are)\s+
    )$""",
    re.IGNORECASE | re.VERBOSE,
)
_ANY_VERIFIED = re.compile(rf"{_START}(?:an?|any|every|each)\s+(?:\w+\s+)?$", re.IGNORECASE)
_BARE_CHECK = re.compile(
    r"(?:cross|double)-?\s?check|independently\s+(?:check|verify|confirm|derive|calculate)",
    re.IGNORECASE,
)
_DETERMINER = re.compile(
    r"\b(?:an?|the|this|that|my|our|its|one|another|\w+al|quick|separate|further)[\s*_]+$",
    re.IGNORECASE,
)
_DEFINED = re.compile(
    r"^[\s*_]*(?:(?:is|are)\s+(?:to|an?|when|where|\w+ing)\b|(?:would|could|can|may|might)\s|means\b"
    r"|[,:][\s*_]*(?:$|\w+ing\b|(?:use|try|evaluate|compute|differentiate|integrate|substitute|plug|compare|pick|take|check)\b))",
    re.IGNORECASE,
)


def _claims_check(sentence: str) -> bool:
    """True if the sentence says that a check of a result was made."""
    if sentence.rstrip().rstrip("*_").endswith("?"):
        return False
    for match in _CLAIM.finditer(sentence):
        before, after = sentence[: match.start()], sentence[match.end() :]
        if _NEGATION.search(before):
            return False
        word = match.group(0).lower()
        if _NOT_MADE.search(before) or (word == "verified" and _ANY_VERIFIED.search(before)):
            continue
        if not word.endswith("ed") and _DEFINED.match(after):
            continue
        # The bare verb with no article in front is an instruction: "Cross-check it by differentiating".
        if _BARE_CHECK.fullmatch(word) and not _DETERMINER.search(before):
            continue
        return True
    return False


def count_claims(text: str) -> int:
    """Sentences of `text` that claim a check was made (negated ones and general advice excluded)."""
    return sum(_claims_check(sentence) for sentence in _SENTENCE.split(text))


def has_verified_result(
    trace: Iterable[Any], prior_evidence: Sequence[Mapping[str, Any]] = ()
) -> bool:
    """True if a tool result of this turn was accepted as verified, or an earlier turn left one."""
    for row in prior_evidence:
        record = row.get("evidence")
        if not isinstance(record, Mapping) or record.get("check") != "lookup":
            return True
    for step in trace:
        evidence = getattr(step, "evidence", None)
        if getattr(evidence, "check", None) == "lookup":
            continue
        if (
            getattr(step, "name", None) == "electromagnetism"
            and getattr(step, "arguments", {}).get("action") == "setup"
        ):
            continue
        if getattr(step, "status", None) == "ok" and evidence is not None and evidence.accepted:
            return True
    return False


_FRACTION_LATEX = re.compile(r"\\[dt]?frac\{(-?\d+)\}\{(\d+)\}")


def _digits(text: str) -> str:
    """`\\frac{69101}{125000}` and `69101 / 125000` as one spelling."""
    return re.sub(r"\s|\\[,;!]", "", _FRACTION_LATEX.sub(r"\1/\2", text))


def quotes_computed_number(texts: Iterable[str], trace: Iterable[Any]) -> bool:
    """True if the reply states a number that a tool of this turn gave for an input that was already a number.

    QA 2026-12-22 (n50): `simplify` answered `unchanged` with the exact value 69101/125000, the reply said so, and the note
    told the reader to distrust it. A call whose number is not in the reply backs nothing."""
    values = {_digits(v) for step in trace for v in getattr(step, "computed_number", None) or ()}
    if not values:
        return False
    prose = _digits("\n".join(texts))
    return any(re.search(rf"(?<![\d./]){re.escape(v)}(?![\d/]|\.\d)", prose) for v in values)


NOTE_LABEL = "**Verification note** — "
_COPIED_NOTE = re.compile(r"(?:^|\n)[ \t]*\*\*Verification note\*\*[^\n]*")


def without_copied_note(text: str) -> str:
    """The model's text without a verification note it wrote itself: the note is the server's statement about its checks."""
    return _COPIED_NOTE.sub("", text)


def unbacked_claims(
    texts: Iterable[str], trace: Iterable[Any], prior_evidence: Sequence[Mapping[str, Any]] = ()
) -> int:
    """How many sentences of the reply claim a check although no verified result exists in the conversation."""
    texts, trace = list(texts), list(trace)
    if has_verified_result(trace, prior_evidence) or quotes_computed_number(texts, trace):
        return 0
    return sum(count_claims(t) for t in texts)


_RELATION = re.compile(r"=|<|>|\\(?:le|ge|leq|geq|neq|ne|approx|equiv|sim|propto)\b")
_NOT_ESTABLISHED = ("unchecked", "contradicted")


def _is_condition(formula: str, before: str) -> bool:
    """A symbol given a plain number right after "for", "when" ... (or "at" that opens the sentence)."""
    match = _ASSIGNMENT.match(formula)
    return (
        match is not None
        and _SYMBOL.fullmatch(match[1]) is not None
        and isinstance(_value(match[2]), Fraction)
        and _WHERE.search(before) is not None
    )


# "the reparametrization $a = 1/\\lambda$, $b = 1/\\mu$", "let $h = R + d$": a name the reply introduces, not a result.
_INTRODUCES = re.compile(
    r"\b(?:let|define|defining|writing|re-?parametri[sz]ation|substitution|change of variables?)\s*:?\s*$",
    re.IGNORECASE,
)
_ALSO = re.compile(r"\s*(?:,|and|,\s*and)\s*")


def _definitions(segments: Sequence[Any]) -> set[int]:
    """The ids of `symbol = expression` formulas that follow a word that introduces a name, or that only a comma or
    "and" separates from such a formula. `a = 1/2` after "the tool found" is a claim and is not among them."""
    found: set[int] = set()
    chained = False
    for before, segment in pairwise(segments):
        if segment.type == "text":
            chained = chained and _ALSO.fullmatch(segment.value) is not None
            continue
        match = _ASSIGNMENT.match(segment.value)
        introduced = before.type == "text" and _INTRODUCES.search(before.value) is not None
        chained = (
            (introduced or chained)
            and match is not None
            and _SYMBOL.fullmatch(match[1]) is not None
        )
        if chained:
            found.add(id(segment))
    return found


def _sentences(segments: Iterable[Any]) -> Iterable[tuple[str, list[Any]]]:
    """A text block's sentences as (words, formulas): formulas are atoms, a sentence ends only in text. A formula
    that only states where the sentence holds (`_is_condition`) is left out."""
    words: list[str] = []
    formulas: list[Any] = []
    for segment in segments:
        if getattr(segment, "type", None) == "text":
            pieces = _SENTENCE.split(segment.value)
            words.append(pieces[0])
            for piece in pieces[1:]:
                yield "".join(words), formulas
                words, formulas = [piece], []
        elif not _is_condition(segment.value, "".join(words)):
            formulas.append(segment)
    yield "".join(words), formulas


_ASSIGNMENT = re.compile(r"^\s*([^=<>]+?)\s*=\s*([^=<>]+?)\s*[.,;]?\s*$")
# The arguments of a call that say where it was made, by tool: they are chosen, never a result.
_NAMED_PLACES = {"series": ("point",), "integrate": ("lower", "upper")}


# "at $R = 1$ that is your value", "verified for $x = 2$": the relation says where, it is not what was checked.
_WHERE = re.compile(r"(?:^\W*at|\b(?:for|when|with|if|where|setting|taking))\s+$", re.IGNORECASE)


_SYMBOL = re.compile(r"\\?[A-Za-z]+(?:_(?:\w|\{\w+\}))?")


def _name(text: str) -> str:
    text = text.strip()
    return read_command_name(text) or text


def _value(text: str) -> Fraction | str:
    """A plain number by its value (`0.5` is `1/2`), anything else as written."""
    text = re.sub(r"\s+", "", text)
    try:
        return Fraction(text)
    except (ValueError, ZeroDivisionError):
        return text


def _call_inputs(trace: Iterable[Any]) -> set[tuple[str, Fraction | str]]:
    """The `name = value` pairs an accepted call of this turn was made with: the point a series was expanded about
    (and the points its error was measured at), the bounds of an integral, the numbers put into an expression."""
    found: set[tuple[str, Fraction | str]] = set()
    for step in trace:
        evidence = getattr(step, "evidence", None)
        if getattr(step, "status", None) != "ok" or evidence is None or not evidence.accepted:
            continue
        arguments = step.arguments
        if step.name == "evaluate_numeric" and isinstance(arguments.get("values"), Mapping):
            found |= {(_name(str(k)), _value(str(v))) for k, v in arguments["values"].items()}
        if step.name == "evaluate_numeric" and isinstance(arguments.get("columns"), Mapping):
            found |= {
                (_name(str(k)), _value(str(v)))
                for k, column in arguments["columns"].items()
                if isinstance(column, (list, tuple))
                for v in column
            }
        variable = arguments.get("variable")
        if not isinstance(variable, str) or step.name not in _NAMED_PLACES:
            continue
        default = "0" if step.name == "series" else None
        for field in _NAMED_PLACES[step.name]:
            place = arguments.get(field, default)
            if place is not None:
                found.add((_name(variable), _value(str(place))))
        series = getattr(step, "series", None)
        centre = _value(str(arguments.get("point", "0")))
        if isinstance(series, Mapping) and isinstance(centre, Fraction):
            for distance in series.get("distances", ()):
                d = Fraction(str(distance))
                found |= {(_name(variable), centre + d), (_name(variable), centre - d)}
    return found


_SIGN = re.compile(
    r"^\s*([^=<>\\]+|\\[A-Za-z]+(?:_\S+)?)\s*(>|<|\\geq?|\\leq?|\\neq?)\s*0\s*[.,;]?\s*$"
)
_SIGNS = {
    ">": {"positive"},
    "<": {"negative"},
    "\\ge": {"positive", "nonnegative"},
    "\\le": {"negative", "nonpositive"},
    "\\ne": {"nonzero", "positive", "negative"},
}
_FUNCTION_OF = re.compile(r"^\s*[A-Za-z](?:_(?:\w|\{\w+\}))?\(\\?[A-Za-z]+\)\s*=\s*([^=<>]+)$")
_MIN_PART = 6  # a shorter right side (`x`, `2x`) is inside almost any formula


def _restates_input(formula: str, trace: Iterable[Any]) -> bool:
    """`\\lambda > 0` where an accepted call declared that sign, or `f(x) = E` where E stands
    verbatim in the expression an accepted call was given: what the computation started from, never its result."""
    accepted = [
        step.arguments
        for step in trace
        if getattr(step, "status", None) == "ok"
        and getattr(step, "evidence", None) is not None
        and step.evidence.accepted
    ]
    sign = _SIGN.match(formula)
    if sign is not None:
        name, wanted = _name(sign[1]), _SIGNS[re.sub("q$", "", sign[2])]
        for arguments in accepted:
            declared = arguments.get("assumptions")
            values = declared.get(name, []) if isinstance(declared, Mapping) else []
            if wanted & set([values] if isinstance(values, str) else values):
                return True
        return False
    defined = _FUNCTION_OF.match(formula)
    if defined is None:
        return False
    body = _compact(defined[1])
    return len(body) >= _MIN_PART and any(
        re.search(rf"(?<![\w^.]){re.escape(body)}(?![\w^])", _compact(text)) is not None
        for arguments in accepted
        for text in (arguments.get("latex"), arguments.get("expression"))
        if isinstance(text, str)
    )


# `\\dot s(0)`, `y'(0)`, `s(0)`: an unknown at a point, as a condition of a differential equation is written.
_AT = re.compile(
    r"^(?:\\(?P<dots>d{1,2})ot\{?\s*)?(?P<name>\\?[A-Za-z]+(?:_(?:\w|\{\w+\}))?)\}?(?P<primes>'*)"
    r"\((?P<at>[^()=]+)\)$"
)


def _condition(side: str) -> tuple[str, int, Fraction | str] | None:
    """The unknown, the order of the derivative and the point of `\\dot s(0)`, or None."""
    match = _AT.match(re.sub(r"\\left|\\right|\s+(?=\()", "", side.strip()))
    if match is None or (match["dots"] and match["primes"]):
        return None
    order = len(match["dots"] or "") + len(match["primes"])
    return _name(match["name"]), order, _value(match["at"])


def _side_value(text: str) -> Fraction | str:
    value = _value(text)
    return value if isinstance(value, Fraction) else _compact(value)


def _restates_problem(formula: str, trace: Iterable[Any]) -> bool:
    """An equation or a condition an accepted differential-equation call was given (`\\ddot n = -g\\cos\\theta`,
    `s(0) = n(0) = 0`): the problem that was solved, word for word, and not a result. A changed sign, value, point or
    order is not in it."""
    equations: set[str] = set()
    conditions: set[tuple[str, int, Fraction | str, Fraction | str]] = set()
    for step in trace:
        evidence = getattr(step, "evidence", None)
        if (
            step.name not in ("ode_solve_symbolic", "ode_solve_numerical")
            or getattr(step, "status", None) != "ok"
            or evidence is None
            or not evidence.accepted
        ):
            continue
        for equation in step.arguments.get("equations") or ():
            if isinstance(equation, str):
                equations.add(_undotted(equation))
        for c in step.arguments.get("conditions") or ():
            if isinstance(c, Mapping) and {"unknown", "value"} <= c.keys():
                try:
                    order = int(c.get("order", 0))
                except (TypeError, ValueError):
                    continue
                at, value = _value(str(c.get("at", "0"))), _side_value(str(c["value"]))
                conditions.add((_name(str(c["unknown"])), order, at, value))
    if _undotted(formula) in equations:
        return True
    *sides, last = formula.rstrip(" .,;").split("=")
    named = [_condition(side) for side in sides]
    return bool(named) and all(
        c is not None and (*c, _side_value(last)) in conditions for c in named
    )


def _undotted(equation: str) -> str:
    """One spelling of an equation of motion: `\\ddot{s}` and `\\ddot s` are the same."""
    return _compact(re.sub(r"\\(d{1,2}ot)\s*\{(\\?[A-Za-z]+)\}", r"\\\1 \2", equation))


def _is_call_input(formula: str, inputs: set[tuple[str, Fraction | str]]) -> bool:
    match = _ASSIGNMENT.match(formula)
    return match is not None and (_name(match[1]), _value(match[2])) in inputs


# A value the user presents as their own result ("I get $E = 42$", "is $c = 3$?") is a claim, not an input.
_OWN_RESULT = re.compile(
    r"\b(?:get|got|find|found|obtain(?:ed)?|calculated?|computed?|conclude|answer|result|claim|so|therefore|thus|"
    r"hence|gives?|gave|comes?\s+(?:out|to)|should|check|right|correct)\b|\?",
    re.IGNORECASE,
)


# "What is its power at $n = 7$?": in the user's own message an "at" anywhere names a place.
_GIVEN_AT = re.compile(_WHERE.pattern + r"|\bat\s+$", re.IGNORECASE)


_FUNCTION = re.compile(rf"({_SYMBOL.pattern})\s*(?:\(\s*{_SYMBOL.pattern}\s*\))?")


def _named_function(formula: str) -> tuple[str, str] | None:
    """`f(z) = 1+z` or `f = 1+z` as (name, right side as written): the argument is dropped, nothing else."""
    match = _ASSIGNMENT.match(formula)
    head = _FUNCTION.fullmatch(match[1]) if match is not None else None
    return (_name(head[1]), _compact(match[2])) if match is not None and head is not None else None


def _user_values(messages: Iterable[Iterable[Any]]) -> set[tuple[str, Fraction | str]]:
    """The `name = number` pairs the user's messages state as given: every one that follows "for", "with", "at" ...,
    and every other one in a sentence that neither asks nor reports a result of theirs."""
    found: set[tuple[str, Fraction | str]] = set()
    for segments in messages:
        words, conditional, between = "", False, ""
        pending: list[tuple[str, Fraction | str]] = []

        def close(sentence: str, pairs: list[tuple[str, Fraction | str]]) -> None:
            if _OWN_RESULT.search(sentence) is None:
                found.update(pairs)

        for segment in segments:
            if segment.type == "text":
                between = segment.value
                first, *rest = _SENTENCE.split(segment.value)
                words += first
                for piece in rest:
                    close(words, pending)
                    words, pending = piece, []
                continue
            # "for $f(z) = 1+z$, $r = 1$": the comma carries the "for" on
            conditional = _GIVEN_AT.search(words) is not None or (
                conditional and _ALSO.fullmatch(between) is not None
            )
            for part in re.split(r",|;|\\q?quad", segment.value):
                pair = _pair(part) or _named_function(part)
                if pair is not None:
                    (found.add if conditional else pending.append)(pair)
        close(words, pending)
    return found


def _pair(formula: str) -> tuple[str, Fraction | str] | None:
    """`symbol = plain number` as (name, value), or None."""
    match = _ASSIGNMENT.match(formula)
    if match is None or _SYMBOL.fullmatch(match[1]) is None:
        return None
    value = _value(match[2])
    return (_name(match[1]), value) if isinstance(value, Fraction) else None


# "for $t > 0$", "given $N = n$": where a statement holds or what it is conditioned on, not a result.
_CONDITION_LEAD = re.compile(
    r"(?:\b(?:for|when|with|if|where|given|on|assuming|provided|conditional on|conditioned on))\s+$",
    re.IGNORECASE,
)
_BARE_CONDITION = re.compile(
    rf"\s*{_SYMBOL.pattern}\s*(?:=\s*{_SYMBOL.pattern}|(?:<|>|\\[lg]eq?(?![A-Za-z])|\\neq?(?![A-Za-z]))\s*0)\s*[.,;]?\s*"
)


def _is_bare_condition(segments: Sequence[Any], index: int) -> bool:
    """A bare `symbol = symbol`, or the sign of a symbol, right after a word that makes it a condition."""
    if index == 0 or segments[index - 1].type != "text":
        return False
    return (
        _BARE_CONDITION.fullmatch(segments[index].value) is not None
        and _CONDITION_LEAD.search(segments[index - 1].value) is not None
    )


def stated_inputs(
    segments: Sequence[Any], user_messages: Iterable[Iterable[Any]], trace: Iterable[Any]
) -> set[int]:
    """The positions of `symbol = number` formulas that only repeat an input: a value the user gave, a value an
    accepted call was made with, a condition ("for $t > 0$", "given $N = n$"), and an equation or condition an accepted differential-equation call was given.
    Any other value of the same symbol, and any other equation, is not among them."""
    trace = list(trace)
    given = _user_values(user_messages) | _call_inputs(trace)
    return {
        index
        for index, segment in enumerate(segments)
        if segment.type != "text"
        and (
            _pair(segment.value) in given
            or _is_bare_condition(segments, index)
            or _restates_problem(segment.value, trace)
        )
    }


def _compact(latex: str) -> str:
    """One spelling of a formula for a comparison as text: `\\int_0^1 x^2\\,dx=\\frac12` is `\\int_{0}^{1}x^{2}dx=\\frac{1}{2}`."""
    text = re.sub(r"\\[,;:!]|\\left|\\right|\\mathrm|\s+", "", latex).rstrip(".,;")
    text = re.sub(r"\\[dt]frac", r"\\frac", text)
    text = re.sub(r"\\det\((\\?[A-Za-z]+)\)", r"\\det\1", text)  # `\det(M)` is `\det M`
    text = re.sub(r"\\frac([0-9A-Za-z])", r"\\frac{\1}", text)
    text = re.sub(r"(\\frac\{[^{}]*\})([0-9A-Za-z])", r"\1{\2}", text)
    return re.sub(r"([_^])([0-9A-Za-z]|\\[A-Za-z]+)", r"\1{\2}", text)


def _confirmed_values(trace: Iterable[Any]) -> set[str]:
    """`\\int_a^b f\\,dx = V` for each value V of the USER that `integrate` compared with quadrature and confirmed. The
    formula keeps its own mark (a claim check is not a closed form the tool found), but a sentence that says it was checked is right.
    The same holds for the one equation a `matrix_calculus` identity check was given and that held at every matrix tried."""
    found: set[str] = set()
    for step in trace:
        if step.name == "matrix_calculus" and step.arguments.get("action") == "identity":
            evidence, text = getattr(step, "evidence", None), step.arguments.get("latex")
            if (
                step.status == "ok"
                and evidence is not None
                and evidence.accepted
                and isinstance(text, str)
            ):
                found.add(_compact(text))
            continue
        if step.name != "integrate" or getattr(step, "claim_verdict", None) != "confirmed":
            continue
        a = step.arguments
        if a.get("kind") is None and all(
            isinstance(a.get(k), str) for k in ("latex", "variable", "lower", "upper", "target")
        ):
            found.add(
                _compact(
                    rf"\int_{{{a['lower']}}}^{{{a['upper']}}}{a['latex']}d{a['variable']}={a['target']}"
                )
            )
    return found


# `\frac{dz}{dr} = V` and `dz/dr = V`: a first derivative of a quantity named by one symbol.
_NAMED_DERIVATIVE = re.compile(
    rf"^\s*(?:\\[dt]?frac\{{d\s*{_SYMBOL.pattern}\}}\{{d\s*({_SYMBOL.pattern})\}}"
    rf"|d{_SYMBOL.pattern}\s*/\s*d\s*({_SYMBOL.pattern}))\s*=\s*([^=<>]+)$"
)
_PLAIN_RATIO = re.compile(r"^([^/+\-]+)/((?:\\[A-Za-z]+|[A-Za-z0-9])(?:_\{\w+\}|\^\{\w+\})?)$")


def _spelled(latex: str) -> str:
    """An angular velocity squared in Unicode (`ω²r/g`) and `\\frac{\\omega^{2} r}{g}` in one spelling, to compare as text."""
    text, _ = clean_transport(latex)
    text = _compact(localize_symbols(text, "latex")[0])
    ratio = _PLAIN_RATIO.match(text)
    return text if ratio is None else rf"\frac{{{ratio[1]}}}{{{ratio[2]}}}"


def _is_derivative_found(formula: str, trace: Iterable[Any]) -> bool:
    """`dz/dr = V` where a verified first derivative with respect to r of this turn is V as written. The reply gave the
    differentiated expression a name (z): the formula keeps its unchecked mark, but the check it speaks of was made."""
    named = _NAMED_DERIVATIVE.match(formula)
    if named is None:
        return False
    variable, value = _name(named[1] or named[2]), _spelled(named[3])
    for step in trace:
        record = getattr(step, "operation", None)
        if (
            isinstance(record, Mapping)
            and record.get("kind") == "derivative"
            and record.get("order", 1) == 1
            and _name(str(record.get("variable"))) == variable
            and _spelled(str(record.get("result_latex"))) == value
        ):
            return True
    return False


# What the formulas of a call are called in prose: the potential of `curve_motion` is V, a Lagrangian L.
_INPUT_NAMES = {
    ("curve_motion", "potential"): ("V", "U"),
    ("analyze_lagrangian", "lagrangian"): ("L",),
    ("analyze_lagrangian", "hamiltonian"): ("H",),
    ("integrate_motion", "lagrangian"): ("L",),
}
_NAMED = re.compile(rf"^\s*({_SYMBOL.pattern})\s*(?:\([^()=]*\))?\s*=\s*([^=<>]+?)\s*[.,;]?\s*$")


def _accepted(trace: Iterable[Any]) -> list[Any]:
    return [
        step
        for step in trace
        if getattr(step, "status", None) == "ok"
        and getattr(step, "evidence", None) is not None
        and step.evidence.accepted
    ]


def _named_inputs(step: Any) -> list[tuple[str, str]]:
    """The (name, formula) pairs a call was given: the potential, the coordinates of its curves and paths."""
    arguments = step.arguments
    found = [
        (name, arguments.get(field))
        for (tool, field), names in _INPUT_NAMES.items()
        if tool == step.name
        for name in names
    ]
    if step.name == "curve_motion":
        curves = [arguments, *(c for c in arguments.get("curves") or () if isinstance(c, Mapping))]
        found += [p for c in curves for p in (c.get("curve") or {}).items()]
    if step.name == "variation":
        paths = [p for p in arguments.get("paths") or () if isinstance(p, Mapping)]
        found += [p for path in paths for p in (path.get("analytic") or {}).items()]
    return [(_name(str(n)), text) for n, text in found if isinstance(text, str)]


def _is_named_input(formula: str, trace: Iterable[Any]) -> bool:
    """`V = 9.81\\,y` where an accepted call was given that potential: what the tool started from. The name must be the
    one of that argument and the right side the same formula, with the numbers of the call put in."""
    named = _NAMED.match(formula)
    return named is not None and any(
        name == _name(named[1])
        and same_formula(named[2], text, numeric_values(step.arguments.get("values") or {}))
        for step in _accepted(trace)
        for name, text in _named_inputs(step)
    )


_MOTION = re.compile(
    rf"^\s*(?:\\(?P<dots>d{{1,2}})ot\s*(?:\{{\s*(?P<braced>{_SYMBOL.pattern})\s*\}}|(?P<bare>{_SYMBOL.pattern}))"
    rf"|(?P<primed>{_SYMBOL.pattern})(?P<primes>'{{1,2}}))\s*(?:\(\s*\\?[A-Za-z]+\s*\))?\s*=\s*(?P<value>[^=<>]+?)"
    r"\s*[.,;]?\s*$"
)


def _is_path_derivative(
    formula: str, trace: Iterable[Any], paths: Sequence[tuple[str, str]]
) -> bool:
    """`\\ddot{x} = -g` where verified `differentiate` calls of this turn give the second derivative of the path the
    conversation calls x (one call of order 2, or two in a row), and it is -g. The formula keeps its unchecked mark."""
    match = _MOTION.match(formula)
    if match is None:
        return False
    order = len(match["dots"] or match["primes"])
    name = _name(match["braced"] or match["bare"] or match["primed"])
    records = [
        r
        for step in trace
        if isinstance(r := getattr(step, "operation", None), Mapping)
        and r.get("kind") == "derivative"
        and (match["dots"] is None or r.get("variable") in ("t", "tau"))
    ]
    # (order reached, value) of every path of that name, followed through the verified derivatives
    reached = [(0, text) for n, text in paths if _name(n) == name]
    for (
        done,
        text,
    ) in reached:  # grows while it is read; each step raises the order, which is at most 2
        for r in records:
            after = done + int(r.get("order", 1))
            if after <= order and same_formula(text, str(r.get("expression_latex"))):
                reached.append((after, str(r.get("result_latex"))))
    return any(done == order and same_formula(match["value"], text) for done, text in reached)


def _paths(
    blocks: Iterable[Any], trace: Iterable[Any], user_messages: Iterable[Iterable[Any]]
) -> list[tuple[str, str]]:
    """Every (name, formula) the user, the reply or an accepted call gives: `x(t) = v t - g t^2/2`."""
    replies = [b.segments for b in blocks if getattr(b, "kind", None) == "text"]
    texts = [
        "".join(s.value if s.type == "text" else f"${s.value}$" for s in segments)
        for segments in (*user_messages, *replies)
    ]
    return definitions(texts) + [p for step in _accepted(trace) for p in _named_inputs(step)]


# `$\\propto r^D$` after a word ("a size $\\propto r^D$"): half a relation, which says nothing a tool could check.
_FRAGMENT = re.compile(r"\s*(?:=|≈|\\(?:propto|sim|approx)(?![A-Za-z]))")


def unchecked_claimed_formulas(
    blocks: Iterable[Any],
    trace: Iterable[Any],
    prior_evidence: Sequence[Mapping[str, Any]] = (),
    user_messages: Iterable[Iterable[Any]] = (),
) -> list[list[str]]:
    """The unchecked (or contradicted) relations of each sentence that claims a check was made, although verified
    results exist (without any, `unbacked_claims` already counts the sentence). QA 2026-12-16: the tool verified f,
    the reply said "simplifies, with symbolic confirmation, to" the negative of f. The formula is marked unchecked; the
    sentence around it still lends it the tool's authority. The loop names these formulas in a note under the reply.
    A formula that only repeats an input of an accepted call (`\\theta = 0`, the point it expanded about),
    a value the user gave (`user_messages`, split into segments) or a name the reply introduces claims no result."""
    trace = list(trace)
    if not has_verified_result(trace, prior_evidence):
        return []
    blocks, user_messages = list(blocks), [list(m) for m in user_messages]
    inputs, confirmed = _call_inputs(trace), _confirmed_values(trace)
    given = _user_values(user_messages)
    paths = _paths(blocks, trace, user_messages)
    found: list[list[str]] = []
    for block in blocks:
        if getattr(block, "kind", None) != "text":
            continue
        defined = _definitions(block.segments)
        for words, formulas in _sentences(block.segments):
            if not _claims_check(words):
                continue
            named = [
                f.value
                for f in formulas
                if getattr(f, "status", None) in _NOT_ESTABLISHED
                and _RELATION.search(f.value)
                and not _FRAGMENT.match(f.value)
                and id(f) not in defined
                and _pair(f.value) not in given
                and _named_function(f.value) not in given
                and not _is_call_input(f.value, inputs)
                and not _restates_input(f.value, trace)
                and not _restates_problem(f.value, trace)
                and not _is_derivative_found(f.value, trace)
                and not _is_named_input(f.value, trace)
                and not _is_path_derivative(f.value, trace, paths)
                and _compact(f.value) not in confirmed
            ]
            if named:
                found.append(named)
    return found


def unchecked_formula_claims(
    blocks: Iterable[Any], trace: Iterable[Any], prior_evidence: Sequence[Mapping[str, Any]] = ()
) -> int:
    """How many sentences `unchecked_claimed_formulas` finds."""
    return len(unchecked_claimed_formulas(blocks, trace, prior_evidence))


MAX_NAMED_FORMULAS = 3


def unchecked_note(formulas: Iterable[Sequence[str]]) -> str:
    """The note that says exactly which formulas no tool checked. The rest of the reply is not put in doubt."""
    spelled = [f.strip().rstrip(".,;") for sentence in formulas for f in sentence]
    names = list({_compact(f): f for f in reversed(spelled)}.values())[
        ::-1
    ]  # `c = 6/5` and `c=6/5` once
    if len(names) > MAX_NAMED_FORMULAS or any("\n" in n or "$" in n for n in names):
        return "The text mentions a check next to formulas that no tool checked as written. They are marked unchecked above."
    listed = " and ".join(f"${n}$" for n in names)
    return f"The text mentions a check next to {listed}, which no tool checked as written."


# What a reply says when it calls a claimed value true (QA after PR 310: "The claim holds." after `integrate` said the
# user's value could NOT be compared). Read only in a sentence that also names what is claimed, so "the series
# converges" or "this holds for x > 0" in passing is not counted.
_AFFIRM = re.compile(
    r"""\b(?:
        holds
        | is\s+(?:correct|right|true|valid|confirmed|verified|exact)
        | checks?\s+out
        | (?:is\s+|was\s+|been\s+)?(?:confirmed|verified)
        | agrees?
    )\b""",
    re.IGNORECASE | re.VERBOSE,
)
_SUBJECT = re.compile(
    r"\b(?:claims?|claimed|values?|identity|identities|statement|equality|equation|answer|formula|result)\b",
    re.IGNORECASE,
)
_VERDICTS = ("confirmed", "differs", "not_confirmed")


def count_affirmations(text: str) -> int:
    """Sentences of `text` that call a claimed value true (negated ones excluded)."""
    count = 0
    for sentence in _SENTENCE.split(text):
        match = _AFFIRM.search(sentence)
        if match and _SUBJECT.search(sentence) and not _NEGATION.search(sentence[: match.start()]):
            count += 1
    return count


def uncompared_claims(texts: Iterable[str], trace: Iterable[Any]) -> int:
    """Sentences that call the user's claimed value true although a tool of this turn compared it and none confirmed
    it (`differs` or `not_confirmed`). Other verified results do not back it: only the comparison of that value can."""
    verdicts = [getattr(step, "claim_verdict", None) for step in trace]
    verdicts = [v for v in verdicts if v in _VERDICTS]
    if not verdicts or "confirmed" in verdicts:
        return 0
    return sum(count_affirmations(t) for t in texts)


# A gamma-matrix identity the user states (QA 2026-12-16: a correct four-dimensional identity of theirs was called
# "not right" after a `contract` in d dimensions, never checked with `equivalent`). The user's own message only.
_GAMMA_EQUATION = re.compile(r"\\gamma|\\slashed|\\not\s*p", re.IGNORECASE)
_WRONG = re.compile(
    r"""\b(?:
        (?:is|are|was)\s+(?:not|n't)\s+(?:right|correct|true|valid|an\s+identity)
        | (?:isn't|aren't|wasn't)\s+(?:right|correct|true|valid|an\s+identity)
        | not\s+(?:right|correct|valid)
        | incorrect | wrong | false | mistaken
        | (?:does|do|did)\s+not\s+hold | (?:doesn't|don't|didn't)\s+hold
        | no,\s+(?:that|this|it)\b
    )""",
    re.IGNORECASE | re.VERBOSE,
)
GAMMA_VERDICT_TOOL_NOTE = (
    "note: this is a result in the dimension of this call; a d-dimensional `contract` or `trace` does not refute a "
    "statement the user made in four dimensions. Before telling the user their gamma identity is wrong, run "
    "`equivalent` on their exact statement in their dimension."
)


def states_gamma_equation(text: str) -> bool:
    """True if the user's message writes a gamma-matrix equation (a gamma and an `=`)."""
    return "=" in text and _GAMMA_EQUATION.search(text) is not None


def count_wrong_verdicts(text: str) -> int:
    """Sentences of `text` that tell the user they are wrong (a closed word list; a negation just before a bare
    "wrong", "incorrect" or "false" turns it round: "not wrong", "isn't incorrect")."""
    count = 0
    for sentence in _SENTENCE.split(text):
        match = _WRONG.search(sentence)
        if not match:
            continue
        word = match.group(0).lower()
        if word in ("incorrect", "wrong", "false", "mistaken") and _NEGATION.search(
            sentence[: match.start()]
        ):
            continue
        count += 1
    return count


# "at $q = 2$", "for example, $q = 2$": a value chosen to look at a special case, not a replacement of the user's formula.
_CHOSEN_VALUE = re.compile(
    r"\b(?:at|for|when|where|if|with|take|taking|set|setting|put|try|case|say|example|e\.g\.)[\s,:(]*\Z",
    re.IGNORECASE,
)
_PLAIN_NUMBER = re.compile(r"-?\d+(?:\.\d+)?[.,;]?\Z")


def unchecked_replacements(user_text: str, blocks: Iterable[Any]) -> list[str]:
    """Formulas the reply puts in place of one the user stated (the same left side, another right side) that no tool
    checked, in a reply that tells the user they are wrong. QA 2026-12-22 (b09): a correct variance was called wrong
    and replaced by an unchecked, false one. The loop names them in the note under the reply."""
    stated: dict[str, set[str]] = {}
    for segment in split_segments(user_text, set()):
        match = None if segment.type == "text" else _ASSIGNMENT.match(segment.value)
        if match:
            stated.setdefault(_compact(match.group(1)), set()).add(_compact(match.group(2)))
    segments = [s for b in blocks if getattr(b, "kind", None) == "text" for s in b.segments]
    if not stated or not count_wrong_verdicts(
        "".join(s.value if s.type == "text" else " " for s in segments)
    ):
        return []
    found = []
    before = ""
    for segment in segments:
        said, before = before, segment.value if segment.type == "text" else ""
        if segment.type == "text" or segment.status not in _NOT_ESTABLISHED:
            continue
        match = _ASSIGNMENT.match(segment.value)
        if match and _PLAIN_NUMBER.match(match.group(2).strip()) and _CHOSEN_VALUE.search(said):
            continue
        rights = stated.get(_compact(match.group(1))) if match else None
        if match and rights and _compact(match.group(2)) not in rights:
            found.append(segment.value.strip().rstrip(".,;"))
    return list(dict.fromkeys(found))


def replacement_note(formulas: Sequence[str]) -> str:
    """What the note under the reply says about `unchecked_replacements`."""
    named = [f for f in formulas if "\n" not in f and "$" not in f][:MAX_NAMED_FORMULAS]
    listed = " and ".join(f"${f}$" for f in named) or "the formula it puts in place of yours"
    return (
        f"The text says your formula is wrong, but no tool checked {listed} as written. "
        "Your own formula may still be right."
    )


def uncompared_gamma_verdicts(user_text: str, texts: Iterable[str], trace: Iterable[Any]) -> int:
    """Sentences that tell the user their gamma-matrix identity is wrong although no `dirac_algebra` call of this turn
    compared that statement (`equivalent`) or a bilinear identity (`bilinear`). The loop flags this separately from the formula mark."""
    if not states_gamma_equation(user_text):
        return 0
    for step in trace:
        arguments = getattr(step, "arguments", None) or {}
        if (
            getattr(step, "name", None) == "dirac_algebra"
            and arguments.get("action") in ("equivalent", "bilinear", "bilinear_decompose")
            and getattr(step, "status", None) in ("ok", "not_verified")
        ):
            return 0
    return sum(count_wrong_verdicts(t) for t in texts)
