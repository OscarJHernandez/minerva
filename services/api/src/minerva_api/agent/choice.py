"""Did the user say which method to use, or hand the numbers over? (Ask unless they did.)

`ode_analyze` lists the methods that apply. A message that is only an equation, or "solve this", names
none: the assistant then lists them and asks, instead of running the first. The reading is a fixed set of
words about the user's own message; it never reads the model's text, and a doubt means "not named" (the
assistant asks), which costs one question and never a wrong answer.

An initial-value problem to solve needs no menu either: its answer is one function, so the closed form is
tried first and the other methods are mentioned. A textbook way to the closed form (separation of variables, a
Laplace transform) opens the closed form too, and nothing else (`asks_for_the_closed_form`).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from fractions import Fraction

_METHOD_WORDS = re.compile(
    r"\bclosed[- ]form\b|\bexact(?:ly)?\b|\banalytic(?:al(?:ly)?)?\b|\bsymbolic(?:ally)?\b|"
    r"\bgeneral solution\b|\bnumeric(?:al(?:ly)?)?\b|\brunge\b|\bsimulat\w+|\bpower series\b|"
    r"\btaylor\b|\bseries (?:solution|expansion)\b|\bperturb\w*|\bpoincar\w*|\blindstedt\b|"
    r"\bsmall parameter\b|\bphase (?:plane|portrait)\b|\bequilibri\w*|\bstability\b|\bstable\b|"
    r"\bfixed points?\b",
    re.IGNORECASE,
)
# The textbook ways to a closed form: each of them asks for the formula itself, never for a numerical run or a series.
_TEXTBOOK_WORDS = re.compile(
    r"\bseparat\w+\s+(?:of\s+)?(?:the\s+)?variables\b|\bseparable\b|\bintegrating\s+factors?\b|"
    r"\blaplace(?:\s+transforms?)?\b(?!'?s?\s+equation)|\bvariation\s+of\s+(?:the\s+)?(?:parameters?|constants?)\b|"
    r"\b(?:method\s+of\s+)?undetermined\s+coefficients\b|\bcharacteristic\s+(?:equation|polynomial)\b|"
    r"\breduction\s+of\s+order\b|\bmatrix\s+exponential\b",
    re.IGNORECASE,
)
_SENTENCE_END = re.compile(r"(?<=[.?!])\s+|\n+")
# "Do not use an integrating factor", "without separating variables", "anything but Laplace".
_NEGATED = re.compile(
    r"\b(?:not|never|without|avoid\w*|cannot|\w+n['\u2019]t|instead\s+of|rather\s+than|(?:anything|everything)\s+but|except)\b"
    r"[^,;:]*$",
    re.IGNORECASE,
)
# "Is it separable or linear?", "Does an integrating factor exist?" ask about the equation. "Can you solve it with
# an integrating factor?" and "What does the characteristic equation give?" ask for the method.
_CLASSIFYING = re.compile(
    r"^\W*(?:and\s+|so\s+|but\s+)?(?:is|are|was|does|do|why|when)\b.*\?\s*$", re.I | re.S
)
# "Derive $q(t)$", "find $y(x)$": what is asked for is the function itself, which is the closed form.
# "Solve $y' = y$" still names none.
_ASKS_FOR_FUNCTION = re.compile(
    r"\b(?:derive|find|determine|obtain|compute|work\s+out)\s+(?:an?\s+expression\s+for\s+|the\s+function\s+)?"
    r"\$?\s*\\?[A-Za-z]+(?:_(?:\w|\{\w+\}))?\s*\(\s*\\?[A-Za-z]+\s*\)\s*\$?(?=\s*(?:[.,;:?!]|$|\b(?:for|when|if|given|from|with|as|where|and)\b))",
    re.IGNORECASE,
)
# A reply to the assistant's list of methods: "the first one", "2", "option 3", "the last".
_REPLY_WORDS = re.compile(
    r"^\s*(?:option\s*|method\s*|number\s*|no\.?\s*|#)?[1-9]\s*[.)]?\s*$|"
    r"\b(?:first|second|third|fourth|fifth|1st|2nd|3rd|4th|5th|last)\b(?:\s+(?:one|option|method))?|"
    r"\b(?:option|method|number)\s*[1-9]\b",
    re.IGNORECASE,
)


# "Solve ... with $y(0) = 1$": a value of the unknown, or of one of its derivatives, at a point.
_INITIAL_VALUE = re.compile(
    # A whole name, so that the end of `sin(0) =` is not an unknown `n`.
    r"(?<![A-Za-z\\])(?:\\(?:dot|ddot)\s*(?:\{\s*\\?[A-Za-z]+\s*\}|\\?[A-Za-z]+)|"
    r"\\?(?!(?:a|arc)?(?:sin|cos|tan|cot|sec|csc)h?(?![A-Za-z])|(?:exp|ln|log|sqrt|erf|sgn)(?![A-Za-z]))[A-Za-z]+)(?:_(?:\w|\{\w+\}))?"
    r"\s*(?:'{1,4}|\^\s*\{?\s*(?:\\prime\s*)+\}?|\^\s*\{\s*\(\d\)\s*\})?"
    r"\s*(?:\\left\s*)?\(\s*(?:-?\s*\d+(?:\.\d+)?|t_\{?0\}?|x_\{?0\}?)\s*(?:\\right\s*)?\)\s*="
)
_SOLVE = re.compile(
    r"\b(?:solve|solving|solution|find|determine|derive|obtain|compute|calculate|work\s+out)\b",
    re.I,
)
_ABOUT_METHODS = re.compile(
    r"\b(?:which|what)\b[^.?!]*\b(?:methods?|approach(?:es)?|techniques?|ways?)\b|\bhow\s+(?:can|could|should|would|do)\b|"
    # Whether there is a solution, or only one, is another question than what it is.
    r"\b(?:unique(?:ness)?|exist(?:s|ence)?)\b|\b(?:have|has|having)\s+(?:an?\s+|any\s+|more\s+than\s+one\s+)?solutions?\b",
    re.I,
)


def _names_a_textbook_way(text: str) -> bool:
    """The user chose a textbook way to the closed form: not one they rule out or only ask about."""
    if _ABOUT_METHODS.search(text):
        return False
    for sentence in _SENTENCE_END.split(text):
        if _CLASSIFYING.search(sentence):
            continue
        for match in _TEXTBOOK_WORDS.finditer(sentence):
            if not _NEGATED.search(sentence[: match.start()]):
                return True
    return False


def asks_for_the_closed_form(text: str) -> bool:
    """True if the closed form may run without a menu, and only that: an initial-value problem to solve (the
    message asks to solve or find, and states a value of the unknown at a point), or a textbook way to it."""
    return _names_a_textbook_way(text) or bool(
        _SOLVE.search(text) and _INITIAL_VALUE.search(text) and not _ABOUT_METHODS.search(text)
    )


def names_a_method(text: str, *, replying: bool = False) -> bool:
    """True if the user's message names a solution method; with `replying` (the assistant has just
    listed methods) a pick by position also counts."""
    if _METHOD_WORDS.search(text) or _ASKS_FOR_FUNCTION.search(text):
        return True
    return replying and bool(_REPLY_WORDS.search(text))


# --- numbers for a numerical run ---------------------------------------------------------------------
# Initial values, parameter values and the end of the interval are the user's. The one exception is a
# user who says, in words, that the assistant should choose: then the assistant may, and the result says
# so. The phrases are strict (a doubt means "not delegated": the assistant asks) and only a *user*
# message counts.
_DELEGATION = re.compile(
    r"\b(?:you|minerva)\s+(?:can\s+|may\s+|should\s+|please\s+)?(?:choose|pick|decide|select|set)\b|"
    r"\b(?:choose|pick|select)\s+(?:some(?:thing|\s+\w+){0,2}|any(?:thing)?|whatever|reasonable|sensible|"
    r"sane|typical|default|good|suitable|the\s+values|them|these|values|numbers)\b|"
    r"\b(?:something|anything|whatever|values|numbers)\s+(?:that(?:'s|\s+is)\s+)?"
    r"(?:reasonable|sensible|sane|typical|suitable)\b|"
    r"\b(?:use|go\s+with)\s+(?:your|the|those|these)\s+(?:own\s+)?(?:example|suggest\w*|values|numbers|defaults?|"
    r"parameters|settings)\b|\bwhatever\s+(?:you|works|is\s+fine)\b|\bup\s+to\s+you\b",
    re.IGNORECASE,
)
# A question about what would be reasonable is not a hand-over.
_QUESTION = re.compile(
    r"\b(?:which|what|how)\b[^.?!]*\b(?:reasonable|sensible|values|numbers)\b[^.?!]*\?", re.I
)
_NUMBER = re.compile(
    r"(?<![A-Za-z0-9_.^])[-+]?(?:\d+\s*/\s*\d+|\d+\.?\d*(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?)"
)
# The unbraced bounds of `\int_0^1`: numbers the user wrote, unlike the digit of a name such as `x_0`.
_BOUNDS = re.compile(
    r"\\(?:i?int|sum|prod)(?:\\limits)?\s*_(?:(\d)|\{[^{}]*\}|[A-Za-z])\s*(?:\^(\d))?"
)
DELEGATION_WINDOW = 3  # the message that delegates and the two after it ("try again", Retry)


def delegates_numbers(text: str) -> bool:
    """True if a user message hands the choice of numbers to the assistant."""
    if _QUESTION.search(text):
        return False
    return bool(_DELEGATION.search(text))


def numbers_in(text: str) -> list[float]:
    """The numbers written in a text (`0.5`, `1e-3`, `3/4`); a digit inside a name (`y1`, `r_0`) is not one."""
    out: list[float] = []
    for match in _NUMBER.finditer(text):
        token = match.group().replace(" ", "")
        try:
            out.append(float(Fraction(token)) if "/" in token else float(token))
        except (ValueError, ZeroDivisionError):
            continue
    out.extend(float(b) for match in _BOUNDS.finditer(text) for b in match.groups() if b)
    return out


def delegation_active(user_messages: Sequence[str]) -> bool:
    """Whether the user handed the numbers over in one of the last few messages and has not since given
    numbers of their own. Oldest message first."""
    recent = list(user_messages)[-DELEGATION_WINDOW:]
    for index in range(len(recent) - 1, -1, -1):
        if delegates_numbers(recent[index]):
            return not any(numbers_in(later) for later in recent[index + 1 :])
    return False
