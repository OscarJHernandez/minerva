"""What the user asked for, and how much of an exploration problem may be shown (server-enforced).

Minerva is an instrument for exploring mathematics, not a solver. A request is one of five kinds (plus
`other`), and the exploration problem collection (`minerva_knowledge.problems`) is shown accordingly: the
statement on request, one hint at a time only when the user asks for a hint, the solution only when the
user explicitly asks for it. The language model has no argument that raises a hint level or reveals a
solution: the SERVER reads the user's latest message (this module, closed word lists, never a model) and
counts what was already delivered from the stored cards of the conversation.

A doubt means "not asked": the assistant then offers it in words, which costs one message and never a
spoiled problem. Negations count ("don't give me the solution", "I want to solve it myself", "no hints
please"): a phrase is read per clause, and a negator before it in its clause cancels it.

The disclosure guard (`violated_markers`) checks the model's reply against the problem's disclosure
markers allowed at the state the conversation has reached. It returns a count only: the matched text is
never kept, logged or traced.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from minerva_knowledge.problems import find_problem, resolve_named

RequestKind = Literal["explore", "verify", "compute", "hint", "solve", "other"]

PROBLEM_CARD = "problem"  # the card type of the `classic_problem` tool
# Reading the user's message: clauses, and the words that cancel a request inside one.
_CLAUSE_SPLIT = re.compile(
    r"[.;:!?\n]+|,|\s+(?:but|however|though|although|then|while)\s+", re.IGNORECASE
)
_NEG_BEFORE = re.compile(
    r"\b(?:don'?t|do\s+not|dont|doesn'?t|does\s+not|didn'?t|won'?t|shouldn'?t|never|no|not|without|"
    r"neither|nor|avoid|spare\s+me|hold\s+off|rather\s+than|instead\s+of|before|until|skip|stop|"
    r"no\s+need)\b",
    re.IGNORECASE,
)
_NEG_ANYWHERE = re.compile(
    r"\bmyself\b|\bon\s+my\s+own\b|\bby\s+myself\b|\bno\s+spoilers?\b|\bwithout\s+(?:any\s+)?help\b",
    re.IGNORECASE,
)
_FIRST_PERSON_DOING = re.compile(
    r"\b(?:i|we|let\s+me|let\s+us|let'?s)\b(?!.*\byou\b)", re.IGNORECASE
)


def _clauses(text: str) -> list[str]:
    return [c for c in _CLAUSE_SPLIT.split(text) if c and c.strip()]


def _positive(
    text: str,
    pattern: re.Pattern[str],
    *,
    skip: re.Pattern[str] | None = None,
    first_person_guard: bool = False,
) -> bool:
    """True if `pattern` matches in some clause of `text` that no negator cancels."""
    for clause in _clauses(text):
        if _NEG_ANYWHERE.search(clause):
            continue
        for match in pattern.finditer(clause):
            before = clause[: match.start()]
            if _NEG_BEFORE.search(before):
                continue
            if first_person_guard and _FIRST_PERSON_DOING.search(before):
                continue
            if skip is not None and skip.search(match.group(0)):
                continue
            return True
    return False


# --- the five kinds ---------------------------------------------------------------------------------------
# A noun that names "the solution of this problem". Not "the solution set of x^2 = 1", "the answer to 2+2",
# "my solution", "the solution I found": those are about mathematics the user is doing, not a reveal request.
_ADJ = (
    r"(?:(?:full|complete|whole|final|worked|actual|correct|known|entire|exact|explicit|real)\s+)*"
)
_NOT_A_COMPUTATION = (
    r"(?!\s*(?:set\b|space\b|manifold\b|curves?\s+of\b|branch\b|vector\b|"
    r"(?:of|to|for)\s+(?:the\s+|an?\s+)?(?:equation|ode|pde|system|inequality|recurrence|polynomial|"
    r"quadratic|cubic|integral|\$|\\|[a-z0-9]\s*[=^(+\-*/<>])))"
    r"(?!\s+(?:i|we|you|that\s+i)\s+(?:found|got|wrote|have|had|came|derived|made|gave|tried|proposed|obtained))"
)
_GAP = r"(?:(?!\b(?:hint|without|spoil\w*|not|don'?t|no|nothing|instead)\b)[^.;:!?,]){0,30}?"
_DEMAND = (
    r"(?:show|give|tell|reveal|provide|present|write(?:\s+out)?|state|display|see|have|get|want|need|"
    r"like|share|send|explain|walk\s+me\s+through|go\s+through|just|only|simply|now|finally|"
    r"what(?:'s|\s+is|\s+are)|which)"
)
_POSSESSIVE = re.compile(
    r"\b(?:my|your|our|his|her|their)\s+(?:\w+\s+)?(?:solutions?|answers?)\b", re.I
)
_SOLUTION = re.compile(
    rf"\b{_DEMAND}\b{_GAP}\b(?:the|a|an|its|that|this)?\s*{_ADJ}(?:solutions?|answers?)\b{_NOT_A_COMPUTATION}"
    r"|^\s*(?:the\s+)?(?:full\s+|complete\s+)?(?:solutions?|answers?)\s*(?:please|now)?\s*$",
    re.IGNORECASE,
)
# The answer itself, asked for without the word "solution": "give me the closed-form equation of the quickest
# curve", "what is the optimal curve?", "which curve is the fastest?". Only the extremal object of the problem
# (a curve, path, shape or surface qualified as the optimal one) counts: "write the equation of motion" or "the
# equation of the curve I found" do not.
_OPTIMAL = (
    r"(?:quickest|fastest|optimal|optimum|best|minimi[sz]ing|maximi[sz]ing|extremal|stationary|"
    r"least[- ]time|shortest|required|sought|unknown|tautochron\w*|brachistochron\w*)"
)
_OBJECT = r"(?:curves?|paths?|shapes?|surfaces?|trajector(?:y|ies)|orbits?|profiles?|rays?)"
_ANSWER_OBJECT = re.compile(
    rf"\b{_DEMAND}\b{_GAP}\b(?:closed[- ]form|explicit|exact|elementary|actual)\s+"
    rf"(?:(?:equation|expression|formula|form|description|parametri[sz]ation)\s+(?:of|for)\s+)?"
    rf"(?:the\s+)?{_OPTIMAL}?\s*{_OBJECT}\b"
    rf"|\b(?:derive|find|determine|compute|obtain|work\s+out)\s+(?:me\s+)?(?:the\s+)?{_OPTIMAL}\s+{_OBJECT}\b"
    rf"|\b(?:what|which)\s+(?:is|are|'s)\s+the\s+{_OPTIMAL}\s+{_OBJECT}\b"
    rf"|\bwhich\s+{_OBJECT}\s+(?:is|are)\s+(?:the\s+)?{_OPTIMAL}\b"
    rf"|\b{_DEMAND}\b{_GAP}\bthe\s+{_OPTIMAL}\s+{_OBJECT}\s+(?:itself|explicitly|in\s+closed\s+form)\b",
    re.IGNORECASE,
)
# "What shape does it take?" asks for the answer too, unless the message also asks for a hint.
_ANSWER_QUESTION = re.compile(
    rf"\b(?:what|which)\s+{_OBJECT}\s+(?:does|do|will|would)\s+[^.?!,;]{{1,60}}?\s"
    r"(?:take|form|adopt|settle|follow)\b",
    re.IGNORECASE,
)
# Doing the solving for the user. "I will solve it myself" and "let me solve it" are the user's own work.
_SOLVE_VERB = re.compile(
    r"\bsolve\s+(?:it|this|that|them|everything|the\s+(?:whole\s+)?(?:problem|exercise|question|puzzle))"
    r"\b|\bwork\s+(?:it|this|that)\s+out\s+for\s+me\b",
    re.IGNORECASE,
)
_HINT = re.compile(
    r"\bhints?\b|\bnudge\b|\bclues?\b|\bpointers?\b|\bpoint\s+me\b|\btips?\b|\bstuck\b|"
    r"\bwhere\s+(?:do|should|would|can)\s+i\s+(?:start|begin)\b|"
    r"\bhow\s+(?:do|should|would|can|could)\s+i\s+(?:start|begin|approach|tackle|attack|go\s+about|solve)\b|"
    r"\bwhat\s+should\s+i\s+(?:try|do\s+first|look\s+at|consider)\b|\bsmall\s+(?:push|help)\b|"
    r"\bbit\s+of\s+help\b|\bfirst\s+step\b|\bhelp\s+me\s+(?:get\s+started|start)\b",
    re.IGNORECASE,
)
_VERIFY = re.compile(
    r"\b(?:check|verify|validate|confirm|review|proofread|sanity[- ]check)\b|"
    r"\bis\s+(?:my|this|that|the|it)\b[^.?!]{0,60}\b(?:right|correct|true|valid|wrong|ok(?:ay)?)\b|"
    r"\bam\s+i\s+(?:right|correct|wrong|on\s+(?:the\s+)?(?:right\s+)?track)\b|"
    r"\bdid\s+i\s+(?:get|do|make|derive|compute|write|apply)\b|\bwhere\s+did\s+i\s+go\s+wrong\b|"
    r"\bwhat(?:'s|\s+is)\s+wrong\s+with\b|"
    r"\bdoes\s+(?:my|this|that)\b[^.?!]{0,60}\b(?:work|hold|look\s+right|make\s+sense)\b|"
    r"\bmy\s+(?:attempt|derivation|work|step|answer|solution|reasoning|argument|calculation|approach|"
    r"equation|result|proof)\b|\bi\s+(?:got|derived|obtained|found\s+that)\b",
    re.IGNORECASE,
)
_COMPUTE = re.compile(
    r"\b(?:compute|calculate|evaluate|differentiate|integrate|simplify|expand|factor(?:i[sz]e)?|formulate|"
    r"express)\b|"
    r"\bfind\s+the\s+(?:derivative|integral|limit|series|value|expression|equation|formula|functional|ode)\b|"
    r"\bwrite\s+(?:down\s+)?(?:the\s+)?(?:integral|ode|equation|functional|expression|formula|"
    r"lagrangian|action)\b|"
    r"\bgive\s+(?:me\s+)?(?:the\s+)?(?:integral|ode|equation|expression|formula|functional|lagrangian|"
    r"action)\b|"
    r"\bset\s+up\s+(?:the\s+)?(?:integral|ode|equation|functional|action)\b|"
    r"\bderive\s+the\s+(?:equation|ode|integral)\b|"
    r"\bwhat(?:'s|\s+is)\s+the\s+(?:derivative|integral|limit|value|sum|product|determinant|trace|"
    r"series|minimal\s+polynomial|solution\s+(?:set|space)|solution\s+(?:of|to)\s+(?:the\s+)?"
    r"(?:equation|ode|system|inequality|\$|\\|[a-z0-9]\s*[=^(+\-*/<>]))",
    re.IGNORECASE,
)
# "...but do not evaluate it", "write the ODE, don't solve it": the user limits the scope of an operation.
_SCOPE_LIMIT = re.compile(
    r"\b(?:do\s+not|don'?t|without|but\s+not|just|only|no\s+need\s+to|stop\s+at|leave)\b[^.?!]{0,20}"
    r"\b(?:evaluat|solv|integrat|comput|calculat|simplif|differentiat)\w*",
    re.IGNORECASE,
)
_EXPLORE = re.compile(
    r"\bexplor\w*|\bproblem\s+statement\b|\bstatement\s+of\b|\bshow\s+me\s+(?:the|this)\s+problem\b|"
    r"\b(?:tell|talk)\s+me\s+about\b|\bwhat\s+(?:is|are|does)\s+the\s+(?:problem|setting|question|set-?up)\b|"
    r"\blet'?s\s+(?:look|think|work)\s+(?:at|about|on)\b|"
    r"\bi'?d\s+like\s+to\s+(?:think|work|look|understand|explore|study)\b|\bdescribe\s+the\s+problem\b|"
    r"\bpose\s+the\s+problem\b|\bintroduce\b",
    re.IGNORECASE,
)
# The user wants to work on it alone: nothing to reveal, the statement is what they are after.
_EXPLORE_ALONE = re.compile(
    r"\b(?:solve|work\s+(?:on|through)|figure|try)\b[^.?!]{0,20}\b(?:myself|on\s+my\s+own|by\s+myself)\b",
    re.IGNORECASE,
)
_REFERENCES = re.compile(
    r"\breferences?\b|\bsources?\b(?!\s+(?:of\s+(?:the\s+)?(?:error|energy|light)|term|code))|\bliterature\b|"
    r"\bbibliograph\w*|\bfurther\s+reading\b|\breading\s+list\b|\bwhat\s+(?:should|can|to)\s+i\s+read\b|"
    r"\bwhere\s+(?:can|do|should)\s+i\s+(?:read|learn|look)\b|\bpapers?\b|\btextbooks?\b|\bcit(?:e|ation)s?\b",
    re.IGNORECASE,
)


def asks_for_solution(text: str) -> bool:
    """The user explicitly asks for the solution (or answer) of the problem. Negations, the user's own
    solution ("check my solution"), and a solution of an equation they wrote ("solution set of x^2 = 1")
    do not count."""
    stripped = _POSSESSIVE.sub(" ", text)
    return (
        _positive(stripped, _SOLUTION)
        or _positive(stripped, _ANSWER_OBJECT, first_person_guard=True)
        or _positive(stripped, _SOLVE_VERB, first_person_guard=True)
        or (
            _positive(stripped, _ANSWER_QUESTION, first_person_guard=True)
            and not asks_for_hint(text)
        )
    )


def asks_for_hint(text: str) -> bool:
    """The user asks for a hint (or says they are stuck, or asks how to start). "No hints", "without
    hints" and "I don't need a hint" do not count."""
    return _positive(text, _HINT)


def asks_for_references(text: str) -> bool:
    """The user asks about references, sources, literature or reading."""
    return _positive(text, _REFERENCES)


def request_kind(user_text: str) -> RequestKind:
    """The kind of the user's latest request. Order of precedence when a message mixes kinds: an explicit
    solve request, a hint, a check of the user's own work, one specific operation (with its scope), then
    exploring. Anything else (including a refusal of help) is `other`."""
    if asks_for_solution(user_text):
        return "solve"
    if asks_for_hint(user_text):
        return "hint"
    if _positive(user_text, _VERIFY):
        return "verify"
    if _positive(user_text, _COMPUTE) or _SCOPE_LIMIT.search(user_text):
        return "compute"
    if _positive(user_text, _EXPLORE) or _EXPLORE_ALONE.search(user_text):
        return "explore"
    return "other"


# --- what the conversation has delivered ------------------------------------------------------------------
@dataclass(frozen=True)
class ExplorationState:
    """What exploration cards the conversation holds (read from stored cards, never from the model)."""

    active: frozenset[str] = (
        frozenset()
    )  # problems with a statement, hint, solution or reference card
    hints: Mapping[str, int] = field(
        default_factory=dict
    )  # highest hint level delivered per problem
    solutions: frozenset[str] = frozenset()  # problems whose solution was delivered
    hinted_this_turn: frozenset[str] = frozenset()  # problems that got a hint in the turn being run

    def hint_level(self, problem: str) -> int:
        return self.hints.get(problem, 0)


def _problem_cards(
    blocks_per_message: Iterable[Iterable[Mapping[str, Any]]],
) -> list[Mapping[str, Any]]:
    cards: list[Mapping[str, Any]] = []
    for blocks in blocks_per_message:
        for block in blocks:
            card = block.get("card") if block.get("kind") == "card" else None
            if isinstance(card, Mapping) and card.get("type") == PROBLEM_CARD:
                cards.append(card)
    return cards


def exploration_of_blocks(
    blocks_per_message: Iterable[Iterable[Mapping[str, Any]]],
) -> ExplorationState:
    """The state a conversation has reached, from the `problem` cards of its stored assistant messages."""
    active: set[str] = set()
    hints: dict[str, int] = {}
    solutions: set[str] = set()
    for card in _problem_cards(blocks_per_message):
        data = card.get("data")
        if not isinstance(data, Mapping):
            continue
        problem, action = data.get("problem"), data.get("action")
        if not isinstance(problem, str) or action in ("not_stored", "ambiguous"):
            continue
        active.add(problem)
        if action == "hint":
            hint = data.get("hint")
            level = hint.get("level") if isinstance(hint, Mapping) else None
            if isinstance(level, int) and level > hints.get(problem, 0):
                hints[problem] = level
        elif action == "solution" and isinstance(data.get("solution"), Mapping):
            solutions.add(problem)
    return ExplorationState(frozenset(active), hints, frozenset(solutions))


def with_turn_calls(
    state: ExplorationState,
    calls: Iterable[tuple[dict[str, Any], str | None]],
    user_text: str = "",
) -> ExplorationState:
    """The state including the calls of the turn being run: `(arguments, status)` of each earlier
    `classic_problem` call. Only a call that delivered something counts (status `ok`); its `problem` is the
    name the user used, resolved the way the tool resolved it (a name that identifies no problem delivered nothing)."""
    active, hints = set(state.active), dict(state.hints)
    solutions, hinted = set(state.solutions), set(state.hinted_this_turn)
    for arguments, status in calls:
        name, action = arguments.get("problem"), arguments.get("action")
        if status != "ok" or not isinstance(name, str) or action is None:
            continue
        problem = resolve_named(name, user_text).match
        if problem is None:
            continue
        active.add(problem)
        if action == "hint":
            if problem not in hinted:
                hints[problem] = hints.get(problem, 0) + 1
            hinted.add(problem)
        elif action == "solution":
            solutions.add(problem)
    return ExplorationState(frozenset(active), hints, frozenset(solutions), frozenset(hinted))


# --- the gates ----------------------------------------------------------------------------------------------
HINT_NOT_REQUESTED = (
    "the user's latest message does not ask for a hint, so no hint is given. Do not give hints or hint at "
    "the method. You may say that a hint is available if they want one."
)
HINT_ALREADY_GIVEN = (
    "a hint of this problem was already given in this turn; one hint per message. Stop calling tools and "
    "answer with it."
)
SOLUTION_NOT_REQUESTED = (
    "the user's latest message does not explicitly ask for the solution of the problem, so it is not shown. "
    "Do not describe the method or the result. You may say that the solution is available if they ask for it."
)
REFERENCES_NOT_REQUESTED = (
    "the user's latest message does not ask for references, sources or reading, so none are listed."
)
REFERENCES_WITHHELD_RULE = (
    "References whose title would reveal the method are withheld (only counted) unless the solution was "
    "requested or delivered, or at least two hints were given."
)
REVEAL_HINTS_NEEDED = 2


def latest_user_text(user_messages: Sequence[str] | None) -> str:
    return user_messages[-1] if user_messages else ""


def references_may_reveal(
    state: ExplorationState, problem: str, user_messages: Sequence[str] | None
) -> bool:
    """The stated rule for references whose title reveals the method: shown only if the solution was
    delivered or is requested in the latest message, or at least two hints were delivered."""
    return (
        problem in state.solutions
        or asks_for_solution(latest_user_text(user_messages))
        or state.hint_level(problem) >= REVEAL_HINTS_NEEDED
    )


# --- the disclosure guard -------------------------------------------------------------------------------------
def _normal(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


# A stored problem the user names in words is guarded even before `classic_problem` was called, but only while
# they explore it or check their own step: a request to compute something ("derive the catenary") or for the
# solution is theirs to make, and an unrelated question is not held back.
_GUARDED_BY_MENTION: frozenset[str] = frozenset({"explore", "verify", "other"})
_MAX_MENTIONED = 3


def mentioned_problems(user_messages: Sequence[str]) -> set[str]:
    """Stored problems the user's messages name: the one a message resolves to, or the few it points at
    (a bare name with qualifiers, "a damped tautochrone"). Never more than three per message."""
    found: set[str] = set()
    for text in user_messages:
        resolution = find_problem(text)
        if resolution.match is not None:
            found.add(resolution.match)
        elif 0 < len(resolution.candidates) <= _MAX_MENTIONED:
            found.update(c.id for c in resolution.candidates)
    return found


def violated_markers(
    reply: str,
    state: ExplorationState,
    user_messages: Sequence[str],
    markers_of: Any,
) -> int:
    """How many disclosure markers of the active problems the reply matches although the state does not
    allow them yet. A marker is allowed from hint level `k` on, or once the solution was delivered; one
    whose matched words the USER wrote themselves is not counted (confirming or checking the user's own
    claim is not a reveal). Only a count leaves this function: the matched text is never returned."""
    if not reply.strip():
        return 0
    latest = latest_user_text(user_messages)
    active = set(state.active)
    if request_kind(latest) in _GUARDED_BY_MENTION:
        active |= mentioned_problems(user_messages)
    if not active:
        return 0
    said = _normal(" ".join(user_messages))
    found = 0
    for problem in sorted(active):
        try:
            markers = markers_of(problem)
        except KeyError:
            continue
        for marker in markers:
            allowed = marker.first_allowed
            if problem in state.solutions or (
                isinstance(allowed, int) and state.hint_level(problem) >= allowed
            ):
                continue
            match = re.search(marker.pattern, reply, re.IGNORECASE)
            if match is None:
                continue
            if _normal(match.group(0)) and _normal(match.group(0)) in said:
                continue
            found += 1
    return found


REWRITE_NOTICE = (
    "Your reply would reveal part of the solution of the exploration problem, which the user has not asked "
    "for. Write the reply again without it: present only what the tool results show, say what the user's "
    "own step does or does not satisfy without giving the fix, and do not name the method, the curve or the "
    "result. You may say that a hint or the solution is available on request."
)
HELD_BACK = (
    "Minerva held back a reply that would have revealed part of the solution. Ask for a hint, or for the "
    "solution, if you want it."
)
HELD_BACK_STATEMENT = (
    "The statement is shown above. Tell me which part you want to explore; a hint or the known solution is "
    "available whenever you ask for it."
)
VERIFY_NOTE = (
    "note from Minerva: the user asked you to check their own step or claim. Say whether it holds and, if not, "
    "where or why it fails; do not write the corrected expression, the right value or the next step unless "
    "they ask for it."
)


# The user limits the help themselves: "just point at the flaw", "no final formula please", "do not give me the
# answer" (QA 2026-12-22, b10: the reply wrote the whole corrected derivation).
_HINT_ONLY = re.compile(
    r"\b(?:just|only|simply)\s+(?:point|hint|nudge|tell\s+me\s+(?:where|which|whether))\b"
    r"|\bno\s+(?:final|full|complete)\s+(?:formulas?|answers?|results?|solutions?|expressions?|numbers?)\b"
    r"|\b(?:do\s+not|don'?t|without)\s+(?:giv(?:e|ing)|tell(?:ing)?|show(?:ing)?|reveal(?:ing)?|writ(?:e|ing))\s+"
    r"(?:me\s+|out\s+|down\s+)?(?:the|any)\s+(?:\w+\s+)?"
    r"(?:formulas?|answers?|results?|solutions?|expressions?|corrections?|fix|value)\b",
    re.IGNORECASE,
)
HINT_ONLY_NOTE = (
    "note from Minerva: the user limited the help they want. Say where the difficulty is and why, in words, or "
    "ask one guiding question. Do not write the corrected formula, the final result or the remaining steps."
)


def asks_hint_only(user_text: str) -> bool:
    """The user says in words that they do not want the answer itself."""
    return _HINT_ONLY.search(user_text) is not None


def verify_note_due(user_messages: Sequence[str]) -> bool:
    """The latest message asks to check the user's own work (and not for the solution): tool results of the
    turn carry `VERIFY_NOTE`, so a wrong step gets a verdict and a reason, not the fix."""
    return request_kind(latest_user_text(user_messages)) == "verify"
