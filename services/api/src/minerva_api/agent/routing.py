"""Deterministic first steps: a request whose tool is not in doubt does not need the model to pick it.

A user who writes a Lagrangian and asks for its equations of motion wants `analyze_lagrangian`. A small
model costs several calls (and failed ones) to get there; this module reads the same message with fixed
rules and proposes the call. It only *proposes*: the call goes through the same resolve/clean/`execute` path
as any other, its result is checked and shown like any other, and if it does not come back as one of the
outcomes the rule accepts the turn continues as if no route existed. The model still writes every word the
user reads. Nothing here computes or decides correctness, and a rule never runs on one signal: it needs
structure it can read in the message or the conversation AND words that ask for the operation (a keyword
alone never routes). A rule that cannot read every argument from what the user wrote returns None and the
model plans; no rule fills in a variable, bound, size or assumption the user did not give.

Rules (`RULES`): `lagrangian_equations`; `followup_reuse` ("differentiate that result": `@rN` of the one
result the previous turn produced); `ode_analyze` (one equation with a derivative of an applied function:
classification only, solving stays the user's choice); `lagrangian_followup` ("what is conserved?" after one
analysed Lagrangian); `explicit_row_column` (one fully specified numeric product); `matrix_simplify` (a formula over matrices the user declared as n x n); `explicit_operation` (one imperative sentence: simplify, differentiate,
Taylor series or antiderivative of one formula, every argument written in it); `complex_plane_text` (a message
that is entirely the complex-plane text grammar: `f = ...`, `window ...`, `contour ...`, `integrate`, `residue at ...`).
Each is a pure function of the message and a `RouteContext`.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

from minerva_engine.notation.derivatives import spelled_derivatives

from .complex_text import main_call, read_complex_text
from .decay_route import read_decay_request
from .mathinput import strip_assignment
from .segments import split_segments
from .statmech_route import read_bounded_levels

MAX_COORDINATES = 8

_ASKS_FOR_EQUATIONS = re.compile(
    r"equations?\s+of\s+motion|euler[\s\-]*lagrange\s+equations?|\be\.?o\.?m\.?s?\b|"
    r"\bequations?\s+(?:that\s+)?(?:govern|describe)s?\b",
    re.IGNORECASE,
)
# Requests the first call cannot answer alone: the model plans those from the start.
_NEEDS_PLANNING = re.compile(
    r"\bhamilton(?:ian)?\b|\blegendre\b|\bnoether\b.*\bwithout\b|\bcompare\b|\bversus\b|\bvs\.?\b",
    re.IGNORECASE,
)
_VELOCITY_LATEX = re.compile(r"\\dot\s*(\{\s*(\\?[A-Za-z]+)\s*\}|\\?([A-Za-z]+))(\s*[_^])?")
_ACCELERATION = re.compile(r"\\ddot")
_LAGRANGIAN_LINE = re.compile(r"(?:^|\n|\s)L\s*(?:\(.*?\))?\s*=\s*([^\n]+)")


@dataclass(frozen=True)
class Route:
    """The call to run, and a fixed label for why (never the user's text).

    `answers` are the tool statuses the rule counts as an answer worth keeping: a call that comes back with
    any other status is dropped and the model plans (a rule whose honest outcome is a refusal, like a
    non-commuting product, lists it here).
    """

    tool: str
    arguments: dict[str, object] = field(default_factory=dict)
    reason: str = "lagrangian_equations"
    answers: frozenset[str] = frozenset({"ok"})


@dataclass(frozen=True)
class RouteContext:
    """What a rule may read besides the message: the conversation, never the model's words."""

    user_messages: Sequence[str] = ()  # every user message of the conversation, oldest first
    results: Mapping[str, str] = field(default_factory=dict)  # verified result id -> engine LaTeX
    latest: tuple[str, ...] = ()  # result ids the previous assistant turn produced
    # The tool calls the previous assistant turn made, as (tool, arguments): what the user can point at.
    previous_calls: tuple[tuple[str, Mapping[str, object]], ...] = ()


NO_CONTEXT = RouteContext()
Rule = Callable[[str, RouteContext], "Route | None"]


_DELIMITED = re.compile(r"\$|\\\(|\\\[")


def _split(text: str) -> tuple[list[str], str]:
    """The formulas of the message and the words around them. Delimited math (`$...$`) when there is any;
    otherwise a Lagrangian typed as `L = ...` on its own, whose right side runs to the end of the line."""
    if _DELIMITED.search(text):
        segments = split_segments(text, set())
        return (
            [s.value for s in segments if s.type != "text"],
            " ".join(s.value for s in segments if s.type == "text"),
        )
    match = _LAGRANGIAN_LINE.search(text)
    if match is None:
        return [], text
    return [match.group(1).strip().rstrip(".")], text[: match.start(1)] + " " + text[match.end(1) :]


def _coordinates(formula: str) -> list[str] | None:
    """Coordinates from the velocities written in `formula`, or None when that is not unambiguous."""
    names: list[str] = []
    for match in _VELOCITY_LATEX.finditer(formula):
        if match.group(4) and match.group(4).strip() == "_":
            return None  # `\dot{q}_1`: an indexed coordinate, left to the model
        name = (match.group(2) or match.group(3) or "").lstrip("\\")
        if "_" in (match.group(2) or ""):
            return None
        names.append(name)
    if "\\" not in formula:
        spelled = spelled_derivatives(formula)
        if spelled is None:
            return None  # a name with two readings (`xddot`): left to the model
        if any(order > 1 for _, order in spelled):
            return None  # an acceleration: not a first-order Lagrangian, left to the model
        names += [stem for stem, _ in spelled]
    unique = list(dict.fromkeys(names))
    if not unique or len(unique) > MAX_COORDINATES or any(not n for n in unique):
        return None
    return unique


def lagrangian_equations(text: str, context: RouteContext = NO_CONTEXT) -> Route | None:
    """One Lagrangian in the message and a request for its equations of motion."""
    formulas, words = _split(text)
    if not _ASKS_FOR_EQUATIONS.search(words) or _NEEDS_PLANNING.search(words):
        return None
    candidates = [f for f in formulas if _coordinates(f) is not None]
    if len(candidates) != 1 or _ACCELERATION.search(candidates[0]):
        return None
    source = strip_assignment(candidates[0].strip(), "L")
    coordinates = _coordinates(candidates[0])
    if coordinates is None or "=" in source:
        return None
    return Route("analyze_lagrangian", {"lagrangian": source, "coordinates": coordinates})


# --- reading a symbol out of engine-printed LaTeX ------------------------------------------------------
_FUNCTION_COMMANDS = frozenset(
    [
        "frac",
        "left",
        "right",
        "cdot",
        "sin",
        "cos",
        "tan",
        "cot",
        "sec",
        "csc",
        "sinh",
        "cosh",
        "tanh",
        "exp",
        "log",
        "ln",
        "sqrt",
        "arcsin",
        "arccos",
        "arctan",
        "pi",
    ]
)


def single_symbol(latex: str) -> str | None:
    """The one variable of an engine-printed expression, or None when there is not exactly one plain letter.

    Conservative on purpose: any command that is not an elementary function (a Greek letter, an operator),
    a subscript or a multi-letter name makes the answer None, because the letters would hide a symbol.
    """
    text = latex.replace(r"\mathrm{e}", " ").replace(r"\mathrm{i}", " ")
    if set(re.findall(r"\\([A-Za-z]+)", text)) - _FUNCTION_COMMANDS:
        return None
    text = re.sub(r"\\[A-Za-z]+", " ", text)
    if "_" in text or "\\" in text:
        return None
    words = re.findall(r"[A-Za-z]+", text)
    if any(len(w) > 1 for w in words):
        return None
    names = set(words)
    return next(iter(names)) if len(names) == 1 else None


# --- followup_reuse: "differentiate that result", "integrate it from 0 to 1" -----------------------------
_REUSE = re.compile(
    r"\b(differentiate|integrate)\s+(?:(?:that|this|the)\s+(?:(?:last|previous|latest)\s+)?"
    r"(?:result|expression|answer)|it|that|this)\b",
    re.IGNORECASE,
)
_OPERATION_WORDS = re.compile(
    r"\b(differentiate|integrate|derivative|integral|simplify|expand|factor|series|taylor|solve|substitute)\b",
    re.IGNORECASE,
)
# Wording that changes the request beyond the plain operation: the model plans those.
_REUSE_COMPLICATIONS = re.compile(
    r"\b(second|third|fourth|twice|partial|mixed|numeric\w*|compare|verify|prove|check|then|also|both)\b",
    re.IGNORECASE,
)
_VARIABLE = re.compile(
    r"\b(?:with respect to|w\.r\.t\.?|wrt|over|in|by)\s+\$?([A-Za-z])\$?(?![A-Za-z])", re.IGNORECASE
)
_LONE_SYMBOL = re.compile(r"\s*-?[A-Za-z0-9.]+\s*")  # `$t$`, `$0$`: naming a variable or a bound
_NUMBER = r"-?\d+(?:\.\d+)?"
_BOUNDS = re.compile(
    rf"\b(?:from\s+\$?({_NUMBER})\$?\s+to\s+\$?({_NUMBER})\$?|between\s+\$?({_NUMBER})\$?\s+and\s+\$?({_NUMBER})\$?)",
    re.IGNORECASE,
)
_BOUND_WORDS = re.compile(r"\b(from|between|limits?|bounds?|interval|range)\b", re.IGNORECASE)


def followup_reuse(text: str, context: RouteContext = NO_CONTEXT) -> Route | None:
    """`differentiate` or `integrate` of the one result the previous turn produced, written as `@rN`.

    Signals: a request that names the operation and points at "it" / "that result" (words), and exactly one
    verified result from the previous turn (state). The variable is the one the user named, or the one plain
    letter of the result; the bounds are numbers the user wrote. Anything else, the model plans.
    """
    if _DELIMITED.search(text) and any(
        not _LONE_SYMBOL.fullmatch(formula) for formula in _split(text)[0]
    ):
        return None  # a formula in the message: the user is not pointing at the earlier result
    matches = list(_REUSE.finditer(text))
    if len(matches) != 1 or len(_OPERATION_WORDS.findall(text)) != 1:
        return None
    if _REUSE_COMPLICATIONS.search(text):
        return None
    if len(context.latest) != 1 or context.latest[0] not in context.results:
        return None
    result_id = context.latest[0]
    rest = text[matches[0].end() :]
    named = _VARIABLE.findall(rest)
    if len(set(v.lower() for v in named)) > 1:
        return None
    variable = named[0] if named else single_symbol(context.results[result_id])
    if variable is None:
        return None
    reference = f"@{result_id}"
    if matches[0].group(1).lower() == "differentiate":
        if _BOUND_WORDS.search(rest):
            return None
        return Route(
            "differentiate",
            {"latex": reference, "variables": [{"name": variable}]},
            reason="followup_reuse",
        )
    arguments: dict[str, object] = {"latex": reference, "variable": variable}
    bounds = _BOUNDS.search(rest)
    if bounds is not None:
        low, high = (
            (bounds.group(1), bounds.group(2))
            if bounds.group(1)
            else (bounds.group(3), bounds.group(4))
        )
        arguments |= {"lower": low, "upper": high}
    elif _BOUND_WORDS.search(rest):
        return None  # limits in words the rule cannot read
    return Route("integrate", arguments, reason="followup_reuse")


# --- explicit_operation: "Simplify $f$", "Differentiate $f$ with respect to $x$", a Taylor series, an antiderivative ---
# The whole message is one imperative sentence about one formula, and every argument is in it: the variable is named
# ("with respect to x") or is the formula's one plain letter, a Taylor series names its point and its order. Any other
# word (twice, numerically, assuming, from/to, compare ...) means the request is more than the plain operation and the
# model plans. A bare `e` or `i` in the formula is refused: in LaTeX those are plain symbols here, and a user who typed
# `e^x` meant Euler's number, which only the model (writing \exponentialE) or the user can say.
_PLEASE = r"(?:please\s+)?(?:(?:can|could|would)\s+you\s+)?"
_WRT = re.compile(
    r"\bwith respect to\s+(?:the\s+(?:real\s+|complex\s+)?variable\s+)?\$?([A-Za-z])\$?(?![A-Za-z])",
    re.IGNORECASE,
)
_POINT = re.compile(
    rf"\b(?:about|around|at)\s+(?:(?:the\s+point|[A-Za-z]\s*=)\s*)?\$?({_NUMBER})\$?(?![\w.])",
    re.IGNORECASE,
)
_ORDER = re.compile(
    r"\b(?:up to|to|through)\s+order\s+(\d{1,2})\b|\border\s+(\d{1,2})\b", re.IGNORECASE
)
_VERBS = {
    "simplify": re.compile(rf"^{_PLEASE}simplify$", re.IGNORECASE),
    "differentiate": re.compile(
        rf"^{_PLEASE}(?:differentiate|(?:find|compute|give|calculate)\s+the\s+derivative\s+of)$",
        re.IGNORECASE,
    ),
    "series": re.compile(
        rf"^{_PLEASE}(?:give|find|compute|calculate|write)(?:\s+me)?\s+the\s+taylor\s+(?:series|polynomial)\s+of$",
        re.IGNORECASE,
    ),
    "integrate": re.compile(
        rf"^{_PLEASE}(?:(?:find|give|compute)\s+(?:an|the)\s+(?:antiderivative|indefinite integral)\s+of|integrate)$",
        re.IGNORECASE,
    ),
}
_NONSCALAR = re.compile(r"\b(?:matri(?:x|ces)|vectors?|tensors?|noncommut\w*)\b", re.IGNORECASE)
_BARE_EI = re.compile(r"(?<![A-Za-z\\])[ei](?![A-Za-z])")
# The honest outcomes of each operation, kept as the answer (the model then reports them): a result, or a refusal that
# is itself the answer. Anything else (not verified, a parse error, a limit) drops the route and the model plans.
_ANSWERS = {
    "simplify": frozenset({"ok", "unchanged", "conditions_not_satisfied"}),
    "differentiate": frozenset({"ok", "unsupported"}),
    "integrate": frozenset({"ok", "unsupported"}),
    "series": frozenset({"ok", "unsupported"}),
}


def explicit_operation(text: str, context: RouteContext = NO_CONTEXT) -> Route | None:
    """`simplify`, `differentiate`, `series` or `integrate` (indefinite) of the one formula in a plain imperative
    sentence. No assumption, variable, point or order is supplied that the sentence does not contain."""
    if _NONSCALAR.search(" ".join([*context.user_messages, text])):
        return (
            None  # matrices, vectors and tensors have their own tools; the scalar ones refuse them
        )
    formulas, _ = _split(text)
    expressions = [f for f in formulas if not _LONE_SYMBOL.fullmatch(f)]
    if len(expressions) != 1 or "@" in expressions[0] or _BARE_EI.search(expressions[0]):
        return None
    if "=" in expressions[0]:
        return None  # an equation is not an expression to simplify or differentiate
    expression = expressions[0].strip()
    named = _WRT.findall(text)
    point, order = _POINT.findall(text), [a or b for a, b in _ORDER.findall(text)]
    if len({v.lower() for v in named}) > 1 or len(point) > 1 or len(order) > 1:
        return None
    # The sentence without the phrases that carry the arguments and without its formulas.
    sentence = _ORDER.sub(" ", _POINT.sub(" ", _WRT.sub(" ", text)))
    sentence = re.sub(r"\$[^$]*\$|\\\(.*?\\\)|\\\[.*?\\\]", " ", sentence)
    sentence = " ".join(sentence.split()).rstrip(".?!").strip()
    operation = next((name for name, verb in _VERBS.items() if verb.fullmatch(sentence)), None)
    if operation is None:
        return None
    if operation == "simplify":
        if named or point or order:
            return None
        return Route(
            "simplify",
            {"latex": expression},
            reason="explicit_operation",
            answers=_ANSWERS[operation],
        )
    variable = named[0] if named else single_symbol(expression)
    if variable is None:
        return None
    if operation == "differentiate" and not (point or order):
        return Route(
            "differentiate",
            {"latex": expression, "variables": [{"name": variable}]},
            reason="explicit_operation",
            answers=_ANSWERS[operation],
        )
    if operation == "integrate" and not (point or order):
        return Route(
            "integrate",
            {"latex": expression, "variable": variable},
            reason="explicit_operation",
            answers=_ANSWERS[operation],
        )
    if operation == "series" and point and order:
        return Route(
            "series",
            {"latex": expression, "variable": variable, "point": point[0], "order": int(order[0])},
            reason="explicit_operation",
            answers=_ANSWERS[operation],
        )
    return None


# --- ode_analyze: an equation with a derivative of an applied function -----------------------------------
_ODE_CHARS = re.compile(r"^[A-Za-z0-9'()+\-*/^=.,\s]+$")
_ODE_DERIVATIVE = re.compile(r"(?<![A-Za-z])([A-Za-z])('{1,4})\(([A-Za-z])\)")
_ODE_APPLIED = re.compile(r"(?<![A-Za-z])([A-Za-z])'*\(([A-Za-z])\)")
_ODE_FUNCTIONS = frozenset(
    ["sin", "cos", "tan", "exp", "log", "ln", "sqrt", "sinh", "cosh", "tanh"]
)
_ODE_ASKS = re.compile(
    r"\b(solve|classify|analy[sz]e|what kind|what type|which method|how (?:can|could|do|would|to))\b",
    re.IGNORECASE,
)
# Words that pick a method, state conditions or ask for something else: the model plans those.
_ODE_OTHER = re.compile(
    r"\b(numeric\w*|series|closed|initial|boundary|conditions?|laplace|perturb\w*|phase|equilibri\w*|"
    r"stab\w*|plot|verify|check|prove|compare|simplif\w*|differentiate|integrate)\b",
    re.IGNORECASE,
)


def ode_analyze(text: str, context: RouteContext = NO_CONTEXT) -> Route | None:
    """`ode_analyze` of one equation that contains a derivative of an applied function (`y''(x) = y(x)`).

    Signals: the formula reads as an ordinary differential equation (structure) and the words around it ask
    to classify or solve it, or are absent. The tool only classifies and lists the applicable methods: it
    solves nothing and the server still makes the user choose a method.
    """
    if not _DELIMITED.search(text):
        return None
    formulas, words = _split(text)
    if len(formulas) != 1 or "\\" in words or _ODE_OTHER.search(words):
        return None
    if _ASKS_FOR_EQUATIONS.search(words):
        return None  # Lagrangian wording
    residue = re.sub(r"[\s.,;:!?]+", "", words)
    if residue and not _ODE_ASKS.search(words):
        return None
    equation = formulas[0].strip().rstrip(".").strip()
    if not _ODE_CHARS.fullmatch(equation) or equation.count("=") != 1 or "dot" in equation:
        return None
    if any(
        len(name) > 1 and name not in _ODE_FUNCTIONS for name in re.findall(r"[A-Za-z]+", equation)
    ):
        return None
    derivatives = _ODE_DERIVATIVE.findall(equation)
    if not derivatives:
        return None
    arguments = {arg for _, arg in re.findall(r"(?<![A-Za-z])([A-Za-z])'*\(([A-Za-z])\)", equation)}
    if len(arguments) != 1:
        return None  # several independent variables: a partial equation, or an unclear one
    return Route(
        "ode_analyze",
        {"equations": [equation], "independent": arguments.pop()},
        reason="ode_analyze",
    )


# --- explicit numeric row times column -----------------------------------------------------------
_ROW_COLUMN_REQUEST = re.compile(
    r"(?:please\s+)?(?:(?:evaluate|compute)(?:\s+the\s+matrix\s+product)?|multiply)\s*[.?!]?",
    re.IGNORECASE,
)
_EXPLICIT_MATRIX = re.compile(
    r"\\begin\{(?P<env>bmatrix|pmatrix|matrix)\}(?P<cells>.*?)\\end\{(?P=env)\}",
    re.DOTALL,
)
_NUMERIC_MATRIX_CELL = re.compile(
    r"[+-]?(?:\d+(?:\.\d+)?|\\sqrt\{\d+\}|\\frac\{\d+\}\{(?:[1-9]\d*|\\sqrt\{[1-9]\d*\})\})"
)


def explicit_row_column(text: str, context: RouteContext = NO_CONTEXT) -> Route | None:
    """Evaluate one explicitly written numeric row times column, with no change to the entries."""
    formulas, words = _split(text)
    if len(formulas) != 1 or not _ROW_COLUMN_REQUEST.fullmatch(words.strip()):
        return None
    formula = formulas[0].strip()
    if len(formula) > 1000:
        return None
    matrices = list(_EXPLICIT_MATRIX.finditer(formula))
    if len(matrices) != 2:
        return None
    left, right = matrices
    if (
        formula[: left.start()].strip()
        or formula[right.end() :].strip()
        or formula[left.end() : right.start()].strip() not in ("", r"\cdot", r"\times")
    ):
        return None
    row = [cell.strip() for cell in left["cells"].split("&")]
    column = [cell.strip() for cell in right["cells"].split(r"\\")]
    if not 1 <= len(row) == len(column) <= 8 or not all(
        _NUMERIC_MATRIX_CELL.fullmatch(cell) for cell in (*row, *column)
    ):
        return None
    return Route(
        "matrix_calculus",
        {
            "action": "evaluate",
            "latex": "A B",
            "matrices": [
                {"name": "A", "entries": [row]},
                {"name": "B", "entries": [[cell] for cell in column]},
            ],
        },
        reason="explicit_row_column",
    )


# --- matrix_simplify: a formula over matrices the user declared as n x n ---------------------------------
_MATRIX_DECLARATION = re.compile(
    r"\b((?:[A-Z])(?:\s*(?:,|and|&)\s*[A-Z])*)\s+(?:are|is|be)\s+(?:both\s+)?(\d+)\s*(?:x|\u00d7|by)\s*(\d+)\s+matri(?:x|ces)\b"
)
_MATRIX_ASKS = re.compile(r"\b(simplify|expand|multiply out|reduce)\b", re.IGNORECASE)
_MATRIX_OTHER = re.compile(
    r"\b(commut\w*|invertib\w*|assum\w*|if|when|unless|evaluate|numeric\w*|gradient|derivative|"
    r"differentiate|integra\w*|trace|determinant|eigen\w*|compare|verify|prove|check)\b",
    re.IGNORECASE,
)
_MATRIX_COMMANDS = frozenset({"exp", "left", "right", "cdot"})


def declared_matrix_sizes(messages: Sequence[str]) -> dict[str, int]:
    """Square sizes the user gave in words ("A and B are 2x2 matrices"). A name given two sizes is dropped."""
    sizes: dict[str, int] = {}
    clashes: set[str] = set()
    for message in messages:
        for found in _MATRIX_DECLARATION.finditer(message):
            rows, cols = int(found.group(2)), int(found.group(3))
            if rows != cols or not 1 <= rows <= 8:
                continue
            for name in re.findall(r"[A-Z]", found.group(1)):
                if sizes.get(name, rows) != rows:
                    clashes.add(name)
                sizes[name] = rows
    return {k: v for k, v in sizes.items() if k not in clashes}


def matrix_simplify(text: str, context: RouteContext = NO_CONTEXT) -> Route | None:
    """`matrix_calculus` (simplify) of a formula whose every letter is a matrix the user declared n x n.

    Signals: the user's words declare the matrices and sizes (conversation), and ask to simplify or expand
    one formula over exactly those names (message). Commutation, invertibility and every other property
    stay undeclared: a message that mentions them is left to the model, and the tool answers
    `conditions_not_satisfied` where a result needs one.
    """
    if not _MATRIX_ASKS.search(text):
        return None
    formulas, words = _split(text) if _DELIMITED.search(text) else ([], text)
    if len(formulas) != 1 or _MATRIX_OTHER.search(words) or "=" in formulas[0]:
        return None
    formula = formulas[0].strip().rstrip(".").strip()
    if set(re.findall(r"\\([A-Za-z]+)", formula)) - _MATRIX_COMMANDS:
        return None
    if re.search(r"[_']|\^\s*\{?\s*T\b", formula):
        return None  # indexed names, primes, transposes: left to the model
    bare = re.sub(r"\\[A-Za-z]+", " ", formula)
    letters = re.findall(r"[A-Za-z]+", bare)
    sizes = declared_matrix_sizes([*context.user_messages, text])
    if not letters or any(len(w) > 1 or w not in sizes for w in letters):
        return None
    names = list(dict.fromkeys(letters))
    return Route(
        "matrix_calculus",
        {
            "latex": formula,
            "matrices": [{"name": n, "rows": sizes[n]} for n in names],
            "action": "simplify",
        },
        reason="matrix_simplify",
        answers=frozenset({"ok", "conditions_not_satisfied"}),
    )


# --- lagrangian_followup: "what is conserved?" after the equations of motion of one Lagrangian -----------
_CONSERVED_ASKS = re.compile(
    r"\b(?:what|which|any|anything)\b[^.?!]*\bconserved\b|\bconserved quantit(?:y|ies)\b|"
    r"\bconstants? of (?:the )?motion\b|\bconservation laws?\b",
    re.IGNORECASE,
)
# Wording that asks for more than the default search or something else: the model plans those.
_CONSERVED_OTHER = re.compile(
    r"\b(hidden|thorough\w*|deep\w*|beyond|exhaustive|noether|verify|prove|check|numeric\w*|"
    r"hamilton\w*|compare|solve|integrate|derivative|differentiate)\b",
    re.IGNORECASE,
)


def lagrangian_followup(text: str, context: RouteContext = NO_CONTEXT) -> Route | None:
    """`find_conserved_quantities` for the Lagrangian the previous turn analysed.

    Signals: the user asks what is conserved, in words, with no formula of their own (words), and the previous
    assistant turn analysed exactly one Lagrangian (conversation). The Lagrangian and the coordinates are the
    ones in that earlier call, unchanged, and so is its time symbol (issue #152); a Lagrangian that is itself a reference, or a message that names a
    deeper search, is left to the model.
    """
    if _DELIMITED.search(text) or not _CONSERVED_ASKS.search(text) or _CONSERVED_OTHER.search(text):
        return None
    analysed = [args for name, args in context.previous_calls if name == "analyze_lagrangian"]
    if len(analysed) != 1 or len(context.previous_calls) != 1:
        return None
    lagrangian, coordinates = analysed[0].get("lagrangian"), analysed[0].get("coordinates")
    if (
        not isinstance(lagrangian, str)
        or "@" in lagrangian
        or not isinstance(coordinates, list)
        or not coordinates
        or not all(isinstance(c, str) for c in coordinates)
    ):
        return None
    arguments: dict[str, object] = {"lagrangian": lagrangian, "coordinates": list(coordinates)}
    # The time symbol is part of the system the earlier call analysed: without it a Lagrangian with a
    # coordinate `t` (Schwarzschild, time `s`) clashes with the default time symbol. The syntax is not
    # copied: the stored arguments are the model's raw ones, and a call that parsed only after recovery
    # switched the syntax would carry the wrong one; the default `auto` reads the formula itself.
    time_symbol = analysed[0].get("time")
    if isinstance(time_symbol, str) and time_symbol:
        arguments["time"] = time_symbol
    return Route("find_conserved_quantities", arguments, reason="lagrangian_followup")


# A free scalar position-space kernel needs both a closed physical declaration and a direct request.
_SCALAR_WORD = r"(?:free|real|massless|scalar|field|canonically|normalized|bare|neutral)"
_SCALAR_DECLARATION = re.compile(rf"\b{_SCALAR_WORD}(?:[\s,-]+{_SCALAR_WORD})*\b")
_POSITION_OBSERVABLE = r"anti[- ]?commutator|commutator|wightman|time[- ]ordered|retarded|advanced"
_KERNEL_OBSERVABLE = re.compile(rf"\b(?:{_POSITION_OBSERVABLE})\b")
_KERNEL_REQUEST = re.compile(
    r"(?:^|,)\s*(?:(?:and then|then|please|can you|could you|would you)\s+)?"
    r"(?:derive|compute|calculate|obtain|find|give|work out)\s+"
    r"(?:(?:me|the|a|position[- ]space|coordinate[- ]space|canonical|canonically normalized|"
    r"free|real|massless|scalar|field|vacuum|two[- ]point|distributional)\s+){0,12}"
    rf"(?P<observable>{_POSITION_OBSERVABLE})\b"
)
_KERNEL_CONFLICT = re.compile(
    r"\b(?:not|never|don't|shouldn't|avoid|exclude|except|compare|contrast|versus|vs|whether|"
    r"interact\w*|perturb\w*|coupl\w*|thermal|temperature|curved|rindler|noncanonical|"
    r"cavity|lattice|wick rotate|euclidean|gauge|photon|electromagnetic|fermion|"
    r"momentum[- ]space|fourier[- ]mode|massive|half[- ]normalized|rescale|"
    r"quote|mentions?|wording)\b"
)
_KERNEL_ALTERNATIVE = re.compile(r"\b(?:or|rather than|instead|without|half)\b")
_KERNEL_NORMALIZATION = re.compile(r"\b(?:canonically[- ]normalized|canonical[- ]normalization)\b")
_KERNEL_DIMENSION = re.compile(r"\b([0-9]+)\s*\+\s*([0-9]+)\b(?:[- ]dimensional)?")
_OTHER_DIMENSION = re.compile(
    r"\b(?!four\b|4\b)(?:one|two|three|five|six|seven|eight|nine|ten|[0-9]+)"
    r"[- ](?:space[- ]?time\s+)?dimensions?\b"
)
_KERNEL_SIGNATURE = re.compile(r"(?<![+-])([+-])\s*,?\s*([+-])\s*,?\s*([+-])\s*,?\s*([+-])(?![+-])")
_SIGNATURE_DECLARATION = re.compile(
    rf"\b(?:metric(?:\s+signature)?|signature)\s*(?:is\s+|[:=]\s*)?\(?\s*{_KERNEL_SIGNATURE.pattern}"
)
_NATURAL_UNITS = re.compile(
    r"(?<!\w)(?:hbar\s*=\s*c|c\s*=\s*hbar)\s*=\s*1(?![\w/]|\.[0-9])"
    r"|(?<!\w)hbar\s*=\s*1(?![\w/]|\.[0-9])\s*(?:,|and)\s*c\s*=\s*1(?![\w/]|\.[0-9])"
    r"|(?<!\w)c\s*=\s*1(?![\w/]|\.[0-9])\s*(?:,|and)\s*hbar\s*=\s*1(?![\w/]|\.[0-9])"
)
_MASS_VALUE = re.compile(r"\b(?:m|mass)\s*=\s*([+-]?(?:[0-9]+(?:[./][0-9]+)?|[a-z]\w*))")
_UNIT_VALUE = re.compile(r"\b(?:hbar|c)\s*=\s*([+-]?[0-9]+(?:[./][0-9]+)?)")
_KERNEL_POSITION = re.compile(r"\b(?:position|coordinate)[- ]space\b")
_KERNEL_SEPARATION = re.compile(r"\bseparation\s+([a-z])\s*=\s*([a-z])\s*-\s*([a-z])\b")
_KERNEL_SENTENCES = re.compile(r"[.!?;\n]+")
_OBSERVABLE_NAME = {
    "anticommutator": "anticommutator",
    "commutator": "commutator",
    "wightman": "wightman",
    "timeordered": "time_ordered",
    "retarded": "retarded",
    "advanced": "advanced",
}


_KERNEL_WORDS = frozenset(
    """
    a about according after along also an and any are as ask assume at bare be before calculate
    can canonical canonically check checked compute consider coordinate could define derive
    describe distinguish does explain explicitly field find flat for form free from give ground
    how i identify if in is it its kernel massless me metric minkowski neutral normalization
    normalized obtain of on one operator our out please position possible propagator real
    relative report requested scalar separation show signature spacetime specify state stated
    step take tensor that the then this to tool tools two under use vacuum verification verify
    want wave what where with work would you
    """.split()  # noqa: SIM905 - keep this closed vocabulary compact
)
_KERNEL_AUXILIARY_WORDS = frozenset(
    """
    able advanced agrees algebra analytical analytically annihilate annihilates anti
    anticommutator available branch branches can cannot carries commutator cone consistent
    contact convention conventions covariant delta demonstrate difference direct distribution
    distributional equation establish establishes explicit fixing fourier function general
    global gordon homogeneous instead integral klein light limit minus mode modes no ordered
    ordering point points prescription principal regular retarded separately shell sign sine
    spatial structure symbolic term terms test they time transform value vanishes verify
    wightman zero
    """.split()  # noqa: SIM905 - keep this closed vocabulary compact
)
_FOUR_DIMENSIONAL = re.compile(r"\b(?:four|4)[- ]dimensional\b")
_PHOTON_CONFLICT = re.compile(
    r"\b(?:not|never|don't|shouldn't|avoid|exclude|except|compare|contrast|versus|vs|whether|"
    r"interact\w*|perturb\w*|massive|proca|coulomb|landau|axial|temporal|"
    r"non[- ]?covariant|thermal|temperature|curved|euclidean|retarded|advanced|"
    r"momentum[- ]space|position[- ]space|off[- ]shell|quote|mentions?|wording)\b"
)
_FREE_PHOTON = re.compile(
    r"\bfree\s+(?:electromagnetic(?:\s+(?:potential|field))|photon(?:\s+field)?)\b"
)
_PHOTON_INDEX = r"(?:mu|nu|alpha|beta|rho|sigma|[a-z])"
_UPPER_PHOTON_INDEX = rf"A\s*\^\s*(?:\{{\s*({_PHOTON_INDEX})\s*\}}|({_PHOTON_INDEX}))"
_PHOTON_COMMUTATOR = re.compile(
    rf"\[\s*{_UPPER_PHOTON_INDEX}\s*\(\s*([a-z])\s*\)\s*,\s*"
    rf"{_UPPER_PHOTON_INDEX}\s*\(\s*([a-z])\s*\)\s*\]"
)
_SCALAR_COMMUTATOR = re.compile(
    r"\[\s*phi\s*\(\s*([a-z])\s*\)\s*,\s*phi\s*\(\s*([a-z])\s*\)\s*\]"
    r"\s*=\s*([+-]?)\s*i\s*(Delta|[A-Z])\s*\(\s*([a-z])\s*-\s*([a-z])\s*\)"
    r"(?!\s*[+*/=-])"
)
_PHOTON_REQUEST = re.compile(
    r"(?:^|,)\s*(?:(?:please|can you|could you|would you)\s+)?"
    r"(?:derive|compute|calculate|obtain|find|give|work out)"
    r"\s+(?:(?:the|photon|potential|commutator)\s+){0,4}$",
    re.IGNORECASE,
)
_PHOTON_RELATIVE = re.compile(
    r"^\s*(?:relative to|in terms of|using)\s+(?:(?:this|the)\s+)?"
    r"(?P<target>Delta|[A-Z]|(?:massless\s+)?scalar\s+commutator)\b"
)
_PHOTON_WORDS = frozenset(
    """
    abelian assumptions bleuler contraction electromagnetic feynman gauge gupta indices lorenz
    multiplier ordered photon potential quantization quantize quantized scalar spacetime upper
    """.split()  # noqa: SIM905 - keep this closed vocabulary compact
)


def _kernel_first_question(text: str, context: RouteContext) -> bool:
    # Only self-contained requests, with no inherited physics to reconcile.
    if context.results or context.latest or context.previous_calls:
        return False
    if tuple(context.user_messages) not in ((), (text,)):
        return False
    return (
        re.search(r"\b(?:if(?! possible\b)|were|would be|suppose|pretend)\b", text, re.IGNORECASE)
        is None
    )


def _kernel_spelling(text: str) -> str:
    return text.translate({0x2212: "-", 0x2013: "-", 0x2019: "'", 0x210F: "hbar", 0x0127: "hbar"})


def _known_kernel_words(text: str, extra: frozenset[str] = frozenset()) -> bool:
    # A specific unrecognized premise should send the whole request to the model.
    return re.search(r"[^\w\s.,;:!?()-]|(?<!\w)-|-(?!\w)", text) is None and set(
        re.findall(r"\w+", text)
    ) <= (_KERNEL_WORDS | _KERNEL_AUXILIARY_WORDS | extra)


def _standard_kernel_signature(text: str) -> bool:
    return bool(_SIGNATURE_DECLARATION.search(text)) and set(_KERNEL_SIGNATURE.findall(text)) == {
        ("+", "-", "-", "-")
    }


def free_scalar_position_kernel(text: str, context: RouteContext = NO_CONTEXT) -> Route | None:
    """Route one explicit position-space request for a canonically normalized massless vacuum scalar."""
    if not _kernel_first_question(text, context):
        return None
    plain = _kernel_spelling(text).casefold()
    if _KERNEL_CONFLICT.search(plain):
        return None
    requests = [
        (sentence, match)
        for sentence in _KERNEL_SENTENCES.split(plain)
        for match in _KERNEL_REQUEST.finditer(sentence)
    ]
    if len(requests) != 1 or len(_KERNEL_OBSERVABLE.findall(plain)) != 1:
        return None
    sentence, request = requests[0]
    if _KERNEL_ALTERNATIVE.search(sentence):
        return None
    separation = _KERNEL_SEPARATION.search(sentence)
    if not _KERNEL_POSITION.search(sentence) and (
        separation is None or len(set(separation.groups())) != 3
    ):
        return None
    if not any(
        {"free", "real", "massless", "scalar"}.issubset(re.findall(r"\w+", item.group()))
        for item in _SCALAR_DECLARATION.finditer(plain)
    ):
        return None
    dimensions = _KERNEL_DIMENSION.findall(plain)
    if (
        not re.search(r"\bminkowski\b", plain)
        or not re.search(r"\bvacuum\b", plain)
        or not _KERNEL_NORMALIZATION.search(plain)
        or (dimensions and set(dimensions) != {("3", "1")})
        or (not dimensions and not _FOUR_DIMENSIONAL.search(plain))
        or _OTHER_DIMENSION.search(plain)
    ):
        return None
    if (
        not _standard_kernel_signature(plain)
        or not _NATURAL_UNITS.search(plain)
        or any(value != "1" for value in _UNIT_VALUE.findall(plain))
        or any(value != "0" for value in _MASS_VALUE.findall(plain))
    ):
        return None
    remaining = _SIGNATURE_DECLARATION.sub(" ", plain)
    for notation in (
        _KERNEL_POSITION,
        _KERNEL_SEPARATION,
        _KERNEL_DIMENSION,
        _FOUR_DIMENSIONAL,
        _NATURAL_UNITS,
        _MASS_VALUE,
    ):
        remaining = notation.sub(" ", remaining)
    remaining = re.sub(
        r"\bsymbolic or distribution tools\b", "symbolic and distribution tools", remaining
    )
    if not _known_kernel_words(remaining, frozenset({"dimensional"})):
        return None
    observable = _OBSERVABLE_NAME[request.group("observable").replace("-", "").replace(" ", "")]
    return Route(
        "free_field_kernel",
        {
            "field": "scalar",
            "observable": observable,
            "mass": "0",
            "representation": "position_integral",
        },
        reason="free_scalar_position_kernel",
    )


def photon_scalar_commutator(text: str, context: RouteContext = NO_CONTEXT) -> Route | None:
    """Relative Feynman-gauge potential commutator with explicit upper indices and scalar sign."""
    if not _kernel_first_question(text, context):
        return None
    syntax = _kernel_spelling(text).translate(
        {
            0x03BC: "mu",
            0x03BD: "nu",
            0x03B1: "alpha",
            0x03B2: "beta",
            0x03C6: "phi",
            0x03D5: "phi",
            0x0394: "Delta",
        }
    )
    syntax = re.sub(r"\\(?:left|right|bigl|bigr|Bigl|Bigr)\b|\$|\\[()]", "", syntax)
    syntax = re.sub(r"\\(?=mu\b|nu\b|alpha\b|beta\b|rho\b|sigma\b|phi\b|Delta\b)", "", syntax)
    syntax = syntax.replace(r"\mathrm{i}", "i")
    plain = syntax.casefold()
    if (
        _PHOTON_CONFLICT.search(plain)
        or set(_KERNEL_OBSERVABLE.findall(plain)) != {"commutator"}
        or not _FREE_PHOTON.search(plain)
        or not re.search(r"\bcovariant\b", plain)
        or not re.search(r"\bfeynman[- ]gauge\b", plain)
        or not _standard_kernel_signature(plain)
        or not re.search(r"\bmassless\s+(?:real\s+)?scalar\s+commutator\b", plain)
        or any(value != "0" for value in _MASS_VALUE.findall(plain))
        or re.search(r"\bA\s*_", syntax)
    ):
        return None
    photon_matches = list(_PHOTON_COMMUTATOR.finditer(syntax))
    scalar_matches = list(_SCALAR_COMMUTATOR.finditer(syntax))
    if len(photon_matches) != 1 or len(scalar_matches) != 1:
        return None
    photon, scalar = photon_matches[0], scalar_matches[0]
    first_braced, first, x, second_braced, second, y = photon.groups()
    sx, sy, sign, kernel, lx, ly = scalar.groups()
    if sign == "-" or x == y or (first_braced or first) == (second_braced or second):
        return None
    if (sx, sy, lx, ly) != (x, y, x, y):
        return None
    before = _KERNEL_SENTENCES.split(syntax[: photon.start()])[-1]
    relative = _PHOTON_RELATIVE.match(syntax[photon.end() :])
    if not _PHOTON_REQUEST.search(before) or relative is None:
        return None
    target = relative.group("target")
    if target != kernel and not target.endswith("scalar commutator"):
        return None
    remaining = _SCALAR_COMMUTATOR.sub(" ", _PHOTON_COMMUTATOR.sub(" ", syntax)).casefold()
    remaining = _SIGNATURE_DECLARATION.sub(" ", remaining)
    remaining = _MASS_VALUE.sub(" ", remaining)
    remaining = _NATURAL_UNITS.sub(" ", remaining)
    if not _known_kernel_words(remaining, _PHOTON_WORDS | {kernel.casefold()}):
        return None
    return Route(
        "free_field_kernel",
        {
            "field": "photon",
            "observable": "commutator",
            "mass": "0",
            "gauge_parameter": "1",
            "representation": "relative_to_scalar",
        },
        reason="photon_scalar_commutator",
    )


def two_body_decay(text: str, context: RouteContext = NO_CONTEXT) -> Route | None:
    if context.results or context.latest or context.previous_calls:
        return None
    if tuple(context.user_messages) not in ((), (text,)):
        return None
    if (request := read_decay_request(text)) is None:
        return None
    return Route("evaluate_numeric", request.arguments(), reason="two_body_decay")


def bounded_canonical_levels(text: str, context: RouteContext = NO_CONTEXT) -> Route | None:
    if context.results or context.latest or context.previous_calls:
        return None
    if tuple(context.user_messages) not in ((), (text,)):
        return None
    if (request := read_bounded_levels(text)) is None:
        return None
    return Route("statistical_mechanics", request.arguments(), reason="bounded_canonical_levels")


def static_pion_exchange(text: str, context: RouteContext = NO_CONTEXT) -> Route | None:
    from .pion_route import pion_arguments

    if context.previous_calls or any(message != text for message in context.user_messages):
        return None
    args = pion_arguments(text)
    return Route("nuclear_forces", args, "static_pion_exchange") if args else None


def joint_normal_posterior(text: str, context: RouteContext = NO_CONTEXT) -> Route | None:
    from .joint_normal_route import joint_normal_arguments

    if context.previous_calls or any(message != text for message in context.user_messages):
        return None
    arguments = joint_normal_arguments(text)
    if arguments is None:
        return None
    return Route("statistical_model", arguments, "joint_normal_posterior")


def hypothesis_derivation(text: str, context: RouteContext = NO_CONTEXT) -> Route | None:
    """A proof request identifying a published statistical test or theorem."""
    from .hypothesis_names import derivation_entry, theorem_audit_entry

    if context.previous_calls:
        entry_id = theorem_audit_entry(text, context.previous_calls)
    elif any(message != text for message in context.user_messages):
        return None
    else:
        entry_id = derivation_entry(text)
    if entry_id is None:
        return None
    return Route("get_entry", {"id": entry_id}, "hypothesis_derivation")


# --- complex_plane_text: a message that is the workbench's text grammar, nothing else --------------------------
# Structure: EVERY statement of the message reads as the grammar (`agent/complex_text.py`, the same grammar as the
# workbench's `complex-plane-text.ts`), with every number it needs; a prose sentence, a typo'd keyword, a circle without
# a radius or a window without `f` makes the whole message not this grammar. Words: the operation is asked for by a
# verb of the grammar (`integrate`, `winding`, `residue at p`) or, for a plain picture, by the `window` line itself.
# Every value is the user's own text; the one call is the main verb (integrate > residue > winding > picture) and the
# model, which writes the answer, still sees the rest of the message.
_COMPLEX_TEXT_ANSWERS = frozenset({"ok", "unsupported"})


def complex_plane_text(text: str, context: RouteContext = NO_CONTEXT) -> Route | None:
    """`complex_plane` for a message that is entirely the complex-plane text grammar."""
    model = read_complex_text(text)
    if model is None:
        return None
    arguments = main_call(model)
    if arguments is None:
        return None
    return Route(
        "complex_plane",
        arguments,
        reason="complex_plane_text",
        answers=_COMPLEX_TEXT_ANSWERS,
    )


def oriented_si_law(text: str, context: RouteContext = NO_CONTEXT) -> Route | None:
    from .integral_laws import read_law

    if not context.user_messages or context.user_messages[-1] != text or read_law(text) is None:
        return None
    return Route(
        "electromagnetism",
        {"action": "integral_law"},
        reason="oriented_si_law",
        answers=frozenset({"ok", "conditions_not_satisfied"}),
    )


RULES: tuple[Rule, ...] = (
    oriented_si_law,
    static_pion_exchange,
    hypothesis_derivation,
    joint_normal_posterior,
    lagrangian_equations,
    followup_reuse,
    lagrangian_followup,
    ode_analyze,
    explicit_row_column,
    matrix_simplify,
    free_scalar_position_kernel,
    photon_scalar_commutator,
    two_body_decay,
    bounded_canonical_levels,
    complex_plane_text,
    explicit_operation,  # last: the specific rules above read the same sentences with more context
)


def plan_route(user_text: str, context: RouteContext = NO_CONTEXT) -> Route | None:
    """The first rule that applies to this message, or None (the model plans)."""
    for rule in RULES:
        found = rule(user_text, context)
        if found is not None:
            return found
    return None
