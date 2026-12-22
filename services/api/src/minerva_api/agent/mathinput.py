"""What a tool tells the model about how its mathematical input was read, or why it could not be.

The engine reports two typed records (`minerva_engine.notation.models`): an `InputReading` with the changes made
to read an accepted input (`Xdot` read as the velocity of `X`), and an `InputDiagnostic` for one that could not
be read (a closed `code`, the field, the user's symbols and the spellings that would work). Both are shown to the
model in the same fixed shape by every tool, so a small model reads one convention rather than one prose format
per tool, and the loop can act on the `code` without parsing text.

Nothing here is logged except the `code` (a closed vocabulary, see `tracing.REASON_CODES`): the symbols and
suggestions are the user's names and live only in the stored message.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterator
from typing import Any, Literal

from minerva_engine.notation.models import (
    InputDiagnostic,
    InputReading,
    Normalization,
    NormalizationKind,
)
from minerva_engine.notation.names import read_command_name
from minerva_engine.notation.syntax import choose_syntax
from minerva_engine.notation.transport import (
    clean_transport,
    localize_symbols,
    read_braced_exponents,
    restore_control_escapes,
)

# Every argument that carries mathematics as one string, in every tool (the single list: references
# `@rN`/`@eN`, the scalar-tool guard, hints, dropped-assumption notes and transport cleaning all read it).
MATH_FIELDS = ("latex", "expression", "equation", "lagrangian", "hamiltonian", "integrand")
# Formula arguments of the physics and probability tools that are cleaned like the fields above but are NOT in the
# list above: the list above is read by reference resolution (`@rN`), the scalar-tool guard and the evidence rules,
# which these tools do not take part in (`wkb`'s `potential`, the densities of `random_variable_transform`).
CLEANED_FIELDS_OF: dict[str, tuple[str, ...]] = {
    "wkb": ("potential",),
    "quantum_perturbation": ("potential", "delta_position", "delta_strength"),
    "random_variable_transform": ("density", "second_density"),
}
CLEANED_FIELDS = tuple(dict.fromkeys(f for fields in CLEANED_FIELDS_OF.values() for f in fields))
# Lists of such strings, cleaned only for the tool that has them (`transform` and `inverse` name other things
# elsewhere).
CLEANED_LIST_FIELDS: dict[str, tuple[str, ...]] = {
    "random_variable_transform": ("transform", "inverse"),
    "perturbation_series": ("conditions", "proposed", "frequencies"),
}
# Bare-name arguments of single tools that hold a name or a number: `\\hbar` is the word hbar and `\\omega` the
# name omega (the closed reading of `names.read_command_name`); a number or an expression is left alone.
CLEANED_NAME_FIELDS: dict[str, tuple[str, ...]] = {"wkb": ("hbar", "mass", "energy")}
# Arguments that are lists of such strings.
MATH_LIST_FIELDS = ("equations", "roots")
# Lists of strings that are formulas only in the differential-equation tools (`conditions` of another tool is a
# different kind of text), cleaned like `equations`.
ODE_MATH_LIST_FIELDS = ("conditions", "compare_with")
# Arguments that are grids of entries (a metric; tensor components), read by the engine under `format: auto`
# one syntax for the whole grid when that reads every entry, otherwise entry by entry where unambiguous.
GRID_FIELDS = ("metric",)

# Arguments that hold a bare name (never a formula), and how: one name, a list of names, a mapping keyed by name, or
# a list of objects with a `name`. A model that writes the LaTeX command or the Unicode letter for a Greek name
# (`\nu`, a Unicode Greek letter, `\theta_{1}`, `\hbar`) means the symbol the parser reads that as; `read_command_name` is the one
# closed reading and its inverse is the corruption operator `names:latex_greek`. `coordinates` and the Lagrangian
# tools clean their own declared names (`names.clean_name`), so they are not here.
NAME_FIELDS = (
    "variable",
    "parameter",
    "unknown",
    "small_parameter",
    "time",
    "response",
    "independent",
)
NAME_LIST_FIELDS = (
    "constants",
    "unknowns",
    "unknown",
    "random",
    "cyclic",
    "momenta",
    "invertible",
    "self_commuting",
    "repeating",
    "functions",
    "variables",
    "predictors",
)
# `columns` is the data columns of `evaluate_numeric`: the key of a column is the symbol of the expression.
NAME_KEY_FIELDS = ("assumptions", "values", "parameters", "fixed", "equilibrium", "columns")
NAMED_OBJECT_FIELDS = ("fields", "matrices", "variables")

SyntaxChoice = Literal["auto", "latex", "text"]
FORMAT_DESCRIPTION = (
    "`auto` (default) reads text syntax (`theta_dot`, `*`, `sin(x)`) as text and anything with a "
    "backslash as LaTeX; set `latex` or `text` to say which."
)

# Tools that read `format: auto` by default, and tools whose expression field is text syntax by nature.
AUTO_TOOLS = frozenset(
    {
        "analyze_lagrangian",
        "routh_reduce",
        "search_invariants",
        "find_conserved_quantities",
        "wkb",
        "check_trajectory",
    }
)
TEXT_TOOLS = frozenset(
    {
        "tensor_canonicalize",
        "field_quantization",
        "random_variable_transform",
        "quantum_perturbation",
    }
)
_ASSIGNED = {"lagrangian": "L", "hamiltonian": "H"}


def resolve_syntax(source: str, requested: SyntaxChoice) -> Literal["latex", "text"]:
    """Choose between the two strict parsers; the input itself is never rewritten."""
    if requested != "auto":
        return requested
    return choose_syntax(source)


def strip_assignment(source: str, name: str) -> str:
    """`L = expr` -> `expr` for a single `=` whose left side is exactly `name`; anything else unchanged."""
    left, sign, right = source.partition("=")
    if sign and left.strip() == name and "=" not in right:
        return right.strip()
    return source


def _syntax(tool: str, arguments: dict[str, Any], text: str) -> Literal["latex", "text"]:
    requested = arguments.get("format")
    if requested in ("latex", "text"):
        return requested  # type: ignore[no-any-return]
    if tool in TEXT_TOOLS:
        return "text"
    if requested == "auto" or (requested is None and tool in AUTO_TOOLS):
        return resolve_syntax(text, "auto")
    return "latex"


_EXPECTATION_GLYPH = re.compile(r"(?<!\\)\\mathbb[ \t]+E(?=[ \t]*(?:\\left[ \t]*)?\[)")


def _prepare_text(
    tool: str, arguments: dict[str, Any], key: str, value: str
) -> tuple[str, list[Normalization]]:
    text, notes = clean_transport(value)
    out = list(notes)
    letter = _ASSIGNED.get(key)
    if letter is not None:
        bare = strip_assignment(text, letter)
        if bare != text:
            out.append(
                Normalization(
                    kind=NormalizationKind.ASSIGNMENT,
                    source=f"{letter} =",
                    target="",
                    note="the expression after the equals sign is the one analysed",
                )
            )
            text = bare
    syntax = _syntax(tool, arguments, text)
    text, local = localize_symbols(text, syntax)
    if tool == "expectation" and key == "latex" and syntax == "latex":
        # TeX's one-token argument and its braced form typeset the same glyph.
        text, changes = _EXPECTATION_GLYPH.subn(lambda _: r"\mathbb{E}", text)
        if changes:
            out.append(
                Normalization(
                    kind=NormalizationKind.TRANSPORT,
                    source=r"\mathbb E",
                    target=r"\mathbb{E}",
                    note="braced the single expectation glyph",
                )
            )
    braced: tuple[Normalization, ...] = ()
    if (
        syntax == "text"
    ):  # `x^{-1}` is `x^(-1)` in text syntax only; in LaTeX the braces are the syntax
        text, braced = read_braced_exponents(text)
    return text, [*out, *local, *braced]


_LEFT_SIDE = re.compile(
    r"\s*(?P<name>\\?[A-Za-z]+(?:_\{?\w+\}?)?)\s*(?:\([^()=]*\))?\s*=(?!=)\s*(?P<rest>.+)",
    re.DOTALL,
)


def _strip_named(text: str, names: tuple[str, ...]) -> tuple[str, list[Normalization]]:
    """`x(t) = expr`, `x = expr` -> `expr` for a single `=` after one of `names`; anything else unchanged."""
    match = _LEFT_SIDE.fullmatch(text)
    if match is None or "=" in match["rest"] or match["name"].lstrip("\\") not in names:
        return text, []
    left = text[: match.start("rest")].strip()
    note = "the expression after the equals sign is the one used"
    return match["rest"].strip(), [
        Normalization(kind=NormalizationKind.ASSIGNMENT, source=left, target="", note=note)
    ]


def _curve_entries(
    tool: str, arguments: dict[str, Any], entries: Any, declared: list[Any]
) -> tuple[Any, list[Normalization]]:
    """A mapping {name: expression} of a path or curve: `x(t)` as a key is `x`, each value cleaned like a formula."""
    if not isinstance(entries, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in entries.items()
    ):
        return entries, []
    notes: list[Normalization] = []
    out: dict[str, Any] = {}
    for key, value in entries.items():
        name = key
        called = re.fullmatch(r"\s*(\\?[A-Za-z]\w*)\s*\(\s*\\?\w+\s*\)\s*", key)
        bare = read_command_name(called[1]) or called[1] if called else read_command_name(key)
        if bare is not None and bare != key and bare in declared and bare not in entries:
            name = bare
            notes.append(_name_note(key, name))
        text, found = clean_transport(value)
        text, stripped = _strip_named(text, (name,))
        text, more = _prepare_text(tool, arguments, "path", text)
        out[name] = text
        notes += [*found, *stripped, *more]
    return out, notes


def _clean_nested(
    tool: str, arguments: dict[str, Any]
) -> tuple[dict[str, Any], list[Normalization]]:
    """The formulas that `variation` and `check_trajectory` (`paths`) and `curve_motion` (`curve`, `curves`, `potential`) hold in objects."""
    out = dict(arguments)
    notes: list[Normalization] = []
    inner: dict[str, Any]  # the mapping inside each object, and the names it may declare
    if tool == "variation":
        field, inner = "paths", {"analytic": arguments.get("functions")}
        reading = arguments
    elif tool == "check_trajectory":
        field = "paths"
        inner = {"q": arguments.get("coordinates"), "p": arguments.get("momenta")}
        reading = arguments
        for end in ("lower", "upper"):
            if isinstance(arguments.get(end), str):
                out[end], more = _prepare_text(tool, arguments, end, arguments[end])
                notes += more
    elif tool == "curve_motion":
        declared = arguments.get("coordinates")
        field, inner = "curves", {"curve": declared}
        # One syntax for the whole call, as the tool itself resolves it.
        reading = {**arguments, "format": curve_syntax(arguments)}
        if isinstance(value := arguments.get("potential"), str):
            text, found = clean_transport(value)
            text, stripped = _strip_named(text, ("V", "U"))
            out["potential"], more = _prepare_text(tool, reading, "potential", text)
            notes += [*found, *stripped, *more]
        out["curve"], more = _curve_entries(
            tool, reading, arguments.get("curve"), _listed(declared)
        )
        notes += more
        if "curve" not in arguments:
            del out["curve"]
    else:
        return arguments, []
    items = arguments.get(field)
    if isinstance(items, list):
        cleaned: list[Any] = []
        for item in items:
            for key in [k for k in inner if isinstance(item, dict) and k in item]:
                entries, more = _curve_entries(tool, reading, item[key], _listed(inner[key]))
                item = {**item, key: entries}
                notes += more
            cleaned.append(item)
        out[field] = cleaned
    return out, notes


def _listed(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def curve_syntax(arguments: dict[str, Any]) -> Literal["latex", "text"]:
    """The syntax of a `curve_motion` call: one for all its formulas."""
    requested = arguments.get("format")
    if requested in ("latex", "text"):
        return requested  # type: ignore[no-any-return]

    def texts(value: Any) -> Iterator[str]:
        if isinstance(value, str):
            yield clean_transport(value)[0]
        elif isinstance(value, dict):
            for v in value.values():
                yield from texts(v)
        elif isinstance(value, list):
            for v in value:
                yield from texts(v)

    fields = ("potential", "mass", "curve", "start", "end", "metric", "starts", "start_range")
    fields = (*fields, "start_speed")
    parts = [t for f in fields for t in texts(arguments.get(f))]
    for item in _listed(arguments.get("curves")):
        if isinstance(item, dict):
            parts += [t for f in ("curve", "start", "end") for t in texts(item.get(f))]
    return resolve_syntax(" ".join(parts), "auto")


def prepare_arguments(
    tool: str, arguments: dict[str, Any]
) -> tuple[dict[str, Any], tuple[Normalization, ...]]:
    """The arguments of a call with transport damage removed from every mathematical string, and what changed.

    Runs on the arguments after `@rN` references are filled in and before the call is keyed, validated or
    run, so that a call differing from an earlier one only by `\\*`, a `$` wrapper or `L =` is the same call.
    The list of changes is closed (`notation.transport`); a field that is not a string is left alone.
    """
    out = dict(arguments)
    notes: list[Normalization] = []
    for key in (*MATH_FIELDS, *CLEANED_FIELDS_OF.get(tool, ())):
        value = arguments.get(key)
        if isinstance(value, str):
            out[key], found = _prepare_text(tool, arguments, key, value)
            notes.extend(found)
    list_fields = (
        (*MATH_LIST_FIELDS, *ODE_MATH_LIST_FIELDS) if tool.startswith("ode_") else MATH_LIST_FIELDS
    )
    list_fields = (*list_fields, *CLEANED_LIST_FIELDS.get(tool, ()))
    for key in list_fields:
        values = arguments.get(key)
        if isinstance(values, list) and all(isinstance(v, str) for v in values):
            cleaned: list[str] = []
            for v in values:
                text, found = _prepare_text(tool, arguments, key, v)
                cleaned.append(text)
                notes.extend(found)
            out[key] = cleaned
    out, name_notes = _clean_nested(tool, out)
    notes.extend(name_notes)
    out, name_notes = _clean_names(out)
    notes.extend(name_notes)
    out, name_notes = _python_lambda(tool, out)
    notes.extend(name_notes)
    out, name_notes = _assumed_names(tool, out)
    notes.extend(name_notes)
    for key in CLEANED_NAME_FIELDS.get(tool, ()):
        value = out.get(key)
        if isinstance(value, str):
            restored, _ = restore_control_escapes(value)
            name = read_command_name(restored)
            if name is not None and name != value:
                out[key] = name
                notes.append(_name_note(value, name))
    return (out if notes else arguments), tuple(dict.fromkeys(notes))


def _name_note(source: str, target: str) -> Normalization:
    return Normalization(
        kind=NormalizationKind.NAME_SPELLING,
        source=source,
        target=target,
        note="a declared name is written without the backslash: the command is the symbol of that name",
    )


def map_names(
    arguments: dict[str, Any], change: Callable[[str], str | None]
) -> tuple[dict[str, Any], list[tuple[str, str]]]:
    """A copy of `arguments` with `change(name)` applied to every declared name of the closed field lists above
    (None: leave the name), and the (before, after) of each change. Keys of a mapping are changed only when the
    result collides with no other key, so two names never merge. Used by the cleaning and by its inverse."""
    out = dict(arguments)
    changes: list[tuple[str, str]] = []

    def one(name: str) -> str:
        new = change(name)
        if new is None or new == name:
            return name
        changes.append((name, new))
        return new

    for key in NAME_FIELDS:
        value = arguments.get(key)
        if isinstance(value, str):
            out[key] = one(value)
    for key in NAME_LIST_FIELDS:
        value = arguments.get(key)
        if isinstance(value, list) and value and all(isinstance(v, str) for v in value):
            out[key] = [one(v) for v in value]
    for key in NAME_KEY_FIELDS:
        value = arguments.get(key)
        if isinstance(value, dict) and all(isinstance(k, str) for k in value):
            renamed = {k: change(k) or k for k in value}
            if len(set(renamed.values())) == len(renamed):
                out[key] = {renamed[k]: v for k, v in value.items()}
                changes.extend((k, renamed[k]) for k in value if renamed[k] != k)
    for key in NAMED_OBJECT_FIELDS:
        value = arguments.get(key)
        if isinstance(value, list) and value and all(isinstance(v, dict) for v in value):
            items = []
            for item in value:
                name = item.get("name")
                items.append({**item, "name": one(name)} if isinstance(name, str) else item)
            out[key] = items
    return out, changes


def _clean_names(arguments: dict[str, Any]) -> tuple[dict[str, Any], list[Normalization]]:
    def read(name: str) -> str | None:
        # A name mangled by JSON (TAB + `heta` for `\\theta`) is restored first, by the same closed rule as a formula.
        restored, _ = restore_control_escapes(name)
        return read_command_name(restored)

    out, changes = map_names(arguments, read)
    return out, [_name_note(before, after) for before, after in changes]


_JOINED_NAME = re.compile(r"([A-Za-z]+)(\d+)")


def _latex_formulas(tool: str, arguments: dict[str, Any]) -> list[str]:
    """Every formula of the call when all of them are LaTeX, otherwise an empty list."""
    formulas = [v for k in MATH_FIELDS if isinstance(v := arguments.get(k), str)]
    for key in MATH_LIST_FIELDS:
        values = arguments.get(key)
        if isinstance(values, list):
            formulas.extend(v for v in values if isinstance(v, str))
    if any(_syntax(tool, arguments, f) != "latex" for f in formulas):
        return []
    return formulas


_PYTHON_LAMBDA = frozenset({"lam", "lamda", "lmbda"})


def _python_lambda(
    tool: str, arguments: dict[str, Any]
) -> tuple[dict[str, Any], list[Normalization]]:
    """A declared `lam`, `lamda` or `lmbda` for the `\\lambda` of a LaTeX formula.

    `lambda` is reserved in Python, so models shorten it. The name then stood for no symbol of the formula, and a
    derivative with respect to it was a verified 0. It is read as `lambda` only if every formula is LaTeX, one of
    them has a plain `\\lambda`, none has the short spelling, and the call does not also declare `lambda`."""
    formulas = _latex_formulas(tool, arguments)
    if not any(re.search(r"\\lambda(?![A-Za-z]|\s*_)", f) for f in formulas):
        return arguments, []
    if any(re.search(r"lamb?da|lmbda|lam", re.sub(r"\\[A-Za-z]+", " ", f)) for f in formulas):
        return arguments, []
    seen: set[str] = set()

    def note(name: str) -> None:
        seen.add(name)

    map_names(arguments, note)
    if "lambda" in seen or len(seen & _PYTHON_LAMBDA) != 1:
        return arguments, []
    out, changes = map_names(arguments, lambda n: "lambda" if n in _PYTHON_LAMBDA else None)
    return out, [
        Normalization(
            kind=NormalizationKind.NAME_SPELLING,
            source=before,
            target=after,
            note=f"{before} is the \\lambda of the formula",
        )
        for before, after in changes
    ]


def _assumed_names(
    tool: str, arguments: dict[str, Any]
) -> tuple[dict[str, Any], list[Normalization]]:
    """`assumptions` keyed `g1` for the symbol a LaTeX formula writes `g_1` or `g_{1}`.

    In LaTeX `g1` is never one symbol, so the key says nothing about the formula and the assumption was lost
    without a word (a limit then ran with complex parameters until its time was up). It is read as `g_1` only
    if every formula of the call is LaTeX, one of them has that symbol, none has `g1` as written and `g_1` has no
    assumption of its own."""
    assumed = arguments.get("assumptions")
    if not isinstance(assumed, dict):
        return arguments, []
    formulas = _latex_formulas(tool, arguments)
    if not formulas:
        return arguments, []
    renamed: dict[str, str] = {}
    for name in assumed:
        match = _JOINED_NAME.fullmatch(name) if isinstance(name, str) else None
        if match is None:
            continue
        stem, digits = match.groups()
        target = f"{stem}_{digits}"
        letter = re.escape(stem) if len(stem) == 1 else rf"\\{stem}"
        written = re.compile(
            rf"(?<![A-Za-z\\]){letter}\s*_\s*(?:{digits}(?!\d)|\{{\s*{digits}\s*\}})"
        )
        if len(digits) > 1:
            written = re.compile(rf"(?<![A-Za-z\\]){letter}\s*_\s*\{{\s*{digits}\s*\}}")
        joined = re.compile(rf"(?<![A-Za-z\\]){letter}\s*{digits}(?!\d)")
        if (
            target not in assumed
            and any(written.search(f) for f in formulas)
            and not any(joined.search(f) for f in formulas)
        ):
            renamed[name] = target
    if not renamed:
        return arguments, []
    out = {**arguments, "assumptions": {renamed.get(k, k): v for k, v in assumed.items()}}
    return out, [
        Normalization(
            kind=NormalizationKind.NAME_SPELLING,
            source=name,
            target=target,
            note=f"the assumption on {name} is about the symbol the formula writes {target}",
        )
        for name, target in renamed.items()
    ]


def transport_line(notes: tuple[Normalization, ...]) -> str | None:
    """One line telling the model (and the stored message) what was removed to read a call's input."""
    if not notes:
        return None
    return "input cleaned: " + "; ".join(n.describe() for n in notes)


def input_record(data: dict[str, Any]) -> tuple[InputReading | None, InputDiagnostic | None]:
    """The `reading` and `diagnostic` an engine report carried into a card (nested, or the card's own data)."""
    for inner in (data.get("report"), data.get("result"), data):
        if not isinstance(inner, dict):
            continue
        reading, diagnostic = inner.get("reading"), inner.get("diagnostic")
        if reading is None and diagnostic is None:
            continue
        try:
            return (
                InputReading.model_validate(reading) if reading else None,
                InputDiagnostic.model_validate(diagnostic) if diagnostic else None,
            )
        except ValueError:
            return None, None
    return None, None


def reading_lines(reading: InputReading | None) -> list[str]:
    """One line saying what was changed to read the input; empty when the input was read as written."""
    if reading is None or not reading.normalizations:
        return []
    return ["input: " + "; ".join(n.describe() for n in reading.normalizations)]


def diagnostic_line(status: str, diagnostic: InputDiagnostic | None) -> str | None:
    """The machine-readable form of why an input was refused: one compact JSON object on its own line."""
    if diagnostic is None:
        return None
    payload = {
        "status": "invalid_input" if status == "parse_error" else status,
        "code": diagnostic.code.value,
        "field": diagnostic.field,
        "symbols": diagnostic.symbols,
        "suggestions": diagnostic.suggestions,
        "recoverable": diagnostic.recoverable,
    }
    return "diagnostic: " + json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


# Codes that need a decision from the user or a declaration, not a respelling: no retry instruction for them.
_NEEDS_DECISION = frozenset(
    {
        "ambiguous_derivative",
        "mixed_derivative_spellings",
        "undeclared_dependent",
        "ambiguous_notation",
        "acceleration_in_input",
        "derivative_of_expression",
        "total_derivative_requested",
    }
)
RETRY_INSTRUCTION = (
    "next: rewrite the input as the diagnostic suggests (rename or respell using `suggestions` when given) "
    "and call the tool again; do not answer from your own reasoning as if the tool had run. "
    "For a missing argument, use only the value the user supplied and ask if it is absent."
)


ASK_USER_INSTRUCTION = (
    "next: this is the user's choice and has no default. Ask the user for exactly what the diagnostic names "
    "and end the turn; do not call the tool again this turn with a value the user did not give."
)


def asks_user(diagnostic: InputDiagnostic | None) -> bool:
    """A refusal only the user can resolve (a convention they choose): the model must ask, not retry.
    QA 2026-12-16: the model retried `dirac_algebra` three times on a missing convention instead of asking."""
    return diagnostic is not None and diagnostic.code.value == "convention_missing"


def wants_retry(status: str, diagnostic: InputDiagnostic | None, text: str) -> bool:
    """True for a refusal the model can fix by respelling: a recoverable typed diagnostic that is not a question
    for the user, or the reserved-name refusal (which carries a hint instead of a diagnostic)."""
    if status != "parse_error":
        return False
    if diagnostic is not None:
        return diagnostic.recoverable and diagnostic.code.value not in _NEEDS_DECISION
    return "reserved" in text


def input_lines(
    status: str, reading: InputReading | None, diagnostic: InputDiagnostic | None
) -> tuple[list[str], str | None]:
    """The lines to add to a tool result and the `reason_code` to record (None when there is no diagnostic)."""
    lines = reading_lines(reading)
    line = diagnostic_line(status, diagnostic)
    if line is not None:
        lines.append(line)
    return lines, diagnostic.code.value if diagnostic is not None else None
