r"""Argument shapes a model gets wrong in predictable ways, repaired from a closed list.

A small model sends `"X, Y, s"` where the schema wants `["X", "Y", "s"]`, a JSON object as a string, an
`expression` where the tool's one formula field is `lagrangian`, or one equation where a list is expected.
Each of these has exactly one sensible reading, and the schema says what the tool wants; guessing is never
needed. This module changes the *shape* of an argument (never a formula: that is `mathinput`'s transport
cleaning) and reports each change, so the trace and the model see what was done.

Repairs, in this order, each only when the schema decides the target:

* a field the tool does not have, named like a formula (`expression`, `expr`, `formula`, `input`, `equation`), becomes the
  tool's only formula field when that field is absent;
* a string given where a list of names is wanted is split on commas (`"X, Y, s"`, `"[X, Y]"`) when every piece
  is a valid name;
* a string given where a list of formulas is wanted becomes a one-item list;
* a JSON string given where an object or list is wanted is parsed (also when its quotes are escaped once more,
  `[\"t\"]`), a backslash that starts LaTeX (`\dot`,
  `\theta`) kept as a backslash rather than read as a JSON escape;
* an explicitly discriminated union of object models accepts a JSON-encoded object. Its JSON string values
  retain their standard escapes and the decoded object goes through the normal discriminator validation;
* a number given where text is wanted becomes its text (`_coerce_numbers`, the same rule `execute` applies, so
  that validity, the trace and the call key agree).
* a theorem (`gradient_theorem`, `divergence_theorem`, `stokes_theorem`) sent with no `expression` and exactly one
  declared field of the kind the theorem takes (a scalar for the gradient theorem, a vector for the others)
  gets that field's name as its expression: the theorem is about that field and there is no other reading.
* a declared matrix whose `entries` is one flat row-major list (sized `rows` x `cols`, or n x n when n^2 entries
  come with no size) is reshaped into rows; a size given together with entries of exactly that shape is dropped
  (it says nothing the entries do not). A flat list of the wrong length, or a size that contradicts the entries,
  is not touched and is refused with both shapes named.
* `assumptions: {"X": ["real"]}` for a declared matrix of a gradient, Jacobian, Hessian or identity call is dropped
  (those actions are over the reals already); any other assumption on a matrix stays refused.
* in the unit tools, a quantity name written in LaTeX (`\dot{r}`, `\theta`) becomes the symbol the parser
  reads it as (`r_dot`, `theta`), by the engine's closed grammar (`plain_quantity_name`).

Anything else stays an `invalid_arguments` refusal with the per-field message.
"""

from __future__ import annotations

import json
import math
import re
import types
from collections.abc import Mapping
from decimal import Decimal
from typing import Annotated, Any, Union, get_args, get_origin

from minerva_engine.notation.models import Normalization, NormalizationKind
from minerva_engine.pi_groups import plain_quantity_name
from pydantic import BaseModel

from .mathinput import MATH_FIELDS, MATH_LIST_FIELDS

# Names a model uses for "the formula" in a tool whose formula field is called something else.
FORMULA_ALIASES = ("expression", "expr", "formula", "input", "math", "integrand", "equation")
_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
# How a tool's own validator says that it names every argument it does not have (`tools` then adds no line of its own).
ARGUMENT_REFUSED = "because of an argument this tool does not have"


def _unwrap(annotation: Any) -> Any:
    """`X | None` -> `X`."""
    if get_origin(annotation) in (Union, types.UnionType):
        options = [a for a in get_args(annotation) if a is not type(None)]
        if len(options) == 1:
            return options[0]
    return annotation


def _is_list_of_str(annotation: Any) -> bool:
    annotation = _unwrap(annotation)
    return get_origin(annotation) is list and get_args(annotation) == (str,)


def _is_container(annotation: Any) -> bool:
    annotation = _unwrap(annotation)
    return get_origin(annotation) in (list, dict) or (
        isinstance(annotation, type) and issubclass(annotation, BaseModel)
    )


def _is_discriminated_object(info: Any) -> bool:
    members = get_args(info.annotation)
    return (
        isinstance(info.discriminator, str)
        and get_origin(info.annotation) in (Union, types.UnionType)
        and all(isinstance(member, type) and issubclass(member, BaseModel) for member in members)
    )


def _unique_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON object keys")
    return result


def _invalid_json_constant(_: str) -> Any:
    raise ValueError("nonfinite JSON value")


def _finite_json_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise ValueError("JSON number is outside the finite float range")
    return value


def _read_json_object(value: str) -> dict[str, Any] | None:
    if not value.lstrip().startswith("{"):
        return None
    try:
        decoded = json.loads(
            value,
            object_pairs_hook=_unique_json_keys,
            parse_constant=_invalid_json_constant,
            parse_float=_finite_json_float,
        )
    except (ValueError, RecursionError):
        return None
    return decoded if isinstance(decoded, dict) else None


def _note(field: str, before: str, after: str, why: str) -> Normalization:
    return Normalization(
        kind=NormalizationKind.SHAPE, source=f"{field}: {before}", target=after, note=why
    )


_EMPTY: tuple[Any, ...] = (None, "", "{}", "[]", "null", {}, [])


def _split_names(text: str) -> list[str] | None:
    pieces = [p.strip().strip("'\"") for p in text.strip().strip("[]").split(",")]
    if pieces and all(_NAME.fullmatch(p) for p in pieces):
        return pieces
    return None


def _formula_list_as_text(text: Any) -> list[str] | None:
    """`["x' = y", "y' = -x"]` sent as one string: its formulas, or None unless all of it is a JSON list of text."""
    if not isinstance(text, str) or not (text.strip()[:1] == "[" and text.strip()[-1:] == "]"):
        return None
    for candidate in (text, text.replace('\\"', '"')):
        try:
            decoded = json.loads(_keep_latex_backslashes(candidate))
        except (ValueError, RecursionError):
            continue
        if (
            isinstance(decoded, list)
            and decoded
            and all(isinstance(item, str) and item.strip() for item in decoded)
        ):
            return decoded
        return None
    return None


def _is_pair(info: Any) -> bool:
    """A list field the schema fixes at exactly two items (an interval's ends)."""
    low = high = None
    for item in getattr(info, "metadata", ()):
        low = getattr(item, "min_length", low)
        high = getattr(item, "max_length", high)
    return low == 2 and high == 2


def _split_interval(text: str) -> list[str] | None:
    """`[a, b]` or `(a, b)` (exactly two items, brackets balanced, quotes allowed) -> [a, b]; anything else None."""
    body = text.strip()
    if len(body) < 5 or (body[0], body[-1]) not in {("[", "]"), ("(", ")")}:
        return None
    depth, cuts = 0, []
    for index, char in enumerate(body[1:-1], start=1):
        if char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
            if depth < 0:
                return None
        elif char == "," and depth == 0:
            cuts.append(index)
    if depth != 0 or len(cuts) != 1:
        return None
    pieces = [body[1 : cuts[0]].strip(), body[cuts[0] + 1 : -1].strip()]
    pieces = [piece.strip("'\"").strip() for piece in pieces]
    return pieces if all(pieces) and not any(p[:1] in "[{" for p in pieces) else None


def repair_arguments(
    model: type[BaseModel], arguments: dict[str, Any]
) -> tuple[dict[str, Any], tuple[Normalization, ...]]:
    """`arguments` with the repairable shape errors fixed (the same dict when there are none), and the changes."""
    fields = model.model_fields
    out = dict(arguments)
    notes: list[Normalization] = []

    # A strict tool refuses a call for an argument it does not have. One that is empty says nothing: leave it out.
    if model.model_config.get("extra") == "forbid":
        known = set(fields) | {f.alias for f in fields.values() if f.alias}
        for name in [n for n in out if n not in known and out[n] in _EMPTY]:
            notes.append(_note(name, "empty", "left out", "this tool has no such argument"))
            del out[name]

    if model.__name__ in {"StochasticProcessInput", "FreeFieldKernelInput"}:
        parameters = out.get("parameters")
        if isinstance(parameters, dict):
            repaired = dict(parameters)
            for symbol, kinds in parameters.items():
                if (
                    isinstance(kinds, list)
                    and len(kinds) == 1
                    and kinds[0] in ("real", "positive", "nonnegative")
                ):
                    repaired[symbol] = kinds[0]
                    notes.append(
                        _note(
                            "parameters", str(kinds), kinds[0], "read one declared parameter domain"
                        )
                    )
            if repaired != parameters:
                out["parameters"] = repaired

    # A model sometimes repeats a real mode or the explicit state domain among its
    # scalar parameters. Remove only an identical assumption; conflicting ones stay visible.
    if model.__name__ == "FieldQuantizationInput":
        assumptions = out.get("assumptions")
        coords, velocities = out.get("coordinates", []), out.get("velocities", [])
        if (
            isinstance(assumptions, dict)
            and isinstance(coords, list)
            and isinstance(velocities, list)
        ):
            repeated = {
                name
                for name in (*coords, *velocities)
                if isinstance(name, str) and assumptions.get(name) == ["real"]
            }
            if repeated:
                out["assumptions"] = {
                    name: flags for name, flags in assumptions.items() if name not in repeated
                }
                for name in sorted(repeated):
                    notes.append(
                        _note(
                            "assumptions",
                            name,
                            name,
                            "real domain already declared by the real mode",
                        )
                    )
    elif model.__name__ == "StochasticProcessInput" and out.get("action") == "generator":
        params, state = out.get("parameters"), out.get("state", "x")
        domain = out.get("state_domain", "real")
        if (
            isinstance(params, dict)
            and isinstance(state, str)
            and domain in ("real", "positive")
            and params.get(state) == domain
        ):
            out["parameters"] = {name: kind for name, kind in params.items() if name != state}
            notes.append(
                _note(
                    "parameters",
                    state,
                    state,
                    "same domain already declared for the diffusion state",
                )
            )

    formula_fields = [f for f in fields if f in MATH_FIELDS]
    if len(formula_fields) == 1 and formula_fields[0] not in out:
        for alias in FORMULA_ALIASES:
            if alias in out and alias not in fields and isinstance(out[alias], str):
                out[formula_fields[0]] = out.pop(alias)
                notes.append(
                    _note(
                        alias,
                        "the formula",
                        formula_fields[0],
                        f"this tool's formula is `{formula_fields[0]}`",
                    )
                )
                break

    for name, value in list(out.items()):
        info = fields.get(name)
        if info is not None and _is_list_of_str(info.annotation) and name in MATH_LIST_FIELDS:
            sent = value[0] if isinstance(value, list) and len(value) == 1 else value
            formulas = _formula_list_as_text(sent)
            if formulas is not None:
                out[name] = formulas
                notes.append(
                    _note(
                        name, "a JSON list as text", "a list", "this field takes a list of formulas"
                    )
                )
                continue
        if info is None or not isinstance(value, str):
            continue
        annotation = info.annotation
        if _is_discriminated_object(info):
            decoded = _read_json_object(value)
            if decoded is not None:
                out[name] = decoded
                notes.append(_note(name, "a JSON string", "dict", "this field takes a JSON object"))
            continue
        if _is_list_of_str(annotation) and _is_pair(info):
            ends = _split_interval(value)
            if ends is not None:
                out[name] = ends
                notes.append(
                    _note(name, repr(value), repr(ends), "this field takes a list of two ends")
                )
                continue
        if _is_list_of_str(annotation):
            if name in MATH_LIST_FIELDS:
                out[name] = [value]
                notes.append(_note(name, "one formula", "a list of one", "this field takes a list"))
                continue
            names = _split_names(value)
            if names is not None:
                out[name] = names
                notes.append(
                    _note(name, repr(value), repr(names), "this field takes a list of names")
                )
                continue
        if _is_container(annotation) and value.lstrip()[:1] in "[{":
            try:
                parsed = json.loads(_keep_latex_backslashes(value))
            except ValueError:
                # Encoded twice: `[\"t\", \"r\"]` (the quotes still escaped). Undo the escaped quotes once,
                # nothing else, and the result still has to validate against the schema.
                if '\\"' not in value:
                    continue
                try:
                    parsed = json.loads(_keep_latex_backslashes(value.replace('\\"', '"')))
                except ValueError:
                    continue
            if isinstance(parsed, (list, dict)):
                out[name] = parsed
                notes.append(
                    _note(
                        name,
                        "a JSON string",
                        type(parsed).__name__,
                        "this field takes JSON, not text",
                    )
                )

    for name, value in list(out.items()):
        info = fields.get(name)
        if (
            info is not None
            and isinstance(value, (int, float))
            and not isinstance(value, bool)
            and _unwrap(info.annotation) is str
        ):
            out[name] = str(value)
            notes.append(_note(name, str(value), repr(str(value)), "this field takes text"))

    _equation_to_zero(model, out, notes)
    _kind_wrapper(fields, out, notes)
    _theorem_expression(fields, out, notes)
    _item_keys(fields, out, notes)
    _matrix_shapes(fields, out, notes)
    _real_matrices(fields, out, notes)
    _inequality_assumption_names(model, out, notes)
    _unit_null_is_unknown(fields, out, notes)
    _default_assumption(fields, out, notes)
    _nested_numbers(fields, out, notes)
    _quantity_names(model, out, notes)
    _missing_numeric_action(model, out, notes)

    return (out if notes else arguments), tuple(notes)


# A backslash pair JSON means as an escape when a model writes LaTeX inside a JSON string: `\\`, `\"`, `\/` and
# `\uXXXX`. Every other backslash is LaTeX (`\dot`, and also `\theta`, `\nu`, `\beta`, whose `\t`, `\n`, `\b`
# are valid JSON escapes that would silently become a tab, a newline or a backspace).
_JSON_ESCAPE = re.compile(r'\\(\\|"|/|u[0-9a-fA-F]{4}|.)', re.DOTALL)


def _keep_latex_backslashes(text: str) -> str:
    return _JSON_ESCAPE.sub(
        lambda m: m.group(0) if len(m.group(1)) > 1 or m.group(1) in '\\"/' else "\\" + m.group(0),
        text,
    )


# Tools whose names are quantities, and the fields that hold names: a name the model wrote in LaTeX
# (`\dot{r}`, `\theta`) is the symbol the parser makes of it (`r_dot`, `theta`). Only a name that is not
# already a valid name is touched, and only into one the engine's closed grammar accepts.
_QUANTITY_NAME_TOOLS = {
    "UnitsCheckArgs": ("quantities", "unknown"),
    "DimensionalArgs": ("quantities", "unknown", "repeating"),
}


def _rename(text: Any, changed: list[tuple[str, str]]) -> Any:
    if not isinstance(text, str) or _NAME.fullmatch(text):
        return text
    plain = plain_quantity_name(text)
    if plain is None:
        return text
    changed.append((text, plain))
    return plain


def _quantity_names(
    model: type[BaseModel], out: dict[str, Any], notes: list[Normalization]
) -> None:
    for field in _QUANTITY_NAME_TOOLS.get(model.__name__, ()):
        value = out.get(field)
        changed: list[tuple[str, str]] = []
        if isinstance(value, str):
            out[field] = _rename(value, changed)
        elif isinstance(value, list):
            out[field] = [
                {**item, "name": _rename(item["name"], changed)}
                if isinstance(item, dict) and "name" in item
                else _rename(item, changed)
                for item in value
            ]
        if changed:
            notes.append(
                _note(
                    field,
                    ", ".join(before for before, _ in changed),
                    ", ".join(after for _, after in changed),
                    "a quantity is named by its symbol: \\dot{r} is r_dot, \\theta is theta",
                )
            )


# Tools whose one formula is a quantity (not an equation) and the field that holds it. A relation read from a
# numbered equation arrives as `Q = 0`, and `Q` alone is the only reading: the tool differentiates the quantity.
_QUANTITY_FIELDS = {"TimeDerivativeArgs": "latex"}
_EQUALS_ZERO = re.compile(r"^(?P<lhs>[^=]+?)\s*=\s*0\s*$")


def _equation_to_zero(
    model: type[BaseModel], out: dict[str, Any], notes: list[Normalization]
) -> None:
    """`Q = 0` sent where a quantity `Q` is wanted (one `=`, the right side exactly 0): `Q`, shown as a repair.
    `Q = 5` or `Q = f` is not touched: that is a different statement and stays the tool's own refusal."""
    name = _QUANTITY_FIELDS.get(model.__name__)
    value = out.get(name) if name else None
    if name is None or not isinstance(value, str):
        return
    match = _EQUALS_ZERO.match(value.strip())
    if match is None or "\\le" in value or "\\ge" in value:
        return
    out[name] = match.group("lhs").strip()
    notes.append(
        _note(
            name,
            "an equation `Q = 0`",
            "the quantity `Q`",
            "this tool takes the quantity, not an equation",
        )
    )


def _tags(info: Any) -> dict[str, Any]:
    """tag -> model class, for a field whose type is a union chosen by a tag (`Field(discriminator="kind")`)."""
    tag = getattr(info, "discriminator", None)
    if not isinstance(tag, str):
        return {}
    found: dict[str, Any] = {}
    for member in get_args(info.annotation):
        member_field = getattr(member, "model_fields", {}).get(tag)
        if member_field is not None and isinstance(member_field.default, str):
            found[member_field.default] = member
    return found


def _kind_wrapper(
    fields: Mapping[str, Any], out: dict[str, Any], notes: list[Normalization]
) -> None:
    """`{"level_family": {...}}` for `{"kind": "level_family", ...}`: the member nested under its own tag.

    Closed rule: the value is an object with exactly one key, that key is one of the union's tags and its value
    is an object that is not tagged differently. Anything else (two keys, an unknown key) is left to the
    validation message, never guessed."""
    for name, value in list(out.items()):
        info = fields.get(name)
        tags = _tags(info) if info is not None else {}
        if not tags or not isinstance(value, dict) or len(value) != 1:
            continue
        ((key, inner),) = value.items()
        if key not in tags or not isinstance(inner, dict) or inner.get("kind", key) != key:
            continue
        out[name] = {**inner, "kind": key}
        notes.append(
            _note(
                name,
                f"{{{key!r}: {{...}}}}",
                f"{{'kind': {key!r}, ...}}",
                "the system's type is its `kind` key, not an outer key",
            )
        )


def _plain_number(value: float) -> str:
    """A number written as text without an exponent (`1e-05` is `0.00001`): the digits the model sent, no more."""
    if isinstance(value, int):
        return str(value)
    return format(Decimal(repr(value)), "f")


def _bare(annotation: Any) -> Any:
    """`Annotated[X, ...]` -> `X` and `X | None` -> `X`, recursively."""
    while True:
        if get_origin(annotation) is Annotated:
            annotation = get_args(annotation)[0]
            continue
        inner = _unwrap(annotation)
        if inner is annotation:
            return annotation
        annotation = inner


def _stringify(annotation: Any, value: Any) -> tuple[Any, bool]:
    """`value` with every number put where the schema wants text (a list of text, a model's text field),
    and whether anything changed. Numbers stay numbers wherever the schema takes a number (and an integer where
    the schema takes an integer or text, as the Markov matrix does)."""
    annotation = _bare(annotation)
    if get_origin(annotation) in (Union, types.UnionType):
        options = [_bare(a) for a in get_args(annotation) if a is not type(None)]
        if str in options and isinstance(value, float) and not isinstance(value, bool):
            return _plain_number(value), True
        if str in options and isinstance(value, int) and not isinstance(value, bool):
            return (value, False) if int in options else (str(value), True)
        return value, False
    if annotation is str:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return _plain_number(value), True
        return value, False
    if get_origin(annotation) is dict and isinstance(value, dict):
        _, inner = get_args(annotation)
        pairs = {key: _stringify(inner, item) for key, item in value.items()}
        if any(changed for _, changed in pairs.values()):
            return {key: item for key, (item, _) in pairs.items()}, True
        return value, False
    if get_origin(annotation) is list and isinstance(value, list):
        (inner,) = get_args(annotation)
        items = [_stringify(inner, item) for item in value]
        if any(changed for _, changed in items):
            return [item for item, _ in items], True
        return value, False
    if (
        isinstance(annotation, type)
        and issubclass(annotation, BaseModel)
        and isinstance(value, dict)
    ):
        out = dict(value)
        changed = False
        for key, item in value.items():
            info = annotation.model_fields.get(key)
            if info is not None:
                new, did = _stringify(info.annotation, item)
                if did:
                    out[key] = new
                    changed = True
        return (out, True) if changed else (value, False)
    return value, False


def _nested_numbers(
    fields: Mapping[str, Any], out: dict[str, Any], notes: list[Normalization]
) -> None:
    """`components: [1, 0, 0]` inside a list of objects, where the tool takes text: 1 is "1"."""
    for name, value in list(out.items()):
        info = fields.get(name)
        if info is None or not isinstance(value, (list, dict)):
            continue
        annotation = info.annotation
        if isinstance(value, dict) and isinstance(info.discriminator, str):
            tag = value.get(info.discriminator)
            if isinstance(tag, str):
                annotation = _tags(info).get(tag, annotation)
        new, changed = _stringify(annotation, value)
        if changed:
            out[name] = new
            notes.append(
                _note(
                    name,
                    "numbers",
                    "text",
                    "this field takes text, so each number is written as text",
                )
            )


# Keys a model was seen to use for a list item's field (2026-11-18 live traces), with the field the tool means.
# Closed: a key is renamed only when the item has no field of the right name already.
_ITEM_KEY_ALIASES: dict[str, dict[str, str]] = {"matrices": {"symbol": "name"}}


def _item_keys(fields: Mapping[str, Any], out: dict[str, Any], notes: list[Normalization]) -> None:
    """`matrices: [{"symbol": "A", ...}]` -> `name`; and a condition without `unknown` when exactly one
    unknown is listed (`unknowns: ["x"]`), which can only mean that one."""
    for name, aliases in _ITEM_KEY_ALIASES.items():
        items = out.get(name)
        if name not in fields or not isinstance(items, list):
            continue
        fixed: list[Any] = []
        changed = False
        for item in items:
            if isinstance(item, dict):
                for alias, right in aliases.items():
                    if alias in item and right not in item:
                        item = {right if k == alias else k: v for k, v in item.items()}
                        changed = True
            fixed.append(item)
        if changed:
            out[name] = fixed
            notes.append(
                _note(
                    name,
                    "items keyed by a symbol",
                    "items keyed by name",
                    "each item is named by `name`",
                )
            )
    conditions, unknowns = out.get("conditions"), out.get("unknowns")
    if (
        "conditions" in fields
        and "unknowns" in fields
        and isinstance(conditions, list)
        and isinstance(unknowns, list)
        and len(unknowns) == 1
        and isinstance(unknowns[0], str)
        and any(isinstance(c, dict) and "unknown" not in c for c in conditions)
    ):
        out["conditions"] = [
            {"unknown": unknowns[0], **c} if isinstance(c, dict) and "unknown" not in c else c
            for c in conditions
        ]
        notes.append(
            _note(
                "conditions",
                "conditions without an unknown",
                f"unknown {unknowns[0]!r}",
                "the one listed unknown is the one every condition is about",
            )
        )


def _matrix_shapes(
    fields: Mapping[str, Any], out: dict[str, Any], notes: list[Normalization]
) -> None:
    """Two closed shape repairs on `matrices: [{"name", "entries", "rows", "cols"}]`, each with one reading.

    * `entries` as one flat list of entry texts, whose length is exactly rows x cols (cols defaults to rows; with
      no size, a perfect square n x n): the entries read row-major. Any other length is left to the refusal.
    * a size (`rows` and/or `cols`) next to entries of exactly that shape: the size is redundant, dropped.
      A size that contradicts the entries is left to the refusal, which names both shapes."""
    items = out.get("matrices")
    if "matrices" not in fields or not isinstance(items, list):
        return
    fixed: list[Any] = []
    for item in items:
        if not isinstance(item, dict) or not isinstance(item.get("entries"), list):
            fixed.append(item)
            continue
        original, item = item, dict(item)
        name = item.get("name", "matrix")
        entries = item["entries"]
        rows, cols = item.get("rows"), item.get("cols")
        sizes = [v for v in (rows, cols) if v is not None]
        if (
            all(type(v) is int and v >= 1 for v in sizes)
            and entries
            and not any(isinstance(e, (list, dict)) for e in entries)
        ):
            count = len(entries)
            if rows is None and cols is None:
                side = int(count**0.5)
                shape = (side, side) if side * side == count else None
            elif rows is not None:
                shape = (rows, cols if cols is not None else rows)
            else:
                shape = None  # a column count alone does not say the rows
            if shape is not None and shape[0] * shape[1] == count:
                item["entries"] = [
                    list(entries[r * shape[1] : (r + 1) * shape[1]]) for r in range(shape[0])
                ]
                notes.append(
                    _note(
                        f"matrices.{name}.entries",
                        f"a flat list of {count}",
                        f"{shape[0]}x{shape[1]} rows",
                        f"entries reshaped to {shape[0]}x{shape[1]} row-major",
                    )
                )
                entries = item["entries"]
        if (
            sizes
            and entries
            and all(isinstance(r, list) for r in entries)
            and all(type(v) is int for v in sizes)
        ):
            actual = (len(entries), len(entries[0]))
            if (rows is None or rows == actual[0]) and (
                (cols if cols is not None else rows) in (None, actual[1])
            ):
                dropped = ", ".join(f"{k}={item.pop(k)}" for k in ("rows", "cols") if k in item)
                notes.append(
                    _note(
                        f"matrices.{name}",
                        f"entries {actual[0]}x{actual[1]} and also {dropped}",
                        "entries only",
                        "the entries already give the size",
                    )
                )
        fixed.append(item if item != original else original)
    if any(a is not b for a, b in zip(fixed, items, strict=True)):
        out["matrices"] = fixed


# Actions whose matrices are real by definition: `real` said of one of them changes nothing.
_REAL_FIELD_ACTIONS = {"gradient", "jacobian", "hessian", "identity"}


def _real_matrices(
    fields: Mapping[str, Any], out: dict[str, Any], notes: list[Normalization]
) -> None:
    """`assumptions: {"X": ["real"]}` for a declared matrix of a gradient, Jacobian, Hessian or identity call:
    those actions work over the reals, so the assumption is already the case and is dropped (the engine
    refuses a scalar assumption on a matrix). Any other assumption on a matrix (`positive`) is left to the
    refusal, which says what to do; a matrix is never read as a scalar here."""
    items, assumptions = out.get("matrices"), out.get("assumptions")
    if (
        "matrices" not in fields
        or "assumptions" not in fields
        or out.get("action") not in _REAL_FIELD_ACTIONS
        or not isinstance(items, list)
        or not isinstance(assumptions, dict)
    ):
        return
    declared = {i["name"] for i in items if isinstance(i, dict) and isinstance(i.get("name"), str)}
    cleaned: dict[str, Any] = {}
    dropped: list[str] = []
    for symbol, flags in assumptions.items():
        if symbol in declared and isinstance(flags, list) and "real" in flags:
            dropped.append(symbol)
            kept = [f for f in flags if f != "real"]
            if kept:
                cleaned[symbol] = kept
        else:
            cleaned[symbol] = flags
    if dropped:
        out["assumptions"] = cleaned
        notes.append(
            _note(
                "assumptions",
                "real for " + ", ".join(dropped),
                "nothing",
                "a declared matrix is real in this action, so the assumption is already the case",
            )
        )


def _inequality_assumption_names(
    model: type[BaseModel], out: dict[str, Any], notes: list[Normalization]
) -> None:
    """`check_inequality` with `assumptions: ["x", "y"]` (a list of names, no properties): every symbol of an
    inequality is real in that tool, so the names are read as `{"x": ["real"], ...}`, shown as a normalization.
    Only there: in another tool a list of names carries no property to read, and the schema error stays."""
    value = out.get("assumptions")
    if (
        model.__name__ != "CheckInequalityArgs"
        or not isinstance(value, list)
        or not value
        or not all(isinstance(v, str) and _NAME.fullmatch(v.strip()) for v in value)
    ):
        return
    names = [v.strip() for v in value]
    out["assumptions"] = {n: ["real"] for n in names}
    notes.append(
        _note(
            "assumptions",
            repr(names),
            repr(out["assumptions"]),
            "a list of names states no property; every symbol here is real, so each is read as real "
            "(give the interval or sign the user stated in `domain` or `assumptions`)",
        )
    )


def _unit_null_is_unknown(
    fields: Mapping[str, Any], out: dict[str, Any], notes: list[Normalization]
) -> None:
    """`quantities: [{"name": "C_3", "unit": null}]` with no kind is how a model says "I do not know the unit of
    C_3, and that is what I want": the name moves to `unknown`. An entry that gives a kind, or a unit, is left
    alone, and an entry with neither key is still refused."""
    items = out.get("quantities")
    unknown = fields.get("unknown")
    if (
        "quantities" not in fields
        or unknown is None
        or not _is_list_of_str(unknown.annotation)
        or not isinstance(items, list)
    ):
        return
    asked = [
        i
        for i in items
        if isinstance(i, dict)
        and isinstance(i.get("name"), str)
        and "unit" in i
        and i["unit"] is None
        and i.get("kind") is None
    ]
    if not asked:
        return
    current = out.get("unknown")
    listed = [u for u in current if isinstance(u, str)] if isinstance(current, list) else []
    names = [i["name"] for i in asked if i["name"] not in listed]
    out["quantities"] = [i for i in items if not any(i is a for a in asked)]
    out["unknown"] = [*listed, *names]
    notes.append(
        _note(
            "quantities",
            ", ".join(f"{i['name']} (unit: null)" for i in asked),
            "unknown: " + ", ".join(i["name"] for i in asked),
            "a quantity with no unit and no kind is the one whose unit is asked for",
        )
    )


def _default_assumption(
    fields: Mapping[str, Any], out: dict[str, Any], notes: list[Normalization]
) -> None:
    """`assumptions: {"x": ["complex"]}`: complex is what every symbol is unless declared otherwise, so stating
    it changes nothing. It is not a declarable assumption (the tool refuses it); drop it, never the others."""
    assumptions = out.get("assumptions")
    if "assumptions" not in fields or not isinstance(assumptions, dict):
        return
    cleaned: dict[str, Any] = {}
    changed = False
    for symbol, items in assumptions.items():
        if isinstance(items, list) and "complex" in items:
            changed = True
            kept = [i for i in items if i != "complex"]
            if kept:  # a symbol that only said "complex" has nothing left to declare
                cleaned[symbol] = kept
        else:
            cleaned[symbol] = items
    if changed:
        out["assumptions"] = cleaned
        notes.append(
            _note(
                "assumptions",
                "complex",
                "nothing",
                "symbols are complex unless declared, so it is already the case",
            )
        )


_THEOREM_FIELD_KIND = {
    "gradient_theorem": "scalar",
    "divergence_theorem": "vector",
    "stokes_theorem": "vector",
}


def _missing_numeric_action(
    model: type[BaseModel], out: dict[str, Any], notes: list[Normalization]
) -> None:
    """An expression with at most values and no action is `evaluate`: every other action needs a field of its own
    (data, points, counts, a bracket), and an equation would be a root."""
    if model.__name__ != "NumericArgs" or out.get("action") not in (None, ""):
        return
    latex = out.get("latex")
    given = {name for name, value in out.items() if value not in (None, "", [], {})}
    plain = {"latex", "values", "assumptions", "digits", "format"}
    if isinstance(latex, str) and latex.strip() and "=" not in latex and given <= plain:
        out["action"] = "evaluate"
        notes.append(_note("action", "missing", "evaluate", "an expression and its values only"))


def _theorem_expression(
    fields: dict[str, Any], out: dict[str, Any], notes: list[Normalization]
) -> None:
    """A theorem about the one declared field of its kind, sent without an expression, is about that field."""
    wanted = _THEOREM_FIELD_KIND.get(str(out.get("integral")))
    declared = out.get("fields")
    if (
        wanted is None
        or not {"expression", "fields", "integral"} <= set(fields)
        or str(out.get("expression") or "").strip()
        or not isinstance(declared, list)
    ):
        return
    candidates = [
        f["name"]
        for f in declared
        if isinstance(f, dict) and f.get("kind") == wanted and isinstance(f.get("name"), str)
    ]
    if len(declared) == 1 and len(candidates) == 1:
        out["expression"] = candidates[0]
        notes.append(
            _note(
                "expression",
                "(missing)",
                candidates[0],
                f"the theorem is about the one declared {wanted} field {candidates[0]}",
            )
        )
