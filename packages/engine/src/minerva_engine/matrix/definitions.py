"""`definitions`: a matrix written as an expression of declared matrices, substituted exactly before checking.

A tutoring derivation names blocks (`Sigma_hv = W_h Sigma_0 W_v^T`) and then states an identity between them. The
call may send those names in `definitions` (`{"Sigma_hv": "W_h*Sigma_0*transpose(W_v)"}`) instead of declaring
each as an unrelated matrix, which would make the identity false. Nothing is guessed:

* a defined name is replaced, wherever it stands as a whole name, by its expression **in parentheses** (so no
  precedence changes), after the definition itself was read in the same plain-text syntax and its own earlier
  definitions were substituted; the same single pass never rescans substituted text;
* a definition must read (shapes included) with the declared matrices; a cycle, a name that is also declared in
  `matrices`, has assumptions, or is a function word (`inv`, `tr`, `T`, ...) is refused, never renamed;
* `X^T` of a defined name is read as `transpose(X)` by the same closed rule as for a declared matrix;
* every definition that the expression uses is listed on the result (name, text as sent, expanded text, shape).

Only `identity`, `gradient`, `jacobian` and `hessian` read definitions: the other actions refuse them.
"""

from __future__ import annotations

import re
from collections.abc import Collection

from ..notation.models import InputCode, Normalization, NormalizationKind
from . import mexpr as mx
from .input_reading import read_matrix_text
from .models import MatrixCalculusInput, MatrixDefinitionRead

_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]*\Z")
_WORD = re.compile(r"(?<![A-Za-z0-9_.\\])[A-Za-z][A-Za-z0-9_]*(?![A-Za-z0-9_])")
_RESERVED = frozenset(
    {"inv", "transpose", "tr", "trace", "det", "logdet", "diag", "eye", "log", "ln", "exp", "sqrt"}
    | {"T", "I", "E", "pi", "oo", "e", "sum", "lambda", "in"}
)
_SCALAR_NODES = (
    mx.Num,
    mx.Sym,
    mx.Tr,
    mx.Det,
    mx.LogDet,
    mx.AsScalar,
    mx.SAdd,
    mx.SMul,
    mx.SPow,
    mx.SFun,
)
_EQUALS = re.compile(r"(?<![=<>!])=(?!=)")


def _refuse(message: str, reason: str, *names: str, suggestions: tuple[str, ...] = ()) -> None:
    raise mx.MatrixExprError(
        message,
        reason,
        code=InputCode.MATRIX_DEFINITION_INVALID,
        symbols=names,
        suggestions=suggestions,
    )


def check_names(data: MatrixCalculusInput) -> None:
    """The names of `definitions` are plain, not declared and not reserved."""
    declared = {d.name for d in data.matrices}
    for name in data.definitions:
        if not _NAME.match(name) or name in _RESERVED:
            _refuse(
                f"{name!r} cannot be the name of a definition: use a plain name of letters, digits and "
                "underscores that is not a function word (inv, transpose, tr, det, logdet, eye, T, I, ...)",
                "definition_name_invalid",
                name,
                suggestions=("rename the definition",),
            )
        if name in declared:
            _refuse(
                f"{name} is both declared in `matrices` and defined in `definitions`: it is one or the "
                "other (a defined name is replaced by its expression, a declared one is a free matrix)",
                "definition_name_clash",
                name,
                suggestions=(f"remove {name} from `matrices`", f"remove {name} from `definitions`"),
            )
        if name in data.expression.assumptions:
            _refuse(
                f"{name} is defined in `definitions` and also has scalar assumptions "
                f"{list(data.expression.assumptions[name])}: a definition is an expression, not a "
                "scalar symbol",
                "definition_name_clash",
                name,
                suggestions=(f"remove the assumption on {name}",),
            )


def _expand(
    name: str,
    texts: dict[str, str],
    done: dict[str, str],
    visiting: tuple[str, ...],
) -> str:
    if name in done:
        return done[name]
    if name in visiting:
        cycle = " -> ".join((*visiting[visiting.index(name) :], name))
        _refuse(
            f"the definitions refer to each other ({cycle}): a definition may use declared matrices "
            "and earlier definitions only",
            "definition_cycle",
            *visiting[visiting.index(name) :],
            suggestions=("write each defined matrix in terms of declared matrices",),
        )
    text = texts[name]
    done[name] = substitute(
        text, {n: _expand(n, texts, done, (*visiting, name)) for n in _used(text, texts)}
    )
    return done[name]


def _used(text: str, names: Collection[str]) -> list[str]:
    seen: list[str] = []
    for match in _WORD.finditer(text):
        word = match.group(0)
        after = text[match.end() : match.end() + 1]
        if word in names and after != "(" and word not in seen:
            seen.append(word)
    return seen


def substitute(text: str, expanded: dict[str, str]) -> str:
    """Each whole name of `expanded` in `text` replaced by its expression in parentheses (one pass)."""
    if not expanded:
        return text

    def swap(match: re.Match[str]) -> str:
        word = match.group(0)
        after = match.string[match.end() : match.end() + 1]
        if word in expanded and after != "(":
            return f"({expanded[word]})"
        return word

    return _WORD.sub(swap, text)


def apply_definitions(
    data: MatrixCalculusInput, text: str, read_notes: tuple[Normalization, ...]
) -> tuple[str, tuple[Normalization, ...], list[MatrixDefinitionRead]]:
    """`text` (the expression, already read for `^T` with the defined names too) with the definitions substituted.

    Returns the new text, one `matrix_definition` Normalization per definition used, and the listing for the result.
    """
    if not data.definitions:
        return text, read_notes, []
    shapes = {d.name: d.shape for d in data.matrices}
    ctx = mx.Context(shapes)
    names = set(data.definitions)
    texts: dict[str, str] = {}
    for name, raw in data.definitions.items():
        if _EQUALS.search(raw):
            _refuse(
                f"the definition of {name} is an equation: write only the expression {name} stands for "
                f'(for example {{"{name}": "A*B"}})',
                "definition_unreadable",
                name,
                suggestions=("send the right-hand side only",),
            )
        read, _ = read_matrix_text(raw, shapes.keys() | names, set(data.expression.assumptions))
        texts[name] = read
    done: dict[str, str] = {}
    for name in texts:
        _expand(name, texts, done, ())
    listing: dict[str, MatrixDefinitionRead] = {}
    for name, expanded in done.items():
        try:
            node = mx.parse(expanded, ctx)
            shape = (1, 1) if isinstance(node, _SCALAR_NODES) else mx.shape_of(node, ctx)
        except mx.MatrixExprError as exc:
            _refuse(
                f"the definition of {name} does not read with the declared matrices: {exc}",
                "definition_unreadable",
                name,
                suggestions=(
                    "write it in the plain-text syntax (inv, transpose, tr, *, +, -) of declared matrices",
                ),
            )
        listing[name] = MatrixDefinitionRead(
            name=name, text=data.definitions[name], expanded=expanded, shape=shape, used=False
        )
    out = substitute(text, {n: done[n] for n in _used(text, names)})
    used_directly = _used(text, names)
    needed: set[str] = set()

    def collect(name: str) -> None:
        if name in needed:
            return
        needed.add(name)
        for dep in _used(texts[name], names):
            collect(dep)

    for name in used_directly:
        collect(name)
    for name, item in listing.items():
        item.used = name in needed
    notes = list(read_notes)
    for name in data.definitions:
        if name in needed:
            notes.append(
                Normalization(
                    kind=NormalizationKind.MATRIX_DEFINITION,
                    source=name,
                    target=f"({done[name]})",
                    note=f"{name} is defined in `definitions` as {data.definitions[name]}; "
                    "substituted exactly, in parentheses",
                )
            )
    return out, tuple(notes), list(listing.values())


def definition_lines(listing: list[MatrixDefinitionRead]) -> list[str]:
    """One line per used definition for `assumptions_used` (shown on the card and to the model)."""
    return [
        f"definition: {d.name} := {d.expanded} ({d.shape[0]}x{d.shape[1]}), substituted exactly"
        for d in listing
        if d.used
    ] + [f"definition not used by the expression: {d.name}" for d in listing if not d.used]


def drop_defined_invertible(data: MatrixCalculusInput) -> MatrixCalculusInput:
    """`invertible` may name a defined matrix; the inverse of its expression is checked where it exists."""
    if not data.definitions or not set(data.invertible) & set(data.definitions):
        return data
    kept = [n for n in data.invertible if n not in data.definitions]
    return data.model_copy(update={"invertible": kept})
