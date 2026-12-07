"""`m^T`, `X^{T}`, `(x - m)^\\top`: the transpose, read as `transpose(...)` in the gradient actions' text syntax.

A small model writes the textbook spelling of the transpose into the plain-text expression. The text syntax
has `**` (and `^`) only for integer powers, so `m^T*A*m` was refused as "only integer powers are supported".
The spelling is rewritten here, visibly (one `Normalization` per change, shown to the model and kept in the
stored trace), and only where it can mean nothing else:

* the operand is a declared matrix or vector, `inv(...)`/`transpose(...)` of something, or a parenthesised
  expression that mentions a declared matrix;
* the suffix is `.T` (the numpy spelling, always the transpose), or `T`, `{T}`, `\\top`, `{\\top}`, `\\intercal` or `\\mathsf{T}`/`\\mathrm{T}`, and a plain `T` only when
  `T` is not itself a declared matrix or a symbol the call gave assumptions to (then `^T` is a power).

Anything else (`(a + b)^T` of scalars, `tr(A)^T`, `2^T`, a symbolic power) is left as written and refused by
the reader with the sentence "write transpose(m)". The inverse, `transpose(M)` -> `M^T`, is the corruption
operator `syntax:transpose_notation` (`agent/evaluation/corruption.py`).
"""

from __future__ import annotations

import re
from collections.abc import Collection

from ..notation.models import Normalization, NormalizationKind

_WRAPPED = r"(?:\\mathsf\{T\}|\\mathrm\{T\}|\\top|\\intercal|T)"
_SUFFIX = re.compile(
    rf"\^\s*(?:\{{\s*(?P<braced>{_WRAPPED})\s*\}}|(?P<bare>\\top(?![A-Za-z])|\\intercal(?![A-Za-z])|T(?![A-Za-z0-9_])))"
)
_ATTRIBUTE = re.compile(r"\.\s*T(?![A-Za-z0-9_])")
_NAME = re.compile(r"[A-Za-z0-9_]")
_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
_SPELLINGS_OF_T = {"T", r"\mathsf{T}", r"\mathrm{T}"}
MAX_CHANGES = 50


def _open_of(text: str, close: int) -> int | None:
    depth = 0
    for i in range(close, -1, -1):
        if text[i] == ")":
            depth += 1
        elif text[i] == "(":
            depth -= 1
            if depth == 0:
                return i
    return None


def _operand(text: str, caret: int, matrices: Collection[str]) -> tuple[int, str] | None:
    """(start, operand text) of the matrix expression directly left of the caret, or None."""
    end = caret
    while end > 0 and text[end - 1] == " ":
        end -= 1
    if end == 0:
        return None
    last = text[end - 1]
    if _NAME.match(last):
        start = end
        while start > 0 and _NAME.match(text[start - 1]):
            start -= 1
        if start > 0 and text[start - 1] in ".\\":
            return None
        word = text[start:end]
        return (start, word) if word in matrices else None
    if last != ")":
        return None
    open_at = _open_of(text, end - 1)
    if open_at is None:
        return None
    inner = text[open_at + 1 : end - 1]
    start = open_at
    while start > 0 and _NAME.match(text[start - 1]):
        start -= 1
    function = text[start:open_at]
    if function:
        # a function call: only inv(...) and transpose(...) are matrices (tr, det, logdet are scalars)
        return (start, text[start:end]) if function in {"inv", "transpose"} else None
    mentioned = set(_TOKEN.findall(inner))
    return (open_at, inner) if mentioned & set(matrices) else None


def operand_before(text: str, caret: int, matrices: Collection[str]) -> tuple[int, str] | None:
    """(start, text) of the declared matrix expression directly left of `caret`, or None (public `_operand`)."""
    return _operand(text, caret, matrices)


def read_transpose(
    text: str, matrices: Collection[str], symbols: Collection[str] = ()
) -> tuple[str, tuple[Normalization, ...]]:
    """`text` with each unambiguous `operand^T` written `transpose(operand)`, and the changes made.

    `matrices`: the declared matrices and vectors; `symbols`: other names the call declared (assumptions),
    which stop a plain `T` from being read as the transpose. Text without `^` is returned unchanged.
    """
    if "^" not in text and ".T" not in text.replace(" ", ""):
        return text, ()
    t_is_taken = "T" in matrices or "T" in symbols
    notes: list[Normalization] = []
    out = text
    changed = True
    while changed and len(notes) < MAX_CHANGES:
        changed = False
        found_matches = sorted(
            [*_SUFFIX.finditer(out), *_ATTRIBUTE.finditer(out)], key=lambda m: m.start()
        )
        for match in found_matches:
            attribute = (
                match.re is _ATTRIBUTE
            )  # `X.T` is never a power: `T` being declared does not matter
            spelling = "" if attribute else (match.group("braced") or match.group("bare"))
            if not attribute and spelling in _SPELLINGS_OF_T and t_is_taken:
                continue
            found = _operand(out, match.start(), matrices)
            if found is None:
                continue
            start, operand = found
            target = f"transpose({operand})"
            notes.append(
                Normalization(
                    kind=NormalizationKind.TRANSPOSE_NOTATION,
                    source=out[start : match.end()],
                    target=target,
                    note=(
                        "X.T is the transpose of a declared matrix; the syntax here writes transpose(...)"
                        if attribute
                        else "^T is the transpose of a declared matrix; the gradient syntax writes transpose(...)"
                    ),
                )
            )
            out = out[:start] + target + out[match.end() :]
            changed = True
            break  # positions moved: scan again, inner transposes first
    return out, tuple(notes)
