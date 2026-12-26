"""The spellings a model sends to the plain-text matrix actions (`gradient`, `jacobian`, `hessian`, `identity`).

Everything here is a closed, visible reading: each change is a `Normalization` shown to the model and kept in the
stored trace, and anything that does not fit a rule is left alone, so the reader refuses it as before.

* `read_matrix_text`: LaTeX for names the call declared (`matrix_latex`) and `X.T` (`transpose_notation`), then the
  existing `^T` reading. The LaTeX reading knows only: a declared name's own LaTeX spelling (`\\Sigma_{XX}` for
  `Sigma_XX`), `X^{-1}` of a declared matrix or a parenthesised expression that mentions one (`inv(X)`),
  `X^{\\top}`/`X^T`, `\\operatorname{tr}`/`\\mathrm{tr}`/`\\text{tr}`, `\\det`, `\\log\\det` and `\\log|X|` (`logdet`),
  `\\cdot`, factors written side by side (`*`: two matrices, a scalar name or number and a matrix, two scalars),
  `\\left(`/`\\right)`, thin spaces, `name_{12}` (`name_12`), `\\log(...)`/`\\ln(...)`/`\\exp(...)`/`\\sqrt{...}` of a
  scalar group, `\\exponentialE^{...}`/`\\mathrm{e}^{...}` (`exp(...)`) and `\\frac{a}{b}` (`(a)/(b)`, the
  parser refuses a matrix denominator). The bold spellings of a declared name (`\\mathbf{x}`, `\\boldsymbol{x}`,
  `\\boldsymbol\\Lambda`, `\\bm{x}`) are read as that matrix by `read_bold_names`, which also renames the
  declaration. It is all or nothing: if anything else in LaTeX is left (`\\sin`, `\\sum`, `_{i}`, a brace) the text
  is returned unchanged and the refusal that names the plain-text spelling stays. A scalar `X^{-1}` (a name that is not a declared matrix) is
  never an inverse: it stays a power, as `e^{-1}` does.
* `read_identity_symbol`: `I` is never guessed. It becomes `eye(n)` only if exactly one declared square size makes
  the expression read (shapes match); otherwise it is refused with the sizes that were possible.
* The refusals for index notation and for attributes other than `.T` live in `mexpr` (they are raised by the reader).

The inverse of the LaTeX reading is the corruption operator `syntax:matrix_latex`, of `.T` `syntax:transpose_attribute`
and of the identity symbol `syntax:identity_symbol` (`agent/evaluation/corruption.py`).
"""

from __future__ import annotations

import ast
import re
from collections.abc import Callable, Collection, Iterable

from ..notation.models import InputCode, Normalization, NormalizationKind
from ..notation.names import read_command_name
from ..notation.transport import read_braced_exponents
from .mexpr import _KEYWORD, _KEYWORD_SUFFIX, SCALAR_FUNCTIONS, MatrixExprError
from .models import MatrixCalculusInput
from .transpose_notation import read_transpose

_COMMAND_NAME = re.compile(r"\\[A-Za-z]+(?:_\{[A-Za-z0-9]+\}|_[A-Za-z0-9])?")
_BRACED_NAME = re.compile(r"(?<![A-Za-z0-9_\\])([A-Za-z][A-Za-z0-9]*)_\{([A-Za-z0-9]+)\}")
_LEFT_RIGHT = re.compile(r"\\(?:left|right)\s*(?=[()|])")
_LOG_DET = re.compile(r"\\(?:log|ln)\s*\\det(?![A-Za-z])")
_LOG_ABS = re.compile(r"\\(?:log|ln)\s*\|\s*([^|()]+?)\s*\|")
_WORDS = re.compile(r"\\(?:operatorname|mathrm|text)\{(tr|det|logdet|inv)\}")
_DET_TR = re.compile(r"\\(det|tr)(?![A-Za-z])")
_CALL_SPACE = re.compile(r"(?<![A-Za-z0-9_])(tr|det|logdet|inv)\s+\(")
_CDOT = re.compile(r"\\cdot(?![A-Za-z])")
_INVERSE = re.compile(r"\^\s*\{\s*-\s*1\s*\}")
_TOKEN = re.compile(r"\s+|[A-Za-z][A-Za-z0-9_]*|\d+(?:\.\d+)?|\*\*|[()+\-*/^,=]")
_FUNCTIONS = {"tr", "det", "logdet", "inv", "transpose"}
_CALLS = _FUNCTIONS | set(SCALAR_FUNCTIONS) | {"eye"}
_THIN_SPACE = re.compile(r"\\[,;:!]|\\ ")
_SCALAR_COMMAND = re.compile(r"\\(log|ln|exp)(?![A-Za-z])\s*(?=\()")
_BRACED_COMMAND = re.compile(
    r"\\(frac|sqrt)(?![A-Za-z])\s*(?=\{)|\\(?:exponentialE|mathrm\{e\})\s*\^\s*(?=[{A-Za-z0-9])"
)
_ANY_BRACED_NAME = re.compile(r"(?<![A-Za-z0-9_\\])([A-Za-z][A-Za-z0-9]*)_\{([A-Za-z0-9]+)\}")
_BOLD_SPELLING = re.compile(
    r"\\(?:mathbf|boldsymbol|bm)\s*(?:\{\s*(?P<braced>\\?[A-Za-z]+)\s*\}|(?P<bare>\\[A-Za-z]+|[A-Za-z]))"
    r"(?P<sub>_\{[A-Za-z0-9]+\}|_[A-Za-z0-9])?"
)
_WRAPPED = {"tr", "det", "logdet"}


# --------------------------------------------------------------------------- LaTeX for declared names


def _declared_names(text: str, names: Collection[str]) -> str:
    """`\\Sigma_{XX}` is `Sigma_XX` and `\\mu` is `mu` when that name is declared; `x_{12}` is `x_12` likewise."""

    def command(match: re.Match[str]) -> str:
        read = read_command_name(match.group(0))
        if read is None or read not in names:
            return match.group(0)
        following = match.string[match.end() : match.end() + 1]
        return read + (" " if following.isalnum() or (following in "_\\" and following) else "")

    def braced(match: re.Match[str]) -> str:
        joined = f"{match.group(1)}_{match.group(2)}"
        return joined if joined in names else match.group(0)

    return _BRACED_NAME.sub(braced, _COMMAND_NAME.sub(command, text))


def _tokens(text: str) -> list[str] | None:
    """The tokens of a plain-text expression, whitespace kept; None when a character is not read here."""
    out: list[str] = []
    pos = 0
    while pos < len(text):
        match = _TOKEN.match(text, pos)
        if match is None:
            return None
        out.append(match.group(0))
        pos = match.end()
    return out


def _group_map(tokens: list[str]) -> dict[int, int] | None:
    """For every `)` the index of its `(`, and for every `(` the index of its `)`; None if unbalanced."""
    stack: list[int] = []
    pairs: dict[int, int] = {}
    for i, t in enumerate(tokens):
        if t == "(":
            stack.append(i)
        elif t == ")":
            if not stack:
                return None
            o = stack.pop()
            pairs[o], pairs[i] = i, o
    return None if stack else pairs


def _prev(tokens: list[str], i: int) -> int | None:
    while i >= 0 and tokens[i].isspace():
        i -= 1
    return i if i >= 0 else None


def _next(tokens: list[str], i: int) -> int | None:
    while i < len(tokens) and tokens[i].isspace():
        i += 1
    return i if i < len(tokens) else None


def _mentions(tokens: list[str], lo: int, hi: int, names: Collection[str]) -> bool:
    return any(t in names for t in tokens[lo : hi + 1])


def _ends_matrix(tokens: list[str], i: int, pairs: dict[int, int], names: Collection[str]) -> bool:
    """Does the operand that ends at token `i` contain a declared matrix (a name, a power of one, a group)?"""
    t = tokens[i]
    before = _prev(tokens, i - 1)
    if t == ")":
        o = pairs[i]
        caret = _prev(tokens, o - 1)
        if caret is not None and tokens[caret] == "^":
            base = _prev(tokens, caret - 1)
            return base is not None and _ends_matrix(tokens, base, pairs, names)
        return _mentions(tokens, o, i, names)
    if before is not None and tokens[before] == "^":
        base = _prev(tokens, before - 1)
        return base is not None and _ends_matrix(tokens, base, pairs, names)
    return t in names


def _starts_matrix(
    tokens: list[str], j: int, pairs: dict[int, int], names: Collection[str]
) -> bool:
    t = tokens[j]
    if t == "(":
        return _mentions(tokens, j, pairs[j], names)
    if t in _FUNCTIONS:
        k = _next(tokens, j + 1)
        return k is not None and tokens[k] == "(" and _mentions(tokens, k, pairs[k], names)
    return t in names


def _wrap_function_words(text: str, names: Collection[str]) -> str | None:
    """`logdet Sigma` -> `logdet(Sigma)`, `tr inv(S)` -> `tr(inv(S))`: a function word applies to the one factor
    after it. None (all or nothing) when the argument is not one factor, or another factor follows it."""
    tokens = _tokens(text)
    if tokens is None:
        return None
    pairs = _group_map(tokens)
    if pairs is None:
        return None
    out: list[str] = []
    i = 0
    while i < len(tokens):
        t = tokens[i]
        k = _next(tokens, i + 1)
        if t in _WRAPPED and (k is None or tokens[k] != "("):
            if k is None:
                return None
            end = k
            if tokens[k] in {"inv", "transpose"}:
                nxt = _next(tokens, k + 1)
                if nxt is None or tokens[nxt] != "(":
                    return None
                end = pairs[nxt]
            elif tokens[k] not in names:
                return None
            after = _next(tokens, end + 1)
            if after is not None and tokens[after] == "^":  # `logdet Sigma^2`: not one plain factor
                return None
            if after is not None and (
                tokens[after] in names
                or tokens[after] in _FUNCTIONS
                or tokens[after] == "("
                or tokens[after][0].isdigit()
            ):
                return None  # `tr A B`: tr(A) B or tr(A*B)? not decided here
            out.append(t + "(" + "".join(tokens[k : end + 1]) + ")")
            i = end + 1
            continue
        out.append(t)
        i += 1
    return "".join(out)


_INDEXED_SCALAR = re.compile(r"[A-Za-z]+_\d+")


def _known_scalar(token: str, names: Collection[str], symbols: Collection[str]) -> bool:
    """A number, a name the call gave an assumption, or an indexed name (`x_1`, `w_12`): a scalar the reader may
    multiply a neighbour by. Any other undeclared name stays a possible matrix the caller forgot to declare."""
    if token in names or token in _CALLS:
        return False
    return token[0].isdigit() or token in symbols or _INDEXED_SCALAR.fullmatch(token) is not None


def _known_group(
    tokens: list[str], lo: int, hi: int, names: Collection[str], symbols: Collection[str]
) -> bool:
    inside = [t for t in tokens[lo + 1 : hi] if t[0].isalnum()]
    return all(_known_scalar(t, names, symbols) or t in _CALLS for t in inside)


def _scalar_ends(
    tokens: list[str],
    i: int,
    pairs: dict[int, int],
    names: Collection[str],
    symbols: Collection[str],
) -> bool:
    t = tokens[i]
    if t == ")":
        return _known_group(tokens, pairs[i], i, names, symbols)
    return _known_scalar(t, names, symbols)


def _scalar_starts(
    tokens: list[str],
    j: int,
    pairs: dict[int, int],
    names: Collection[str],
    symbols: Collection[str],
) -> bool:
    t = tokens[j]
    if t == "(":
        return _known_group(tokens, j, pairs[j], names, symbols)
    return t[0].isalpha() and _known_scalar(t, names, symbols)


def _juxtaposition(text: str, names: Collection[str], symbols: Collection[str] = ()) -> str | None:
    """Two factors written side by side get a `*` between them: two that contain a declared matrix, a number
    or scalar name beside a matrix, or two scalars (a name or number, then a name or a group). A name that is
    not a declared matrix and touches `(` is a call (`f(x)`), never a product."""
    tokens = _tokens(text)
    if tokens is None:
        return None
    pairs = _group_map(tokens)
    if pairs is None:
        return None
    out: list[str] = []
    i = 0
    while i < len(tokens):
        t = tokens[i]
        out.append(t)
        j = None if t.isspace() else _next(tokens, i + 1)
        adjacent_call = j is not None and tokens[j] == "(" and j == i + 1 and t not in names
        if (
            j is not None
            and tokens[j] not in {")", ","}
            and t not in {"(", "+", "-", "*", "/", "^", "**", "=", ","}
            and not t.isspace()
            and not (t in _CALLS and tokens[j] == "(")
            and not adjacent_call
            and (
                _ends_matrix(tokens, i, pairs, names)
                or _scalar_ends(tokens, i, pairs, names, symbols)
            )
            and (
                _starts_matrix(tokens, j, pairs, names)
                or _scalar_starts(tokens, j, pairs, names, symbols)
            )
        ):
            out.append("*")
            i = j  # the blanks between the two factors are replaced by the `*`
            continue
        i += 1
    return "".join(out)


def _inverse_exponents(text: str, names: Collection[str]) -> str:
    """`X^{-1}` -> `inv(X)` for a declared matrix, `inv(inner)` for `(inner)^{-1}` when it mentions one. Any other
    base (a scalar, `e`) keeps its power."""
    from .transpose_notation import operand_before

    out = text
    for _ in range(50):
        match = _INVERSE.search(out)
        if match is None:
            break
        found = operand_before(out, match.start(), names)
        if found is None:
            # a scalar's power: leave it, but step over this one
            out = out[: match.start()] + "^\x00" + out[match.end() :]
            continue
        start, operand = found
        out = out[:start] + f"inv({operand})" + out[match.end() :]
    return out.replace("^\x00", "^{-1}")


def _spaced(word: str, match: re.Match[str]) -> str:
    """A function word, set off from a name that touches it on the left (`k\\det` is `k det`, not `kdet`)."""
    before = match.string[max(match.start() - 1, 0) : match.start()]
    return (" " if before and (before.isalnum() or before in ")}") else "") + word + " "


def _joined_subscript(match: re.Match[str]) -> str:
    """`w_{12}` is the name `w_12`; a following letter or command stays a separate factor."""
    following = match.string[match.end() : match.end() + 1]
    gap = " " if following.isalnum() or following == "\\" else ""
    return f"{match.group(1)}_{match.group(2)}{gap}"


def _group_end(text: str, start: int) -> int | None:
    """Index just after the balanced `{...}` that opens at `start`, or None."""
    depth = 0
    for k in range(start, len(text)):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                return k + 1
    return None


def _glue(before: str, piece: str, after: str) -> str:
    """`piece` between its neighbours, with a `*` where it touches a factor on either side."""
    left = before.rstrip()
    right = after.lstrip()
    star_left = "*" if left and (left[-1].isalnum() or left[-1] in ")}") else ""
    star_right = "*" if right and (right[0].isalnum() or right[0] in "(\\") else ""
    return f"{before}{star_left}{piece}{star_right}{after}"


def _function_name(match: re.Match[str]) -> str:
    before = match.string[: match.start()].rstrip()
    star = "*" if before and (before[-1].isalnum() or before[-1] in ")}") else ""
    return star + match.group(1)


def _scalar_commands(text: str) -> str | None:
    """`\\log(`, `\\ln(`, `\\exp(` as function names; `\\frac{a}{b}` as `((a)/(b))`, `\\sqrt{a}` as `sqrt(a)` and
    `\\exponentialE^{a}` / `\\mathrm{e}^{a}` as `exp(a)`, innermost last. None if a group does not close."""
    out = _SCALAR_COMMAND.sub(_function_name, text)
    for _ in range(60):
        match = _BRACED_COMMAND.search(out)
        if match is None:
            break
        command = match.group(1)
        pos = match.end()
        if command is None:  # an exponential: `^{a}` or `^x`
            if out[pos] == "{":
                end = _group_end(out, pos)
                if end is None:
                    return None
                inner, stop = out[pos + 1 : end - 1], end
            else:
                inner, stop = out[pos], pos + 1
            piece = f"exp({inner})"
        elif command == "sqrt":
            end = _group_end(out, pos)
            if end is None:
                return None
            piece, stop = f"sqrt({out[pos + 1 : end - 1]})", end
        else:
            first = _group_end(out, pos)
            if first is None or first >= len(out) or out[first] != "{":
                return None
            second = _group_end(out, first)
            if second is None:
                return None
            piece = f"(({out[pos + 1 : first - 1]})/({out[first + 1 : second - 1]}))"
            stop = second
        out = _glue(out[: match.start()], piece, out[stop:])
    return out


def read_latex(text: str, names: Collection[str], symbols: Collection[str] = ()) -> str | None:
    """The plain-text reading of a LaTeX-spelled matrix expression, or None if any of it is outside the closed rules."""
    out = _LEFT_RIGHT.sub("", text.strip().strip("$"))
    out = _THIN_SPACE.sub(" ", out)
    out = _LOG_DET.sub(lambda m: _spaced("logdet", m), out)
    out = _LOG_ABS.sub(lambda m: f"logdet({m.group(1)})", out)
    out = _WORDS.sub(lambda m: _spaced(m.group(1), m), out)
    out = _DET_TR.sub(lambda m: _spaced(m.group(1), m), out)
    out = _CALL_SPACE.sub(r"\1(", out)
    out = _CDOT.sub("*", out)
    out = _declared_names(out, names)
    out = _ANY_BRACED_NAME.sub(_joined_subscript, out)
    grouped = _scalar_commands(out)
    if grouped is None:
        return None
    out = grouped
    out = _inverse_exponents(out, names)
    out, _ = read_transpose(out, names, symbols)
    out, _ = read_braced_exponents(out)
    if re.search(r"[\\{}]", out):
        return None
    wrapped = _wrap_function_words(out, names)
    joined = _juxtaposition(wrapped, names, symbols) if wrapped is not None else None
    if joined is None or not joined:
        return None
    joined = re.sub(r" {2,}", " ", joined.strip())
    return joined if _reads_as_text(joined) else None


def _reads_as_text(text: str) -> bool:
    """Python's grammar accepts every side of the text (an equation: each side alone). Never executed.

    A brace is never text: `A^{-1}` parses as a power with a set, and was then refused as "unsupported syntax: Set"
    instead of being read as the inverse."""
    if "{" in text:
        return False
    try:
        for side in re.split(r"(?<![=<>!])=(?!=)", text):
            ast.parse(
                _KEYWORD.sub(lambda m: m.group(1) + _KEYWORD_SUFFIX, side.strip()).replace(
                    "^", "**"
                ),
                mode="eval",
            )
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return False
    return True


def _bold_base(match: re.Match[str]) -> str | None:
    """The plain name of a bold spelling (`\\mathbf{x}` is `x`, `\\boldsymbol\\Lambda` is `Lambda`)."""
    inner = match.group("braced") or match.group("bare")
    sub = match.group("sub")
    if inner.startswith("\\"):
        command = inner[1:]
        base = read_command_name(inner) or (command if command.isalpha() else None)
    else:
        base = inner if re.fullmatch(r"[A-Za-z][A-Za-z0-9]*", inner) else None
    if base is None:
        return None
    return base + (("_" + sub[1:].strip("{}")) if sub else "")


def read_bold_names(
    data: MatrixCalculusInput,
) -> tuple[MatrixCalculusInput, tuple[Normalization, ...]]:
    """The bold spellings of a declared matrix (`\\mathbf{x}`, `\\boldsymbol{x}`, `\\boldsymbol\\Lambda`, `\\bm{x}`) are
    that matrix: a declaration with such a name is renamed (`x`, `Lambda`) and so are its uses in the text, in
    `variable`, `invertible` and `self_commuting`. Only a name the call declares is read: a bold name that is
    not declared stays as written and is refused as before."""
    notes: list[Normalization] = []
    rename: dict[str, str] = {}
    taken = {d.name for d in data.matrices}
    for d in data.matrices:
        match = _BOLD_SPELLING.fullmatch(d.name.strip())
        base = _bold_base(match) if match else None
        if base and base not in taken and base not in rename.values():
            rename[d.name] = base
    declared = {rename.get(d.name, d.name) for d in data.matrices}

    def swap(match: re.Match[str]) -> str:
        base = _bold_base(match)
        if base is None or base not in declared:
            return match.group(0)
        following = match.string[match.end() : match.end() + 1]
        before = match.string[max(match.start() - 1, 0) : match.start()]
        lead = " " if before and (before.isalnum() or before == "}") else ""
        return (
            lead + base + (" " if following and (following.isalnum() or following == "\\") else "")
        )

    text = data.expression.input
    new_text = _BOLD_SPELLING.sub(swap, text).strip() if "\\" in text else text
    if not rename and new_text == text:
        return data, ()
    for old, new in rename.items():
        notes.append(
            Normalization(
                kind=NormalizationKind.MATRIX_LATEX,
                source=old,
                target=new,
                note="a bold LaTeX name is a declared matrix: it is read as the plain name",
            )
        )
    if new_text != text:
        notes.append(
            Normalization(
                kind=NormalizationKind.MATRIX_LATEX,
                source=text.strip(),
                target=new_text,
                note="bold spellings of declared matrices read as their plain names",
            )
        )

    def mapped(n: str) -> str:
        return rename.get(n, n)

    changed = data.model_copy(
        update={
            "matrices": [d.model_copy(update={"name": mapped(d.name)}) for d in data.matrices],
            "variable": mapped(data.variable) if data.variable else None,
            "invertible": [mapped(n) for n in data.invertible],
            "self_commuting": [mapped(n) for n in data.self_commuting],
            "commuting": [(mapped(a), mapped(b)) for a, b in data.commuting],
            "expression": data.expression.model_copy(
                update={
                    "input": new_text,
                    "assumptions": {mapped(k): v for k, v in data.expression.assumptions.items()},
                }
            ),
        }
    )
    return changed, tuple(notes)


def read_matrix_text(
    text: str, names: Collection[str], symbols: Collection[str] = ()
) -> tuple[str, tuple[Normalization, ...]]:
    """`text` read in the plain-text syntax: LaTeX for declared names, `X.T`, `X^T`; and what was changed."""
    current, transposes = read_transpose(text, names, symbols)
    notes: list[Normalization] = list(transposes)
    if re.search(r"[\\]|\^\s*\{|_\{", text) and not _reads_as_text(current):
        read = read_latex(current, names, symbols)
        if read is not None and read != current.strip():
            notes.append(
                Normalization(
                    kind=NormalizationKind.MATRIX_LATEX,
                    source=current.strip(),
                    target=read,
                    note=(
                        "LaTeX read in the plain-text syntax for the names this call declares "
                        "(X^{-1} is inv(X), X^T is transpose(X), products side by side get *); "
                        "send the plain-text syntax"
                    ),
                )
            )
            current = read
    return current, tuple(notes)


# --------------------------------------------------------------------------- `I` for the identity matrix

_BARE_I = re.compile(r"(?<![A-Za-z0-9_.\\])I(?![A-Za-z0-9_(])")


def uses_bare_i(text: str) -> bool:
    return _BARE_I.search(text) is not None


def square_sizes(shapes: dict[str, tuple[int, int]]) -> dict[int, list[str]]:
    """The sizes n (1 to 8: what `eye(n)` takes) of the declared n x n matrices, with the names that have them."""
    out: dict[int, list[str]] = {}
    for name, (rows, cols) in shapes.items():
        if rows == cols and 1 <= rows <= 8:
            out.setdefault(rows, []).append(name)
    return dict(sorted(out.items()))


def read_identity_symbol(
    text: str,
    shapes: dict[str, tuple[int, int]],
    symbols: Iterable[str],
    reads: Callable[[str], bool],
) -> tuple[str, tuple[Normalization, ...]]:
    """`I` -> `eye(n)` only if exactly one declared square size n makes `reads(text)` true (the expression parses and
    every shape matches); refused otherwise, naming the declared sizes. `I` declared as a matrix or given an
    assumption is not touched. `reads` must raise nothing: it answers whether the candidate text reads."""
    if "I" in shapes or "I" in set(symbols) or not uses_bare_i(text):
        return text, ()
    sizes = square_sizes(shapes)
    fitting = [n for n in sizes if reads(_BARE_I.sub(f"eye({n})", text))]
    if len(fitting) == 1:
        n = fitting[0]
        return _BARE_I.sub(f"eye({n})", text), (
            Normalization(
                kind=NormalizationKind.IDENTITY_SYMBOL,
                source="I",
                target=f"eye({n})",
                note=(
                    f"I was read as the {n} x {n} identity because {n} is the only declared square size "
                    "for which this expression reads; write eye(n) with the size you mean"
                ),
            ),
        )
    listed = (
        ", ".join(f"{n} ({', '.join(names)})" for n, names in sizes.items())
        or "none: no declared matrix is square"
    )
    if len(fitting) > 1:
        why = f"more than one declared size fits here ({', '.join(map(str, fitting))}), so none is chosen"
    elif sizes:
        why = "no declared square size makes the expression read"
    else:
        why = "there is no declared square size to take it from"
    raise MatrixExprError(
        "I is not a name here: the identity matrix is written eye(n) with its size n (a whole number "
        f"from 1 to 8), and the size is never guessed. Declared square sizes: {listed}; {why}",
        InputCode.IDENTITY_MATRIX_SIZE.value,
        code=InputCode.IDENTITY_MATRIX_SIZE,
        symbols=("I",),
        suggestions=tuple(f"eye({n})" for n in (fitting or list(sizes))),
    )
