"""Split model prose into text and formulas, and mark which formulas Minerva can vouch for.

The model is told to quote formulas from tool results, but a prompt is not a guarantee. After the
fact, every formula in its prose is compared with the formulas that tool results and handbook
entries of *this conversation* contain. A formula that is not found is shown as model-written and
unchecked. This is a conservative string comparison on normalised LaTeX, not a proof of anything.
"""

from __future__ import annotations

import re
from collections.abc import Mapping

from minerva_engine.notation.claim_aliases import claim_aliases, lie_display

from .events import Segment

# `$` follows the pandoc rule: the opener is not followed by whitespace, the closer is not preceded by
# whitespace or followed by a digit, so prices such as "$5 to $10" stay text. A bare environment
# (`\\begin{aligned}...\\end{aligned}`) is a display formula. `apps/web/src/lib/inline-math.ts` mirrors this.
MATH = re.compile(
    r"\$\$(?P<d1>.+?)\$\$"
    r"|\\\[(?P<d2>.+?)\\\]"
    r"|\\\((?P<i2>.+?)\\\)"
    r"|(?P<d3>\\begin\{(?P<env>align\*?|aligned|equation\*?|gather\*?|eqnarray\*?)\}.+?\\end\{(?P=env)\})"
    r"|(?<![\\$])\$(?!\s|\$)(?P<i1>[^$\n]*?[^$\s\\])\$(?![\d$])",
    re.DOTALL,
)
# Spacing commands carry no meaning; `\\` (line break) is not one and is kept. Anchored so that
# `\leftarrow` is not read as `\left` + `arrow`.
_SPACING = re.compile(
    r"\\(?:left|right|quad|qquad|thinspace|medspace|thickspace|limits|nolimits)(?![A-Za-z])|\\[,;:>! ]"
)
_ALIASES = (
    # Fraction style only. Preserve command boundaries and escaped backslashes.
    (re.compile(r"(?<!\\)\\[dt]frac(?![A-Za-z])"), r"\\frac"),
    (re.compile(r"\\exponentialE(?![A-Za-z])"), r"\\mathrm{e}"),
    (re.compile(r"\\imaginaryI(?![A-Za-z])"), r"\\mathrm{i}"),
    # The trace and the determinant: `\\mathrm{tr}`, `\\text{Tr}`, `\\operatorname{Tr}` are `\\operatorname{tr}`, and
    # `\\operatorname{det}`, `\\mathrm{det}` are `\\det`, the matrix tools' own spellings (QA after PR 313: a trace an
    # identity check had just confirmed was shown unchecked).
    (
        re.compile(r"\\(?:operatorname|mathrm|text|rm)\s*\{\s*(?:tr|Tr|trace)\s*\}"),
        r"\\operatorname{tr}",
    ),
    (re.compile(r"\\(?:operatorname|mathrm|text|rm)\s*\{\s*det\s*\}"), r"\\det"),
    # A bold or hatted single letter: `\\mathbf{r}` and `\\mathbf r` are one vector (the braces around a
    # single token are otherwise dropped below, which glued the command to its letter).
    (re.compile(r"(\\(?:mathbf|boldsymbol|bm|vec|hat|overrightarrow))\{([A-Za-z])\}"), r"\1 \2"),
    # The three-dimensional delta: `\\delta^3(...)` and `\\delta^{(3)}(...)` are one spelling (only before a
    # parenthesis; `\\delta^3` alone is a power of a symbol and is left alone).
    (
        re.compile(r"\\delta\s*\^\s*(?:\{\s*(?:\(\s*3\s*\)|3)\s*\}|3)(?=\s*(?:\\left)?\s*\()"),
        r"\\delta^{(3)}",
    ),
)
_COMMAND_GAP = re.compile(r"(\\[A-Za-z]+)\s+(?=[A-Za-z])")
# A function applied to one argument is written `\\sin x`, `\\sin(x)` or `\\sin{\\left(x \\right)}` (the
# printer's form). All three become `\\sin(x)`: the same reading, so a correct answer is not shown as
# unchecked for its spelling. `\\sin xy` stays `\\sin(x)y`, as in TeX, so it never equals `\\sin(xy)`.
_FUNCTION = r"\\(?:sin|cos|tan|cot|sec|csc|sinh|cosh|tanh|exp|log|ln|arcsin|arccos|arctan|det|operatorname\{tr\})"
_PRINTED_CALL = re.compile(rf"({_FUNCTION}(?:\^\w)?)\{{\(([^(){{}}]*)\)\}}")
_BARE_ARGUMENT = re.compile(rf"({_FUNCTION}(?:\^\w)?)\x01?([A-Za-z0-9])(?![A-Za-z0-9])")
# `\sin x \, dx`: the argument is the one letter before the space (TeX reads it so; the spacing commands are
# gone by the time whitespace is removed, and `xdx` would then hide the boundary). Applied before whitespace goes.
_SPACED_ARGUMENT = re.compile(rf"({_FUNCTION}(?:\^\w)?)[\x01\s]*([A-Za-z0-9])(?=\s)")
_BRACED = re.compile(r"(?<!\\mathrm)\{(\w)\}")
# One Greek-letter command is one token: `\cos{\theta}`, `\cos\theta` and the printer's `\cos{\left(\theta \right)}` are
# one reading. (`\dot{x}` and `\dot x` are not unified here: that would change the pinned `turn_context` output.) Closed list; the argument must be exactly one
# such command followed by something that cannot extend it, so `\cos\theta\phi`, `\cos 2\theta`, `\cos\theta^2` and
# `\sin xy` keep their own keys (the same caution as above). `\ddot` is its own command and never becomes `\dot`.
_GREEK_LIST = (
    "alpha|beta|gamma|delta|epsilon|varepsilon|zeta|eta|theta|vartheta|iota|kappa|lambda|mu|nu|xi|pi|"
    "rho|varrho|sigma|varsigma|tau|upsilon|phi|varphi|chi|psi|omega|"
    "Gamma|Delta|Theta|Lambda|Xi|Pi|Sigma|Upsilon|Phi|Psi|Omega"
)
_GREEK = rf"\\(?:{_GREEK_LIST})(?![A-Za-z])"
_FOLLOWED_BY_FACTOR = rf"(?=$|[^A-Za-z\\^_0-9]|{_FUNCTION}(?![A-Za-z])|\\(?:dot|ddot|frac|cdot|times|hat)(?![A-Za-z]))"
_GREEK_ARGUMENT = re.compile(
    rf"({_FUNCTION}(?:\^\w)?)(?:\{{({_GREEK})\}}|({_GREEK}){_FOLLOWED_BY_FACTOR})"
)
# `^{\pi}` and `^\pi`, `_{\theta}` and `_\theta` are one script: braces around a single command after a script mark.
_BRACED_COMMAND = re.compile(r"(?<=[\^_])\{(\\[A-Za-z]+)\}")


# A unit vector as `normalize` leaves it: `\hat r`, `\hat{\theta}`, `\hat{\mathbf e}_r`, `\mathbf e_\phi`.
_UNIT = (
    r"(?:\\hat(?:\{\\mathbf\x01?e\}_(?:\{[^{}]*\}|\\?[A-Za-z]+)|\{[^{}]*\}|\x01?\\?[A-Za-z]+)"
    r"|\\mathbf\x01?e_(?:\{[^{}]*\}|\\?[A-Za-z]+))"
)
_ZERO_COMPONENT = re.compile(r"[+-]0" + _UNIT + r"(?![A-Za-z_^{(])")
_ZERO_COMPONENT_LEAD = re.compile(r"^0" + _UNIT + r"\+(?=.)")


def normalize(latex: str) -> str:
    """Whitespace-, spacing-command- and alias-insensitive form used for comparison.

    `\\exponentialE`, `\\mathrm{e}` and bare `e` denote Euler's number. `\\imaginaryI` and
    `\\mathrm{i}` denote the imaginary unit, while bare `i` remains a variable. A space that ends a
    command name is kept (`\\in t` is not `\\int`).
    """
    text = lie_display(claim_aliases(latex))
    for pattern, replacement in _ALIASES:
        text = pattern.sub(replacement, text)
    text = _SPACING.sub(" ", text.replace("\\\\", "\x00")).replace("\x00", "\\\\")
    text = text.replace("{}", "")
    text = _COMMAND_GAP.sub("\\1\x01", text)
    text = _SPACED_ARGUMENT.sub(r"\1(\2)", text)
    text = re.sub(r"\s+", "", text)
    text = _BRACED_COMMAND.sub(r"\1", text)
    # Redundant braces around single tokens, e.g. x^{2} versus x^2 (repeated: {{x}} is x)
    while (reduced := _BRACED.sub(r"\1", text)) != text:
        text = reduced
    text = _PRINTED_CALL.sub(r"\1(\2)", text)
    text = _BARE_ARGUMENT.sub(r"\1(\2)", text)
    text = _GREEK_ARGUMENT.sub(lambda m: f"{m.group(1)}({m.group(2) or m.group(3)})", text)
    # `+ 0\,\hat{\phi}`: a component written as zero adds nothing (QA after PR 312)
    text = _ZERO_COMPONENT_LEAD.sub("", text)
    text = _ZERO_COMPONENT.sub("", text)
    # Keep indexed symbols distinct and never extend a preceding command (e.g. \nu to \nue).
    text = re.sub(
        r"(\\[A-Za-z]+)?\\mathrm\{e\}(?!_)", lambda m: (m[1] + " " if m[1] else "") + "e", text
    )
    return text.replace("\x01", " ")


_TOKEN = re.compile(r"[\w^+\-*/().{}\\|=<>!,]+")
_FUNCTIONS = {
    "sin", "cos", "tan", "cot", "sec", "csc", "sinh", "cosh", "tanh", "exp", "log", "ln", "sqrt",
    "det", "pi", "int", "sum", "arcsin", "arccos", "arctan", "frac", "cdot", "dot", "ddot", "left",
    "right", "alpha", "beta", "gamma", "delta", "theta", "omega", "lambda", "sigma", "infty", "mathbf",
}  # fmt: skip
_WORD = re.compile(r"[A-Za-z]{3,}")


def _mathy(token: str) -> bool:
    """A whitespace-separated token that can be part of a bare formula (no ordinary words)."""
    if not _TOKEN.fullmatch(token):
        return False
    return all(w.lower() in _FUNCTIONS for w in _WORD.findall(token))


def _prose(token: str) -> bool:
    """A bare two-or-more-letter word like "So", "is", "of" (not a function name)."""
    word = token.strip("*_.,;:")
    return bool(re.fullmatch(r"[A-Za-z]{2,}", word)) and word.lower() not in _FUNCTIONS


def _in_table_row(text: str, position: int) -> bool:
    """Whether the line holding `position` starts with a bar (a Markdown table row)."""
    i = text.rfind("\n", 0, position) + 1
    while i < len(text) and text[i] in " \t":
        i += 1
    return text.startswith("|", i)


# A list marker of Markdown: `- `, `* `, `+ `, `1. ` or `1) `, the first token of its line.
_LIST_MARKER = re.compile(r"[-*+\u2022]|\d{1,3}[.)]")


def _starts_line(text: str, position: int) -> bool:
    return not text[text.rfind("\n", 0, position) + 1 : position].strip()


# A typeset operator is not in `_TOKEN`, so a run would start or stop beside it and lose a term: `n \u2212 1 = 7` is
# not `1 = 7`.
_TYPESET_BEFORE = re.compile(r".*[\u2212\u2013\u00d7\u00b7\u00f7\u00b1]")
_TYPESET_AFTER = re.compile(r"[\u2212\u00d7\u00b7\u00f7\u00b1].*")
# Nor is `+ 6 = 20` when the sentence has `2\u00b77 + 6 = 20`, or `x = 2 +` when it has `x = 2 + 3\u00b7y`: an operator
# between the run and its neighbour on the line says that a term was lost.
_OPENS_OPERATOR = re.compile(r"[+*/^]|-\s")
_ENDS_OPERATOR = re.compile(r"[-+*/^]\Z")


def _unmatched_close(body: str) -> bool:
    return body.count(")") > body.count("(")


def _bare_equations(text: str) -> list[tuple[int, int]]:
    """Spans of equations written without $...$, e.g. `x^3 + x^2 + 1 = 0`.

    Maximal runs of whitespace-separated tokens that contain no ordinary words and have a token
    holding `=`, with sentence punctuation and markdown emphasis left outside the span. A run ends with its
    line, and a list marker is not part of it: `a = 0.1` above the item `- p = 1/2` is two equations, not
    `a = 0.1 - p = 1/2`.
    """
    spans: list[tuple[int, int]] = []
    tokens = [(m.start(), m.end(), m.group()) for m in re.finditer(r"\S+", text)]
    # A line of a Markdown table is cells, not an equation: its bars are not math. Its tokens stay in
    # the list but never match, so a run cannot reach across the row.
    tokens = [
        (a, b, "\x00")
        if _in_table_row(text, a) or (_LIST_MARKER.fullmatch(t) and _starts_line(text, a))
        else (a, b, t)
        for a, b, t in tokens
    ]
    # The first token of each line, where a run stops.
    line_starts = {
        k for k in range(1, len(tokens)) if "\n" in text[tokens[k - 1][1] : tokens[k][0]]
    }
    i = 0
    while i < len(tokens):
        if not _mathy(tokens[i][2].strip("*_")):
            i += 1
            continue
        j = i + 1
        while j < len(tokens) and j not in line_starts and _mathy(tokens[j][2].strip("*_")):
            j += 1
        following = j
        # Two-letter words such as "So" or "is" pass the word test; trim them from the ends.
        while j - 1 > i and _prose(tokens[j - 1][2]):
            j -= 1
        while i < j - 1 and _prose(tokens[i][2]):
            i += 1
        start, end = tokens[i][0], tokens[j - 1][1]
        run = text[start:end]
        lead = len(run) - len(run.lstrip("*_"))
        trail = len(run) - len(run.rstrip("*_.,;:"))
        start, end = start + lead, end - trail
        # "(with S = a + b)": the bracket that closes the sentence's own aside is not part of the equation.
        while end > start and text[end - 1] == ")" and _unmatched_close(text[start:end]):
            end -= 1
        body = text[start:end]
        parts = body.split("=")
        if (
            len(parts) >= 2
            and all(re.search(r"[A-Za-z0-9)]", q) for q in parts)
            and not re.search(r"[<>]=?=|==", body)
            and not (i > 0 and i not in line_starts and _TYPESET_BEFORE.fullmatch(tokens[i - 1][2]))
            and not (
                j < len(tokens) and j not in line_starts and _TYPESET_AFTER.fullmatch(tokens[j][2])
            )
            and not (i > 0 and i not in line_starts and _OPENS_OPERATOR.match(body))
            and not _ENDS_OPERATOR.search(body)
        ):
            spans.append((start, end))
        i = following
    return spans


def _mark(body: str, known: set[str], quoted: Mapping[str, str]) -> tuple[str, str | None]:
    """The mark of a formula the model wrote: produced by a tool, merely quoted, or unchecked."""
    key = normalize(body)
    if key in known:
        return "from_tool", None
    if key in quoted:
        return "quoted", quoted[key]
    return "unchecked", None


def _text_segments(text: str, known: set[str], quoted: Mapping[str, str]) -> list[Segment]:
    out: list[Segment] = []
    position = 0
    for start, end in _bare_equations(text):
        if start > position:
            out.append(Segment(type="text", value=text[position:start]))
        body = text[start:end].strip()
        status, note = _mark(body, known, quoted)
        out.append(Segment(type="math", value=body, status=status, note=note))
        position = end
    if position < len(text):
        out.append(Segment(type="text", value=text[position:]))
    return out


def split_segments(
    text: str, known: set[str], quoted: Mapping[str, str] | None = None
) -> list[Segment]:
    """`known` holds normalised formulas a tool produced as results, or machine-checked handbook
    statements. `quoted` maps normalised formulas that appeared in tool output without being a verified
    result (the user's own input as read, a handbook statement that is only stated) to the reason."""
    quoted = quoted or {}
    segments: list[Segment] = []
    position = 0
    for match in MATH.finditer(text):
        if match.start() > position:
            segments.extend(_text_segments(text[position : match.start()], known, quoted))
        display = any(match.group(n) is not None for n in ("d1", "d2", "d3"))
        body = next(
            g
            for g in (
                match.group("d1"),
                match.group("d2"),
                match.group("i2"),
                match.group("d3"),
                match.group("i1"),
            )
            if g is not None
        )
        body = body.strip()
        status, note = _mark(body, known, quoted)
        segments.append(
            Segment(
                type="display_math" if display else "math",
                value=body,
                status=status,
                note=note,
            )
        )
        position = match.end()
    if position < len(text):
        segments.extend(_text_segments(text[position:], known, quoted))
    return segments


def formula_spans(text: str) -> list[tuple[int, int]]:
    """Where in `text` each formula of `split_segments(text, ...)` stands, delimiters included, in
    the same order as its non-text segments (the same scan: delimited formulas, then the bare
    equations in the text between them)."""
    spans: list[tuple[int, int]] = []
    position = 0
    for match in MATH.finditer(text):
        if match.start() > position:
            spans.extend(
                (position + a, position + b)
                for a, b in _bare_equations(text[position : match.start()])
            )
        spans.append((match.start(), match.end()))
        position = match.end()
    if position < len(text):
        spans.extend((position + a, position + b) for a, b in _bare_equations(text[position:]))
    return spans


def leave_out_formulas(text: str, indices: set[int], placeholder: str) -> str:
    """`text` with the formulas at these positions of `formula_spans` replaced by `placeholder`;
    every other character stays as written."""
    out: list[str] = []
    position = 0
    for index, (start, end) in enumerate(formula_spans(text)):
        if index in indices:
            out.append(text[position:start])
            out.append(placeholder)
            position = end
    out.append(text[position:])
    return "".join(out)


def mark_formulas(text: str, indices: set[int], mark: str) -> str:
    """`text` with `mark` added right after the formulas at these positions of `formula_spans`, outside
    their delimiters; the formulas and every other character stay as written."""
    out: list[str] = []
    position = 0
    for index, (_, end) in enumerate(formula_spans(text)):
        if index in indices:
            out.append(text[position:end])
            out.append(mark)
            position = end
    out.append(text[position:])
    return "".join(out)
