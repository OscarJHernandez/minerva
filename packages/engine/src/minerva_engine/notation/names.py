"""Spellings of a declared name, and the symbols read that a misspelt declared name most likely means.

`clean_name` removes LaTeX spelling from a declared name (`\\theta_{1}` is `theta_1`): the parser reads
`\\theta_{1}` in an expression as the symbol `theta_1`, so these are one name. `near_misses` only *describes* a
mismatch (the suggestion of a `declared_name_absent` diagnostic); `alias_in_latex` is the one place a declared
name is read as a different symbol, under the narrow conditions it states.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Iterable

from .models import Normalization, NormalizationKind
from .transport import GREEK

# The LaTeX commands the parser reads as one plain symbol, and the name it gives each (`\varepsilon` is `epsilon`).
# `\Gamma` is the Gamma function, not a letter, so it is not here. The one list: `latexparse` reads its commands from it.
GREEK_COMMANDS = frozenset(
    {
        "alpha", "beta", "gamma", "delta", "epsilon", "varepsilon", "zeta", "eta", "theta",
        "vartheta", "iota", "kappa", "lambda", "mu", "nu", "xi", "rho", "sigma", "tau",
        "upsilon", "phi", "varphi", "chi", "psi", "omega",
        "Delta", "Theta", "Lambda", "Xi", "Sigma", "Upsilon", "Phi", "Psi", "Omega",
    }
)  # fmt: skip
GREEK_COMMAND_NAME = {"varepsilon": "epsilon", "vartheta": "theta", "varphi": "phi"}
_VARIANT = re.compile(rf"\\({'|'.join(GREEK_COMMAND_NAME)})(?![A-Za-z])")
# Letters spelt as a command that are not Greek (`\hbar`, `\ell`).
LETTER_COMMANDS = frozenset({"ell", "hbar"})

_COMMAND_NAME = re.compile(
    r"^\\(?P<cmd>[A-Za-z]+)(?:_(?:\{(?P<sub>[A-Za-z0-9]+)\}|(?P<sub1>[A-Za-z0-9])))?$"
)

_BRACED_NAME = re.compile(
    r"^(?P<base>[A-Za-z])_\{\s*(?:\\(?:mathrm|text|textrm)\{(?P<word>[A-Za-z0-9]+)\}|(?P<sub>[A-Za-z0-9]+))\s*\}$"
)

_DECORATION_NAME = {
    "tilde": "tilde",
    "widetilde": "tilde",
    "hat": "hat",
    "widehat": "hat",
    "check": "check",
}
_DECORATED_NAME = re.compile(
    r"^\\(?P<mark>tilde|widetilde|hat|widehat|check)\s*(?:\{\s*)?"
    r"(?:(?P<letter>[A-Za-z])|\\(?P<cmd2>[A-Za-z]+))\s*\}?"
    r"(?:_(?:\{(?P<sub>[A-Za-z0-9]+)\}|(?P<sub1>[A-Za-z0-9])))?$"
)

_DERIVATIVE_SUFFIXES = ("_ddot", "_dot")


def spelling_key(name: str) -> str:
    """The name with backslashes, braces and underscores removed: `\\theta_{1}`, `theta_1`, `theta1` agree."""
    return "".join(ch for ch in name.strip() if ch not in "\\{}_ ")


def position_name(symbol: str) -> str:
    """`x_1_dot` and `x_1_ddot` are the velocity and acceleration of `x_1`."""
    for suffix in _DERIVATIVE_SUFFIXES:
        if symbol.endswith(suffix):
            return symbol[: -len(suffix)]
    return symbol


def near_misses(declared: str, read: Iterable[str]) -> list[str]:
    """The position names among `read` that are spelt like `declared` up to backslashes, braces and underscores.

    Sorted; empty when nothing is close. Several entries mean the spelling does not single one out.
    """
    key = spelling_key(declared)
    if not key:
        return []
    return sorted(
        {position_name(s) for s in read if spelling_key(position_name(s)) == key} - {declared}
    )


def clean_name(name: str) -> str:
    """A declared name without its LaTeX spelling: backslashes, braces and spaces removed (`\\theta_{1}`), and a
    variant letter as the parser names it (`\\varphi` is `phi`)."""
    name = _VARIANT.sub(lambda m: "\\" + GREEK_COMMAND_NAME[m.group(1)], name)
    return "".join(ch for ch in name.strip() if ch not in "\\{} ")


def alias_in_latex(
    declared: list[str], read: Collection[str]
) -> tuple[dict[str, str], list[Normalization]]:
    """Declared names that a LaTeX input can only mean as one symbol read, and the notes that say so.

    In LaTeX `x1` is never one symbol (it reads as `x*1`), so a declared `x1` absent from the input can only mean
    a symbol written `x_1`. It is read as that symbol only if: the name has no underscore, exactly one position
    name read is spelt alike (`near_misses`), that symbol's velocity is read too (a coordinate has one; a mass
    `m_1` spelt like a declared `m1` does not), it is not itself declared, and no other declared name maps onto
    it. Anything else is left as declared, so the caller refuses it with the near misses as suggestions.
    """
    names = set(read)
    taken = set(declared)
    aliases: dict[str, str] = {}
    for name in declared:
        if "_" in name or name in names or f"{name}_dot" in names:
            continue
        close = near_misses(name, names)
        if len(close) != 1:
            continue
        target = close[0]
        if f"{target}_dot" not in names or target in taken or target in aliases.values():
            continue
        aliases[name] = target
    notes = [
        Normalization(
            kind=NormalizationKind.DECLARED_NAME,
            source=name,
            target=target,
            note=f"the declared coordinate {name} is written {target} in the input, with its velocity",
        )
        for name, target in aliases.items()
    ]
    return aliases, notes


_DOUBLED_BACKSLASH = re.compile(r"\\{2,}(?=[A-Za-z])")


def read_command_name(name: str) -> str | None:
    """The bare name a field means by `\\nu`, a Unicode Greek letter, `\\theta_{1}`, `\\hbar` or `v_{new}` (`nu`,
    `theta_1`, `hbar`, `v_new`).

    A declared name is a bare name; a model that writes the LaTeX command (or the Unicode letter) for it means
    the symbol the parser reads that command as, so this is a spelling and not a reading: only a closed list of
    commands (`GREEK_COMMANDS`, `LETTER_COMMANDS`, one optional subscript of letters and digits) and the Unicode
    letters of `transport.GREEK` are read. None: not such a spelling (a plain name, `\\Gamma`, `\\dot{x}`...).
    """
    # `\\\\theta`: a backslash doubled by a second round of escaping, removed as `clean_transport` does in a formula.
    text = _DOUBLED_BACKSLASH.sub(r"\\", name.strip())
    decorated = _DECORATED_NAME.match(text)
    if (
        decorated is not None
    ):  # `\\tilde{X}`, `\\hat{\\theta}_1`: the parser's `X_tilde`, `theta_1_hat`
        base = decorated.group("letter") or read_command_name(
            "\\" + (decorated.group("cmd2") or "")
        )
        if base is None:
            return None
        sub = decorated.group("sub") or decorated.group("sub1")
        mark = _DECORATION_NAME[decorated.group("mark")]
        return f"{base}_{sub}_{mark}" if sub else f"{base}_{mark}"
    if text and text[0] in GREEK:  # a Unicode Greek letter, with or without a subscript
        head, rest = GREEK[text[0]], text[1:]
        if rest == "" or re.fullmatch(r"_(?:\{[A-Za-z0-9]+\}|[A-Za-z0-9])", rest):
            return head + rest.replace("{", "").replace("}", "")
        return None
    if plain := _BRACED_NAME.match(text):  # `v_{new}`, `v_{\\mathrm{new}}`: the parser's `v_new`
        return f"{plain.group('base')}_{plain.group('word') or plain.group('sub')}"
    match = _COMMAND_NAME.match(text)
    if match is None:
        return None
    command = match.group("cmd")
    if command == "pi":  # only with a subscript: a bare `\pi` is the constant, not a name
        sub = match.group("sub") or match.group("sub1")
        return f"pi_{sub}" if sub else None
    if command in GREEK_COMMANDS:
        base = GREEK_COMMAND_NAME.get(command, command)
    elif command in LETTER_COMMANDS:
        base = command
    else:
        return None
    sub = match.group("sub") or match.group("sub1")
    return f"{base}_{sub}" if sub else base


def spell_as_command(name: str) -> str | None:
    """The inverse of `read_command_name`, for the corruption test: `nu` is `\\nu`, `theta_1` is `\\theta_{1}`.

    None when `name` is not a Greek name (or `hbar`/`ell`) with at most one subscript.
    """
    head, _, sub = name.partition("_")
    if head not in GREEK_COMMANDS and head not in LETTER_COMMANDS:
        return None
    if head in GREEK_COMMAND_NAME or (sub and not re.fullmatch(r"[A-Za-z0-9]+", sub)):
        return None
    return f"\\{head}_{{{sub}}}" if sub else f"\\{head}"
