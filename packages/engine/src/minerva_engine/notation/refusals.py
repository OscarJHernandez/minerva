"""Typed diagnostics for the refusals of the field tools (`wkb`, `quantum_*`, `four_vectors`, `markov_chain`, ...).

These tools refuse an input with a closed `reason` and a sentence. Without a typed diagnostic the agent's failure
budget (`recovery.failure_signature`) sees no signature and counts every refusal as the same stuck call, so a
model that fixes one mistake and makes another is cut off on its fourth call. `refusal_diagnostic` gives each
refusal a code, the field and the user's own names (the words the message puts in backticks), never a guess:
nothing here changes what is refused.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from ..errors import ParseError
from .models import InputCode, InputDiagnostic

_BACKTICK = re.compile(r"`([^`\n]{1,40})`")
_CODES: dict[str, InputCode] = {
    "reserved_name": InputCode.RESERVED_NAME,
    "undeclared_symbol": InputCode.UNDECLARED_SYMBOL,
    "missing_argument": InputCode.MISSING_ARGUMENT,
    "bare_e_symbol": InputCode.BARE_E_SYMBOL,
}
BARE_E_MESSAGE = (
    "a bare `e` is a plain symbol here, not Euler's number: for Euler's number write `\\mathrm{e}` or `\\exp(...)` "
    "in LaTeX and `exp(...)` in text syntax (`E` is the constant there); a different quantity needs another name"
)
_FORMAT_HINT = re.compile(r";?\s*set format latex to write LaTeX")


def refusal_diagnostic(
    reason: str,
    message: str,
    *,
    field: str = "",
    symbols: Iterable[str] | None = None,
    parse_error: ParseError | None = None,
    recoverable: bool = True,
) -> InputDiagnostic:
    """The diagnostic of one refusal: the parser's own code when a parser said why, else a code of the reason."""
    if parse_error is not None and parse_error.code is not None:
        return InputDiagnostic(
            code=parse_error.code,
            field=field,
            symbols=list(parse_error.symbols),
            suggestions=list(parse_error.suggestions),
            recoverable=parse_error.recoverable or recoverable,
        )
    names = (
        list(symbols) if symbols is not None else list(dict.fromkeys(_BACKTICK.findall(message)))
    )
    code = _CODES.get(reason)
    if code is None:
        code = InputCode.INPUT_NOT_ACCEPTED
        names = names if symbols is not None else [reason, *names]
    return InputDiagnostic(
        code=code, field=field, symbols=names[:4], suggestions=[], recoverable=recoverable
    )


def without_format_hint(exc: ParseError) -> ParseError:
    """The same parse error for a field that has no `format` argument: no advice to set one."""
    if exc.code is not InputCode.LATEX_IN_TEXT:
        return exc
    return ParseError(
        _FORMAT_HINT.sub(
            "; this field is text syntax only: write the formula without backslash commands",
            str(exc),
        ),
        code=exc.code,
        symbols=exc.symbols,
        suggestions=(),
        recoverable=exc.recoverable,
    )


def exception_diagnostic(exc: Exception, *, field: str = "") -> InputDiagnostic:
    """The diagnostic of an error the reader raised without a typed refusal: its own code when it has one."""
    message = str(exc)
    parse_error = exc if isinstance(exc, ParseError) else None
    if parse_error is not None and parse_error.code is not None:
        return refusal_diagnostic("parse_error", message, field=field, parse_error=parse_error)
    names = list(dict.fromkeys(_BACKTICK.findall(message)))
    return InputDiagnostic(
        code=InputCode.SYNTAX,
        field=field,
        symbols=(names or [message[:160]])[:4],
        suggestions=[],
        recoverable=True,
    )


def message_diagnostic(
    message: str, *, field: str = "", reason: str | None = None
) -> InputDiagnostic:
    """The diagnostic of a refusal that has only a sentence: the sentence's opening is its signature, so two
    different refusals are two different failures (the sentence names the user's own values)."""
    return InputDiagnostic(
        code=InputCode.INPUT_NOT_ACCEPTED,
        field=field,
        symbols=[reason, message[:160]] if reason else [message[:160]],
        suggestions=[],
        recoverable=True,
    )
