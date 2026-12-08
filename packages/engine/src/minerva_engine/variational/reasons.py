"""Refusals of the `variation` operation that carry a closed reason code."""

from __future__ import annotations

from ..errors import ParseError, UnsupportedInput


class UnsupportedReason(UnsupportedInput):
    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason


class ParseReason(ParseError):
    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason
