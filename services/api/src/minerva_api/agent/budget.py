"""How much of a conversation fits in the model's context window.

A model host that is handed more than its window quietly drops the start of the prompt, and the model
then answers as if the conversation had never happened. So the size of a request is estimated before it
is sent and the tool results of older turns are shortened, then the oldest turns left out, visibly,
until it fits. The estimate is
deliberately pessimistic (a model's own tokenizer is not available here); the host's real count of
prompt tokens is recorded after the call and compared with the window.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

# Measured on the deployed model: the system prompt is about 4.2 characters per token, JSON tool
# schemas about 6, maths-heavy messages fewer. 3.5 errs on the side of dropping history too early.
CHARS_PER_TOKEN = 3.5
MESSAGE_OVERHEAD_CHARS = 24  # role markers and separators of a chat template


def estimate_tokens(chars: int) -> int:
    return int(chars / CHARS_PER_TOKEN) + 1


def message_chars(message: dict[str, Any]) -> int:
    chars = len(str(message.get("content") or "")) + MESSAGE_OVERHEAD_CHARS
    for call in message.get("tool_calls") or []:
        chars += len(str(call.get("name", ""))) + len(json.dumps(call.get("arguments", {})))
    return chars


def request_chars(
    system: str, tools: Sequence[dict[str, Any]], messages: Sequence[dict[str, Any]]
) -> int:
    return len(system) + len(json.dumps(tools)) + sum(message_chars(m) for m in messages)


def turns(history: Sequence[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """History split into turns: each starts at a user message. Leading fragments form a turn."""
    out: list[list[dict[str, Any]]] = []
    for message in history:
        if message.get("role") == "user" or not out:
            out.append([])
        out[-1].append(message)
    return out


SHORT_RESULT_CHARS = 600  # what is kept of a tool result in a turn that only fits shortened
SHORTENED_NOTE = "\n[shortened to fit the context window: an earlier result]"


def _shortened(group: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """`group` with its tool results cut to their first lines; the user's and the model's words are kept."""
    out: list[dict[str, Any]] = []
    for message in group:
        text = str(message.get("content") or "")
        if (
            message.get("role") != "tool"
            or len(text) <= SHORT_RESULT_CHARS
            or text.endswith(SHORTENED_NOTE)
        ):
            out.append(message)
            continue
        cut = text[:SHORT_RESULT_CHARS]
        if "\n" in cut:
            cut = cut[: cut.rindex("\n")]
        out.append({**message, "content": cut + SHORTENED_NOTE})
    return out


def fit_history_shortening(
    history: Sequence[dict[str, Any]], *, fixed_chars: int, limit_tokens: int
) -> tuple[list[dict[str, Any]], int, int]:
    """The newest turns of `history` that fit, how many messages were left out and how many shortened.

    `fixed_chars` is everything else in the request (system prompt, tool schemas, the messages of the
    turn in progress). The last turn (the user's new message) is always kept: if it alone does not fit,
    the caller learns it from the estimate and says so. An earlier turn that does not fit whole is kept
    with its tool results shortened when that fits (the conversation itself is never lost to one large
    result, QA 2026-12-16: a follow-up to a turn of large handbook results lost the whole turn); only
    when even that does not fit are it and every older turn left out.
    """
    groups = turns(history)
    if not groups:
        return [], 0, 0
    kept = [groups[-1]]
    used = fixed_chars + sum(message_chars(m) for m in groups[-1])
    budget = limit_tokens * CHARS_PER_TOKEN
    shortened = 0
    for group in reversed(groups[:-1]):
        size = sum(message_chars(m) for m in group)
        if used + size > budget:
            short = _shortened(group)
            size = sum(message_chars(m) for m in short)
            if used + size > budget:
                break
            shortened += sum(1 for a, b in zip(group, short, strict=True) if a is not b)
            group = short
        kept.append(group)
        used += size
    kept.reverse()
    flat = [m for g in kept for m in g]
    return flat, len(history) - len(flat), shortened


def fit_history(
    history: Sequence[dict[str, Any]], *, fixed_chars: int, limit_tokens: int
) -> tuple[list[dict[str, Any]], int]:
    """`fit_history_shortening` without the count of shortened messages."""
    kept, dropped, _ = fit_history_shortening(
        history, fixed_chars=fixed_chars, limit_tokens=limit_tokens
    )
    return kept, dropped
