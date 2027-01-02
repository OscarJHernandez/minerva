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
import re
from collections.abc import Sequence
from typing import Any

# Measured on the deployed model: the system prompt is about 4.2 characters per token, JSON tool
# schemas about 6, maths-heavy messages fewer. 3.5 errs on the side of dropping history too early.
CHARS_PER_TOKEN = 3.5
MESSAGE_OVERHEAD_CHARS = 24  # role markers and separators of a chat template
# Reasoning carried to the next call of a turn is dense mathematics: about 2.4 characters per token.
THINKING_WEIGHT = CHARS_PER_TOKEN / 2.4


def estimate_tokens(chars: int) -> int:
    return int(chars / CHARS_PER_TOKEN) + 1


# A notice from the server may end with the reasoning of a call that was cut; it is counted and shortened like
# carried reasoning. Only a notice: a user's own `<reasoning>` is their text.
_NOTICE_REASONING = re.compile(
    r"\A(\[(?:Minerva|notice from Minerva)[^\]]*\].*?<reasoning>\n)(.*)(\n</reasoning>.*)\Z",
    re.DOTALL,
)
MIN_REASONING_CHARS = 1000  # a shorter piece of reasoning says nothing useful


def _notice_reasoning(message: dict[str, Any]) -> re.Match[str] | None:
    return (
        _NOTICE_REASONING.match(str(message.get("content") or ""))
        if message.get("role") == "user"
        else None
    )


def without_notice_reasoning(message: dict[str, Any]) -> dict[str, Any]:
    """A notice of the loop without the reasoning it carries, for when a later notice repeats it."""
    notice = _notice_reasoning(message)
    if notice is None:
        return message
    return {**message, "content": notice.group(1) + "[repeated below]" + notice.group(3)}


_DIGIT = re.compile(r"\d")


def message_chars(message: dict[str, Any]) -> int:
    content = str(message.get("content") or "")
    chars = len(content) + MESSAGE_OVERHEAD_CHARS
    if (
        message.get("role") == "tool"
    ):  # exact results are mostly digits, and a digit is a token of its own
        chars += int(len(_DIGIT.findall(content)) * (CHARS_PER_TOKEN - 1))
    if (notice := _notice_reasoning(message)) is not None:
        chars += int(len(notice.group(2)) * (THINKING_WEIGHT - 1))
    chars += int(len(str(message.get("thinking") or "")) * THINKING_WEIGHT)
    for call in message.get("tool_calls") or []:
        chars += len(str(call.get("name", ""))) + len(json.dumps(call.get("arguments", {})))
    return chars


def drop_thinking(
    current: Sequence[dict[str, Any]], over_chars: float, *, newest: bool = False
) -> list[dict[str, Any]]:
    """`current` without the reasoning of its oldest messages, until `over_chars` are saved. The newest reasoning
    stays unless `newest`: it is what the next call goes on from."""
    out = list(current)
    carrying = [i for i, m in enumerate(out) if m.get("thinking") or _notice_reasoning(m)]
    for i in carrying if newest else carrying[:-1]:
        if over_chars <= 0:
            break
        notice = _notice_reasoning(out[i])
        if notice is not None:
            text = notice.group(2)
            left = len(text) - int(over_chars / THINKING_WEIGHT) - 50
            end = f"[...] {text[-left:]}" if left >= MIN_REASONING_CHARS else "[left out: no room]"
            bare = {**out[i], "content": notice.group(1) + end + notice.group(3)}
        else:
            bare = {k: v for k, v in out[i].items() if k != "thinking"}
        over_chars -= message_chars(out[i]) - message_chars(bare)
        out[i] = bare
    return out


def request_chars(
    system: str, tools: Sequence[dict[str, Any]], messages: Sequence[dict[str, Any]]
) -> int:
    return len(system) + len(json.dumps(tools)) + sum(message_chars(m) for m in messages)


def fit_request(
    history: Sequence[dict[str, Any]],
    current: Sequence[dict[str, Any]],
    *,
    system_chars: int,
    tools_chars: int,
    num_ctx: int,
    num_predict: int | None,
) -> tuple[list[dict[str, Any]], int, int, list[dict[str, Any]]]:
    """What of the conversation and of the turn in progress fits the window next to the reply: the history kept, how
    many of its messages were left out and how many shortened, and the turn. Every model call of a turn goes through
    this, the closing call too. Reasoning carried from earlier steps gives way before the conversation does."""
    reserve = min(num_predict or 4096, num_ctx // 4)
    limit = num_ctx - reserve

    def size(messages: Sequence[dict[str, Any]]) -> int:
        return sum(message_chars(m) for m in messages)

    room = limit * CHARS_PER_TOKEN - system_chars - tools_chars - size(current)
    asked = message_chars(history[-1]) if history else 0
    bare = drop_thinking(current, size(history) - room)
    saved = size(current) - size(bare)
    turn = drop_thinking(bare, asked - room - saved, newest=True)
    kept, dropped, shortened = fit_history_shortening(
        history,
        fixed_chars=system_chars + tools_chars + size(turn),
        limit_tokens=limit,
        words_limit_tokens=words_limit(num_ctx, reserve, tools_chars),
    )
    return kept, dropped, shortened, turn


def words_limit(num_ctx: int, reserve: int, tools_chars: int) -> int:
    """The limit up to which the last exchange is kept in words: half the reply's reserve, and tool schemas
    counted at 4.5 characters per token (measured: about 6) instead of the pessimistic 3.5."""
    return num_ctx - reserve // 2 + int(tools_chars * (1 / CHARS_PER_TOKEN - 1 / 4.5))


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


OLDER_ANSWER_CHARS = 800  # of an answer before the last exchange; its question keeps WORDS_CHARS
WORDS_CHARS = 2000  # what is kept of each message of the last exchange when only its words fit
WORDS_NOTE = "\n[... shortened to fit the context window ...]\n"


def _words(text: str, most: int = WORDS_CHARS) -> str:
    """The beginning and the end of a long text: a question starts at one, a result stands at the other."""
    if len(text) <= most:
        return text
    head = most * 2 // 5
    return text[:head].rstrip() + WORDS_NOTE + text[head - most :].lstrip()


def _in_words(
    group: Sequence[dict[str, Any]], answer_chars: int = WORDS_CHARS
) -> list[dict[str, Any]]:
    """An exchange as what was asked and what was finally answered, without its tool calls and their results."""
    out: list[dict[str, Any]] = []
    for role in ("user", "assistant"):
        said = [str(m.get("content") or "") for m in group if m.get("role") == role]
        said = [text for text in said if text.strip()]
        if said:
            out.append(
                {
                    "role": role,
                    "content": _words(
                        said[-1], answer_chars if role == "assistant" else WORDS_CHARS
                    ),
                }
            )
    return out


def fit_history_shortening(
    history: Sequence[dict[str, Any]],
    *,
    fixed_chars: int,
    limit_tokens: int,
    words_limit_tokens: int = 0,
) -> tuple[list[dict[str, Any]], int, int]:
    """The newest turns of `history` that fit, how many messages were left out and how many shortened.

    `fixed_chars` is everything else in the request (system prompt, tool schemas, the messages of the
    turn in progress). The last turn (the user's new message) is always kept: if it alone does not fit,
    the caller learns it from the estimate and says so. An earlier turn that does not fit whole is kept
    with its tool results shortened when that fits (the conversation itself is never lost to one large
    result, QA 2026-12-16: a follow-up to a turn of large handbook results lost the whole turn); only
    when even that does not fit is it, and every older turn, kept in words up to `words_limit_tokens` (the caller's
    less pessimistic limit): the question and the answer without the tool calls, the answer of an older exchange
    shorter than that of the last one (hidden set 2, 2026-12-26: large tool descriptions pushed the last exchange
    out and the model answered another question; 2027-01-01: the first message, which defined the problem, was
    gone in the third turn and the model guessed its coefficients). What does not fit even so is left out, oldest first.
    """
    groups = turns(history)
    if not groups:
        return [], 0, 0
    kept = [groups[-1]]
    used = fixed_chars + sum(message_chars(m) for m in groups[-1])
    budget = limit_tokens * CHARS_PER_TOKEN
    shortened = 0
    in_words = 0  # messages an exchange kept in words no longer has: shortened, not left out
    only_words = False
    for group in reversed(groups[:-1]):
        if not only_words:
            whole = group
            size = sum(message_chars(m) for m in whole)
            if used + size > budget:
                whole = _shortened(group)
                size = sum(message_chars(m) for m in whole)
            if used + size <= budget:
                shortened += sum(1 for a, b in zip(group, whole, strict=True) if a is not b)
                kept.append(whole)
                used += size
                continue
            only_words = True
        words = _in_words(group, WORDS_CHARS if len(kept) == 1 else OLDER_ANSWER_CHARS)
        size = sum(message_chars(m) for m in words)
        if not words or used + size > words_limit_tokens * CHARS_PER_TOKEN:
            break
        kept.append(words)
        used += size
        in_words += len(group) - len(words)
        shortened += len(group)
    kept.reverse()
    flat = [m for g in kept for m in g]
    return flat, len(history) - len(flat) - in_words, shortened


def fit_history(
    history: Sequence[dict[str, Any]], *, fixed_chars: int, limit_tokens: int
) -> tuple[list[dict[str, Any]], int]:
    """`fit_history_shortening` without the count of shortened messages."""
    kept, dropped, _ = fit_history_shortening(
        history, fixed_chars=fixed_chars, limit_tokens=limit_tokens
    )
    return kept, dropped
