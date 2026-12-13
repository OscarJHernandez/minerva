"""Constrained re-emission of an unusable tool call's arguments (issue #285, `docs/agent-reliability.md`).

Ollama's `format` constrains the message content, not `tool_calls`, so a constrained call is a separate,
tool-less request: the model is asked for the arguments object of ONE named tool, its reply is forced to match
that tool's JSON schema, and the loop puts the object into a tool call of the same name. The result is then
treated exactly like any model-written call (shape repair, transport cleaning, typed refusals, the tool's own
checks, the claim check). Only what the model already named is constrained: this never picks or changes a tool.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from .llm import ToolCall

# Defects of a call that the host delivered unusable and whose arguments can be asked for again.
RECOVERABLE_DEFECTS = frozenset({"arguments_not_json", "arguments_not_object"})
MAX_PER_TURN = 2  # model calls of this kind in one turn (a call is never asked twice)

CONSTRAINED_NOTICE = (
    "[system notice, not from the user] Your call of the tool `{name}` could not be read. Reply with ONLY its "
    "arguments as one JSON object that matches this JSON schema, with the values you meant. No other text.\n"
    "Schema: {schema}"
)


def schema_of(tool: Any) -> dict[str, Any]:
    """The JSON schema of a tool's arguments (the same one the model was shown)."""
    params = tool.schema()["function"]["parameters"]
    return params if isinstance(params, dict) else {}


def recoverable_name(call: ToolCall, tools: Mapping[str, Any]) -> str | None:
    """The tool a malformed call named, if it is a known tool and the defect is one that can be re-asked."""
    if call.malformed in RECOVERABLE_DEFECTS and call.name in tools:
        return call.name
    return None


def notice(name: str, schema: Mapping[str, Any]) -> str:
    return CONSTRAINED_NOTICE.format(name=name, schema=json.dumps(schema, separators=(",", ":")))


def with_notice(
    messages: Sequence[dict[str, Any]], name: str, schema: Mapping[str, Any]
) -> list[dict[str, Any]]:
    return [*messages, {"role": "user", "content": notice(name, schema)}]


def parse_arguments(text: str) -> dict[str, Any] | None:
    """The object the constrained reply holds, or None for anything else (the existing handling then applies)."""
    try:
        data = json.loads(text.strip())
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None
