"""LLM clients. The model only plans, asks and explains; it never produces results."""

from __future__ import annotations

import copy
import json
import uuid
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx

from .params import EffectiveParams


def new_call_id() -> str:
    return "call_" + uuid.uuid4().hex[:16]


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any]
    id: str = field(default_factory=new_call_id)
    # Set when the model host delivered a call that cannot be used as sent: "missing_name",
    # "arguments_not_json" or "arguments_not_object". The arguments are then `{}`, never a guess.
    malformed: str | None = None


@dataclass
class Usage:
    """Token counts, cost and finish reason as the provider reported them (None when it did not).
    Nothing is estimated."""

    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cost_usd: float | None = None
    finish_reason: str | None = None  # stop | length | other
    # Speeds the host measured itself (Ollama's eval and prompt_eval durations), tokens per second.
    gen_tokens_per_s: float | None = None
    prompt_tokens_per_s: float | None = None


@dataclass
class Chunk:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: Usage | None = None  # on the last chunk of a reply, when the provider reports it
    # The model's own reasoning, when the host sends it (Ollama `message.thinking`, only with think=true). It is
    # trace material: never reply text, never replayed to the model, never checked or numbered.
    thinking: str = ""


class LLMError(Exception):
    """The model host could not be reached or answered badly (message is safe to show).

    `kind` is one of auth, credits, rate_limit, timeout, unavailable, bad_model, bad_reply, other.
    """

    def __init__(self, message: str, kind: str = "other") -> None:
        super().__init__(message)
        self.kind = kind


class LLMClient(Protocol):
    """Clients receive the neutral history and convert it to their wire format.

    Neutral messages: `{"role": "assistant", "content", "tool_calls": [{"id", "name", "arguments": dict}]}`
    and `{"role": "tool", "tool_call_id", "name", "content"}`.
    """

    name: str
    provider: str

    def chat(
        self, messages: Sequence[dict[str, Any]], tools: Sequence[dict[str, Any]]
    ) -> AsyncIterator[Chunk]: ...


class ThinkFilter:
    """Drops reasoning that a model writes into its reply before a closing `</think>` tag.

    Some reasoning models do this even when thinking is switched off. Text is held back until the tag
    appears, or `limit` characters have passed without one (then it is treated as a normal reply), so
    use it only for models known to leak, because it delays streaming.
    """

    def __init__(self, limit: int = 4000) -> None:
        self._buffer = ""
        self._done = False
        self._limit = limit

    def feed(self, text: str) -> str:
        if self._done:
            return text
        self._buffer += text
        if "</think>" in self._buffer:
            self._done = True
            out = self._buffer.split("</think>", 1)[1].lstrip()
            self._buffer = ""
            return out
        if len(self._buffer) > self._limit:
            self._done = True
            out, self._buffer = self._buffer, ""
            return out
        return ""

    def flush(self) -> str:
        out, self._buffer, self._done = self._buffer, "", True
        return "" if out.lstrip().startswith("<think>") else out


class OllamaClient:
    """Streams `/api/chat` from an Ollama-compatible server (your own model host)."""

    provider = "ollama"

    def __init__(
        self,
        base_url: str,
        model: str,
        timeout_seconds: float = 120.0,
        think: bool = False,
        strip_thinking: bool = False,
        transport: httpx.AsyncBaseTransport | None = None,
        temperature: float = 0.2,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
        constrained_tools: bool = False,
        output_format: dict[str, Any] | None = None,
    ) -> None:
        self.strip_thinking = strip_thinking
        # Operator setting (`MINERVA_LLM_CONSTRAINED_TOOLS`): the loop may re-ask ONCE for the arguments of a
        # tool call that came back unusable, with the tool's JSON schema as `format`. Never sent by itself.
        self.constrained_tools = constrained_tools
        # A JSON schema for one request's reply (`with_schema`); only that client sends `format`.
        self.output_format = output_format
        # Further `options` of the request (num_ctx, num_predict, top_p, top_k): only what is given is sent.
        self.extra_options = dict(options or {})
        # Sampling settings are part of what a benchmark records; the defaults are what chat uses.
        self.temperature = temperature
        self.seed = seed
        self._transport = transport
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.name = model
        # Reasoning models spend tens of seconds "thinking" before every reply. For a chat that mostly
        # chooses tools, answers are faster without it; set think=True to measure whether it helps.
        self.think = think
        self._timeout = httpx.Timeout(timeout_seconds, connect=10.0)
        self._timeout_seconds = timeout_seconds

    def with_params(self, params: EffectiveParams) -> OllamaClient:
        """A client for the same host with these parameters (a turn's own, never shared)."""
        options = params.ollama_options()
        return OllamaClient(
            self.base_url,
            self.model,
            self._timeout_seconds,
            think=params.think,
            strip_thinking=self.strip_thinking,
            transport=self._transport,
            temperature=float(options.pop("temperature")),
            seed=self.seed,
            options=options,
            constrained_tools=self.constrained_tools,
        )

    def with_other_seed(self, step: int) -> OllamaClient:
        """The same client with its fixed seed moved on, for a second attempt; unchanged when no seed is fixed."""
        client = copy.copy(self)
        if client.seed is not None:
            client.seed += step
        return client

    def without_thinking(self) -> OllamaClient:
        """The same client with thinking off: for one re-ask after the reasoning used the whole reply."""
        client = OllamaClient(
            self.base_url,
            self.model,
            self._timeout_seconds,
            think=False,
            strip_thinking=True,  # a reasoning model may still write its thoughts into the reply
            transport=self._transport,
            temperature=self.temperature,
            seed=self.seed,
            options=self.extra_options,
            constrained_tools=self.constrained_tools,
        )
        return client

    def with_schema(self, schema: dict[str, Any]) -> OllamaClient:
        """The same host and model, thinking off, no tools, the reply constrained to this JSON schema.

        Ollama's `format` constrains the message CONTENT, not `tool_calls` (docs.ollama.com, structured
        outputs), so a constrained call cannot be a tool call: the loop asks for the arguments object only
        and puts it into the tool call itself (`loop._constrained_calls`).
        """
        return OllamaClient(
            self.base_url,
            self.model,
            self._timeout_seconds,
            think=False,
            strip_thinking=True,
            transport=self._transport,
            temperature=0.0,
            seed=self.seed,
            options=self.extra_options,
            constrained_tools=self.constrained_tools,
            output_format=schema,
        )

    async def chat(
        self, messages: Sequence[dict[str, Any]], tools: Sequence[dict[str, Any]]
    ) -> AsyncIterator[Chunk]:
        options: dict[str, Any] = {"temperature": self.temperature, **self.extra_options}
        if self.seed is not None:
            options["seed"] = self.seed
        payload = {
            "model": self.model,
            "messages": ollama_messages(messages),
            "tools": list(tools),
            "stream": True,
            "think": self.think,
            "options": options,
        }
        if self.output_format is not None:
            payload.pop("tools")  # a constrained reply is content, not a tool call
            payload["format"] = self.output_format
        try:
            async with (
                httpx.AsyncClient(
                    timeout=self._timeout, follow_redirects=False, transport=self._transport
                ) as client,
                client.stream("POST", f"{self.base_url}/api/chat", json=payload) as response,
            ):
                if response.status_code != 200:
                    raise LLMError(
                        f"The model host answered with status {response.status_code}.",
                        "unavailable",
                    )
                filter_ = ThinkFilter() if self.strip_thinking else None
                async for line in response.aiter_lines():
                    if not line.strip():
                        continue
                    try:
                        data = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise LLMError(
                            "The model host sent an unreadable reply.", "bad_reply"
                        ) from exc
                    message = data.get("message") or {}
                    calls = [_tool_call(c) for c in message.get("tool_calls") or []]
                    text = message.get("content") or ""
                    thought = message.get("thinking")
                    thinking = thought if isinstance(thought, str) else ""
                    if filter_ is not None:
                        text = filter_.feed(text)
                    usage = _usage(data)
                    if text or calls or usage or thinking:
                        yield Chunk(text=text, tool_calls=calls, usage=usage, thinking=thinking)
                if filter_ is not None and (rest := filter_.flush()):
                    yield Chunk(text=rest)
        except httpx.TimeoutException as exc:
            raise LLMError("The model host timed out.", "timeout") from exc
        except httpx.HTTPError as exc:
            raise LLMError("The model host is not reachable.", "unavailable") from exc


def ollama_messages(messages: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Neutral history -> Ollama's shape (`function` wrapper, `tool_name`, no ids)."""
    out: list[dict[str, Any]] = []
    for m in messages:
        if m.get("role") == "assistant" and m.get("tool_calls"):
            out.append(
                {
                    "role": "assistant",
                    "content": m.get("content") or "",
                    "tool_calls": [
                        {"function": {"name": c["name"], "arguments": c["arguments"]}}
                        for c in m["tool_calls"]
                    ],
                    # The end of that call's reasoning, when the loop carries it (`loop._carried`).
                    **({"thinking": m["thinking"]} if m.get("thinking") else {}),
                }
            )
        elif m.get("role") == "tool":
            out.append({"role": "tool", "tool_name": m.get("name", ""), "content": m["content"]})
        else:
            out.append(dict(m))
    return out


def _arguments(raw: Any) -> tuple[dict[str, Any], str | None]:
    """The arguments of a call and, if they could not be used as sent, what was wrong with them."""
    if isinstance(raw, dict):
        return raw, None
    if raw is None:
        return {}, None
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return {}, "arguments_not_json"
        if isinstance(parsed, dict):
            return parsed, None
        return {}, "arguments_not_object"
    return {}, "arguments_not_object"


def _tool_call(raw: Any) -> ToolCall:
    function = raw.get("function") if isinstance(raw, dict) else None
    if not isinstance(function, dict):
        return ToolCall(name="", arguments={}, malformed="missing_name")
    name = function.get("name")
    if not isinstance(name, str) or not name:
        return ToolCall(name="", arguments={}, malformed="missing_name")
    arguments, defect = _arguments(function.get("arguments"))
    return ToolCall(
        name=name,
        arguments=arguments,
        id=str(raw.get("id") or new_call_id()),
        malformed=defect,
    )


_FINISH = {"stop": "stop", "length": "length", "load": "other", "unload": "other"}


def _usage(data: dict[str, Any]) -> Usage | None:
    """Token counts and finish reason from the last line of an Ollama stream, if it has them."""
    if not data.get("done"):
        return None
    prompt, completion = data.get("prompt_eval_count"), data.get("eval_count")
    reason = data.get("done_reason")
    if prompt is None and completion is None and reason is None:
        return None
    return Usage(
        prompt_tokens=prompt if isinstance(prompt, int) else None,
        completion_tokens=completion if isinstance(completion, int) else None,
        finish_reason=_FINISH.get(str(reason), "other") if reason is not None else None,
        gen_tokens_per_s=_rate(completion, data.get("eval_duration")),
        prompt_tokens_per_s=_rate(prompt, data.get("prompt_eval_duration")),
    )


def _rate(tokens: Any, nanoseconds: Any) -> float | None:
    """Tokens per second from a count and a duration in nanoseconds, as Ollama reports them; None when unusable."""
    if isinstance(tokens, bool) or isinstance(nanoseconds, bool):
        return None
    if not isinstance(tokens, int) or not isinstance(nanoseconds, (int, float)):
        return None
    if (
        tokens < 8 or nanoseconds <= 0
    ):  # a handful of tokens (a cached prompt) says nothing about speed
        return None
    return round(tokens / (nanoseconds / 1e9), 1)
