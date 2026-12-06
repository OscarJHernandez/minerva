"""How the harness talks to Minerva: over the chat API, or through the agent loop in this process.

`HttpMinerva` is what a user gets: it logs in to a running API (yours, or the deployed one), opens a
conversation and posts each message to `/v1/chat/conversations/{id}/messages`, reading the server-sent
events until `done`. The model is whatever that server runs; the reply's own `model_info` says which.

`InProcessMinerva` drives `run_agent` with the real tools, verification and claim check, the way
`scripts/eval_models.py` does, on a model the caller names (an Ollama tag). That is how two models are
compared on the same problems without redeploying anything.

Both return a `Reply`: the final assistant message exactly as the chat route stores it (blocks, trace,
debug, stop reason), plus the text a student would read on screen.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Protocol

import httpx

# Card data fields that carry the result as LaTeX, in the order a card shows them.
_RESULT_FIELDS = ("result_latex", "latex", "solution_latex", "statement_latex", "value_latex")
_UNVERIFIED_MARKS = {
    "unchecked": "not checked by Minerva",
    "contradicted": "Minerva says this is wrong",
}


@dataclass
class Reply:
    """One Minerva turn as the harness saw it."""

    text: str  # what the student reads (prose, formulas and cards rendered as text)
    message: dict[str, Any] | None = (
        None  # the stored assistant message, when the turn produced one
    )
    error: str = ""  # transport or loop failure; fixed text, never the cause's content
    seconds: float = 0.0
    model: dict[str, Any] = field(
        default_factory=dict
    )  # what answered, as the reply or backend reports it


class MinervaBackend(Protocol):
    label: str  # how the model under test is named in reports

    async def start(self) -> str:
        """Open a new conversation; returns its id."""
        ...

    async def send(self, conversation: str, text: str) -> Reply: ...

    async def close(self) -> None: ...


def render_reply(message: Mapping[str, Any] | None) -> str:
    """The assistant message as a student would read it: prose with `$...$` formulas, each formula Minerva
    could not check marked as such, and each result card as one line with its title and result."""
    if not message:
        return ""
    parts: list[str] = []
    for block in message.get("blocks") or []:
        if block.get("kind") == "text":
            out: list[str] = []
            for seg in block.get("segments") or []:
                value = str(seg.get("value", ""))
                kind = seg.get("type")
                if kind == "math":
                    value = f"${value}$"
                elif kind == "display_math":
                    value = f"$${value}$$"
                mark = _UNVERIFIED_MARKS.get(str(seg.get("status")))
                if mark and kind != "text":
                    value += f" [{mark}]"
                out.append(value)
            parts.append("".join(out))
        elif block.get("kind") == "card" and block.get("card"):
            parts.append(render_card(block["card"]))
    text = "\n\n".join(p.strip() for p in parts if p.strip())
    return text or str(message.get("text", ""))


def render_card(card: Mapping[str, Any]) -> str:
    data = card.get("data") or {}
    raw = data.get("result")
    nested: dict[str, Any] = raw if isinstance(raw, dict) else {}
    status = data.get("status") or nested.get("status")
    result = next((data[k] for k in _RESULT_FIELDS if data.get(k)), None) or next(
        (nested[k] for k in _RESULT_FIELDS if nested.get(k)), None
    )
    line = f"[Minerva result card: {card.get('title', card.get('type', 'result'))}"
    if status:
        line += f" (status: {status})"
    line += "]"
    if result:
        line += f" ${result}$"
    elif card.get("type") == "error" and data.get("message"):
        line += f" {data['message']}"
    return line


class MinervaHttpError(RuntimeError):
    pass


class HttpMinerva:
    """A running Minerva API, as a signed-in user.

    `base` is the API root (`http://localhost:8100`) or the web app's proxy (`https://<host>/api`): the routes
    are `<base>/v1/...`. The account's email and password come from the environment
    (`MINERVA_QA_EMAIL`, `MINERVA_QA_PASSWORD`); with `register=True` the account is created first if it does
    not exist (the API must allow registration). A Cloudflare Access service token in front of the app is read
    from `MINERVA_CF_ACCESS_CLIENT_ID` / `MINERVA_CF_ACCESS_CLIENT_SECRET`.
    """

    def __init__(
        self,
        base: str,
        email: str,
        password: str,
        *,
        register: bool = False,
        timeout: float = 600.0,
        transport: httpx.AsyncBaseTransport | None = None,
        rate_limit_wait: float = 20.0,
    ) -> None:
        self.base = base.rstrip("/")
        self.email, self.password, self.register = email, password, register
        self.label = "deployed"
        self.rate_limit_wait = rate_limit_wait
        headers: dict[str, str] = {}
        cid = os.environ.get("MINERVA_CF_ACCESS_CLIENT_ID")
        secret = os.environ.get("MINERVA_CF_ACCESS_CLIENT_SECRET")
        if cid and secret:
            headers = {"CF-Access-Client-Id": cid, "CF-Access-Client-Secret": secret}
        self.client = httpx.AsyncClient(
            timeout=httpx.Timeout(timeout, connect=30.0), headers=headers, transport=transport
        )
        self._signed_in = False

    async def _sign_in(self) -> None:
        if self._signed_in:
            return
        body = {"email": self.email, "password": self.password}
        response = await self.client.post(f"{self.base}/v1/auth/login", json=body)
        if response.status_code == 401 and self.register:
            response = await self.client.post(f"{self.base}/v1/auth/register", json=body)
        if response.status_code not in (200, 201):
            raise MinervaHttpError(f"could not sign in to Minerva (HTTP {response.status_code})")
        status = await self.client.get(f"{self.base}/v1/chat/status")
        if status.status_code == 200:
            doc = status.json()
            model = doc.get("model") or doc.get("model_name")
            if model:
                self.label = f"deployed:{model}"
        self._signed_in = True

    async def start(self) -> str:
        await self._sign_in()
        response = await self.client.post(
            f"{self.base}/v1/chat/conversations", json={"title": "Tutor QA"}
        )
        if response.status_code != 201:
            raise MinervaHttpError(f"could not open a conversation (HTTP {response.status_code})")
        return str(response.json()["id"])

    async def send(self, conversation: str, text: str) -> Reply:
        started = time.monotonic()
        url = f"{self.base}/v1/chat/conversations/{conversation}/messages"
        for attempt in range(4):
            try:
                reply = await self._stream(url, text[:4000])
            except httpx.HTTPError as exc:
                return Reply(
                    text="",
                    error=f"transport: {type(exc).__name__}",
                    seconds=time.monotonic() - started,
                )
            if reply is not None:
                reply.seconds = time.monotonic() - started
                return reply
            await asyncio.sleep(
                self.rate_limit_wait * (attempt + 1)
            )  # 429: the chat is rate limited per user
        return Reply(text="", error="rate_limited", seconds=time.monotonic() - started)

    async def _stream(self, url: str, text: str) -> Reply | None:
        final: dict[str, Any] | None = None
        error = ""
        async with self.client.stream("POST", url, json={"content": text}) as response:
            if response.status_code == 429:
                return None
            if response.status_code != 200:
                return Reply(text="", error=f"http_{response.status_code}")
            for event, data in await _read_sse(response):
                if event == "message":
                    final = data
                elif event == "error":
                    error = "turn_error"
        reply = Reply(text=render_reply(final), message=final, error=error if final is None else "")
        if final and final.get("model_info"):
            reply.model = dict(final["model_info"])
        return reply

    async def close(self) -> None:
        await self.client.aclose()


async def _read_sse(response: httpx.Response) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    event, data_lines = "message", list[str]()
    async for line in response.aiter_lines():
        if not line:
            if data_lines:
                events.extend(_event(event, data_lines))
            event, data_lines = "message", []
        elif line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:"):
            data_lines.append(line[5:].lstrip())
    if data_lines:
        events.extend(_event(event, data_lines))
    return events


def _event(event: str, data_lines: Sequence[str]) -> list[tuple[str, dict[str, Any]]]:
    try:
        data = json.loads("\n".join(data_lines))
    except json.JSONDecodeError:
        return []
    return [(event, data)] if isinstance(data, dict) else []


def parse_sse(raw: str) -> list[tuple[str, dict[str, Any]]]:
    """Parse a whole server-sent-event body (used by tests and by replays of saved streams)."""
    events: list[tuple[str, dict[str, Any]]] = []
    for chunk in raw.split("\n\n"):
        event, data_lines = "message", list[str]()
        for line in chunk.splitlines():
            if line.startswith("event:"):
                event = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].lstrip())
        if data_lines:
            events.extend(_event(event, data_lines))
    return events


class InProcessMinerva:
    """The agent loop in this process, with the real tools and checks, on an injected model client.

    Each conversation keeps its earlier turns as the chat route stores them, and every turn is built by the
    route's own `turn_context` (through `evaluation.runner.observe`), so a follow-up sees the same `@rN`
    results, restrictions and declarations a user's follow-up would.
    """

    def __init__(
        self,
        llm: Any,
        ctx: Any,
        *,
        label: str,
        limits: Any = None,
        params: Any = None,
        routing: bool = True,
        identity: dict[str, Any] | None = None,
    ) -> None:
        from ..agent.loop import AgentLimits

        self.llm, self.ctx, self.label = llm, ctx, label
        self.limits = limits or AgentLimits(max_steps=8, max_seconds=180.0, max_tool_calls=12)
        self.params, self.routing = params, routing
        self.identity = identity or {"name": label}
        self._stored: dict[str, list[Any]] = {}

    async def start(self) -> str:
        conversation = f"c{len(self._stored) + 1}"
        self._stored[conversation] = []
        return conversation

    async def send(self, conversation: str, text: str) -> Reply:
        from ..agent.evaluation.cases import NO_TOOL, EvalCase
        from ..agent.evaluation.runner import observe

        stored = self._stored[conversation]
        case = EvalCase(
            id="tutor-qa",
            category="symbolic",
            prompt=text[:4000],
            expected_tool=NO_TOOL,
            source="tutor QA: an open conversation, scored by the judge, not by the case",
        )
        obs = await observe(
            self.llm,
            case,
            self.ctx,
            self.limits,
            stored=stored,
            params=self.params,
            routing=self.routing,
        )
        final = obs.final
        if final is not None:
            stored.append(SimpleNamespace(role="user", content={"text": case.prompt}))
            stored.append(SimpleNamespace(role="assistant", content=final))
        reply = Reply(
            text=render_reply(final),
            message=final,
            error="" if final is not None else ("turn_error" if obs.error else "no_reply"),
            seconds=obs.seconds,
            model=dict(self.identity),
        )
        return reply

    async def close(self) -> None:
        return None


def inprocess_ollama(
    base_url: str,
    model: str,
    *,
    think: bool | None = None,
    num_predict: int | None = None,
    num_ctx: int | None = None,
    timeout: float = 300.0,
    compute_timeout: float = 30.0,
    max_seconds: float = 180.0,
    seed: int | None = None,
) -> InProcessMinerva:
    """Minerva's loop on an Ollama model (`qwen3.5:35b`, a Qwen 4 tag ...), with the server's default
    parameters and the given overrides. The host's address is used for requests only, never recorded."""
    from minerva_engine import Engine, Limits
    from minerva_knowledge import KnowledgeBase

    from ..agent.evaluation.cli import model_identity
    from ..agent.llm import OllamaClient
    from ..agent.loop import AgentLimits
    from ..agent.params import defaults
    from ..agent.tools import ToolContext
    from ..settings import Settings

    params = defaults(Settings(_env_file=None))
    update: dict[str, Any] = {}
    if think is not None:
        update["think"] = think
    if num_predict is not None:
        update["num_predict"] = num_predict
    if num_ctx is not None:
        update["num_ctx"] = num_ctx
    if update:
        params = params.model_copy(update=update)
    llm = OllamaClient(
        base_url, model, timeout_seconds=timeout, think=bool(params.think), seed=seed
    )
    llm = llm.with_params(params)
    ctx = ToolContext(
        engine=Engine(Limits(timeout_seconds=compute_timeout)), kb=KnowledgeBase.load()
    )
    ctx.engine.warm_up()
    identity = model_identity("ollama", model, base_url) or {"name": model, "known": False}
    identity = {k: v for k, v in identity.items() if "url" not in k and "host" not in k}
    # The parameters the turns are sent with (thinking, reply budget, window): a run with other settings
    # than the deployed chart measures another configuration, and the report says which was used.
    identity["settings"] = {
        "think": bool(params.think),
        "num_predict": params.num_predict,
        "num_ctx": params.num_ctx,
        "temperature": getattr(params, "temperature", None),
    }
    label = f"{model}{' (thinking)' if params.think else ''}"
    return InProcessMinerva(
        llm,
        ctx,
        label=label,
        limits=AgentLimits(max_steps=8, max_seconds=max_seconds, max_tool_calls=12),
        params=params,
        identity=identity,
    )


class PooledMinerva:
    """One model served by several hosts with the same weights: each session runs on the least busy host.

    The sessions of one run are spread over the hosts so `--parallel N` can use them all; every member must
    report the same digest (checked when the pool is built), so the results are one model's. A conversation
    stays on the host it started on (its earlier turns live there).
    """

    def __init__(self, members: Sequence[InProcessMinerva]) -> None:
        if not members:
            raise ValueError("a pool needs at least one host")
        digests = {str(m.identity.get("digest") or "") for m in members}
        if len(digests) != 1 or "" in digests:
            raise ValueError(
                "every host of a pool must report the same, known model digest; got "
                + ", ".join(sorted(d or "unknown" for d in digests))
            )
        self.members = list(members)
        self.label = members[0].label
        self.identity = dict(members[0].identity)
        self._owner: dict[str, InProcessMinerva] = {}
        self._active = [0] * len(self.members)

    async def start(self) -> str:
        index = min(range(len(self.members)), key=lambda i: self._active[i])
        member = self.members[index]
        conversation = f"h{index}:{await member.start()}"
        self._owner[conversation] = member
        self._active[index] += 1
        return conversation

    async def send(self, conversation: str, text: str) -> Reply:
        member = self._owner[conversation]
        return await member.send(conversation.split(":", 1)[1], text)

    def finished(self, conversation: str) -> None:
        member = self._owner.pop(conversation, None)
        if member is not None:
            self._active[self.members.index(member)] -= 1

    @property
    def params(
        self,
    ) -> Any:  # the run settings the report shows: every member runs with the same ones
        return self.members[0].params

    @property
    def limits(self) -> Any:
        return self.members[0].limits

    @property
    def hosts(self) -> int:
        return len(self.members)

    async def close(self) -> None:
        for member in self.members:
            await member.close()
