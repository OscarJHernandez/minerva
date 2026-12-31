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
import contextlib
import json
import os
import re
import time
from collections.abc import AsyncIterator, Mapping, Sequence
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


_NUMBER = re.compile(r"\s*[-+]?\s*\d+(?:[.,]\d+)?\s*")


def is_lone_formula(latex: str) -> bool:
    """A formula that is a single symbol or number: it asserts nothing, so it is not a claim to check.

    The symbol rule is the server's own (`loop.is_lone_symbol`, which the chat uses for its evidence
    percentage); a plain number is added, because `$0$` and `$+1$` name a value, not a statement."""
    from ..agent.loop import is_lone_symbol

    return is_lone_symbol(latex) or _NUMBER.fullmatch(latex) is not None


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
    partial_message: dict[str, Any] | None = None  # emitted content when no final message arrived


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
                lone = seg.get("status") == "unchecked" and is_lone_formula(
                    str(seg.get("value", ""))
                )
                if seg.get("differs") and kind != "text":
                    # The tool's own name with a different expression: say so and name the verified one.
                    value += f" [differs from a result Minerva verified: {seg.get('note') or ''}]"
                elif mark and kind != "text" and not lone:
                    value += f" [{mark}]"
                out.append(value)
            parts.append("".join(out))
        elif block.get("kind") == "card" and block.get("card"):
            parts.append(render_card(block["card"]))
    text = "\n\n".join(p.strip() for p in parts if p.strip())
    return text or str(message.get("text", ""))


def render_partial_reply(partial: Mapping[str, Any]) -> str:
    """Show only content already emitted, clearly separated from a completed answer."""
    parts = ["Turn incomplete: no final Minerva answer was received."]
    if partial.get("text"):
        parts.append("Unverified text already streamed:\n" + str(partial["text"]))
    for card in partial.get("cards") or []:
        if isinstance(card, Mapping):
            parts.append(render_card(card))
    if partial.get("truncated"):
        parts.append("(Some already-emitted content was omitted at the capture limit.)")
    return "\n\n".join(part for part in parts if part)


_PARTIAL_TEXT_CHARS = 8000
_PARTIAL_EVENTS = 12
_PARTIAL_CARD_BYTES = 12000
_PARTIAL_CALL_BYTES = 8000


@dataclass
class PartialEvents:
    """One bounded accumulator for SSE and in-process observer events."""

    text: str = ""
    calls: list[dict[str, Any]] = field(default_factory=list)
    cards: list[dict[str, Any]] = field(default_factory=list)
    truncated: bool = False

    def consume(self, kind: str, data: Mapping[str, Any]) -> None:
        if kind == "text":
            delta = data.get("delta")
            if isinstance(delta, str):
                self.add_text(delta)
        elif kind == "tool_call":
            self.add_call({k: data[k] for k in ("id", "name", "arguments") if k in data})
        elif kind == "card":
            self.add_card(data)

    def add_text(self, value: str) -> None:
        room = _PARTIAL_TEXT_CHARS - len(self.text)
        self.text += value[: max(0, room)]
        self.truncated = self.truncated or len(value) > max(0, room)

    def add_call(self, value: Mapping[str, Any]) -> None:
        if len(self.calls) >= _PARTIAL_EVENTS:
            self.truncated = True
            return
        item = dict(value)
        arguments = item.get("arguments")
        if (
            arguments is not None
            and len(json.dumps(arguments, ensure_ascii=False, default=str).encode("utf-8"))
            > _PARTIAL_CALL_BYTES
        ):
            item.pop("arguments", None)
            item["arguments_omitted"] = True
            self.truncated = True
        self.calls.append(item)

    def add_card(self, value: Mapping[str, Any]) -> None:
        if len(self.cards) >= _PARTIAL_EVENTS:
            self.truncated = True
            return
        if (
            len(json.dumps(value, ensure_ascii=False, default=str).encode("utf-8"))
            > _PARTIAL_CARD_BYTES
        ):
            self.truncated = True
            return
        self.cards.append(dict(value))

    def snapshot(self) -> dict[str, Any] | None:
        if not (self.text or self.calls or self.cards):
            return None
        return {
            "text": self.text,
            "calls": self.calls,
            "cards": self.cards,
            "truncated": self.truncated,
            "incomplete": True,
        }


MAX_ENTRIES = 5  # handbook entries shown from one search card
ENTRY_CHARS = 600
MAX_ROWS = 8  # rows of one list on a card (equations, roots, constants ...)
ROW_CHARS = 400
CARD_CHARS = 2400

# Lists of objects a card shows row by row: the key, then the fields that name a row, then its formula.
_ROW_LISTS = (
    "equations",
    "momenta",
    "accelerations",
    "constants",
    "solutions",
    "roots",
    "factors",
    "values",
    "terms",
    "domain",
    "quantities",
    "sides",
    "groups",
)
_ROW_LABELS = ("coordinate", "label", "name", "variable", "key", "multiplicity")
_ROW_FORMULAS = (
    "latex",
    "exact_latex",
    "factor_latex",
    "interval_latex",
    "coefficient_latex",
    "dimension_latex",
    "equation_latex",
)
# Lists of LaTeX strings a card shows.
_FORMULA_LISTS = (
    "equations_latex",
    "solved_latex",
    "conditions_latex",
    "restrictions_latex",
    "exact_roots_latex",
    "components_latex",
)


def _clip(text: str, limit: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _math(text: Any) -> str:
    return f"${text}$"


def render_entries(entries: Sequence[Any]) -> list[str]:
    """Handbook entries as a reader sees them: title, statement, where it holds, how it was checked."""
    lines: list[str] = []
    for entry in list(entries)[:MAX_ENTRIES]:
        if not isinstance(entry, Mapping):
            continue
        parts = [f"- {entry.get('title') or entry.get('id') or 'entry'}"]
        if entry.get("statement_latex"):
            parts.append(_math(entry["statement_latex"]))
        if entry.get("validity"):
            parts.append(f"Holds when: {_clip(entry['validity'], 300)}")
        if entry.get("conditions"):
            conditions = entry["conditions"]
            joined = (
                "; ".join(str(c) for c in conditions)
                if isinstance(conditions, list)
                else str(conditions)
            )
            parts.append(f"Conditions: {_clip(joined, 200)}")
        if entry.get("verification"):
            parts.append(f"(verification level: {entry['verification']})")
        reference = entry.get("reference")
        if isinstance(reference, Mapping) and reference.get("source"):
            where = reference["source"] + (
                f", {reference['locator']}" if reference.get("locator") else ""
            )
            parts.append(f"Source: {where}")
        lines.append(_clip(" ".join(parts), ENTRY_CHARS))
    if len(entries) > MAX_ENTRIES:
        lines.append(f"- ({len(entries) - MAX_ENTRIES} more entries not shown)")
    return lines


def _rows(data: Mapping[str, Any]) -> list[str]:
    lines: list[str] = []
    for key in _ROW_LISTS:
        rows = data.get(key)
        if not isinstance(rows, list):
            continue
        for row in rows[:MAX_ROWS]:
            if not isinstance(row, Mapping):
                continue
            formula = next((row[f] for f in _ROW_FORMULAS if row.get(f)), None)
            if formula is None and row.get("decimal"):
                formula = row["decimal"]
            if formula is None:
                continue
            if isinstance(formula, list):
                formula = ", ".join(str(f) for f in formula)
            label = next((str(row[f]) for f in _ROW_LABELS if row.get(f)), "")
            lines.append(_clip(f"- {label + ': ' if label else ''}{_math(formula)}", ROW_CHARS))
    for key in _FORMULA_LISTS:
        rows = data.get(key)
        if isinstance(rows, list):
            lines += [_clip(f"- {_math(r)}", ROW_CHARS) for r in rows[:MAX_ROWS] if r]
    return lines


def render_card(card: Mapping[str, Any]) -> str:
    """A result card as a person sees it: the title and status, the result, and the rows, verdict, conditions
    and handbook entries the panel lists below it. Plain text with LaTeX in `$...$`, capped in length."""
    data = card.get("data") or {}
    nested_parts = [data[k] for k in ("result", "report") if isinstance(data.get(k), dict)]
    merged: dict[str, Any] = {**data}
    for nested in nested_parts:
        merged.update({k: v for k, v in nested.items() if v not in (None, "", [], {})})
    status = merged.get("status")
    result = next((merged[k] for k in _RESULT_FIELDS if merged.get(k)), None)
    line = f"[Minerva result card: {card.get('title', card.get('type', 'result'))}"
    if status:
        line += f" (status: {status})"
    line += "]"
    if result:
        line += f" {_math(result)}"
    elif card.get("type") == "error" and data.get("message"):
        line += f" {data['message']}"
    details: list[str] = []
    if merged.get("verdict"):
        details.append(f"Verdict: {merged['verdict']}")
    if merged.get("lhs_latex") and merged.get("rhs_latex"):
        relation = merged.get("relation") or "="
        details.append(
            f"Sides: {_math(merged['lhs_latex'])} {_math(relation)} {_math(merged['rhs_latex'])}"
        )
    if merged.get("method_text"):
        details.append(f"Method: {_clip(merged['method_text'], ROW_CHARS)}")
    counter = merged.get("counterexample")
    if counter:
        details.append(f"Counterexample: {_clip(json.dumps(counter, default=str), ROW_CHARS)}")
    if merged.get("condition"):
        details.append(f"Condition: {_clip(merged['condition'], ROW_CHARS)}")
    explains = (status and status != "ok") or merged.get("verdict") or not result
    if explains and merged.get("message") and card.get("type") != "error":
        details.append(f"Note: {_clip(merged['message'], ROW_CHARS)}")
    details += _rows(merged)
    if card.get("type") == "field_tool":
        for row in (data.get("rows") or [])[:MAX_ROWS]:
            condition = f" ({row['condition']})" if row.get("condition") else ""
            details.append(_clip(f"- {row['label']}: {_math(row['latex'])}{condition}", ROW_CHARS))
        details.extend(
            f"Condition: {_clip(condition, ROW_CHARS)}"
            for condition in data.get("conditions") or []
        )
    entries = data.get("entries")
    if isinstance(entries, list):
        if entries:
            details.append(f"Handbook entries found ({len(entries)}):")
            details += render_entries(entries)
        elif card.get("type") == "entries":
            details.append("No handbook entry matched.")
    return _clip_card("\n".join([line, *details]))


def _clip_card(text: str) -> str:
    return text if len(text) <= CARD_CHARS else text[: CARD_CHARS - 3] + "..."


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
        host: str | None = None,
    ) -> None:
        self.base = base.rstrip("/")
        self.email, self.password, self.register = email, password, register
        self.host = host  # a model-host label of the deployment, or "auto"; None: the default host
        self.label = "deployed" if host is None else f"deployed@{host}"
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
        self._sign_in_lock = asyncio.Lock()

    async def prepare(self) -> None:
        """Sign in and learn the model's name now, so that every session of a parallel run has the final label."""
        await self._sign_in()

    async def _sign_in(self) -> None:
        async with self._sign_in_lock:
            await self._sign_in_once()

    async def _sign_in_once(self) -> None:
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
                self.label = f"deployed:{model}" + (f"@{self.host}" if self.host else "")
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
                await self._stop(conversation)
                return Reply(
                    text="",
                    error=f"transport: {type(exc).__name__}",
                    seconds=time.monotonic() - started,
                )
            if reply is not None:
                reply.seconds = time.monotonic() - started
                if reply.error.startswith("transport"):
                    await self._stop(conversation)
                return reply
            await asyncio.sleep(
                self.rate_limit_wait * (attempt + 1)
            )  # 429: the chat is rate limited per user
        return Reply(text="", error="rate_limited", seconds=time.monotonic() - started)

    async def _stop(self, conversation: str) -> None:
        """End a turn this harness no longer reads: the server would finish it otherwise, and answer 409 meanwhile."""
        with contextlib.suppress(httpx.HTTPError):
            await self.client.post(f"{self.base}/v1/chat/conversations/{conversation}/stop")

    async def _stream(self, url: str, text: str) -> Reply | None:
        final: dict[str, Any] | None = None
        error = ""
        emitted = PartialEvents()
        body: dict[str, Any] = {"content": text}
        if self.host:
            body["provider"] = {"kind": "ollama", "host": self.host}
        async with self.client.stream("POST", url, json=body) as response:
            if response.status_code == 429:
                return None
            if response.status_code != 200:
                return Reply(text="", error=f"http_{response.status_code}")
            try:
                async for event, data in _iter_sse(response):
                    if event == "message":
                        final = data
                    elif event == "error":
                        error = "turn_error"
                    else:
                        emitted.consume(event, data)
            except httpx.HTTPError as exc:
                error = f"transport: {type(exc).__name__}"
        partial = emitted.snapshot() if final is None else None
        reply = Reply(
            text=(
                render_reply(final)
                if final is not None
                else render_partial_reply(partial)
                if partial is not None
                else ""
            ),
            message=final,
            error="" if final is not None else error,
            partial_message=partial,
        )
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


async def _iter_sse(response: httpx.Response) -> AsyncIterator[tuple[str, dict[str, Any]]]:
    """Yield complete SSE events as they arrive, retaining earlier events if the stream fails."""
    event, data_lines = "message", list[str]()
    async for line in response.aiter_lines():
        if not line:
            if data_lines:
                for item in _event(event, data_lines):
                    yield item
            event, data_lines = "message", []
        elif line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:"):
            data_lines.append(line[5:].lstrip())
    if data_lines:
        for item in _event(event, data_lines):
            yield item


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
        emitted = PartialEvents()
        obs = await observe(
            self.llm,
            case,
            self.ctx,
            self.limits,
            stored=stored,
            params=self.params,
            routing=self.routing,
            on_visible_event=emitted.consume,
        )
        final = obs.final
        if final is not None:
            stored.append(SimpleNamespace(role="user", content={"text": case.prompt}))
            stored.append(SimpleNamespace(role="assistant", content=final))
        partial = None
        if final is None:
            partial = emitted.snapshot()
        reply = Reply(
            text=(
                render_reply(final)
                if final is not None
                else render_partial_reply(partial)
                if partial is not None
                else ""
            ),
            message=final,
            error="" if final is not None else ("turn_error" if obs.error else "no_reply"),
            seconds=obs.seconds,
            model=dict(self.identity),
            partial_message=partial,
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
    """Minerva's loop on an Ollama model (`qwen4:35b-a3b`, for example), with the server's default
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
        limits=AgentLimits(
            max_steps=8,
            max_seconds=max_seconds,
            max_tool_calls=12,
            second_look=bool(params.think),
        ),
        params=params,
        identity=identity,
    )


async def prepare_backends(backends: Sequence[Any]) -> None:
    """Let every backend that needs it settle its report label before any session starts.

    A failure here is left for the first session to report (`run_session` records a start error), so a bad
    login still ends up in the report, as before.
    """
    for backend in backends:
        prepare = getattr(backend, "prepare", None)
        if prepare is not None:
            with contextlib.suppress(Exception):
                await prepare()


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
