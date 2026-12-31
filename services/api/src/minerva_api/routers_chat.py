"""Chat with the agent: conversations, stored messages, and a streamed reply (server-sent events)."""

from __future__ import annotations

import asyncio
import base64
import binascii
import contextlib
import copy
import json
import re
import time
import uuid
from collections.abc import AsyncGenerator, AsyncIterator
from datetime import datetime
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query, Request, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from minerva_engine import MotionRequest, VariationInput, trace_scope
from minerva_engine.distributions.models import NotationName, Reading, check_readings
from minerva_engine.statmech.models import Sweep
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import delete, select, tuple_
from sqlalchemy.orm import Session

from .agent.equations import (
    EquationTable,
    number_blocks,
    number_stored,
    strip_equation_tags,
)
from .agent.events import AssistantMessage, Block, Card, TraceStep, TurnDebug
from .agent.identity import (
    ModelInfo,
    hosted_info,
    probe,
    probe_digest,
    scripted_info,
    stamped,
)
from .agent.llm import LLMClient, LLMError
from .agent.loop import AgentLimits, TurnInfo, TurnSnapshot, prompt_sha, run_agent
from .agent.openrouter import check_connection
from .agent.params import ParamError, ParamOverrides, describe, resolve
from .agent.plot_tools import PlotArgs
from .agent.segments import normalize, split_segments
from .agent.statmech_tools import StatMechArgs
from .agent.tools import (
    ApproximationArgs,
    ComplexPlaneArgs,
    DistributionArgs,
    GeometryArgs,
    OdeAnalyzeArgs,
    OdeNumericArgs,
    OdeSymbolicArgs,
    PerturbationArgs,
    ToolContext,
    VariationArgs,
    execute,
)
from .agent.tracing import (
    AgentCompleted,
    Sink,
    StopReason,
    ToolCompleted,
    Tracer,
    activate,
    deactivate,
    tool_status,
)
from .agent.turn_context import _declaration_inputs, declarations_of, turn_context
from .agent.vision import FormulaReader, clean_candidates
from .db import ChatMessage, Conversation, RunningTurn, User, utcnow
from .deps import DbDep, EngineDep, KbDep, LimiterDep, SettingsDep, UserDep, current_user
from .llm_hosts import HostBoard
from .logging import error_fields, get_logger
from .providers import (
    LOCAL_MODEL_ID,
    PROBE_TTL,
    OpenRouterTest,
    ProviderChoice,
    choose_host,
    local_model_choices,
    ollama_memory,
    ollama_models,
    provider_status,
    resolve_llm,
    server_key_allowed,
)
from .running_turns import (
    MAX_TURNS_PER_USER,
    TooManyTurns,
    TurnRunner,
    TurnRunning,
    answering_seconds,
    claim,
    release,
    running_for_user,
    still_owns,
)
from .settings import Settings

router = APIRouter(prefix="/v1/chat", tags=["chat"])
log = get_logger()


# What the default setting writes: the turn's summary and one line per tool call that failed or was
# declined (agent/tracing.py), so a failure can be found without turning every event on.
SUMMARY_EVENTS = frozenset({"agent.completed", "tool.failed", "tool.declined"})


def _event_sink(mode: str) -> Sink | None:
    """Where trace events go as they happen: the server log, which holds no content.

    Events carry identifiers, counts, durations and fixed-vocabulary values only (agent/tracing.py), and
    the log allow-list (logging.py) drops anything else, so this cannot write an expression, a tool
    argument or result, or model text at any setting.
    """
    if mode == "off":
        return None

    def sink(record: dict[str, Any]) -> None:
        name = str(record["event"])
        if mode == "summary" and name not in SUMMARY_EVENTS:
            return
        log.info(name, **{k: v for k, v in record.items() if k != "event" and v is not None})

    return sink


class StatusOut(BaseModel):
    enabled: bool
    mode: str
    model: str
    images: bool = False  # can formulas be read from a picture ("Add image")
    providers: dict[str, Any] = Field(default_factory=dict)
    # Parameter defaults, which fields this account may change, and whether the smallest request
    # (system prompt + core tools) fits the model's window. Absent when not signed in.
    params: dict[str, Any] | None = None
    context_ok: bool = True
    build: str = ""  # the commit this API was built from, for the debug report
    # What the default model is, as its host reports it (agent/identity.py); None when no model is configured.
    identity: ModelInfo | None = None


class ImageIn(BaseModel):
    image: str = Field(min_length=1)  # base64 of a PNG, JPEG or WebP


class ExtractedFormula(BaseModel):
    latex: str
    status: str
    read_as: str | None = None
    message: str = ""


class ImageFormulas(BaseModel):
    formulas: list[ExtractedFormula]


class ConversationOut(BaseModel):
    id: uuid.UUID
    title: str
    updated_at: datetime


class MessageOut(BaseModel):
    id: uuid.UUID
    role: str
    content: dict[str, Any]
    created_at: datetime


class ConversationDetail(ConversationOut):
    messages: list[MessageOut]
    # The highest equation number ever given out in this conversation (a high-water mark: it stays above the
    # numbers of messages that were replaced). A debug report carries it so a replay numbers like the live chat.
    equation_counter: int = 0
    # Set while a reply is being written (whoever started it, whether or not anybody watches): for how long.
    answering_seconds: int | None = None


class AnsweringOut(BaseModel):
    seconds: int | None  # None: no reply is being written


class NewConversation(BaseModel):
    title: str | None = Field(default=None, max_length=120)


class RenameConversation(BaseModel):
    title: str = Field(min_length=1, max_length=120)

    @field_validator("title", mode="before")
    @classmethod
    def trim_title(cls, value: Any) -> Any:
        return value.strip() if isinstance(value, str) else value


class SendMessage(BaseModel):
    content: str = Field(min_length=1, max_length=4000)
    provider: ProviderChoice | None = None  # absent: the server's default provider
    # Overrides of the model parameters for this turn (debug panel); ranges and who may change what
    # are enforced by `agent.params.resolve`.
    params: ParamOverrides | None = None
    # new: a new message. retry: answer the last user message again (the reply after it, if any, is
    # replaced; `content` is ignored). edit: replace the text of the last user message with `content` and
    # answer it again. Neither stores the user's message a second time.
    mode: Literal["new", "retry", "edit"] = "new"


class ConnectionOut(BaseModel):
    ok: bool
    message: str
    credit_remaining: float | None = None
    supports_tools: bool = False


def _llm(request: Request) -> LLMClient | None:
    return request.app.state.llm  # type: ignore[no-any-return]


def _vision(request: Request) -> FormulaReader | None:
    return request.app.state.vision  # type: ignore[no-any-return]


def _owned(db: Session, conversation_id: uuid.UUID, user_id: uuid.UUID) -> Conversation:
    row = db.scalar(
        select(Conversation).where(
            Conversation.id == conversation_id, Conversation.user_id == user_id
        )
    )
    if row is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Not found")
    return row


async def _identity_of(
    request: Request,
    settings: Settings,
    provider: str,
    model: str,
    *,
    fresh: bool = False,
    base_url: str | None = None,
) -> ModelInfo:
    """Which model this is, as its host reports it. The status chip may use a 30 s cache; a reply's stamp
    (`fresh=True`) never does, so a reply sent just after the alias was re-pointed is not stamped with the old
    weights. A hosted model (OpenRouter) is named and marked as one: its weights are not ours to report."""
    if provider == "openrouter":
        return hosted_info("openrouter", model)
    if provider == "scripted" or settings.llm_mode == "scripted":
        return scripted_info()
    transport = getattr(request.app.state, "ollama_probe_transport", None)
    cache: dict[str, tuple[float, ModelInfo]] = request.app.state.__dict__.setdefault(
        "model_identity", {}
    )
    now = time.monotonic()
    url = base_url or settings.llm_base_url
    key = f"{model}@{url}"  # the cache is in memory only; the address is never sent anywhere
    hit = cache.get(key)
    if not fresh and hit and now - hit[0] < PROBE_TTL:
        return hit[1]
    found = await probe(url, model, transport=transport)
    if found.known:  # an unanswered probe is not cached: the next request asks again
        cache[key] = (now, found)
    return found


@router.get("/status", response_model=StatusOut)
async def chat_status(request: Request, db: DbDep, settings: SettingsDep) -> StatusOut:
    llm = _llm(request)
    try:  # public endpoint; the per-user flag is added only when a session exists
        user: User | None = current_user(request, db, settings)
    except HTTPException:
        user = None
    providers = provider_status(settings, user)
    if settings.llm_mode == "scripted":
        providers["ollama"]["reachable"] = True
        providers["ollama"].update(local_model_choices([], settings.llm_model))
    else:
        installed = await ollama_models(request, settings)
        providers["ollama"]["reachable"] = installed is not None
        memory = await ollama_memory(request, settings) if installed else {}
        providers["ollama"].update(
            local_model_choices(installed or [], settings.llm_model if installed else "", memory)
        )
        board: HostBoard | None = getattr(request.app.state, "hosts", None)
        if board is not None and board.several and user is not None:
            # Labels and what each host reported, to signed-in users only; never an address (llm_hosts.py).
            providers["ollama"]["hosts"] = [
                s.public()
                for s in await board.status(
                    settings.llm_model, getattr(request.app.state, "ollama_probe_transport", None)
                )
            ]
    default_model = (
        settings.openrouter_model
        if settings.llm_mode == "openrouter"
        else (llm.name if llm else "")
    )
    return StatusOut(
        enabled=settings.llm_mode != "off",
        mode=settings.llm_mode,
        model=default_model,
        images=llm is not None and _vision(request) is not None,
        providers=providers,
        params=describe(settings, user.email) if user is not None else None,
        context_ok=_context_ok(settings),
        build=settings.build_sha,
        identity=(
            await _identity_of(
                request,
                settings,
                "openrouter" if settings.llm_mode == "openrouter" else "ollama",
                default_model,
            )
            if llm is not None and default_model
            else None
        ),
    )


@router.get("/model-info", response_model=ModelInfo)
async def model_info(
    request: Request,
    db: DbDep,
    settings: SettingsDep,
    model: str = Query(min_length=1, max_length=100, pattern=LOCAL_MODEL_ID.pattern),
) -> ModelInfo:
    """What one installed local model is, as the host reports it (for the chip when the user picks another)."""
    current_user(request, db, settings)
    installed = await ollama_models(request, settings)
    if installed is None or model not in installed:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Not found")
    return await _identity_of(request, settings, "ollama", model)


@router.post("/providers/openrouter/test", response_model=ConnectionOut)
async def test_openrouter(
    body: OpenRouterTest,
    request: Request,
    user: UserDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> ConnectionOut:
    """Test Connection: checks the key and model without a paid completion. The key is not stored."""
    if not settings.openrouter_available:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "OpenRouter is not enabled on this server."
        )
    if not limiter.allow(f"ortest:{user.id}", 10):
        raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, "Too many tests; slow down.")
    if body.api_key and body.api_key.get_secret_value():
        if not settings.openrouter_byok:
            raise HTTPException(
                status.HTTP_403_FORBIDDEN,
                "Personal OpenRouter keys are not enabled on this server.",
            )
        key = body.api_key.get_secret_value()
    elif server_key_allowed(settings, user):
        key = settings.openrouter_api_key.get_secret_value()
    else:
        raise HTTPException(
            status.HTTP_403_FORBIDDEN, "Add your own OpenRouter API key to test the connection."
        )
    report = await check_connection(
        key,
        body.model,
        transport=getattr(request.app.state, "openrouter_transport", None),
    )
    log.info("provider_test", provider="openrouter", status="ok" if report.ok else "failed")
    return ConnectionOut(
        ok=report.ok,
        message=report.message,
        credit_remaining=report.credit_remaining,
        supports_tools=report.supports_tools,
    )


def _image_kind(data: bytes) -> str | None:
    """The real type from the first bytes; what the client declared is not trusted."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if data.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    return None


@router.post("/formula-image", response_model=ImageFormulas)
async def read_formula_image(
    request: Request,
    user: UserDep,
    engine: EngineDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> ImageFormulas:
    """Transcribe formulas from a picture and show how Minerva's parser reads each one.

    Nothing is stored or logged: the picture lives in memory for this request only, and the reply is
    a proposal the user confirms before it goes into a message.
    """
    reader = _vision(request)
    if _llm(request) is None or reader is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Reading images is not set up.")
    if not limiter.allow(f"image:{user.id}", settings.image_rate_per_minute):
        raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, "Too many images; slow down.")
    too_big = HTTPException(status.HTTP_413_CONTENT_TOO_LARGE, "The image is too large.")
    limit = settings.image_max_bytes * 4 // 3 + 1024  # base64 inside a small JSON envelope
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > limit:
        raise too_big
    body = bytearray()
    async for part in request.stream():  # stop reading as soon as the cap is passed
        body += part
        if len(body) > limit:
            raise too_big
    try:
        data = base64.b64decode(ImageIn.model_validate_json(bytes(body)).image, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Unreadable image.") from exc
    if len(data) > settings.image_max_bytes:
        raise too_big
    if _image_kind(data) is None:
        raise HTTPException(
            status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "Use a PNG, JPEG or WebP image."
        )
    started = time.monotonic()
    outcome = "error"
    try:
        try:
            raw = await reader.read(data)
        except LLMError as exc:
            raise HTTPException(status.HTTP_502_BAD_GATEWAY, str(exc)) from exc
        candidates = clean_candidates(raw, settings.max_input_chars)
        readings = await run_in_threadpool(engine.read_formulas, candidates)
        outcome = "ok"
        return ImageFormulas(
            formulas=[
                ExtractedFormula(
                    latex=latex,
                    status=reading.status.value,
                    read_as=reading.read_as,
                    message=reading.message,
                )
                for latex, reading in zip(candidates, readings, strict=True)
            ]
        )
    finally:
        log.info(
            "formula_image",
            operation="read_image",
            status=outcome,
            duration_ms=int((time.monotonic() - started) * 1000),
            user_id=str(user.id),
        )


@router.get("/conversations", response_model=list[ConversationOut])
def list_conversations(user: UserDep, db: DbDep) -> list[ConversationOut]:
    rows = db.scalars(
        select(Conversation)
        .where(Conversation.user_id == user.id)
        .order_by(Conversation.updated_at.desc())
        .limit(100)
    )
    return [ConversationOut(id=r.id, title=r.title, updated_at=r.updated_at) for r in rows]


class PageCursor(BaseModel):
    updated_at: datetime
    id: uuid.UUID


class ConversationSearch(BaseModel):
    query: str = Field(default="", max_length=120)
    before: PageCursor | None = None
    limit: int = Field(default=50, ge=1, le=100)


class ConversationPage(BaseModel):
    items: list[ConversationOut]
    before: PageCursor | None


@router.post("/conversations/search")
def search_conversations(body: ConversationSearch, user: UserDep, db: DbDep) -> ConversationPage:
    # Search terms can contain private mathematics. Keep them out of URLs and access logs.
    statement = select(Conversation).where(Conversation.user_id == user.id)
    if query := body.query.strip():
        statement = statement.where(Conversation.title.icontains(query, autoescape=True))
    if cursor := body.before:
        statement = statement.where(
            tuple_(Conversation.updated_at, Conversation.id) < (cursor.updated_at, cursor.id)
        )
    rows = db.scalars(
        statement.order_by(Conversation.updated_at.desc(), Conversation.id.desc()).limit(
            body.limit + 1
        )
    ).all()
    items = [ConversationOut.model_validate(r, from_attributes=True) for r in rows[: body.limit]]
    before = (
        PageCursor.model_validate(items[-1], from_attributes=True)
        if len(rows) > body.limit
        else None
    )
    return ConversationPage(items=items, before=before)


class AnswerFeedback(BaseModel, extra="forbid"):
    rating: (
        Literal[
            "helpful",
            "wrong_result",
            "explanation",
            "misunderstood",
            "assumptions",
            "missing_capability",
            "slow",
        ]
        | None
    )


@router.put("/conversations/{conversation_id}/messages/{message_id}/feedback", status_code=204)
def rate_answer(
    conversation_id: uuid.UUID,
    message_id: uuid.UUID,
    body: AnswerFeedback,
    user: UserDep,
    db: DbDep,
) -> None:
    _owned(db, conversation_id, user.id)
    row = db.scalar(
        select(ChatMessage)
        .where(
            ChatMessage.conversation_id == conversation_id,
            ChatMessage.id == message_id,
            ChatMessage.role == "assistant",
        )
        .with_for_update()
    )
    if row is None:
        raise HTTPException(404, "Answer not found.")
    content = dict(row.content)
    if body.rating is None:
        content.pop("feedback", None)
    else:
        content["feedback"] = body.rating
    row.content = content
    db.commit()


def _display_content(message: ChatMessage) -> dict[str, Any]:
    if message.role != "assistant":
        return message.content
    content = dict(message.content)
    debug = content.pop("debug", None)
    if debug:
        content["usage"] = {
            key: debug.get(key)
            for key in (
                "provider",
                "model",
                "context_window",
                "prompt_estimate_tokens",
                "history_dropped",
            )
        }
        content["usage"]["llm_calls"] = [
            {key: call.get(key) for key in ("prompt_tokens", "completion_tokens")}
            for call in debug.get("llm_calls", [])
        ]
    if content.get("trace"):
        # An empty trace drives the no-tool warning. Keep it distinct from a missing legacy trace.
        content.pop("trace")
    return content


@router.post("/conversations", response_model=ConversationOut, status_code=status.HTTP_201_CREATED)
def create_conversation(body: NewConversation, user: UserDep, db: DbDep) -> ConversationOut:
    row = Conversation(user_id=user.id, title=(body.title or "New conversation").strip()[:120])
    db.add(row)
    db.commit()
    return ConversationOut(id=row.id, title=row.title, updated_at=row.updated_at)


@router.get("/conversations/{conversation_id}", response_model=ConversationDetail)
def get_conversation(
    conversation_id: uuid.UUID, user: UserDep, db: DbDep, compact: bool = False
) -> ConversationDetail:
    row = _owned(db, conversation_id, user.id)
    answering = answering_seconds(db, row.id)  # read before the messages, see below
    messages = list(
        db.scalars(
            select(ChatMessage)
            .where(ChatMessage.conversation_id == row.id)
            .order_by(ChatMessage.created_at, ChatMessage.id)
        )
    )
    if _backfill_numbers(db, row, messages):
        db.commit()
    return ConversationDetail(
        id=row.id,
        title=row.title,
        updated_at=row.updated_at,
        messages=[
            MessageOut(
                id=m.id,
                role=m.role,
                content=_display_content(m) if compact else m.content,
                created_at=m.created_at,
            )
            for m in messages
        ],
        equation_counter=row.equation_counter,
        # A reply is stored just before its turn is over: with the reply here there is nothing to wait for.
        answering_seconds=answering if messages and messages[-1].role == "user" else None,
    )


def _turns(request: Request) -> TurnRunner:
    return request.app.state.turns  # type: ignore[no-any-return]


@router.get("/conversations/{conversation_id}/answering", response_model=AnsweringOut)
def answering(conversation_id: uuid.UUID, user: UserDep, db: DbDep) -> AnsweringOut:
    """Is a reply still being written? What a page asks every few seconds while it waits for one."""
    return AnsweringOut(seconds=answering_seconds(db, _owned(db, conversation_id, user.id).id))


@router.post("/conversations/{conversation_id}/stop", status_code=status.HTTP_204_NO_CONTENT)
async def stop_answering(
    conversation_id: uuid.UUID, request: Request, user: UserDep, db: DbDep
) -> None:
    """The user's Stop: ends the running turn, which stores what had arrived. Nothing running: nothing to do."""
    conv_id = _owned(db, conversation_id, user.id).id
    db.rollback()  # the turn writes while this waits: hold no transaction
    await _turns(request).stop(conv_id)


@router.patch("/conversations/{conversation_id}", response_model=ConversationOut)
def rename_conversation(
    conversation_id: uuid.UUID, body: RenameConversation, user: UserDep, db: DbDep
) -> ConversationOut:
    row = _owned(db, conversation_id, user.id)
    row.title = body.title
    db.commit()
    return ConversationOut(id=row.id, title=row.title, updated_at=row.updated_at)


@router.delete("/conversations/{conversation_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_conversation(
    conversation_id: uuid.UUID, request: Request, user: UserDep, db: DbDep
) -> None:
    row = _owned(db, conversation_id, user.id)
    db.execute(delete(RunningTurn).where(RunningTurn.conversation_id == row.id))
    db.execute(delete(ChatMessage).where(ChatMessage.conversation_id == row.id))
    db.delete(row)
    db.commit()
    # A turn that is still running finds no conversation to write to; stop it rather than let it work on.
    _turns(request).cancel_from_thread(conversation_id)


STILL_ANSWERING = "Minerva is still answering in this conversation."
TOO_MANY_ANSWERS = (
    f"Minerva is already answering in {MAX_TURNS_PER_USER} of your conversations. "
    "Wait for one of them or stop it."
)


def _run_tool_directly(
    name: str,
    arguments: dict[str, Any],
    conversation_id: uuid.UUID,
    user: Any,
    db: Any,
    engine: Any,
    kb: Any,
    limiter: Any,
    settings: Any,
    notation: dict[str, str] | None = None,
    numeric: dict[str, Any] | None = None,
    answers: dict[str, Any] | None = None,
) -> MessageOut:
    """Run one tool with the user's own numbers (from a card's form), store it as an assistant message.

    The model is not involved, so it never transcribes the numbers. The result is stored holding the card and
    the tool call, so later turns see it exactly as if the model had called the tool. Works with the chat
    model switched off.
    """
    if not limiter.allow(f"compute:{user.id}", settings.compute_rate_per_minute):
        raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, "Too many requests; slow down.")
    conversation = _owned(db, conversation_id, user.id)
    if answering_seconds(db, conversation.id) is not None:
        raise HTTPException(status.HTTP_409_CONFLICT, STILL_ANSWERING)
    trace_id = uuid.uuid4().hex
    tracer = Tracer(trace_id, _event_sink(settings.agent_events))
    activate(tracer, engine)
    started = time.monotonic()
    try:
        with trace_scope(trace_id):
            output = execute(
                name,
                arguments,
                ToolContext(
                    engine=engine,
                    kb=kb,
                    notation=dict(notation or {}),
                    numeric=dict(numeric or {}),
                    statmech_answers=dict(answers or {}),
                ),
            )
    finally:
        deactivate(tracer)
    elapsed = int((time.monotonic() - started) * 1000)
    sandbox = tracer.sandbox_since(0)
    engine_ms = sum(c.ms for c in sandbox) if sandbox else None
    queue_ms = sum(c.wait_ms for c in sandbox) if sandbox else None
    category = output.error_category
    tracer.emit(
        ToolCompleted,
        None,
        tool=name,
        call_id=output.card.id,
        status=tool_status(output.status),
        duration_ms=elapsed,
        engine_ms=engine_ms,
        queue_ms=queue_ms,
        sandbox_calls=len(sandbox),
        error_category=category,
    )
    tracer.emit(
        AgentCompleted,
        None,
        status="error" if output.status == "error" else "ok",
        total_ms=elapsed,
        tool_calls=1,
        tool_errors=1 if output.status == "error" else 0,
        tool_ms=elapsed,
        engine_ms=engine_ms or 0,
        error_category=category,
    )
    content = AssistantMessage(
        text="",
        blocks=[Block(kind="card", card=output.card)],
        trace=[
            TraceStep(
                id=output.card.id,
                name=name,
                # The user's answer is recorded next to the call so that a replay is faithful.
                arguments={
                    **arguments,
                    **({"notation": notation} if notation else {}),
                    **({"numeric": numeric} if numeric else {}),
                    **({"answers": answers} if answers else {}),
                },
                for_model=output.for_model,
                duration_ms=elapsed,
                status=output.status,
                evidence=output.evidence,
                arguments_valid=output.arguments_valid,
                error_category=category,
                engine_ms=engine_ms,
                verified_latex=list(output.known_latex),
                quoted=dict(output.quoted_latex),
            )
        ],
        # No model took part: the debug record only says so and carries the trace id and events.
        debug=TurnDebug(
            mode="direct",
            prompt_sha=prompt_sha(),
            duration_ms=elapsed,
            trace_id=trace_id,
            stop_reason="completed",
            events=list(tracer.events),
            events_dropped=tracer.dropped,
        ),
        stop_reason="completed",
    ).model_dump(mode="json")
    row = ChatMessage(conversation_id=conversation.id, role="assistant", content=content)
    # A turn may have begun during the computation: its question must not get this card for an answer. Holding the
    # conversation for the write itself decides that; the row is gone again when the transaction commits.
    try:
        claim(db, conversation.id, trace_id)
    except TurnRunning as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, STILL_ANSWERING) from exc
    db.add(row)
    conversation.updated_at = utcnow()
    release(db, conversation.id, trace_id)
    db.commit()
    log.info(
        "compute",
        operation=name,
        status=output.status,
        duration_ms=elapsed,
        user_id=str(user.id),
        trace_id=trace_id,
    )
    return MessageOut(id=row.id, role=row.role, content=row.content, created_at=row.created_at)


@router.post(
    "/conversations/{conversation_id}/tools/integrate_motion",
    response_model=MessageOut,
    status_code=status.HTTP_201_CREATED,
)
def integrate_motion_directly(
    conversation_id: uuid.UUID,
    body: MotionRequest,
    user: UserDep,
    db: DbDep,
    engine: EngineDep,
    kb: KbDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> MessageOut:
    """Run the numerical solution with the user's own numbers (from the Lagrangian card's form)."""
    return _run_tool_directly(
        "integrate_motion",
        body.model_dump(mode="json"),
        conversation_id,
        user,
        db,
        engine,
        kb,
        limiter,
        settings,
    )


@router.post(
    "/conversations/{conversation_id}/tools/ode_solve_numerical",
    response_model=MessageOut,
    status_code=status.HTTP_201_CREATED,
)
def ode_solve_numerical_directly(
    conversation_id: uuid.UUID,
    body: OdeNumericArgs,
    user: UserDep,
    db: DbDep,
    engine: EngineDep,
    kb: KbDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> MessageOut:
    """Integrate with the initial values, parameters and interval the user typed into a card's form."""
    return _run_tool_directly(
        "ode_solve_numerical",
        body.model_dump(mode="json"),
        conversation_id,
        user,
        db,
        engine,
        kb,
        limiter,
        settings,
    )


@router.post(
    "/conversations/{conversation_id}/tools/approximation",
    response_model=MessageOut,
    status_code=status.HTTP_201_CREATED,
)
def approximation_directly(
    conversation_id: uuid.UUID,
    body: ApproximationArgs,
    user: UserDep,
    db: DbDep,
    engine: EngineDep,
    kb: KbDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> MessageOut:
    """Approximate with the point, interval, order, tolerance and period the user typed on the card."""
    return _run_tool_directly(
        "approximation",
        body.model_dump(mode="json"),
        conversation_id,
        user,
        db,
        engine,
        kb,
        limiter,
        settings,
    )


@router.post(
    "/conversations/{conversation_id}/tools/ode_analyze",
    response_model=MessageOut,
    status_code=status.HTTP_201_CREATED,
)
def ode_analyze_directly(
    conversation_id: uuid.UUID,
    body: OdeAnalyzeArgs,
    user: UserDep,
    db: DbDep,
    engine: EngineDep,
    kb: KbDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> MessageOut:
    """Analyse equilibria and local stability with the parameter values and window the user typed."""
    return _run_tool_directly(
        "ode_analyze",
        body.model_dump(mode="json"),
        conversation_id,
        user,
        db,
        engine,
        kb,
        limiter,
        settings,
    )


@router.post(
    "/conversations/{conversation_id}/tools/ode_solve_symbolic",
    response_model=MessageOut,
    status_code=status.HTTP_201_CREATED,
)
def ode_solve_symbolic_directly(
    conversation_id: uuid.UUID,
    body: OdeSymbolicArgs,
    user: UserDep,
    db: DbDep,
    engine: EngineDep,
    kb: KbDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> MessageOut:
    """Find a closed form when the user presses the button on an analysis card (with any conditions
    they typed there)."""
    return _run_tool_directly(
        "ode_solve_symbolic",
        body.model_dump(mode="json"),
        conversation_id,
        user,
        db,
        engine,
        kb,
        limiter,
        settings,
    )


@router.post(
    "/conversations/{conversation_id}/tools/perturbation_solve",
    response_model=MessageOut,
    status_code=status.HTTP_201_CREATED,
)
def perturbation_solve_directly(
    conversation_id: uuid.UUID,
    body: PerturbationArgs,
    user: UserDep,
    db: DbDep,
    engine: EngineDep,
    kb: KbDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> MessageOut:
    """Solve again with the comparison numbers the user typed into the perturbation card's form."""
    if body.compare is None:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT, "Give the numbers for the comparison."
        )
    return _run_tool_directly(
        "perturbation_solve",
        body.model_dump(mode="json"),
        conversation_id,
        user,
        db,
        engine,
        kb,
        limiter,
        settings,
    )


@router.post(
    "/conversations/{conversation_id}/tools/geometry",
    response_model=MessageOut,
    status_code=status.HTTP_201_CREATED,
)
def geometry_directly(
    conversation_id: uuid.UUID,
    body: GeometryArgs,
    user: UserDep,
    db: DbDep,
    engine: EngineDep,
    kb: KbDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> MessageOut:
    """Ask for more about the geometry on a card (its request is posted back unchanged)."""
    return _run_tool_directly(
        "geometry",
        body.model_dump(mode="json"),
        conversation_id,
        user,
        db,
        engine,
        kb,
        limiter,
        settings,
    )


class DistributionAnswer(DistributionArgs):
    """The call of a distribution card with the user's answer to "is that a Dirac delta?"."""

    notation: dict[NotationName, Reading] = Field(default_factory=dict)

    @field_validator("notation")
    @classmethod
    def _sensible_readings(cls, value: dict[str, str]) -> dict[str, str]:
        return check_readings(value)


@router.post(
    "/conversations/{conversation_id}/tools/distribution",
    response_model=MessageOut,
    status_code=status.HTTP_201_CREATED,
)
def distribution_directly(
    conversation_id: uuid.UUID,
    body: DistributionAnswer,
    user: UserDep,
    db: DbDep,
    engine: EngineDep,
    kb: KbDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> MessageOut:
    """Run a distribution card again with what the user answered (the model is not involved)."""
    return _run_tool_directly(
        "distribution",
        body.model_dump(mode="json", exclude={"notation"}),
        conversation_id,
        user,
        db,
        engine,
        kb,
        limiter,
        settings,
        notation={k: v for k, v in body.notation.items()},
    )


class VariationAnswer(VariationInput):
    """A variation card's call with the numbers the USER entered in its form."""


NUMERIC_FIELDS = (
    "action",
    "values",
    "definitions",
    "paths",
    "sweep",
    "perturbations",
    "automatic_perturbations",
    "with_second",
)


@router.post(
    "/conversations/{conversation_id}/tools/variation",
    response_model=MessageOut,
    status_code=status.HTTP_201_CREATED,
)
def variation_directly(
    conversation_id: uuid.UUID,
    body: VariationAnswer,
    user: UserDep,
    db: DbDep,
    engine: EngineDep,
    kb: KbDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> MessageOut:
    """Run a variation card with the user's numbers (the model is not involved)."""
    arguments = body.model_dump(
        mode="json", include=set(VariationArgs.model_fields) - set(NUMERIC_FIELDS)
    )
    numeric = body.model_dump(mode="json", include=set(NUMERIC_FIELDS))
    return _run_tool_directly(
        "variation",
        arguments,
        conversation_id,
        user,
        db,
        engine,
        kb,
        limiter,
        settings,
        numeric=numeric,
    )


class StatMechAnswer(StatMechArgs):
    """A statistical-mechanics card's call with what the USER chose: the phase-space cell, whether the
    copies are indistinguishable, the numbers for an evaluation and a sweep."""

    phase_space_cell: str | None = Field(default=None, max_length=64)
    identical: bool | None = None
    values: dict[str, str] = Field(default_factory=dict, max_length=16)
    sweep: Sweep | None = None


@router.post(
    "/conversations/{conversation_id}/tools/statistical_mechanics",
    response_model=MessageOut,
    status_code=status.HTTP_201_CREATED,
)
def statmech_directly(
    conversation_id: uuid.UUID,
    body: StatMechAnswer,
    user: UserDep,
    db: DbDep,
    engine: EngineDep,
    kb: KbDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> MessageOut:
    """Run a statistical-mechanics card again with the user's choices (the model is not involved)."""
    answer_fields = {"phase_space_cell", "identical", "values", "sweep"}
    answers = {
        k: v
        for k, v in body.model_dump(mode="json", include=answer_fields).items()
        if v not in (None, {}, [])
    }
    return _run_tool_directly(
        "statistical_mechanics",
        body.model_dump(mode="json", exclude=answer_fields),
        conversation_id,
        user,
        db,
        engine,
        kb,
        limiter,
        settings,
        answers=answers,
    )


@router.post(
    "/conversations/{conversation_id}/tools/complex_plane",
    response_model=MessageOut,
    status_code=status.HTTP_201_CREATED,
)
def complex_plane_directly(
    conversation_id: uuid.UUID,
    body: ComplexPlaneArgs,
    user: UserDep,
    db: DbDep,
    engine: EngineDep,
    kb: KbDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> MessageOut:
    """Ask about a contour the user drew or dragged, or a point they picked, on a complex-plane card: the model
    is not involved, the result is a complex-plane card in this conversation."""
    return _run_tool_directly(
        "complex_plane",
        body.model_dump(mode="json"),
        conversation_id,
        user,
        db,
        engine,
        kb,
        limiter,
        settings,
    )


@router.post(
    "/conversations/{conversation_id}/tools/plot",
    response_model=MessageOut,
    status_code=status.HTTP_201_CREATED,
)
def plot_directly(
    conversation_id: uuid.UUID,
    body: PlotArgs,
    user: UserDep,
    db: DbDep,
    engine: EngineDep,
    kb: KbDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> MessageOut:
    """Draw with the window and numbers the user typed on a card (or a statistics card's own family and
    parameters): the model is not involved, the result is a plot card in this conversation."""
    return _run_tool_directly(
        "plot",
        body.model_dump(mode="json"),
        conversation_id,
        user,
        db,
        engine,
        kb,
        limiter,
        settings,
    )


def _context_ok(settings: Settings) -> bool:
    """Does the smallest request (system prompt and the core tools) fit the model's window?"""
    from .agent.budget import estimate_tokens, request_chars
    from .agent.loop import _schemas_for
    from .agent.toolsets import prompt_for, tool_names

    toolset = settings.llm_toolset
    prompt = prompt_for([], toolset)
    tools = _schemas_for(tool_names([], toolset))
    reserve = min(settings.llm_num_predict or 4096, settings.llm_num_ctx // 4)
    needed = estimate_tokens(request_chars(prompt, tools, []))
    return bool(needed < settings.llm_num_ctx - reserve)


def _store_stopped(
    session_factory: Any,
    conv_id: uuid.UUID,
    order: list[str | Card],
    model: ModelInfo | None = None,
    equations: EquationTable | None = None,
    snapshot: TurnSnapshot | None = None,
    *,
    trace_id: str,
) -> None:
    """Keep what had arrived when the turn was stopped, so the conversation shows it as stopped.

    Without this the user's message would sit with no reply, or a reply they saw would be gone after a
    reload. Nothing arrived and no finished draft was held back: nothing is stored. The partial prose is not
    checked (the turn ended), so its formulas carry no mark but also no claim of verification.

    The tool steps that had FINISHED (`TurnSnapshot`, A-006) are stored with it: their trace steps, joined to
    the cards that arrived by id, are all `turn_context` needs to give a later turn `@rN`, restrictions,
    unverified inputs and evidence. A step whose card never arrived is left out, and so is anything still
    running. The cards are numbered like any card (a name, never a verification) and the conversation's
    counter moves on, so a number is not given out twice after a retry or an edit.
    """
    if snapshot is not None and snapshot.draft is not None:
        # A finished reply held back for its second look: the client never got it, but it is what there is.
        order = [*order, snapshot.draft]
    if not order:
        return
    as_written = (
        (lambda body: normalize(body) in equations.index) if equations is not None else None
    )
    order = [strip_equation_tags(i, as_written)[0] if isinstance(i, str) else i for i in order]
    blocks = [
        Block(kind="card", card=item)
        if isinstance(item, Card)
        else Block(kind="text", segments=split_segments(item, set(), {}))
        for item in order
    ]
    snap = snapshot or TurnSnapshot()
    arrived_ids = {i.id for i in order if isinstance(i, Card)}
    trace = [t for t in snap.trace if t.result_id is None or t.id in arrived_ids]
    result_ids = {k: v for k, v in snap.result_ids.items() if k in arrived_ids}
    if equations is not None:  # the cards only: the prose stays as it arrived, with no numbers
        number_blocks([b for b in blocks if b.kind == "card"], equations, result_ids)
    debug = snap.debug.model_copy() if snap.debug is not None else TurnDebug(trace_id=trace_id)
    debug.trace_id = trace_id or debug.trace_id
    debug.stop_reason = StopReason.STOPPED.value
    debug.events = snap.events
    debug.events_dropped = snap.events_dropped
    message = AssistantMessage(
        text="\n\n".join(i for i in order if isinstance(i, str)),
        blocks=blocks,
        trace=trace,
        truncated=True,
        debug=debug,
        stop_reason=StopReason.STOPPED.value,
        model_info=model,
    )
    with session_factory() as session:
        conv = session.get(Conversation, conv_id)
        if conv is None or not still_owns(session, conv_id, trace_id):
            return  # deleted meanwhile, or another turn answers here now
        session.add(
            ChatMessage(
                conversation_id=conv_id, role="assistant", content=message.model_dump(mode="json")
            )
        )
        conv.updated_at = utcnow()
        if equations is not None:
            conv.equation_counter = max(conv.equation_counter, equations.counter)
        session.commit()


FAILED_TEXT = (
    "The assistant hit an internal error before it could answer. Your message was kept; send it "
    "again or use Retry."
)


def _store_failed(
    session_factory: Any,
    conv_id: uuid.UUID,
    order: list[str | Card],
    trace_id: str,
    site: dict[str, Any] | None = None,
    model: ModelInfo | None = None,
) -> None:
    """A turn that failed outside the agent loop leaves a message saying so (with what had arrived),
    so a reload and a debug report show the failure instead of a user message with no reply."""
    blocks = [
        Block(kind="card", card=item)
        if isinstance(item, Card)
        else Block(kind="text", segments=split_segments(item, set(), {}))
        for item in order
    ]
    blocks.append(Block(kind="text", segments=split_segments(FAILED_TEXT, set(), {})))
    message = AssistantMessage(
        text="\n\n".join([i for i in order if isinstance(i, str)] + [FAILED_TEXT]),
        blocks=blocks,
        trace=[],
        truncated=True,
        stop_reason="internal_error",
        model_info=model,
        # What the debug report shows for this turn: the trace id that joins the log line, and where
        # our code raised the exception (never its message).
        debug=TurnDebug(
            trace_id=trace_id,
            stop_reason="internal_error",
            error="The assistant hit an internal error.",
            error_kind="internal",
            error_site=site or {},
        ),
    )
    with session_factory() as session:
        conv = session.get(Conversation, conv_id)
        if conv is None or not still_owns(session, conv_id, trace_id):
            return  # deleted meanwhile, or another turn answers here now
        session.add(
            ChatMessage(
                conversation_id=conv_id, role="assistant", content=message.model_dump(mode="json")
            )
        )
        conv.updated_at = utcnow()
        session.commit()


def _backfill_numbers(db: Any, conversation: Conversation, messages: list[ChatMessage]) -> bool:
    """Number the equations of a conversation that predates equation numbers (and was not numbered yet).

    The same reading-order rule as a live reply, so the numbers are the ones it would have had, and they
    are written back so they never change. A conversation with nothing to number is left alone. True if there
    was something to write; the caller commits.
    """
    if conversation.equation_counter or not messages:
        return False
    table = EquationTable()
    contents = [(m.role, copy.deepcopy(m.content)) for m in messages]
    if not number_stored(contents, table):
        return False
    for m, (_, content) in zip(messages, contents, strict=True):
        m.content = content  # a new object: the JSON column notices the change
    conversation.equation_counter = table.counter
    db.flush()
    return True


def _prior_matrices(messages: list[ChatMessage], current: str = "") -> list[str]:
    """Matrix and vector names this conversation declared, read generously (see `Declarations`)."""
    found = declarations_of(*_declaration_inputs(messages, current))
    return sorted({*found.prior_matrices, *found.prior_vectors})


def _declared_vector_kind(messages: list[ChatMessage], current: str = "") -> frozenset[str]:
    """Of the names `_declared_for_tools` returns, those declared as vectors (see `Declarations`)."""
    return declarations_of(*_declaration_inputs(messages, current)).vector_kind_names


def _declared_for_tools(messages: list[ChatMessage], current: str = "") -> dict[str, str]:
    """name -> where it came from, for the names that make a scalar tool refuse (see `Declarations`)."""
    return declarations_of(*_declaration_inputs(messages, current)).declared_for_tools


def _title(text: str) -> str:
    """First words of the first message. Formulas keep their `$`, so the list can typeset them."""
    short = re.sub(r"\s+", " ", text).strip()[:60]
    return short[: short.rfind("$")] if short.count("$") % 2 else short


KEEPALIVE_SECONDS = 15.0
KEEPALIVE = ": keepalive\n\n"  # an SSE comment: every client ignores it (apps/web/src/lib/sse.ts)


async def _with_keepalive(
    events: AsyncIterator[dict[str, Any]], seconds: float = KEEPALIVE_SECONDS
) -> AsyncIterator[dict[str, Any] | None]:
    """The agent's events, with None whenever `seconds` pass without one.

    The agent runs in ONE task that feeds a queue, so its context variables (the tracer, the engine observer)
    hold across its steps exactly as when it was iterated directly; waiting for the queue never interrupts a
    slow model call. When the consumer goes away (Stop), the task is cancelled, as before."""
    queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()

    async def pump() -> None:
        try:
            async for event in events:
                await queue.put(("event", event))
        except BaseException as exc:  # handed to the consumer, which re-raises it
            await queue.put(("error", exc))
            return
        await queue.put(("end", None))

    task = asyncio.ensure_future(pump())
    try:
        while True:
            try:
                kind, item = await asyncio.wait_for(queue.get(), timeout=seconds)
            except TimeoutError:
                yield None
                continue
            if kind == "end":
                return
            if kind == "error":
                raise item
            yield item
    finally:
        if not task.done():
            task.cancel()
            with contextlib.suppress(BaseException):
                await task


def _last_host(previous: list[ChatMessage]) -> str | None:
    """The host label recorded on the conversation's last reply, if any (Auto keeps a conversation there)."""
    for message in reversed(previous):
        if message.role == "assistant":
            info = message.content.get("model_info") if isinstance(message.content, dict) else None
            host = info.get("host") if isinstance(info, dict) else None
            return host if isinstance(host, str) else None
    return None


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@router.post("/conversations/{conversation_id}/messages")
async def send_message(
    conversation_id: uuid.UUID,
    body: SendMessage,
    request: Request,
    user: UserDep,
    db: DbDep,
    engine: EngineDep,
    kb: KbDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> StreamingResponse:
    if settings.llm_mode == "off":
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "The chat assistant is not configured."
        )
    if not limiter.allow(f"chat:{user.id}", settings.chat_rate_per_minute):
        raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, "Too many messages; slow down.")
    conversation = _owned(db, conversation_id, user.id)
    if answering_seconds(db, conversation.id) is not None:
        raise HTTPException(status.HTTP_409_CONFLICT, STILL_ANSWERING)
    if running_for_user(db, user.id) >= MAX_TURNS_PER_USER:
        raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, TOO_MANY_ANSWERS)
    try:
        params = resolve(settings, body.params, user.email)
    except ParamError as exc:
        raise HTTPException(status.HTTP_403_FORBIDDEN, str(exc)) from exc
    in_order = (
        select(ChatMessage)
        .where(ChatMessage.conversation_id == conversation.id)
        .order_by(ChatMessage.created_at, ChatMessage.id)
    )
    previous = list(db.scalars(in_order))
    host = await choose_host(request, settings, body.provider, _last_host(previous))
    llm, provider_label = resolve_llm(request, settings, user, limiter, body.provider, host)
    board: HostBoard | None = getattr(request.app.state, "hosts", None)
    host_label = (
        host.label
        if host is not None and board is not None and board.several and provider_label == "ollama"
        else None
    )
    host_url = host.url if host is not None and provider_label == "ollama" else None
    if hasattr(
        llm, "with_params"
    ):  # a turn's parameters are its own: never set on the shared client
        llm = llm.with_params(params)
    trace_id = (
        uuid.uuid4().hex
    )  # one per agent request: joins the stored trace, the events and the log
    try:  # from here to the commit nothing is awaited, so the claim and the message are stored together
        claim(db, conversation.id, trace_id, user_id=user.id)
    except TurnRunning as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, STILL_ANSWERING) from exc
    except TooManyTurns as exc:
        raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, TOO_MANY_ANSWERS) from exc
    # Choosing a host takes a moment in which a short turn may have come and gone: only what is read after the
    # claim is the conversation this turn answers.
    db.refresh(conversation)
    previous = list(db.scalars(in_order.execution_options(populate_existing=True)))
    text = body.content
    reused: ChatMessage | None = None  # retry / edit: the user message is kept, not stored again
    if body.mode != "new":
        last_user = next((m for m in reversed(previous) if m.role == "user"), None)
        if last_user is None:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, "There is no message to answer again.")
        cut = previous.index(last_user)
        for later in previous[cut + 1 :]:  # the reply being replaced
            db.delete(later)
        previous = previous[:cut]
        reused = last_user
        if body.mode == "retry":
            text = str(last_user.content.get("text", ""))
    _backfill_numbers(db, conversation, previous)
    turn = turn_context(
        previous,
        text,
        counter=conversation.equation_counter,
        max_messages=params.history_messages,
        max_tokens=params.history_tokens,
    )
    equations, history = turn.equations, turn.history
    shown_references, user_equations = turn.shown_references, turn.user_equations

    if not previous and conversation.title == "New conversation":
        conversation.title = _title(text) or conversation.title
    user_content: dict[str, Any] = {"text": text}
    if user_equations:
        user_content["equations"] = user_equations
    if shown_references:
        user_content["references"] = shown_references
    if reused is not None:
        reused.content = user_content  # a new object: the JSON column notices the change
    else:
        db.add(ChatMessage(conversation_id=conversation.id, role="user", content=user_content))
    conversation.equation_counter = equations.counter
    conversation.updated_at = utcnow()
    db.commit()
    user_id, conv_id = user.id, conversation.id
    session_factory = request.app.state.session_factory
    ctx = ToolContext(engine=engine, kb=kb)
    turn.apply_to(ctx)
    limits = AgentLimits(
        max_steps=settings.agent_max_steps,
        max_seconds=(
            settings.agent_max_seconds_thinking if params.think else settings.agent_max_seconds
        ),
        max_tool_calls=settings.agent_max_tool_calls,
        max_thinking_seconds=settings.agent_max_thinking_seconds,
        retry_thinking_seconds=settings.agent_retry_thinking_seconds,
        keep_reasoning=settings.agent_keep_reasoning,
        setup_check=settings.agent_setup_check,
        answer_conditionally=settings.agent_answer_conditionally,
        answer_twice=(
            settings.agent_answer_twice and bool(params.think) and provider_label == "ollama"
        ),
        use_time_left=(
            settings.agent_use_time_left and bool(params.think) and provider_label == "ollama"
        ),
        second_look=(
            settings.agent_second_look and bool(params.think) and provider_label == "ollama"
        ),
    )
    info = TurnInfo(
        request_id=str(getattr(request.state, "request_id", "")),
        mode=settings.llm_mode,
        api_version=request.app.version,
        trace_id=trace_id,
        sink=_event_sink(settings.agent_events),
        routing=settings.agent_routing,
    )
    model_label = (
        llm.name
        if provider_label != "openrouter"
        or llm.name in settings.openrouter_model_list
        or llm.name == settings.openrouter_model
        else "custom"
    )

    async def turn_chunks() -> AsyncGenerator[str]:
        started = time.monotonic()
        outcome = "error"
        counts: dict[str, Any] = {"steps": 0, "tool_calls": 0, "tool_errors": 0}  # numbers only
        stop_reason = "error"
        arrived: list[
            str | Card
        ] = []  # prose and cards sent so far, in order (kept if the turn is stopped)
        replied = False
        # Who is answering, asked of the host now (never the status cache) and again when the reply is done.
        reply_model: ModelInfo | None = None
        running = (
            board.turn(host_label) if board is not None and host_label else contextlib.nullcontext()
        )
        running.__enter__()  # this host counts as busy until the turn ends, however it ends
        try:
            reply_model = await _identity_of(
                request, settings, provider_label, llm.name, fresh=True, base_url=host_url
            )
            if host_label:
                reply_model = reply_model.model_copy(update={"host": host_label})
            if user_equations or shown_references:
                # What the user's message was found to contain, before the reply: numbers for its displayed
                # formulas and what "equation 3" was taken to mean. (The stored message has the same.)
                yield _sse(
                    "user",
                    {"equations": user_equations, "references": shown_references},
                )
            async for event in _with_keepalive(
                run_agent(
                    llm,
                    history,
                    ctx,
                    limits,
                    **turn.agent_kwargs(),
                    params=params,
                    info=info,
                )
            ):
                if event is None:
                    # Nothing arrived for KEEPALIVE_SECONDS (the model is thinking): an SSE comment keeps
                    # proxies (Cloudflare closes an idle response after ~100 s) from dropping the reply.
                    yield KEEPALIVE
                    continue
                if event["event"] == "text":
                    if arrived and isinstance(arrived[-1], str):
                        arrived[-1] += event["data"]["delta"]
                    else:
                        arrived.append(event["data"]["delta"])
                elif event["event"] == "card":
                    arrived.append(Card.model_validate(event["data"]))
                if event["event"] == "message":
                    stop_reason = str(event["data"].get("stop_reason") or "completed")
                    outcome = "error" if stop_reason in ("model_error", "internal_error") else "ok"
                    trace = event["data"]["trace"]
                    calls = event["data"]["debug"]["llm_calls"]
                    first = [
                        c["first_token_ms"] for c in calls if c.get("first_token_ms") is not None
                    ]
                    prompt = [
                        c["prompt_tokens"] for c in calls if c.get("prompt_tokens") is not None
                    ]
                    done_ = [
                        c["completion_tokens"]
                        for c in calls
                        if c.get("completion_tokens") is not None
                    ]
                    cost = [c["cost_usd"] for c in calls if c.get("cost_usd") is not None]
                    if board is not None and host_label:
                        board.record_speeds(
                            host_label,
                            [c.get("gen_tokens_per_s") for c in calls],
                            [c.get("prompt_tokens_per_s") for c in calls],
                        )
                    counts = {
                        "steps": len(calls),
                        "tool_calls": len(trace),
                        "tool_errors": sum(1 for t in trace if t.get("status") == "error"),
                    }
                    if first:
                        counts["first_token_ms"] = first[0]
                    if prompt:
                        counts["prompt_tokens"] = sum(prompt)
                    if done_:
                        counts["completion_tokens"] = sum(done_)
                    if cost:
                        counts["cost_usd"] = round(sum(cost), 6)
                elif event["event"] == "error":
                    counts["error_kind"] = event["data"].get("debug", {}).get("error_kind")
                if event["event"] == "message":
                    if reply_model is not None:
                        after = (
                            await probe_digest(
                                host_url or settings.llm_base_url,
                                llm.name,
                                transport=getattr(
                                    request.app.state, "ollama_probe_transport", None
                                ),
                            )
                            if reply_model.known
                            else None
                        )
                        event["data"]["model_info"] = stamped(
                            reply_model,
                            after,
                            thinking_requested=params.think,
                            reply_budget=params.num_predict,
                        ).model_dump(mode="json")
                    with session_factory() as session:
                        conv = session.get(Conversation, conv_id)
                        if conv is None or not still_owns(session, conv_id, trace_id):
                            return  # deleted meanwhile, or another turn answers here now
                        reply = ChatMessage(
                            conversation_id=conv_id, role="assistant", content=event["data"]
                        )
                        session.add(reply)
                        conv.updated_at = utcnow()
                        conv.equation_counter = max(conv.equation_counter, equations.counter)
                        session.commit()
                    # Only now is the reply stored: a turn stopped while it is being stamped or written
                    # is a stopped reply (`_store_stopped`), never a turn with no stored answer.
                    replied = True
                    event["data"] = {**event["data"], "message_id": str(reply.id)}
                yield _sse(event["event"], {**event["data"], "trace_id": trace_id})
            yield _sse("done", {"trace_id": trace_id})
        except (asyncio.CancelledError, GeneratorExit):
            # Stopped before the reply was stored: by the user, or by a server that could wait no longer. (A
            # browser that goes away stops nothing: it only stops reading, see `running_turns.py`.)
            if not replied:
                outcome = "error"
                stop_reason = StopReason.STOPPED.value
                _store_stopped(
                    session_factory,
                    conv_id,
                    arrived,
                    reply_model,
                    equations,
                    info.snapshot,
                    trace_id=trace_id,
                )
            raise
        except Exception as exc:
            outcome = "error"
            stop_reason = StopReason.INTERNAL_ERROR.value
            site = error_fields(exc)  # the class and where our code raised it, never the message
            log.error("chat_turn_failed", trace_id=trace_id, **site)
            if not replied:
                with contextlib.suppress(Exception):  # never let the record hide the error event
                    _store_failed(session_factory, conv_id, arrived, trace_id, site, reply_model)
            yield _sse(
                "error", {"message": "The assistant hit an internal error.", "trace_id": trace_id}
            )
            yield _sse("done", {"trace_id": trace_id})
        finally:
            running.__exit__(None, None, None)
            log.info(
                "chat_turn",
                status=outcome,
                duration_ms=int((time.monotonic() - started) * 1000),
                user_id=str(user_id),
                trace_id=trace_id,
                stop_reason=stop_reason,
                provider=provider_label,
                model=model_label,
                **counts,
            )

    return StreamingResponse(
        _turns(request).start(conv_id, trace_id, turn_chunks()),
        media_type="text/event-stream",
        headers={
            # no-transform: a proxy (the web app's, a CDN) must not compress the stream, which makes it
            # arrive in one piece at the end instead of as the reply is written.
            "Cache-Control": "no-store, no-transform",
            "X-Accel-Buffering": "no",
            "X-Trace-ID": trace_id,
        },
    )
