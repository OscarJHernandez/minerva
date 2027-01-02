"""Events streamed to the browser (server-sent events) and stored with each assistant message."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, SerializerFunctionWrapHandler, model_serializer

from .identity import ModelInfo


class Segment(BaseModel):
    """A piece of model prose: plain text, or a formula with its verification mark."""

    type: Literal["text", "math", "display_math"]
    value: str
    # Formulas only. "from_tool": appears in a tool result or handbook entry of this conversation.
    # "checked": an equation the model wrote that Minerva tested numerically and found true.
    # "conditional": false in general but true under extra assumptions (the condition is in `note`).
    # "contradicted": an equation the model wrote that Minerva tested, as an identity or against
    #   definitions stated earlier in the conversation (named in `note`), and found not to hold.
    # "unchecked": written by the model, and Minerva could not check it. A definition, coordinate
    #   change or equation to solve is not an identity: it stays unchecked, with the reason in `note`.
    # "quoted": appears in a tool result without being a verified result (the user's own input as
    #   read, or a handbook statement that is only stated): shown, but not marked as verified.
    status: (
        Literal["from_tool", "quoted", "checked", "conditional", "contradicted", "unchecked"] | None
    ) = None
    note: str | None = None  # e.g. "false in general, but holds if x is positive"
    # The equation number of a displayed formula (see equations.py): a name, never a verification.
    number: int | None = None
    # True when the formula reuses the name of a quantity a tool verified (`Xi = ...` after a statmech card) with a
    # right side that provably differs (`claim_evidence` rule `mismatch`). The status stays "unchecked", never
    # "contradicted"; `note` names the verified equation, and the reader is shown that it differs.
    differs: bool | None = None

    @model_serializer(mode="wrap")
    def _omit_absent_differs(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        """Only a segment that differs stores the key: every other stored segment keeps the shape it had."""
        data: dict[str, Any] = handler(self)
        if data.get("differs") is None:
            data.pop("differs", None)
        return data


class Card(BaseModel):
    """A structured result rendered by Minerva (never by the model) from a tool's own output."""

    id: str
    tool: str
    type: Literal[
        "simplify",
        "identity",
        "inequality",
        "equation_step",
        "differentiate",
        "series",
        "integrate",
        "matrix",
        "sums",
        "expectation",
        "statistics",
        "multivariate_normal",
        "plot",
        "complex_plane",
        "numeric",
        "algebraic",
        "galois",
        "group",
        "limit",
        "problem",
        "integral_transform",
        "curve_motion",
        "geometry",
        "vector",
        "distribution",
        "statmech",
        "identities",
        "entries",
        "entry",
        "tensor",
        "solve",
        "lagrangian",
        "expansion",
        "perturbation",
        "routh",
        "effective_potential",
        "recurrence",
        "invariants",
        "discovery",
        "motion",
        "ode_analysis",
        "ode_solution",
        "ode_numeric",
        "variation",
        "telescoping",
        "approximation",
        "dimensional",
        "field_tool",
        "units",
        "step",
        "note",
        "error",
    ]
    title: str
    data: dict[str, Any] = Field(default_factory=dict)
    number: int | None = None  # the equation number of the primary result, when it has one
    # For a card that lists equations (Christoffel symbols, equations of motion): the number of each listed
    # equation by its key (`card_equations.py`). A number is a name, not a verification.
    numbers: dict[str, int] = Field(default_factory=dict)


CheckKind = Literal[
    "symbolic_zero",  # a symbolic zero test passed (the only thing called "proved")
    "numeric",  # independent numeric agreement at sample points
    "quadrature",  # independent adaptive quadrature
    "series_checks",  # coefficients and remainder checked without sympy.series
    "certified_enclosure",  # an Arb ball excludes 0 at the exact point(s) shown: "certified at these points", never proved
    "structural",  # canonical form of a tensor expression
    "dimensional",  # dimensions only
    "lookup",  # a handbook record: retrieved, not computed
    "none",  # nothing was checked
]
EvidenceReason = Literal[
    "verified",
    "lookup",
    "sampled",  # a plot: samples were drawn, nothing was verified, not a result
    "unchanged",
    "not_verified",
    "conditions_not_satisfied",
    "unsupported",
    "parse_error",
    "resource_limit",
    "internal_error",
    "no_results",
    "error",
    "timeout",  # the check of the model's own formulas ran out of time
]


class Evidence(BaseModel):
    """What the engine established for one tool result, and why it was accepted or not.

    Numbers and flags only, read from the engine's own result: no expression, so it is safe in events
    and logs. `accepted` means the result may be shown as an engine result; `unchanged`, `not_verified`,
    `unsupported` and the like are not accepted, whatever the model says about them.
    """

    check: CheckKind
    accepted: bool
    reason: EvidenceReason
    points_checked: int | None = None
    points_agreed: int | None = None
    symbolic_zero: bool | None = None
    restrictions: int = 0  # how many validity restrictions the result carries
    restrictions_complete: bool | None = None


class TraceStep(BaseModel):
    """Tool call and the compact text the model saw, kept so later turns have the same context."""

    id: str
    name: str
    arguments: dict[str, Any]
    for_model: str
    # Debugging aids, absent on messages stored before they existed.
    duration_ms: int | None = None
    call_id: str | None = None  # the provider's tool-call id, replayed when history is rebuilt
    status: str | None = None  # the tool's own status (`ok`, `parse_error`, ...) or `error`
    evidence: Evidence | None = None
    arguments_valid: bool | None = None
    error_category: str | None = None  # see tracing.ErrorCategory
    engine_ms: int | None = None  # time inside the sandbox (waiting for a slot included)
    repeated: bool = False  # the same call had already run in this turn
    result_id: str | None = None  # "r1", "r2", ...: how a later call may refer to this result
    # What the model wrote before `@rN` references were replaced; present only when it differs.
    model_arguments: dict[str, Any] | None = None
    # Symbols declared earlier in the conversation that this call uses without declaring them again.
    assumptions_dropped: list[str] = Field(default_factory=list)
    # Formulas this result may be quoted for (verified) and formulas it only quoted, with the reason:
    # kept so later turns mark formulas the same way, instead of guessing from the text.
    verified_latex: list[str] = Field(default_factory=list)
    quoted: dict[str, str] = Field(default_factory=dict)
    # The name the model wrote when it was an accepted alias of `name` (`mechanics.analyze_lagrangian`),
    # and how it was recognised (`toolsets.ALIAS_KINDS`). Absent when the name was already exact.
    requested_name: str | None = None
    alias_kind: str | None = None
    # What the recovery policy did with this call (`recovery.py`): `format_switch` (re-run with the other
    # strict parser after the first reading failed), `refused_equivalent` (an equivalent call had already
    # failed or run), `budget_exhausted` (the tool had failed too often this turn) or `dead_end` (the tool
    # had answered `unchanged`, `unsupported`, `no_results`... too often in a row this turn).
    policy: str | None = None
    # What each verified formula is and the coordinates of the system, so a later equation of the model
    # can be compared with this result (see `claim_evidence.py`).
    routed: bool = False  # chosen by a rule (routing.py), not by the model
    # The engine's verdict on a value the USER claimed (`integrate`'s or `limit`'s `target`/`claimed`):
    # `confirmed`, `differs` or `not_confirmed`, read from the tool's own result. A reply that calls a claim true
    # while no call of the turn confirmed it is counted (`verification_claims.uncompared_claims`). Used within the
    # turn only and never stored (`exclude`), so the stored trace and the turn-context pin stay unchanged.
    claim_verdict: str | None = Field(default=None, exclude=True)
    # The number `simplify` or `sums` gave for an input that is already a number (exact value and decimal; status
    # `unchanged`). It backs "the tool gave 0.5528" (`verification_claims.quotes_computed_number`). Never stored.
    computed_number: list[str] = Field(default_factory=list, exclude=True)
    formula_roles: dict[str, str] = Field(default_factory=dict)
    variables: list[str] = Field(default_factory=list)
    restrictions: list[str] = Field(
        default_factory=list
    )  # where the result is valid (own + inherited)
    # A verified Taylor series as a typed record (`minerva_engine.SeriesEvidence`): what was expanded, about what,
    # to which order, with which coefficients, under which assumptions. Kept so that a later turn links the model's
    # `f = P + O(...)` to it and reads its centre and error locations as parameters (`claim_evidence.py`).
    series: dict[str, Any] | None = None
    # A verified derivative or integral as a typed record (`minerva_engine.OperationEvidence`): of which expression,
    # with respect to which variable, with which result. Kept so that a later turn links the model's
    # `\frac{d}{dx}(E) = R` or `\int E\,dx = F` to it (`operation_evidence.py`).
    operation: dict[str, Any] | None = None
    # The places a verified complex-plane call named (`minerva_engine.PointEvidence`): read as parameters of that call,
    # never as definitions (`point_evidence.py`).
    places: dict[str, Any] | None = None

    @model_serializer(mode="wrap")
    def _omit_absent_records(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        """Only a series or operation step stores its key: every other stored trace keeps exactly the shape it had
        (the recorded pins of the chat route, `fixtures/turn_context_pin*.json`, compare stored rows)."""
        data: dict[str, Any] = handler(self)
        for key in ("series", "operation", "places"):
            if data.get(key) is None:
                data.pop(key, None)
        return data


class Block(BaseModel):
    """One item of an assistant turn, in the order it happened: prose, or a tool result card."""

    kind: Literal["text", "card"]
    segments: list[Segment] = Field(default_factory=list)  # kind == "text"
    card: Card | None = None  # kind == "card"


class LLMCallDebug(BaseModel):
    """One request to the model within a turn: sizes and timings, and (conversation content, stored only in
    the message) the model's own reasoning when it was requested."""

    ms: int
    text_chars: int
    tool_calls: int
    # `step` (a call that may call tools) or `wrap_up` (the last call without tools after an early stop)
    # or `full_ending` (the same with thinking and time of its own, `AgentLimits.full_ending`).
    purpose: str = "step"
    first_token_ms: int | None = None
    finish_reason: str | None = None  # stop | length | tool_calls | other | error | timeout
    prompt_tokens: int | None = None  # as reported by the provider, when it reports them
    completion_tokens: int | None = None
    cost_usd: float | None = None
    # Generation and prompt-reading speed the host measured for this call (tokens per second, Ollama only).
    gen_tokens_per_s: float | None = None
    prompt_tokens_per_s: float | None = None
    # Where the request's size came from, in estimated tokens (budget.estimate_tokens, pessimistic):
    # the system prompt, the tool schemas, the earlier conversation and this turn's own messages.
    est_system: int | None = None
    est_tools: int | None = None
    est_history: int | None = None
    est_turn: int | None = None
    request_sha: str | None = (
        None  # fingerprint of the system prompt and tool schemas this call sent
    )
    groups: list[str] = Field(default_factory=list)  # tool groups loaded for this call
    tools_offered: int | None = None  # tool schemas sent with this call (0 for the wrap-up call)
    # The model's reasoning for this call, when thinking was requested and the host returned it. Conversation
    # content like the tool arguments next to it: stored only in this assistant message, never logged, never
    # replayed. `thinking_chars` is the full length; `thinking` is cut at THINKING_CAP.
    thinking: str | None = None
    thinking_chars: int = 0
    thinking_truncated: bool = False


class ClaimDebug(BaseModel):
    """How an equation the model wrote itself was tested, and why it ended up with its mark."""

    value: str
    status: str  # holds | supported | conditional | fails | unverified
    detail: str = ""
    kind: str | None = None  # identity | relation (a symbol on one side only)
    given: list[str] = Field(default_factory=list)  # earlier definitions the result used
    # `supported`: the verified result it was linked to, by which rule, and how that link was established.
    evidence_source: str | None = None
    evidence_rule: str | None = None
    evidence_basis: str | None = None


class TurnDebug(BaseModel):
    """Everything needed to reproduce a turn, shown only when the user switches debug mode on."""

    # Deterministic routing (routing.py): empty when no rule applied, else decision, reason and tool.
    routing: dict[str, str | int] = Field(default_factory=dict)

    request_id: str = ""
    api_version: str = ""
    mode: str = ""
    provider: str = ""  # ollama | openrouter | scripted (never a key or host)
    model: str = ""
    error_kind: str | None = None
    prompt_sha: str = ""  # system prompt + tool schemas; changes when either is edited
    max_steps: int = 0
    max_seconds: float = 0
    duration_ms: int = 0
    llm_calls: list[LLMCallDebug] = Field(default_factory=list)
    claims: list[ClaimDebug] = Field(default_factory=list)
    error: str | None = None
    # Where an unexpected exception was raised (error_type, error_module, error_line): code locations
    # only, never its message. Empty unless the turn ended in an internal error.
    error_site: dict[str, Any] = Field(default_factory=dict)
    # Added with tracing; absent on messages stored before it existed.
    trace_id: str = (
        ""  # one per agent request; joins the stored trace, the events and the log lines
    )
    stop_reason: str | None = None
    # Which rule ended a `repeated_calls` turn: `identical_repeat` or `unproductive_streak`; None otherwise.
    stop_trigger: str | None = None
    # How a turn that stopped early closed: `model_wrap_up` (one last call without tools answered),
    # `server_summary` (fixed text from the trace), `verified_route_summary` (from an emitted
    # scope-complete routed card), or `none`; empty for a turn that completed.
    closing: str = ""
    # The count that would have ended the turn (`step_limit`, `tool_call_limit`, `repeated_calls`) when the
    # model was asked for its answer instead because the turn had time left (`AgentLimits.use_time_left`).
    replaced_stop: str = ""
    # Tools not run again this turn because they kept answering without a new result (`policy: dead_end`).
    dead_end_tools: list[str] = Field(default_factory=list)
    # Model calls whose reply budget went on reasoning with nothing written (re-asked once with thinking off).
    thinking_exhausted: int = 0
    # Replies the disclosure guard acted on (`scope.py`): re-asked once, replaced by a fixed sentence, or dropped
    # (text before a tool call). A count only: the matched text is never kept.
    disclosure_guard: int = 0
    # The second look at the draft (`second_look.py`): empty when there was none, else `kept`, `revised` (replaced,
    # or a correction added below it) or `tools` (it called tools, and a new reply or the server's own summary
    # answered), and how many things the server had found in the draft.
    second_look: str = ""
    second_look_findings: int = 0
    # The turn was answered twice (`two_replies.py`): empty when it was not, else `kept_first`, `took_second`,
    # `no_pick` (the comparison named none; the first stands) or `failed` (no usable second reply). The calls and
    # trace here are those of the reply shown plus the comparison. Of the other attempt its cost is kept, its text,
    # stop reason and tool outcomes (`other_reply`), and what the comparison wrote (`comparison`): conversation
    # content for triage, shown in debug mode and the copied report only, never logged.
    second_reply: str = ""
    other_reply_ms: int = 0
    other_reply_calls: int = 0
    other_reply: dict[str, Any] = Field(default_factory=dict)
    comparison: str = ""
    # Second attempts that broke or wrote nothing and were run once more in the time that was left.
    second_reply_retries: int = 0
    max_tool_calls: int = 0
    events: list[dict[str, Any]] = Field(default_factory=list)  # tracing.py event records, in order
    events_dropped: int = 0
    # Equation labels the model wrote on its displayed formulas and the server removed (`equations.strip_label`):
    # conversation content like the arguments, stored with the message and shown in debug mode, never logged.
    removed_labels: list[str] = Field(default_factory=list)
    # Equations the model wrote in a time-limited closing that no tool checked. They stay in the reply, marked
    # (`loop.CLOSING_UNCHECKED_MARK`); the field keeps its old name. Conversation content, stored with the
    # message for triage and shown in debug mode only, never logged.
    withheld_equations: list[str] = Field(default_factory=list)
    # Sentences of the reply that say a result was verified, cross-checked or computed independently while no
    # tool result in the conversation was (`verification_claims.py`). A count only; the reply is not changed.
    unbacked_verification_claims: int = 0
    # Sentences that tell the user their gamma-matrix identity is wrong although no `equivalent` or `bilinear` call of
    # the turn compared it (`verification_claims.uncompared_gamma_verdicts`). A count only; the reply is not changed.
    uncompared_gamma_verdicts: int = 0
    claim_check: str | None = (
        None  # ok | none | timeout | error: why claims were or were not checked
    )
    # `claim_check == "error"` only: where the exception was raised (error_type, error_module, error_line:
    # class and a line of our own code, never the message, which can hold the user's formula).
    claim_check_site: dict[str, Any] = Field(default_factory=dict)
    # Tool calls the router made without asking the model (a tool call with no model call before it).
    # `AgentStopped.steps` counts model calls (`len(llm_calls)`); this is the part of the tool calls that
    # needed none.
    routed_calls: int = 0
    formulas: int = 0  # formulas the model wrote in this turn
    formulas_with_evidence: int = 0  # ... that are backed by engine evidence
    evidence_pct: float | None = None
    # The model parameters this turn used (numbers and fixed words), the tool groups it had loaded,
    # and how the request compared with the window: what a debug report needs to tell which
    # settings produced an answer. Absent on messages stored before they existed.
    params: dict[str, Any] = Field(default_factory=dict)
    groups: list[str] = Field(default_factory=list)
    # Why each loaded group was loaded (`toolsets.group_causes`): `earlier`, `keyword:<keyword>`, `tool_used`,
    # `load_tools`, `direct_call` (the model called a tool of a group not loaded yet) or `route`. A keyword is
    # the part of the user's message that matched the group's pattern: conversation content, debug only.
    group_causes: dict[str, str] = Field(default_factory=dict)
    # Groups only a keyword asked for, left out so the conversation and the turn's own steps fit (`toolsets.make_room`).
    groups_left_out: list[str] = Field(default_factory=list)
    # Which subsystem the first failure points at (`diagnosis.diagnose`); empty before it was added.
    diagnosis: dict[str, Any] = Field(default_factory=dict)
    context_window: int = 0
    prompt_estimate_tokens: int = 0
    history_dropped: int = 0  # messages of earlier turns left out so the request fit
    history_shortened: int = 0  # tool results of earlier turns shortened so the turn still fit


class AssistantMessage(BaseModel):
    text: str  # raw model text, used as conversation history
    blocks: list[Block]
    trace: list[TraceStep]
    truncated: bool = False  # a limit or a failure ended the turn early (see stop_reason)
    debug: TurnDebug | None = None
    stop_reason: str | None = (
        None  # tracing.StopReason; absent on messages stored before it existed
    )
    context_trimmed: int = 0  # earlier messages left out of this turn to fit the model's window
    # Which model wrote this reply, as its host reported it when the reply was made (agent/identity.py). Kept with
    # the reply, so an old conversation still says what answered it after the alias is re-pointed.
    model_info: ModelInfo | None = None
