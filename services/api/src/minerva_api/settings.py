"""Runtime configuration, read from MINERVA_* environment variables."""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING, Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

if TYPE_CHECKING:
    from .llm_hosts import ModelHost

# A short starting list of tool-capable models; operators override it with MINERVA_OPENROUTER_MODELS and
# users can type any other id. Confirm the ids against openrouter.ai/models when changing them.
DEFAULT_OPENROUTER_MODELS = (
    "openai/gpt-4.1-mini",
    "anthropic/claude-sonnet-4.5",
    "google/gemini-2.5-flash",
    "qwen/qwen3-235b-a22b-2507",
)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="MINERVA_", env_file=".env", extra="ignore")

    env: str = "development"
    # The commit this image was built from (a build argument of the image); "unknown" for a local run.
    build_sha: str = "unknown"
    database_url: str = "sqlite+pysqlite:///:memory:"
    # Placeholder default is rejected outside development (see `validate_for_runtime`).
    session_secret: SecretStr = SecretStr("change-me-generate-a-random-value")
    session_ttl_hours: int = 24 * 14
    cookie_secure: bool = False
    cookie_name: str = "minerva_session"
    allowed_origins: str = "http://localhost:3000"
    allow_registration: bool = True

    compute_timeout_seconds: float = Field(default=10.0, gt=0, le=120)
    compute_memory_mb: int = Field(default=1024, ge=128, le=16384)
    compute_max_concurrency: int = Field(default=4, ge=1, le=64)
    max_input_chars: int = Field(default=2000, ge=10, le=20000)

    # Header carrying the real client IP, set by a proxy you control (e.g. cf-connecting-ip behind
    # Cloudflare). Empty means: use the socket peer. Never trust a header that clients can set.
    trusted_ip_header: str = ""
    compute_rate_per_minute: int = 60
    auth_rate_per_minute: int = 10

    # Chat agent (the default provider). "off": chat disabled. "scripted": deterministic stand-in (tests, UI development).
    # "ollama": your own Ollama-compatible host given by llm_base_url / llm_model.
    llm_mode: Literal["off", "scripted", "ollama", "openrouter"] = "off"
    llm_base_url: str = ""
    llm_model: str = ""
    # Several Ollama hosts that serve the same model, as "label=url,label=url" (llm_hosts.py). The first is the
    # default and replaces llm_base_url; the chat lets the user pick one, or "auto" (the least busy). Labels are
    # shown to signed-in users, addresses never leave the server. Keep the real list in deployment config only.
    llm_hosts: str = ""
    # Dense + hybrid handbook search (embedding.py, docs/retrieval-benchmark.md). Off unless embed_model names
    # an embedding model of the Ollama host (embed_base_url, else llm_base_url). The fusion settings are the
    # operator's: calibrate them on the benchmark's dev split (`retrieval-benchmark --embed-url ...`).
    embed_model: str = ""
    embed_base_url: str = ""
    embed_cache_dir: str = ""
    embed_timeout_seconds: float = Field(default=5.0, gt=0, le=60)
    embed_fusion: Literal["rrf", "weighted"] = "weighted"
    embed_dense_weight: float = Field(default=1.0, gt=0, le=10)
    embed_min_cosine: float = Field(default=0.0, ge=0, le=1)
    embed_rescue_cosine: float = Field(
        default=1.1, ge=0, le=1.1
    )  # 1.1: the dense side never answers alone
    embed_veto_cosine: float = Field(default=0.0, ge=0, le=1)
    # Optional: "label=url" of a host_load.py endpoint per host (deploy/ollama/host_load.py), for the busy light.
    llm_host_load: str = ""
    llm_timeout_seconds: float = Field(default=120.0, gt=0, le=900)
    llm_think: bool = False  # let reasoning models think before replying (slower)
    # Re-ask once for the arguments of an unusable tool call, constrained to the tool's JSON schema (Ollama
    # `format`). Off until measured on the operator's host (scripts/template_check.py); docs/agent-reliability.md.
    llm_constrained_tools: bool = False
    llm_strip_thinking: bool = (
        False  # drop reasoning a model leaks into its reply (delays streaming)
    )
    # Model parameters (operator defaults; `agent/params.py` holds the ranges and the per-turn overrides).
    # The context window is sent explicitly: a host that is not told uses its own default (often 2-4k
    # tokens) and silently cuts the start of a longer prompt. 0 means "do not send, use the model's own".
    llm_num_ctx: int = Field(default=32768, ge=2048, le=262144)
    llm_num_ctx_max: int = Field(default=65536, ge=2048, le=262144)  # cap for a per-turn override
    llm_num_predict: int = Field(default=0, ge=0, le=65536)  # longest reply (0: the model's own)
    llm_temperature: float = Field(default=0.2, ge=0, le=2)
    llm_top_p: float = Field(default=0.0, ge=0, le=1)  # 0: not sent
    llm_top_k: int = Field(default=0, ge=0, le=1000)  # 0: not sent
    llm_history_messages: int = Field(default=20, ge=2, le=200)  # stored messages replayed
    llm_history_tokens: int = Field(default=0, ge=0, le=262144)  # 0: only the window limits it
    llm_toolset: Literal["auto", "core", "all"] = "auto"  # which tools are sent (toolsets.py)
    # Run the obvious first tool without asking the model (routing.py); the model still writes the answer.
    agent_routing: bool = True
    # Per-turn overrides from the chat's debug panel. Off unless enabled; the context size can only be
    # changed by the accounts listed here ("*" = every signed-in user), never above llm_num_ctx_max.
    llm_tuning: bool = False
    llm_tuning_emails: str = ""
    # Reading formulas from a picture ("Add image"): a vision-capable model on the same Ollama host
    # (it may be the chat model if that accepts images). Empty: the feature is off.
    llm_vision_model: str = ""
    image_max_bytes: int = Field(default=4_000_000, ge=10_000, le=20_000_000)
    image_rate_per_minute: int = 6
    # Local debugging of the transformation operations: the response's diagnostics then also carry the
    # candidates that were rejected (which may contain expressions). Never logged, never saved,
    # development only.
    debug_compute: bool = False
    # OpenRouter (cloud). Off for users unless byok is true or a server key is set; Ollama stays the
    # local-first default and there is never an automatic fallback between providers.
    openrouter_model: str = ""
    openrouter_models: str = ""  # empty: DEFAULT_OPENROUTER_MODELS
    openrouter_byok: bool = False  # let users bring their own key from the chat UI
    openrouter_api_key: SecretStr = SecretStr("")  # operator key; mount from a Secret, never expose
    # Emails allowed to spend the operator key ("*" = every signed-in user: an explicit operator choice).
    openrouter_key_users: str = ""
    openrouter_daily_turns: int = Field(default=50, ge=1, le=100000)  # per user, operator key only
    openrouter_max_tokens: int = Field(default=4096, ge=64, le=32768)
    openrouter_data_collection: Literal["deny", "allow"] = "deny"
    openrouter_zdr: bool = False  # only route to zero-data-retention endpoints
    openrouter_timeout_seconds: float = Field(default=120.0, gt=0, le=900)
    agent_max_steps: int = Field(default=6, ge=1, le=12)
    agent_max_seconds: float = Field(default=180.0, gt=0, le=900)
    # A turn with thinking requested gets this much time instead: a reasoning model spends 60-120 s thinking per
    # call on a hard problem, and a 180 s turn cut such answers off (tutor QA, 2026-12-06).
    agent_max_seconds_thinking: float = Field(default=600.0, gt=0, le=900)
    agent_max_tool_calls: int = Field(default=12, ge=1, le=40)
    # One model call may reason for at most this long before it writes or calls a tool; then it is asked again
    # with thinking off (tutor QA 2026-12-07: calls that thought past ~230 s never answered).
    agent_max_thinking_seconds: float = Field(default=240.0, gt=0, le=900)
    # In a turn with thinking on the operator's model host, the model reads a draft that states mathematics once
    # more, with what the server found in it, before the user sees it. Replies take longer.
    agent_second_look: bool = True
    # A call may reason for at most this long after an earlier call of the turn was cut (`agent_max_thinking_seconds`).
    agent_retry_thinking_seconds: float = Field(default=150.0, gt=0, le=900)
    # Keep the end of a call's reasoning for the later calls of the turn, read the question again without the
    # draft, and answer under a stated assumption instead of only asking back (the last two are part of the
    # second look). Measured together with the three time limits above (docs/agent-reliability.md, "Answer twice").
    agent_keep_reasoning: bool = True
    agent_setup_check: bool = True
    agent_answer_conditionally: bool = True
    # Under test, off until measured: answer twice and keep the reply the model judges better (`two_replies.py`).
    # Only with thinking on the operator's model host; a turn takes two to three times as long.
    agent_answer_twice: bool = False
    # A turn with thinking on the operator's model host may go past its step and tool-call counts while at least a
    # third of its time is left (`AgentLimits.use_time_left`); the time limit is unchanged.
    agent_use_time_left: bool = True
    # Under test, off until measured: a turn that ran out of time or steps writes its answer in a call that may reason,
    # with the whole work of the turn and time of its own (`AgentLimits.full_ending`). Same condition as above.
    agent_full_ending: bool = False
    # What the agent writes to the server log per request: "off" nothing beyond the request lines,
    # "summary" one `agent.completed` event, "all" every trace event. Events never hold content
    # (expressions, tool arguments or results, model text); see docs/observability.md.
    agent_events: Literal["off", "summary", "all"] = "summary"
    chat_rate_per_minute: int = 20
    # How long a server that is told to stop waits for the answers it is still writing. A deployment gives the
    # longest turn (the Helm chart does); the default keeps a local restart short.
    shutdown_grace_seconds: float = Field(default=5.0, ge=0, le=7200)

    @model_validator(mode="after")
    def _hosts(self) -> Settings:
        from .llm_hosts import parse_hosts

        hosts = parse_hosts(self.llm_hosts)  # raises ValueError with a safe message
        if hosts:
            self.llm_base_url = hosts[0].url
        loads = parse_hosts(self.llm_host_load, "MINERVA_LLM_HOST_LOAD")
        unknown = {h.label for h in loads} - {h.label for h in self.model_hosts}
        if unknown:
            raise ValueError("MINERVA_LLM_HOST_LOAD names a host that is not in MINERVA_LLM_HOSTS")
        return self

    @property
    def host_load_urls(self) -> dict[str, str]:
        from .llm_hosts import parse_hosts

        return {h.label: h.url for h in parse_hosts(self.llm_host_load, "MINERVA_LLM_HOST_LOAD")}

    @property
    def model_hosts(self) -> list[ModelHost]:
        """Every configured Ollama host, the default first. One unnamed host when only llm_base_url is set."""
        from .llm_hosts import ModelHost, parse_hosts

        hosts = parse_hosts(self.llm_hosts)
        if hosts:
            return hosts
        return [ModelHost(label="default", url=self.llm_base_url)] if self.llm_base_url else []

    @field_validator("allowed_origins")
    @classmethod
    def _strip(cls, value: str) -> str:
        return value.strip()

    @property
    def origins(self) -> list[str]:
        return [o.strip().rstrip("/") for o in self.allowed_origins.split(",") if o.strip()]

    @property
    def openrouter_model_list(self) -> list[str]:
        listed = [m.strip() for m in self.openrouter_models.split(",") if m.strip()]
        return listed or list(DEFAULT_OPENROUTER_MODELS)

    @property
    def llm_tuning_user_set(self) -> set[str]:
        return {u.strip().lower() for u in self.llm_tuning_emails.split(",") if u.strip()}

    @property
    def openrouter_key_user_set(self) -> set[str]:
        return {u.strip().lower() for u in self.openrouter_key_users.split(",") if u.strip()}

    @property
    def has_server_key(self) -> bool:
        return bool(self.openrouter_api_key.get_secret_value())

    @property
    def ollama_configured(self) -> bool:
        return bool(self.llm_base_url and self.llm_model) and self.llm_mode in (
            "ollama",
            "openrouter",
        )

    @property
    def openrouter_available(self) -> bool:
        return self.llm_mode != "off" and (self.openrouter_byok or self.has_server_key)

    def validate_for_runtime(self) -> None:
        """Refuse to start in production with placeholder or weak secrets."""
        from .agent.openrouter import MODEL_ID

        for model in [self.openrouter_model, *self.openrouter_model_list]:
            if model and not MODEL_ID.match(model):
                raise RuntimeError(f"invalid OpenRouter model id: {model!r}")
        if self.llm_mode == "openrouter":
            if not self.openrouter_model:
                raise RuntimeError("MINERVA_LLM_MODE=openrouter needs MINERVA_OPENROUTER_MODEL")
            if not (self.openrouter_byok or self.has_server_key):
                raise RuntimeError(
                    "MINERVA_LLM_MODE=openrouter needs MINERVA_OPENROUTER_BYOK=true "
                    "or MINERVA_OPENROUTER_API_KEY"
                )
        if self.llm_mode == "ollama" and not (self.llm_base_url and self.llm_model):
            raise RuntimeError(
                "MINERVA_LLM_MODE=ollama needs MINERVA_LLM_BASE_URL and MINERVA_LLM_MODEL"
            )
        if self.llm_mode == "scripted" and self.env.lower() != "development":
            raise RuntimeError("the scripted stand-in model is for development only")
        if self.debug_compute and self.env.lower() != "development":
            raise RuntimeError("MINERVA_DEBUG_COMPUTE is for development only")
        if self.env.lower() == "development":
            return
        secret = self.session_secret.get_secret_value()
        if secret.startswith("change-me") or len(secret) < 32:
            raise RuntimeError("MINERVA_SESSION_SECRET must be a random value of 32+ characters")
        if not self.cookie_secure:
            raise RuntimeError("MINERVA_COOKIE_SECURE must be true outside development")


@lru_cache
def get_settings() -> Settings:
    return Settings()
