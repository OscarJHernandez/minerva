"""Several Ollama hosts that serve the same model, and how busy each one is.

An operator with more than one machine lists them as `MINERVA_LLM_HOSTS=label=url,label=url`. The first is the
default. A chat turn may ask for one by label, or for "auto", which takes the least busy host that has the model.

Rules that are enforced here:
- Addresses come from settings only and never leave the server: the status answer, the reply's stamp, logs and
  events carry the label, never the URL.
- A label is a short lower-case name (`gpu-a`, `box-2`), checked when the settings are read.
- The light describes what the hosts reported. Ollama does not report how busy the machine is, so a host may also
  run the small `deploy/ollama/host_load.py` endpoint (`MINERVA_LLM_HOST_LOAD=label=url,...`), which reports the
  load average, the CPU count, available memory and, where the kernel exposes it, GPU busy percent. `down`: the
  host did not answer, or it does not have the model. `busy`: this API is running turns on it, it holds another
  model in memory, or its load endpoint reports a busy machine (BUSY_* below). `ok`: none of these. Without a load
  endpoint, work that does not go through this Ollama (another Ollama on the same machine, a training job) is
  invisible, and the status says the load is not reported. Whether the host's copy of
  the model has the same digest as the default host's is reported separately (`same_model`), and "auto" never
  picks a host whose weights differ from the default's.
- Nothing falls back from one host to another during a turn: a failing host is reported like any failing host.
"""

from __future__ import annotations

import asyncio
import re
import statistics
import time
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Literal
from urllib.parse import urlsplit

import httpx

LABEL = re.compile(r"^[a-z0-9][a-z0-9-]{0,23}$")
STATUS_TTL = 10.0  # seconds a host status is reused
PROBE_TIMEOUT = 3.0
MAX_HOSTS = 6
# A machine counts as busy above these (measured by the host's load endpoint).
BUSY_LOAD_PER_CPU = 0.5  # one-minute load average divided by the number of CPUs
BUSY_GPU_PERCENT = 50.0
BUSY_MEMORY_FREE = 0.10  # share of memory still available
# How long Minerva's recent replies on a host took (whole turns, as the user waited), kept in memory only.
RECENT_REPLIES = 10
# How fast the host itself generated and read prompts on Minerva's recent model calls there (Ollama's own counters).
# This compares machines; reply time also depends on how hard the conversation was.
RECENT_CALLS = 20

Light = Literal["ok", "busy", "down"]


@dataclass(frozen=True)
class ModelHost:
    label: str
    url: str


def parse_hosts(text: str, name: str = "MINERVA_LLM_HOSTS") -> list[ModelHost]:
    """`label=url,label=url` -> hosts, in order. Empty text is no list. Raises ValueError with a safe message
    (it never repeats the URL)."""
    hosts: list[ModelHost] = []
    for raw in text.split(","):
        item = raw.strip()
        if not item:
            continue
        label, sep, url = item.partition("=")
        label, url = label.strip(), url.strip().rstrip("/")
        if not sep or not LABEL.match(label):
            raise ValueError(
                f"{name}: each entry is label=url, with a lower-case label of letters, "
                "digits and '-' (at most 24 characters)"
            )
        parts = urlsplit(url)
        if parts.scheme not in ("http", "https") or not parts.netloc:
            raise ValueError(f"{name}: the address of {label!r} is not an http(s) URL")
        if any(h.label == label for h in hosts):
            raise ValueError(f"{name}: {label!r} is listed twice")
        hosts.append(ModelHost(label=label, url=url))
    if len(hosts) > MAX_HOSTS:
        raise ValueError(f"{name}: at most {MAX_HOSTS} hosts")
    return hosts


@dataclass
class HostStatus:
    label: str
    default: bool
    reachable: bool = False
    has_model: bool = False  # the configured model is installed there
    digest: str | None = None  # first 12 characters of that model's digest
    same_model: bool | None = None  # same digest as the default host's (None: not known)
    warm: bool = False  # the configured model is loaded in memory
    other_models_loaded: int = 0  # other models held in memory: someone else is using the host
    running_turns: int = 0  # chat turns this API is running there now
    load_reported: bool = False  # a load endpoint is configured and answered
    cpu_load: float | None = None  # one-minute load average per CPU (1.0: every CPU busy)
    gpu_busy: float | None = None  # percent, where the kernel reports it
    memory_free: float | None = None  # share of memory available
    memory_total_gb: float | None = None  # GB (10^9 bytes), as the load endpoint reports them
    memory_available_gb: float | None = None
    recent_reply_seconds: float | None = (
        None  # median of this API's last RECENT_REPLIES replies there
    )
    recent_replies: int = 0  # how many replies that median is over
    gen_tokens_per_s: float | None = (
        None  # median generation speed over the last RECENT_CALLS model calls
    )
    prompt_tokens_per_s: float | None = None  # median prompt-reading speed over the same calls
    speed_calls: int = 0  # how many model calls the generation median is over
    light: Light = "down"
    reason: str = ""

    def public(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "default": self.default,
            "reachable": self.reachable,
            "has_model": self.has_model,
            "digest": self.digest,
            "same_model": self.same_model,
            "warm": self.warm,
            "other_models_loaded": self.other_models_loaded,
            "running_turns": self.running_turns,
            "load_reported": self.load_reported,
            "cpu_load": self.cpu_load,
            "gpu_busy": self.gpu_busy,
            "memory_free": self.memory_free,
            "memory_total_gb": self.memory_total_gb,
            "memory_available_gb": self.memory_available_gb,
            "recent_reply_seconds": self.recent_reply_seconds,
            "recent_replies": self.recent_replies,
            "gen_tokens_per_s": self.gen_tokens_per_s,
            "prompt_tokens_per_s": self.prompt_tokens_per_s,
            "speed_calls": self.speed_calls,
            "light": self.light,
            "reason": self.reason,
        }


def _judge(status: HostStatus) -> HostStatus:
    if not status.reachable:
        status.light, status.reason = "down", "not reachable"
    elif not status.has_model:
        status.light, status.reason = "down", "the model is not installed there"
    elif status.running_turns:
        n = status.running_turns
        status.light, status.reason = "busy", f"{n} Minerva repl{'y' if n == 1 else 'ies'} running"
    elif status.other_models_loaded:
        status.light, status.reason = "busy", "another model is loaded (someone else is using it)"
    elif status.gpu_busy is not None and status.gpu_busy >= BUSY_GPU_PERCENT:
        status.light, status.reason = "busy", f"GPU {status.gpu_busy:.0f}% busy"
    elif status.cpu_load is not None and status.cpu_load >= BUSY_LOAD_PER_CPU:
        status.light, status.reason = "busy", f"CPU load {status.cpu_load:.0%}"
    elif status.memory_free is not None and status.memory_free < BUSY_MEMORY_FREE:
        status.light, status.reason = "busy", f"only {status.memory_free:.0%} of memory free"
    else:
        status.light = "ok"
        status.reason = (
            "free, model loaded" if status.warm else "free (the model loads on first use)"
        )
        if not status.load_reported:
            status.reason += "; machine load not reported"
    return status


def _number(data: dict[str, Any], key: str) -> float | None:
    value = data.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value != value:  # NaN
        return None
    return float(value)


@dataclass(frozen=True)
class LoadReading:
    cpu_load: float | None  # load average per CPU
    gpu_busy: float | None  # percent
    memory_free: float | None  # share
    memory_total_gb: float | None
    memory_available_gb: float | None


async def _probe_load(url: str, transport: httpx.AsyncBaseTransport | None) -> LoadReading | None:
    """What a host_load.py endpoint reports, or None."""
    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(PROBE_TIMEOUT), follow_redirects=False, transport=transport
        ) as client:
            reply = await client.get(url)
        data = reply.json() if reply.status_code == 200 else None
    except (httpx.HTTPError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    cpus, load1 = _number(data, "cpus"), _number(data, "load1")
    total, available = _number(data, "mem_total"), _number(data, "mem_available")
    gpu = _number(data, "gpu_busy_percent")
    cpu_load = round(load1 / cpus, 3) if cpus and load1 is not None and cpus > 0 else None
    free = round(available / total, 3) if total and available is not None and total > 0 else None
    total_gb = round(total / 1e9, 1) if total and total > 0 else None
    available_gb = (
        round(min(available, total) / 1e9, 1)
        if total and total > 0 and available is not None and available >= 0
        else None
    )
    return LoadReading(
        cpu_load=cpu_load,
        gpu_busy=min(100.0, max(0.0, gpu)) if gpu is not None else None,
        memory_free=free,
        memory_total_gb=total_gb,
        memory_available_gb=available_gb,
    )


async def _probe(
    host: ModelHost, model: str, transport: httpx.AsyncBaseTransport | None
) -> tuple[bool, str | None, bool, bool, int]:
    """(reachable, digest, has_model, warm, other models loaded) from `/api/tags` and `/api/ps`."""
    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(PROBE_TIMEOUT), follow_redirects=False, transport=transport
        ) as client:
            tags, ps = await asyncio.gather(
                client.get(f"{host.url}/api/tags"), client.get(f"{host.url}/api/ps")
            )
    except httpx.HTTPError:
        return False, None, False, False, 0
    if tags.status_code != 200:
        return False, None, False, False, 0

    def rows(reply: httpx.Response) -> list[dict[str, Any]]:
        try:
            data = reply.json().get("models", []) if reply.status_code == 200 else []
        except (ValueError, AttributeError):
            return []
        return [r for r in data if isinstance(r, dict)] if isinstance(data, list) else []

    digest: str | None = None
    has_model = False
    for row in rows(tags):
        if row.get("name") == model or row.get("model") == model:
            has_model = True
            raw = row.get("digest")
            digest = raw[:12] if isinstance(raw, str) and raw else None
    warm = False
    others = 0
    for row in rows(ps):
        if row.get("name") == model or row.get("model") == model:
            warm = True
        else:
            others += 1
    return True, digest, has_model, warm, others


@dataclass
class HostBoard:
    """The configured hosts, the turns this process runs on each, and a short cache of their status."""

    hosts: list[ModelHost]
    load_urls: dict[str, str] = field(default_factory=dict)  # label -> host_load.py address
    running: dict[str, int] = field(default_factory=dict)
    durations: dict[str, deque[float]] = field(
        default_factory=dict
    )  # label -> recent reply seconds
    gen_speeds: dict[str, deque[float]] = field(default_factory=dict)  # label -> tokens/s per call
    prompt_speeds: dict[str, deque[float]] = field(default_factory=dict)
    _cache: tuple[float, str, list[HostStatus]] | None = None

    @property
    def several(self) -> bool:
        return len(self.hosts) > 1

    def get(self, label: str) -> ModelHost | None:
        return next((h for h in self.hosts if h.label == label), None)

    @contextmanager
    def turn(self, label: str) -> Iterator[None]:
        """Count a running chat turn on a host (released however the turn ends) and remember how long it took."""
        self.running[label] = self.running.get(label, 0) + 1
        self._cache = None
        started = time.monotonic()
        try:
            yield
        finally:
            self.running[label] = max(0, self.running.get(label, 1) - 1)
            self.durations.setdefault(label, deque(maxlen=RECENT_REPLIES)).append(
                time.monotonic() - started
            )
            self._cache = None

    def record_speeds(
        self, label: str, gen: list[float | None], prompt: list[float | None]
    ) -> None:
        """Remember the speeds a host measured for a turn's model calls (numbers only)."""
        for store, values in ((self.gen_speeds, gen), (self.prompt_speeds, prompt)):
            kept = [v for v in values if v is not None and v > 0 and v == v]  # drop NaN and zero
            if kept:
                store.setdefault(label, deque(maxlen=RECENT_CALLS)).extend(kept)
        self._cache = None

    def speeds(self, label: str) -> tuple[float | None, float | None, int]:
        """(median generation tokens/s, median prompt tokens/s, calls the first is over)."""
        gen = self.gen_speeds.get(label)
        prompt = self.prompt_speeds.get(label)
        return (
            round(statistics.median(gen), 1) if gen else None,
            round(statistics.median(prompt), 1) if prompt else None,
            len(gen) if gen else 0,
        )

    def recent(self, label: str) -> tuple[float | None, int]:
        """(median seconds, count) of the last RECENT_REPLIES replies this API ran on a host."""
        seen = self.durations.get(label)
        if not seen:
            return None, 0
        return round(statistics.median(seen), 1), len(seen)

    async def status(
        self, model: str, transport: httpx.AsyncBaseTransport | None = None, *, fresh: bool = False
    ) -> list[HostStatus]:
        now = time.monotonic()
        if (
            not fresh
            and self._cache
            and self._cache[1] == model
            and now - self._cache[0] < STATUS_TTL
        ):
            # the running counts change without a probe; keep them current
            return [_judge(self._live(s)) for s in self._cache[2]]
        probes, loads = await asyncio.gather(
            asyncio.gather(*(_probe(h, model, transport) for h in self.hosts)),
            asyncio.gather(*(self._load(h.label, transport) for h in self.hosts)),
        )
        found: list[HostStatus] = []
        for index, (host, (reachable, digest, has_model, warm, others), load) in enumerate(
            zip(self.hosts, probes, loads, strict=True)
        ):
            found.append(
                HostStatus(
                    label=host.label,
                    default=index == 0,
                    reachable=reachable,
                    has_model=has_model,
                    digest=digest,
                    warm=warm,
                    other_models_loaded=others,
                    load_reported=load is not None,
                    cpu_load=load.cpu_load if load else None,
                    gpu_busy=load.gpu_busy if load else None,
                    memory_free=load.memory_free if load else None,
                    memory_total_gb=load.memory_total_gb if load else None,
                    memory_available_gb=load.memory_available_gb if load else None,
                )
            )
        reference = found[0].digest if found else None
        for item in found:
            if item.digest and reference:
                item.same_model = item.digest == reference
        found = [_judge(self._live(s)) for s in found]
        self._cache = (now, model, found)
        return found

    def _live(self, status: HostStatus) -> HostStatus:
        """What changes without a probe: the turns running there and the recent reply times."""
        status.running_turns = self.running.get(status.label, 0)
        status.recent_reply_seconds, status.recent_replies = self.recent(status.label)
        status.gen_tokens_per_s, status.prompt_tokens_per_s, status.speed_calls = self.speeds(
            status.label
        )
        return status

    async def _load(
        self, label: str, transport: httpx.AsyncBaseTransport | None
    ) -> LoadReading | None:
        url = self.load_urls.get(label)
        return await _probe_load(url, transport) if url else None

    async def choose_auto(
        self,
        model: str,
        transport: httpx.AsyncBaseTransport | None = None,
        prefer: str | None = None,
    ) -> HostStatus | None:
        """The least busy host that has the same model as the default host; None if none can serve.

        `prefer` is the host that answered the conversation's last turn: it is kept while it can serve and
        is not busy (its model is warm with this conversation), or while no other host is free.
        """
        statuses = await self.status(model, transport)
        usable = [s for s in statuses if s.light != "down" and (s.default or s.same_model is True)]
        if not usable:
            return None
        kept = next((s for s in usable if s.label == prefer), None)
        if kept is not None and (kept.light == "ok" or not any(s.light == "ok" for s in usable)):
            return kept
        order = {"ok": 0, "busy": 1}
        return min(
            usable,
            key=lambda s: (
                order[s.light],
                s.running_turns,
                s.other_models_loaded,
                s.gpu_busy if s.gpu_busy is not None else 0.0,
                s.cpu_load if s.cpu_load is not None else 0.0,
                not s.warm,  # a loaded model answers at once; loading 35B weights takes a minute
                not s.default,
            ),
        )
