"""Several Ollama hosts: the user picks one by label or "auto", sees how busy each is, never an address.

Every host is a mock with a made-up address. Nothing here depends on a real machine.
"""

import json
from collections import deque
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from minerva_api.agent.llm import _usage
from minerva_api.agent.scripted import ScriptedLLM
from minerva_api.llm_hosts import (
    RECENT_CALLS,
    RECENT_REPLIES,
    HostBoard,
    ModelHost,
    parse_hosts,
)
from minerva_api.settings import Settings

from .conftest import build_app, register
from .test_chat import sse

MODEL = "qwen4:35b-a3b"
SAME = "2590105c1e3f" + "0" * 52


class Hosts:
    """Mock Ollama hosts and load endpoints, by host name of the made-up URL."""

    def __init__(self) -> None:
        self.tags: dict[str, list[dict[str, Any]]] = {
            "alpha.test": [{"name": MODEL, "digest": SAME}],
            "beta.test": [{"name": MODEL, "digest": SAME}],
        }
        self.ps: dict[str, list[dict[str, Any]]] = {"alpha.test": [], "beta.test": []}
        self.load: dict[str, dict[str, Any]] = {}
        self.down: set[str] = set()
        self.calls: list[str] = []
        self.transport = httpx.MockTransport(self.handle)

    def handle(self, request: httpx.Request) -> httpx.Response:
        host, path = request.url.host, request.url.path
        self.calls.append(f"{host}{path}")
        if host in self.down:
            raise httpx.ConnectError("down", request=request)
        if path == "/load":
            return httpx.Response(200, json=self.load.get(host, {}))
        if path == "/api/ps":
            return httpx.Response(200, json={"models": self.ps.get(host, [])})
        if path == "/api/show":
            return httpx.Response(200, json={"details": {"parameter_size": "56.4B"}})
        return httpx.Response(200, json={"models": self.tags.get(host, [])})


HOSTS = "alpha=http://alpha.test:11440,beta=http://beta.test:11434"


def client(hosts: Hosts, **over: object) -> TestClient:
    app = build_app(llm_mode="ollama", llm_hosts=HOSTS, llm_model=MODEL, **over)
    app.state.ollama_probe_transport = hosts.transport
    c = TestClient(app)
    c.__enter__()
    stand_in = ScriptedLLM()
    stand_in.provider = "ollama"
    stand_in.name = MODEL
    app.state.local_llm = stand_in
    app.state.llm = stand_in
    register(c)
    return c


def host_rows(c: TestClient) -> dict[str, dict[str, Any]]:
    rows = c.get("/v1/chat/status").json()["providers"]["ollama"]["hosts"]
    return {r["label"]: r for r in rows}


def reply_info(c: TestClient, host: str | None) -> dict[str, Any]:
    cid = str(c.post("/v1/chat/conversations", json={}).json()["id"])
    provider = {"kind": "ollama", **({"host": host} if host else {})}
    events = sse(c, cid, "hello", provider=provider)
    return next(d for e, d in events if e == "message")["model_info"]


# --- configuration -------------------------------------------------------------------------------


def test_hosts_are_read_in_order_and_the_first_is_the_default() -> None:
    hosts = parse_hosts(" a=http://h1:1/ , b-2=https://h2 ")
    assert hosts == [ModelHost("a", "http://h1:1"), ModelHost("b-2", "https://h2")]
    settings = Settings(llm_mode="ollama", llm_hosts=HOSTS, llm_model=MODEL)
    assert settings.llm_base_url == "http://alpha.test:11440"
    assert [h.label for h in settings.model_hosts] == ["alpha", "beta"]


def test_a_single_base_url_is_one_unnamed_host_as_before() -> None:
    settings = Settings(llm_mode="ollama", llm_base_url="http://one.test", llm_model=MODEL)
    assert [h.label for h in settings.model_hosts] == ["default"]


@pytest.mark.parametrize(
    "text",
    [
        "Alpha=http://h",  # upper case
        "a=ftp://h",
        "a=h:11434",  # no scheme
        "a=http://h,a=http://g",
        "nolabel",
        "a b=http://h",
    ],
)
def test_a_bad_host_list_is_refused_without_repeating_the_address(text: str) -> None:
    with pytest.raises(ValueError) as error:
        parse_hosts(text)
    assert "h:11434" not in str(error.value) and "//h" not in str(error.value)


def test_a_load_endpoint_must_belong_to_a_listed_host() -> None:
    with pytest.raises(ValueError):
        Settings(llm_hosts=HOSTS, llm_host_load="gamma=http://gamma.test/load")


# --- the light -----------------------------------------------------------------------------------


@pytest.mark.anyio
async def test_the_light_follows_what_the_hosts_report() -> None:
    hosts = Hosts()
    board = HostBoard(parse_hosts(HOSTS))
    statuses = {s.label: s for s in await board.status(MODEL, hosts.transport)}
    assert statuses["alpha"].light == "ok" and statuses["alpha"].same_model is True
    assert "load not reported" in statuses["alpha"].reason

    hosts.ps["alpha.test"] = [{"name": MODEL}, {"name": "qwen3:30b"}]
    hosts.down.add("beta.test")
    statuses = {s.label: s for s in await board.status(MODEL, hosts.transport, fresh=True)}
    assert statuses["alpha"].light == "busy" and statuses["alpha"].warm
    assert statuses["alpha"].other_models_loaded == 1
    assert statuses["beta"].light == "down" and statuses["beta"].reason == "not reachable"


@pytest.mark.anyio
async def test_a_host_without_the_model_or_with_other_weights_is_marked() -> None:
    hosts = Hosts()
    hosts.tags["beta.test"] = [{"name": "gemma4:26b", "digest": SAME}]
    board = HostBoard(parse_hosts(HOSTS))
    beta = (await board.status(MODEL, hosts.transport))[1]
    assert beta.light == "down" and not beta.has_model

    hosts.tags["beta.test"] = [{"name": MODEL, "digest": "ffffffffffff" + "0" * 52}]
    beta = (await board.status(MODEL, hosts.transport, fresh=True))[1]
    assert beta.same_model is False and beta.light == "ok"
    best = await board.choose_auto(MODEL, hosts.transport)
    assert best is not None and best.label == "alpha"  # never other weights, however free


@pytest.mark.anyio
async def test_a_load_endpoint_makes_a_busy_machine_amber() -> None:
    hosts = Hosts()
    hosts.load["alpha.test"] = {"cpus": 32, "load1": 24.0, "mem_total": 100, "mem_available": 50}
    hosts.load["beta.test"] = {"cpus": 32, "load1": 2.0, "mem_total": 100, "mem_available": 80}
    board = HostBoard(
        parse_hosts(HOSTS), {"alpha": "http://alpha.test/load", "beta": "http://beta.test/load"}
    )
    alpha, beta = await board.status(MODEL, hosts.transport)
    assert alpha.light == "busy" and alpha.cpu_load == 0.75 and alpha.reason == "CPU load 75%"
    assert beta.light == "ok" and beta.load_reported and beta.memory_free == 0.8
    best = await board.choose_auto(MODEL, hosts.transport)
    assert best is not None and best.label == "beta"

    hosts.load["beta.test"] = {"cpus": 32, "load1": 1.0, "gpu_busy_percent": 90}
    beta = (await board.status(MODEL, hosts.transport, fresh=True))[1]
    assert beta.light == "busy" and beta.reason == "GPU 90% busy"


@pytest.mark.anyio
async def test_a_broken_load_answer_is_not_reported_never_guessed() -> None:
    hosts = Hosts()
    hosts.load["alpha.test"] = {"cpus": 0, "load1": "high", "gpu_busy_percent": True}
    board = HostBoard(parse_hosts(HOSTS), {"alpha": "http://alpha.test/load"})
    alpha = (await board.status(MODEL, hosts.transport))[0]
    assert alpha.cpu_load is None and alpha.gpu_busy is None and alpha.light == "ok"


@pytest.mark.anyio
async def test_auto_prefers_a_free_warm_host_and_counts_running_turns() -> None:
    hosts = Hosts()
    hosts.ps["beta.test"] = [{"name": MODEL}]  # loaded: answers without a minute of loading
    board = HostBoard(parse_hosts(HOSTS))
    best = await board.choose_auto(MODEL, hosts.transport)
    assert best is not None and best.label == "beta"
    with board.turn("beta"):
        best = await board.choose_auto(MODEL, hosts.transport)
        assert best is not None and best.label == "alpha"
        assert (await board.status(MODEL, hosts.transport))[1].light == "busy"
    assert board.running["beta"] == 0


@pytest.mark.anyio
async def test_auto_has_no_choice_when_every_host_is_down() -> None:
    hosts = Hosts()
    hosts.down |= {"alpha.test", "beta.test"}
    board = HostBoard(parse_hosts(HOSTS))
    assert await board.choose_auto(MODEL, hosts.transport) is None


@pytest.mark.anyio
async def test_auto_keeps_the_conversation_on_its_host_unless_that_host_is_busy() -> None:
    hosts = Hosts()
    hosts.ps["alpha.test"] = [{"name": MODEL}]  # alpha is warm: a fresh choice would take it
    board = HostBoard(parse_hosts(HOSTS))
    kept = await board.choose_auto(MODEL, hosts.transport, prefer="beta")
    assert kept is not None and kept.label == "beta"
    with board.turn("beta"):  # busy and alpha is free: move
        moved = await board.choose_auto(MODEL, hosts.transport, prefer="beta")
        assert moved is not None and moved.label == "alpha"
        with board.turn("alpha"):  # nothing free: stay where the conversation is
            stay = await board.choose_auto(MODEL, hosts.transport, prefer="beta")
            assert stay is not None and stay.label == "beta"
    hosts.down.add("beta.test")
    board._cache = None
    gone = await board.choose_auto(MODEL, hosts.transport, prefer="beta")
    assert gone is not None and gone.label == "alpha"  # a host that is down is never kept
    nowhere = await board.choose_auto(MODEL, hosts.transport, prefer="gamma")
    assert nowhere is not None and nowhere.label == "alpha"  # an unknown label is ignored


@pytest.mark.anyio
async def test_the_status_reports_memory_in_gb_and_recent_reply_times(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hosts = Hosts()
    hosts.load["alpha.test"] = {
        "cpus": 32,
        "load1": 3.2,
        "mem_total": 64e9,
        "mem_available": 56.04e9,
    }
    board = HostBoard(parse_hosts(HOSTS), {"alpha": "http://alpha.test/load"})
    clock = iter([0.0, 100.0, 200.0, 230.0, 300.0, 380.0])
    monkeypatch.setattr("minerva_api.llm_hosts.time.monotonic", lambda: next(clock, 1000.0))
    for _ in range(3):
        with board.turn("alpha"):  # turns of 100 s, 30 s and 80 s
            pass
    alpha, beta = await board.status(MODEL, hosts.transport)
    assert alpha.memory_total_gb == 64.0 and alpha.memory_available_gb == 56.0
    assert alpha.cpu_load == 0.1 and alpha.light == "ok"
    assert alpha.recent_reply_seconds == 80.0 and alpha.recent_replies == 3  # the median
    assert beta.recent_reply_seconds is None and beta.recent_replies == 0
    assert beta.memory_total_gb is None and not beta.load_reported
    public = alpha.public()
    assert public["recent_reply_seconds"] == 80.0 and public["memory_available_gb"] == 56.0


@pytest.mark.anyio
async def test_recent_reply_times_keep_only_the_last_ten_and_bypass_the_cache() -> None:
    hosts = Hosts()
    board = HostBoard(parse_hosts(HOSTS))
    first = (await board.status(MODEL, hosts.transport))[0]
    assert first.recent_replies == 0
    for seconds in [500.0] * 5 + [10.0] * 10:
        board.durations.setdefault("alpha", deque(maxlen=RECENT_REPLIES)).append(seconds)
    again = (await board.status(MODEL, hosts.transport))[0]  # served from the cache
    assert again.recent_replies == 10 and again.recent_reply_seconds == 10.0


@pytest.mark.anyio
async def test_a_load_answer_with_impossible_memory_reports_no_gb() -> None:
    hosts = Hosts()
    hosts.load["alpha.test"] = {"cpus": 4, "load1": 1.0, "mem_total": 0, "mem_available": -5}
    board = HostBoard(parse_hosts(HOSTS), {"alpha": "http://alpha.test/load"})
    alpha = (await board.status(MODEL, hosts.transport))[0]
    assert alpha.memory_total_gb is None and alpha.memory_available_gb is None


@pytest.mark.anyio
async def test_the_status_reports_the_hosts_own_token_speeds_as_medians() -> None:
    hosts = Hosts()
    board = HostBoard(parse_hosts(HOSTS))
    board.record_speeds("alpha", [30.0, None, 34.0, 29.0], [480.0, 650.0])
    board.record_speeds("alpha", [float("nan"), 0.0], [None])  # unusable values are dropped
    alpha, beta = await board.status(MODEL, hosts.transport)
    assert alpha.gen_tokens_per_s == 30.0 and alpha.speed_calls == 3
    assert alpha.prompt_tokens_per_s == 565.0
    assert beta.gen_tokens_per_s is None and beta.speed_calls == 0
    for _ in range(RECENT_CALLS):
        board.record_speeds("alpha", [10.0], [])
    again = (await board.status(MODEL, hosts.transport))[0]
    assert again.gen_tokens_per_s == 10.0 and again.speed_calls == RECENT_CALLS
    assert again.public()["gen_tokens_per_s"] == 10.0


def test_ollama_speeds_come_from_its_own_counters() -> None:
    usage = _usage(
        {
            "done": True,
            "done_reason": "stop",
            "prompt_eval_count": 1000,
            "prompt_eval_duration": 2_000_000_000,
            "eval_count": 300,
            "eval_duration": 10_000_000_000,
        }
    )
    assert usage is not None
    assert usage.gen_tokens_per_s == 30.0 and usage.prompt_tokens_per_s == 500.0
    tiny = _usage(
        {"done": True, "prompt_eval_count": 3, "prompt_eval_duration": 1000, "eval_count": 50}
    )
    assert tiny is not None
    assert tiny.prompt_tokens_per_s is None  # a cached prompt says nothing about speed
    assert tiny.gen_tokens_per_s is None  # no duration reported


# --- the API -------------------------------------------------------------------------------------


def test_status_lists_hosts_by_label_and_never_an_address() -> None:
    hosts = Hosts()
    c = client(hosts)
    body = c.get("/v1/chat/status").json()
    rows = host_rows(c)
    assert list(rows) == ["alpha", "beta"] and rows["alpha"]["default"] is True
    assert rows["beta"]["same_model"] is True and rows["beta"]["light"] == "ok"
    text = json.dumps(body)
    assert "alpha.test" not in text and "beta.test" not in text and "11440" not in text


def test_the_host_list_is_for_signed_in_users_only() -> None:
    app = build_app(llm_mode="ollama", llm_hosts=HOSTS, llm_model=MODEL)
    app.state.ollama_probe_transport = Hosts().transport
    with TestClient(app) as anonymous:
        assert "hosts" not in anonymous.get("/v1/chat/status").json()["providers"]["ollama"]


def test_one_host_shows_no_host_list() -> None:
    app = build_app(llm_mode="ollama", llm_base_url="http://one.test", llm_model=MODEL)
    app.state.ollama_probe_transport = Hosts().transport
    with TestClient(app) as c:
        assert "hosts" not in c.get("/v1/chat/status").json()["providers"]["ollama"]


def test_a_reply_names_the_host_that_answered_and_asks_that_host_who_it_is() -> None:
    hosts = Hosts()
    c = client(hosts)
    hosts.calls.clear()
    info = reply_info(c, "beta")
    assert info["host"] == "beta" and info["known"] is True
    assert any(call.startswith("beta.test/api/show") for call in hosts.calls)
    assert not any(call.startswith("alpha.test/api/show") for call in hosts.calls)
    assert reply_info(c, None)["host"] == "alpha"  # no choice: the default host


def test_auto_sends_the_turn_to_the_free_host() -> None:
    hosts = Hosts()
    hosts.ps["alpha.test"] = [{"name": MODEL}, {"name": "qwen3:30b"}]  # someone else is on alpha
    c = client(hosts)
    assert reply_info(c, "auto")["host"] == "beta"


def test_auto_keeps_a_conversation_on_the_host_of_its_last_reply() -> None:
    hosts = Hosts()
    hosts.ps["alpha.test"] = [
        {"name": MODEL},
        {"name": "qwen3:30b"},
    ]  # alpha busy: first turn on beta
    c = client(hosts)
    cid = str(c.post("/v1/chat/conversations", json={}).json()["id"])
    auto = {"kind": "ollama", "host": "auto"}

    def host_of_turn() -> str:
        events = sse(c, cid, "hello", provider=auto)
        return str(next(d for e, d in events if e == "message")["model_info"]["host"])

    assert host_of_turn() == "beta"
    hosts.ps["alpha.test"] = [{"name": MODEL}]  # alpha now free and warm
    c.app.state.hosts._cache = None  # type: ignore[attr-defined]
    assert host_of_turn() == "beta"  # the conversation stays where it started
    fresh = reply_info(c, "auto")  # a new conversation takes the warm host
    assert fresh["host"] == "alpha"


def test_an_unknown_host_or_one_without_the_model_is_refused() -> None:
    hosts = Hosts()
    c = client(hosts)
    cid = str(c.post("/v1/chat/conversations", json={}).json()["id"])
    reply = c.post(
        f"/v1/chat/conversations/{cid}/messages",
        json={"content": "hi", "provider": {"kind": "ollama", "host": "gamma"}},
    )
    assert reply.status_code == 422 and "not configured" in reply.text
    hosts.tags["beta.test"] = []
    reply = c.post(
        f"/v1/chat/conversations/{cid}/messages",
        json={"content": "hi", "provider": {"kind": "ollama", "host": "beta"}},
    )
    assert reply.status_code == 422 and "not installed on beta" in reply.text
    bad = c.post(
        f"/v1/chat/conversations/{cid}/messages",
        json={"content": "hi", "provider": {"kind": "ollama", "host": "http://evil"}},
    )
    assert bad.status_code == 422  # a host is a label, never an address
