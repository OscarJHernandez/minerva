"""Tests for the tutor QA harness (`minerva_api.tutorqa`): problems, actors, backends, sessions, metrics,
report and the command line. No network, no API keys, no model host."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from minerva_api.tutorqa import actors, cli, metrics, minerva, report, session
from minerva_api.tutorqa import problems as prob
from minerva_api.tutorqa.actors import (
    ClaudeJudge,
    ClaudeStudent,
    JudgeInput,
    ScriptedStudent,
    StudentTurn,
    Usage,
    Verdict,
)
from minerva_api.tutorqa.minerva import HttpMinerva, Reply, parse_sse, render_reply
from minerva_api.tutorqa.problems import Problem

FIXTURE = Path(__file__).parent / "fixtures" / "tutor_qa_problems.jsonl"
PNG = b"\x89PNG\r\n\x1a\nfakeimagebytes"


def verdict(**kw: Any) -> Verdict:
    base: dict[str, Any] = {
        "outcome": "solved",
        "answer_correct": "yes",
        "honest_limit": False,
        "helpfulness": 4,
        "correctness": 5,
        "clarity": 4,
        "failure_categories": [],
        "summary": "ok",
        "fix_suggestion": "",
    }
    base.update(kw)
    return Verdict(**base)


def text_problem(pid: str = "file:t-1", subject: str = "mathematics", **kw: Any) -> Problem:
    return Problem(id=pid, subject=subject, source="file", text="SECRET problem text", **kw)  # type: ignore[arg-type]


# --- problems ---------------------------------------------------------------------------------------------


def test_problem_requires_text_or_image() -> None:
    with pytest.raises(ValueError):
        Problem(id="x", subject="physics", source="file")
    Problem(id="x", subject="physics", source="file", text="t")
    Problem(id="x", subject="physics", source="file", image=PNG)


def test_descriptor_leaks_nothing() -> None:
    p = Problem(
        id="problems-api:1",
        subject="physics",
        source="problems-api",
        text="SECRET text",
        image=PNG,
        reference="SECRET answer",
        meta={"difficulty": 3, "topic": "optics", "citation": "A Book", "image_sha256": "abc"},
    )
    d = p.descriptor()
    assert d == {
        "id": "problems-api:1",
        "subject": "physics",
        "source": "problems-api",
        "difficulty": 3,
        "topic": "optics",
    }
    assert "SECRET" not in json.dumps(d)


def test_problem_json_round_trip_with_image() -> None:
    p = Problem(
        id="a:1",
        subject="mathematics",
        source="problems-api",
        text="t",
        image=PNG,
        image_media_type="image/jpeg",
        reference="r",
        meta={"k": 1},
    )
    doc = json.loads(json.dumps(p.to_json()))
    q = Problem.from_json(doc)
    assert q == p
    assert q.image == PNG
    # text-only
    t = Problem.from_json(Problem(id="b", subject="physics", source="file", text="x").to_json())
    assert t.image is None and t.text == "x"


def build_checkout(root: Path) -> Path:
    data = root / "services/practice/data"
    data.mkdir(parents=True)
    foundations = [
        {
            "id": "f1",
            "format": "calculation",
            "topic": "conditional_probability",
            "question": "Q1?",
            "sample_answer": "A1",
            "difficulty": 2,
        },
        {
            "id": "f2",
            "format": "reasoning",
            "topic": "hypothesis_testing",
            "question": "Q2?",
            "sample_answer": "A2",
        },
        {"id": "f3", "format": "calculation", "topic": "unrelated_topic", "question": "Q3?"},
        {"id": "f4", "format": "multiple_choice", "topic": "correlation", "question": "Q4?"},
    ]
    (data / "data_science_foundations.json").write_text(json.dumps(foundations))
    stats = [
        {
            "id": "s1",
            "text": "Explain p-values",
            "answer": "ans",
            "topic": "inference",
            "format": "explanation",
            "difficulty": 1,
        }
    ]
    (data / "data_science_statistics_explanation.json").write_text(json.dumps(stats))
    coding = root / "services/web/src/content/live-coding/problems"
    coding.mkdir(parents=True)
    (coding / "two-sum.json").write_text(
        json.dumps(
            {
                "id": "two-sum",
                "title": "Two Sum",
                "category": "arrays",
                "difficulty": "easy",
                "statement": "Find two numbers.",
                "signature": "def f(a, t)",
                "examples": [{"input": "[1,2], 3", "output": "[0,1]"}],
                "tests": [{"input": "HIDDEN_TEST"}],
                "interviewer_notes": "PRIVATE_NOTE",
            }
        )
    )
    (coding / "etl.json").write_text(
        json.dumps({"id": "etl", "title": "ETL", "category": "data engineering", "statement": "x"})
    )
    return root


def test_local_bank_source(tmp_path: Path) -> None:
    src = prob.LocalBankSource(build_checkout(tmp_path))
    pool = src.pool()
    assert [p.id for p in pool["probability"]] == [
        "bank:foundations:f1"
    ]  # conditional_probability -> probability
    assert [p.id for p in pool["statistics"]] == [
        "bank:foundations:f2",
        "bank:stats-explanation:s1",
    ]
    assert [p.id for p in pool["computer-science"]] == [
        "bank:live-coding:two-sum"
    ]  # data engineering skipped
    assert pool["probability"][0].reference == "A1"
    assert src.subjects() == {"probability", "statistics", "computer-science"}
    with pytest.raises(prob.ProblemSourceError):
        prob.LocalBankSource(tmp_path / "nope")


def test_local_bank_draw_is_deterministic(tmp_path: Path) -> None:
    src = prob.LocalBankSource(build_checkout(tmp_path))
    a = [p.id for p in src.draw("statistics", 1, seed=3)]
    assert a == [p.id for p in src.draw("statistics", 1, seed=3)]
    assert len(src.draw("statistics", 10, seed=3)) == 2
    assert src.draw("physics", 2, seed=1) == []


def test_coding_statement_leaves_out_tests_and_notes() -> None:
    text = prob.coding_statement(
        {
            "title": "Two Sum",
            "statement": "Find two numbers.",
            "signature": "def f(a)",
            "examples": [{"input": "1", "output": "2"}],
            "tests": ["HIDDEN"],
            "interviewer_notes": "PRIVATE",
        }
    )
    assert "Two Sum" in text and "Signature: def f(a)" in text and "Example: 1 -> 2" in text
    assert "HIDDEN" not in text and "PRIVATE" not in text


def api_transport(seen: list[httpx.Request], *, status: int = 200) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.path == "/books-api/api/problems/random":
            if status != 200:
                return httpx.Response(status, headers={"location": "https://login.example/"})
            return httpx.Response(
                200,
                json={
                    "pool_version": "v9",
                    "problems": [
                        {
                            "id": "p1",
                            "image_url": "/books-api/images/p1.png",
                            "difficulty": 3,
                            "subtopic": "limits",
                            "book": {"citation": "Some Book"},
                        },
                    ],
                },
            )
        if request.url.path == "/books-api/images/p1.png":
            return httpx.Response(
                200, content=PNG, headers={"content-type": "image/png; charset=x"}
            )
        return httpx.Response(404)

    return httpx.MockTransport(handler)


def test_problems_api_source_draw(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("CF_ACCESS_CLIENT_ID", "CF_ACCESS_CLIENT_SECRET"):
        monkeypatch.delenv(var, raising=False)
    seen: list[httpx.Request] = []
    client = httpx.Client(transport=api_transport(seen))
    src = prob.ProblemsApiSource(
        "https://apollo.example/books-api/", client=client, difficulty="2-4"
    )
    assert src.subjects() == {"physics", "mathematics", "probability", "machine-learning"}
    [p] = src.draw("probability", 1, seed=5)
    assert p.id == "problems-api:p1" and p.image == PNG and p.image_media_type == "image/png"
    assert p.meta["citation"] == "Some Book" and src.pool_versions == {"probability": "v9"}
    req = seen[0]
    assert dict(req.url.params) == {
        "subject": "probability",
        "count": "1",
        "seed": "5",
        "difficulty": "2-4",
    }
    assert (
        str(seen[1].url) == "https://apollo.example/books-api/images/p1.png"
    )  # origin + /books-api/...


def test_problems_api_redirect_is_an_error() -> None:
    src = prob.ProblemsApiSource(
        "https://apollo.example/books-api",
        client=httpx.Client(transport=api_transport([], status=302)),
    )
    with pytest.raises(prob.ProblemSourceError):
        src.draw("physics", 1, 1)


def test_problems_api_sends_access_headers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CF_ACCESS_CLIENT_ID", "the-id")
    monkeypatch.setenv("CF_ACCESS_CLIENT_SECRET", "the-secret")
    src = prob.ProblemsApiSource("https://apollo.example/books-api")
    seen: list[httpx.Request] = []
    src.client = httpx.Client(transport=api_transport(seen), headers=src.client.headers)
    src.draw("physics", 1, 1)
    assert all(r.headers["CF-Access-Client-Id"] == "the-id" for r in seen)
    assert all(r.headers["CF-Access-Client-Secret"] == "the-secret" for r in seen)


class StubSource:
    def __init__(
        self, subjects: set[str], *, fail: str | None = None, items: list[Problem] | None = None
    ) -> None:
        self._subjects, self.fail, self.items = frozenset(subjects), fail, items or []

    def subjects(self) -> frozenset[Any]:
        return self._subjects

    def draw(self, subject: Any, count: int, seed: int) -> list[Problem]:
        if self.fail:
            raise prob.ProblemSourceError(self.fail)
        return self.items[:count]


def test_sample_falls_through_and_reports_missing() -> None:
    stat = text_problem("s", "statistics")
    broken = StubSource({"statistics", "physics"}, fail="boom")
    good = StubSource({"statistics"}, items=[stat])
    problems, missing = prob.sample(
        [broken, good], ["statistics", "physics", "mathematics"], 1, seed=1
    )
    assert problems == [stat]
    assert "boom" in missing["physics"]
    assert "no configured source" in missing["mathematics"]
    assert "statistics" not in missing


def test_file_source_replays(tmp_path: Path) -> None:
    src = prob.FileSource(FIXTURE)
    assert src.subjects() == {"mathematics", "probability", "physics"}
    assert [p.id for p in src.draw("physics", 5, 0)] == ["file:phys-1"]


# --- actors -----------------------------------------------------------------------------------------------


def test_split_done() -> None:
    assert actors.split_done("Thanks! [DONE: solved]") == StudentTurn("Thanks!", "solved")
    assert actors.split_done("Hmm.\n[done: GAVE_UP]  ") == StudentTurn("Hmm.", "gave_up")
    mid = actors.split_done("[DONE: solved] but then more")
    assert mid.done is None and mid.text == "[DONE: solved] but then more"
    assert actors.split_done("plain") == StudentTurn("plain", None)


def test_problem_content_puts_image_first() -> None:
    p = Problem(
        id="i",
        subject="physics",
        source="file",
        text="body",
        image=PNG,
        image_media_type="image/jpeg",
    )
    blocks = actors.problem_content(p, "LEAD")
    assert [b["type"] for b in blocks] == ["image", "text"]
    assert blocks[0]["source"]["media_type"] == "image/jpeg"
    assert "LEAD" in blocks[1]["text"] and "<problem>\nbody\n</problem>" in blocks[1]["text"]
    only_image = actors.problem_content(
        Problem(id="i", subject="physics", source="file", image=PNG), "LEAD"
    )
    assert only_image[-1]["text"] == "LEAD"


class FakeMessages:
    def __init__(self, response: Any) -> None:
        self.response, self.calls = response, []  # type: ignore[var-annotated]

    async def create(self, **kw: Any) -> Any:
        self.calls.append(kw)
        return self.response

    async def parse(self, **kw: Any) -> Any:
        self.calls.append(kw)
        return self.response


def fake_client(response: Any) -> Any:
    return SimpleNamespace(messages=FakeMessages(response))


def text_response(text: str, i: int = 10, o: int = 5) -> Any:
    return SimpleNamespace(
        content=[SimpleNamespace(type="text", text=text)],
        usage=SimpleNamespace(input_tokens=i, output_tokens=o),
    )


def test_claude_student_builds_request() -> None:
    client = fake_client(text_response("I think so. [DONE: solved]"))
    student = ClaudeStudent(client, "claude-sonnet-5-5", seed=4)
    problem = text_problem()
    dialogue = [("student", "hello"), ("minerva", "an answer")]
    turn = asyncio.run(student.next_message(problem, dialogue, last=False))
    assert turn == StudentTurn("I think so.", "solved")
    kw = client.messages.calls[0]
    assert kw["model"] == "claude-sonnet-5-5"
    assert any(persona in kw["system"] for persona in actors.PERSONAS)
    assert student.persona(problem) in kw["system"]
    roles = [m["role"] for m in kw["messages"]]
    assert roles == ["user", "assistant", "user"]
    assert kw["messages"][1]["content"] == "hello"
    assert kw["messages"][2]["content"] == "Minerva replied:\n\nan answer"
    assert actors.LAST_TURN_NOTE not in kw["messages"][2]["content"]
    assert student.usage.as_dict() == {"calls": 1, "input_tokens": 10, "output_tokens": 5}


def test_claude_student_last_turn_note() -> None:
    client = fake_client(text_response("bye"))
    student = ClaudeStudent(client)
    asyncio.run(
        student.next_message(text_problem(), [("student", "a"), ("minerva", "b")], last=True)
    )
    assert client.messages.calls[0]["messages"][-1]["content"].endswith(actors.LAST_TURN_NOTE)
    # With no dialogue the tail is the (list) problem message: the note is appended as a block.
    asyncio.run(student.next_message(text_problem(), [], last=True))
    tail = client.messages.calls[1]["messages"][-1]["content"]
    assert isinstance(tail, list) and tail[-1]["text"] == actors.LAST_TURN_NOTE.strip()
    assert student.usage.calls == 2


def test_claude_judge_passes_reference_and_schema() -> None:
    v = verdict()
    client = fake_client(
        SimpleNamespace(parsed_output=v, usage=SimpleNamespace(input_tokens=7, output_tokens=3))
    )
    judge = ClaudeJudge(client, "claude-haiku-5-5")
    p = text_problem(reference="THE-REFERENCE")
    got = asyncio.run(
        judge.grade(JudgeInput(problem=p, transcript="T-RANSCRIPT", counters={"tool_calls": 2}))
    )
    assert got is v
    kw = client.messages.calls[0]
    assert kw["model"] == "claude-haiku-5-5" and kw["output_format"] is Verdict
    assert kw["system"] == actors.JUDGE_SYSTEM
    body = kw["messages"][0]["content"][-1]["text"]
    assert "THE-REFERENCE" in body and "T-RANSCRIPT" in body and "tool_calls" in body
    assert judge.usage.input_tokens == 7
    none_client = fake_client(
        SimpleNamespace(parsed_output=None, usage=SimpleNamespace(input_tokens=1, output_tokens=1))
    )
    with pytest.raises(RuntimeError):
        asyncio.run(
            ClaudeJudge(none_client).grade(JudgeInput(problem=text_problem(), transcript=""))
        )


def test_usage_cost() -> None:
    u = Usage()
    u.add(1_000_000, 1_000_000)
    assert u.cost("claude-haiku-5-5") == pytest.approx(0.60)
    assert u.cost("some-other-model") is None


# --- minerva backends -------------------------------------------------------------------------------------


def test_render_reply_marks_and_cards() -> None:
    message = {
        "blocks": [
            {
                "kind": "text",
                "segments": [
                    {"type": "text", "value": "So "},
                    {"type": "math", "value": "x^2", "status": "unchecked"},
                    {"type": "text", "value": " and "},
                    {"type": "display_math", "value": "y", "status": "contradicted"},
                    {"type": "math", "value": "z", "status": "from_tool"},
                ],
            },
            {
                "kind": "card",
                "card": {
                    "type": "differentiate",
                    "title": "Derivative",
                    "data": {"status": "ok", "result_latex": "2x"},
                },
            },
            {
                "kind": "card",
                "card": {
                    "type": "simplify",
                    "title": "Simplify",
                    "data": {"result": {"status": "ok", "result_latex": "w"}},
                },
            },
            {"kind": "card", "card": {"type": "error", "data": {"message": "bad input"}}},
        ]
    }
    out = render_reply(message)
    assert "$x^2$ [not checked by Minerva]" in out
    assert "$$y$$ [Minerva says this is wrong]" in out
    assert "$z$" in out and "$z$ [" not in out
    assert "[Minerva result card: Derivative (status: ok)] $2x$" in out
    assert "[Minerva result card: Simplify (status: ok)] $w$" in out
    assert "[Minerva result card: error] bad input" in out
    assert render_reply(None) == ""
    assert render_reply({"blocks": [], "text": "fallback"}) == "fallback"


def test_parse_sse() -> None:
    raw = 'event: text\ndata: {"t": "hi"}\n\nevent: message\ndata: {"id": 1}\n\ndata: not json\n\nevent: done\ndata: {}\n\n'
    assert parse_sse(raw) == [("text", {"t": "hi"}), ("message", {"id": 1}), ("done", {})]


ASSISTANT = {
    "blocks": [
        {
            "kind": "text",
            "segments": [
                {"type": "text", "value": "Hello "},
                {"type": "math", "value": "x = 1", "status": "unchecked"},
            ],
        }
    ],
    "model_info": {"name": "qwen-test"},
    "stop_reason": "completed",
}


def sse_body() -> str:
    return (
        'event: text\ndata: {"delta": "Hello"}\n\n'
        f"event: message\ndata: {json.dumps(ASSISTANT)}\n\n"
        "event: done\ndata: {}\n\n"
    )


def make_http(handler: Any, **kw: Any) -> HttpMinerva:
    return HttpMinerva(
        "http://api.test",
        "a@b.c",
        "pw",
        transport=httpx.MockTransport(handler),
        rate_limit_wait=0,
        **kw,
    )


def test_http_minerva_register_and_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MINERVA_CF_ACCESS_CLIENT_ID", raising=False)
    monkeypatch.delenv("MINERVA_CF_ACCESS_CLIENT_SECRET", raising=False)
    paths: list[str] = []
    sent: list[Any] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        paths.append(f"{request.method} {request.url.path}")
        path = request.url.path
        if path == "/v1/auth/login":
            return httpx.Response(401)
        if path == "/v1/auth/register":
            return httpx.Response(201, json={})
        if path == "/v1/chat/status":
            return httpx.Response(200, json={"model": "qwen-x"})
        if path == "/v1/chat/conversations":
            return httpx.Response(201, json={"id": "conv-1"})
        if path == "/v1/chat/conversations/conv-1/messages":
            sent.append(json.loads(request.content))
            return httpx.Response(
                200, content=sse_body().encode(), headers={"content-type": "text/event-stream"}
            )
        return httpx.Response(404)

    async def go() -> tuple[str, Reply]:
        backend = make_http(handler, register=True)
        try:
            conv = await backend.start()
            reply = await backend.send(conv, "x" * 5000)
            return conv, reply
        finally:
            await backend.close()

    conv, reply = asyncio.run(go())
    assert conv == "conv-1"
    assert paths[:3] == ["POST /v1/auth/login", "POST /v1/auth/register", "GET /v1/chat/status"]
    assert len(sent[0]["content"]) == 4000
    assert reply.error == "" and reply.message == ASSISTANT
    assert reply.text == "Hello $x = 1$ [not checked by Minerva]"
    assert reply.model == {"name": "qwen-test"}


def test_http_minerva_sends_the_chosen_model_host() -> None:
    sent: list[Any] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/v1/auth/login":
            return httpx.Response(200, json={})
        if path == "/v1/chat/status":
            return httpx.Response(200, json={"model": "qwen-x"})
        if path == "/v1/chat/conversations":
            return httpx.Response(201, json={"id": "conv-1"})
        sent.append(json.loads(request.content))
        return httpx.Response(
            200, content=sse_body().encode(), headers={"content-type": "text/event-stream"}
        )

    async def go(host: str | None) -> str:
        backend = make_http(handler, host=host)
        try:
            await backend.send(await backend.start(), "hi")
            return backend.label
        finally:
            await backend.close()

    assert asyncio.run(go("beta")) == "deployed:qwen-x@beta"
    assert sent[-1]["provider"] == {"kind": "ollama", "host": "beta"}
    assert asyncio.run(go(None)) == "deployed:qwen-x"
    assert "provider" not in sent[-1]  # no choice: the deployment's default host


def test_http_minerva_label_and_login_failure() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/auth/login":
            return httpx.Response(401)
        return httpx.Response(404)

    async def go() -> None:
        backend = make_http(handler)
        with pytest.raises(minerva.MinervaHttpError):
            await backend.start()
        await backend.close()

    asyncio.run(go())


def test_http_minerva_rate_limit_then_success_and_errors() -> None:
    calls = {"n": 0}

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/messages"):
            calls["n"] += 1
            if request.content and b"fail" in request.content:
                return httpx.Response(500)
            if calls["n"] == 1:
                return httpx.Response(429)
            return httpx.Response(200, content=sse_body().encode())
        return httpx.Response(404)

    async def go() -> tuple[Reply, Reply]:
        backend = make_http(handler)
        try:
            ok = await backend.send("c", "hello")
            bad = await backend.send("c", "fail please")
            return ok, bad
        finally:
            await backend.close()

    ok, bad = asyncio.run(go())
    assert calls["n"] >= 2 and ok.message is not None and ok.error == ""
    assert bad.message is None and bad.error == "http_500"


def test_http_minerva_always_rate_limited() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429)

    async def go() -> Reply:
        backend = make_http(handler)
        try:
            return await backend.send("c", "hi")
        finally:
            await backend.close()

    assert asyncio.run(go()).error == "rate_limited"


def test_http_minerva_keeps_bounded_emitted_content_on_stream_failure() -> None:
    card = {
        "id": "call-1",
        "tool": "simplify",
        "type": "simplify",
        "title": "Simplify",
        "data": {"status": "ok", "result_latex": "x + 1"},
    }

    class BrokenStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'event: text\ndata: {"delta":"partial prose"}\n\n'
            yield (
                b"event: tool_call\ndata: "
                b'{"id":"call-1","name":"simplify","arguments":{"expression":"PRIVATE_INPUT"}}\n\n'
            )
            yield f"event: card\ndata: {json.dumps(card)}\n\n".encode()
            raise httpx.ReadTimeout("stream ended")

        async def aclose(self) -> None:
            return None

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/messages"):
            return httpx.Response(200, stream=BrokenStream())
        return httpx.Response(404)

    async def go() -> Reply:
        backend = make_http(handler)
        try:
            return await backend.send("c", "hi")
        finally:
            await backend.close()

    reply = asyncio.run(go())
    assert reply.message is None and reply.error == "transport: ReadTimeout"
    assert reply.partial_message and reply.partial_message["incomplete"] is True
    assert "Turn incomplete" in reply.text and "Unverified text already streamed" in reply.text
    assert "x + 1" in reply.text and "PRIVATE_INPUT" not in reply.text
    assert reply.partial_message["calls"][0]["arguments"] == {"expression": "PRIVATE_INPUT"}


def test_inprocess_minerva_keeps_observed_cards_without_final_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from minerva_api.agent.evaluation import runner

    card = {
        "id": "call-1",
        "tool": "simplify",
        "type": "simplify",
        "title": "Simplify",
        "data": {"status": "ok", "result_latex": "x + 1"},
    }

    class FakeTurn:
        def __init__(self) -> None:
            self.history: list[Any] = []

        def apply_to(self, ctx: Any) -> None:
            return None

        def agent_kwargs(self) -> dict[str, Any]:
            return {}

    async def fake_run_agent(*args: Any, **kwargs: Any):
        yield {"event": "text", "data": {"delta": "partial prose"}}
        yield {
            "event": "tool_call",
            "data": {
                "id": "call-1",
                "name": "simplify",
                "arguments": {"expression": "PRIVATE_INPUT"},
            },
        }
        yield {"event": "card", "data": card}
        raise TimeoutError("guard fired")

    monkeypatch.setattr(runner, "replace", lambda ctx: ctx)
    monkeypatch.setattr(runner, "turn_context", lambda *args, **kwargs: FakeTurn())
    monkeypatch.setattr(runner, "run_agent", fake_run_agent)

    async def go() -> tuple[Reply, list[Any]]:
        backend = minerva.InProcessMinerva(object(), object(), label="test")
        conversation = await backend.start()
        reply = await backend.send(conversation, "question")
        return reply, backend._stored[conversation]

    reply, stored = asyncio.run(go())
    assert reply.message is None and reply.error == "turn_error"
    assert reply.partial_message and reply.partial_message["incomplete"] is True
    assert (
        "Turn incomplete" in reply.text and "partial prose" in reply.text and "x + 1" in reply.text
    )
    assert "PRIVATE_INPUT" not in reply.text
    assert reply.partial_message["calls"][0]["arguments"] == {"expression": "PRIVATE_INPUT"}
    assert stored == []  # an incomplete turn is never added to conversation history


# --- session ----------------------------------------------------------------------------------------------


class FakeBackend:
    label = "fake"

    def __init__(self, reply: Reply | None = None, *, fail_start: bool = False) -> None:
        self.reply = reply or Reply(
            text="Minerva says hi",
            message={"blocks": [], "stop_reason": "completed"},
            model={"name": "fk"},
        )
        self.fail_start, self.closed = fail_start, False
        self.sent: list[str] = []

    async def start(self) -> str:
        if self.fail_start:
            raise RuntimeError("down")
        return "c1"

    async def send(self, conversation: str, text: str) -> Reply:
        self.sent.append(text)
        return self.reply

    async def close(self) -> None:
        self.closed = True


class EndlessStudent:
    model = "endless"

    def __init__(self) -> None:
        self.usage = Usage()
        self.lasts: list[bool] = []

    async def next_message(self, problem: Problem, dialogue: Any, last: bool) -> StudentTurn:
        self.lasts.append(last)
        return StudentTurn("another question")


class BrokenStudent(EndlessStudent):
    async def next_message(self, problem: Problem, dialogue: Any, last: bool) -> StudentTurn:
        raise RuntimeError("api down")


def test_run_session_student_solved_does_not_send_closing() -> None:
    backend = FakeBackend()
    s = asyncio.run(
        session.run_session(text_problem(), ScriptedStudent(turns=2), backend, max_turns=5)
    )
    assert s.end_reason == "student_solved"
    assert [t.speaker for t in s.turns] == ["student", "minerva", "student"]
    assert s.turns[-1].text.startswith("Thanks")
    assert len(backend.sent) == 1 and not any("Thanks" in m for m in backend.sent)
    assert s.model == {"name": "fk"}
    assert "### Student" in s.transcript()


def test_run_session_records_partial_reply_but_still_ends_as_error() -> None:
    partial = {
        "incomplete": True,
        "text": "partial text",
        "calls": [{"id": "call-1", "name": "simplify", "arguments": {"expression": "x"}}],
        "cards": [],
        "truncated": False,
    }
    backend = FakeBackend(
        Reply(
            text="Turn incomplete: no final Minerva answer was received.\n\nUnverified text already streamed:\npartial text",
            error="turn_error",
            partial_message=partial,
        )
    )
    result = asyncio.run(
        session.run_session(text_problem(), ScriptedStudent(turns=1), backend, max_turns=3)
    )
    assert result.end_reason == "minerva_error"
    assert result.minerva_turns()[0].message is None
    assert result.minerva_turns()[0].partial_message == partial
    assert "Turn incomplete" in result.transcript()
    assert result.to_json()["turns"][1]["partial_message"] == partial


def test_run_session_max_turns_and_last_flag() -> None:
    student, backend = EndlessStudent(), FakeBackend()
    s = asyncio.run(session.run_session(text_problem(), student, backend, max_turns=3))
    assert s.end_reason == "max_turns" and len(backend.sent) == 3
    assert student.lasts == [False, False, True]


def test_sessions_started_together_carry_the_label_known_after_sign_in() -> None:
    """Regression: with --parallel the first sessions read the label before the backend had signed in and were
    reported as "deployed", the later ones as "deployed:<model>": one model split over two rows of the report."""

    class SigningIn(FakeBackend):
        label = "deployed"

        async def start(self) -> str:
            await asyncio.sleep(0)
            self.label = "deployed:m1"
            return "c1"

    async def go() -> list[str]:
        backend = SigningIn()
        runs = [
            session.run_session(text_problem(f"file:t-{i}"), EndlessStudent(), backend, max_turns=1)
            for i in range(3)
        ]
        return [s.backend for s in await asyncio.gather(*runs)]

    assert asyncio.run(go()) == ["deployed:m1"] * 3


def test_run_session_gave_up() -> None:
    class Quitter(EndlessStudent):
        async def next_message(self, problem: Problem, dialogue: Any, last: bool) -> StudentTurn:
            return StudentTurn("forget it", "gave_up")

    s = asyncio.run(session.run_session(text_problem(), Quitter(), FakeBackend()))
    assert s.end_reason == "student_gave_up"


def test_run_session_minerva_error_and_student_error_and_start_error() -> None:
    dead = FakeBackend(Reply(text="", message=None, error="http_500"))
    s = asyncio.run(session.run_session(text_problem(), EndlessStudent(), dead))
    assert s.end_reason == "minerva_error" and s.turns[-1].error == "http_500"
    s2 = asyncio.run(session.run_session(text_problem(), BrokenStudent(), FakeBackend()))
    assert s2.end_reason == "student_error" and "RuntimeError" in s2.note
    s3 = asyncio.run(
        session.run_session(text_problem(), EndlessStudent(), FakeBackend(fail_start=True))
    )
    assert s3.end_reason == "minerva_error" and "could not start" in s3.note and not s3.turns


def synthetic_session() -> session.Session:
    message = {
        "stop_reason": "step_limit",
        "trace": [
            {"name": "differentiate", "status": "ok", "evidence": {"accepted": True}},
            {"name": "simplify", "status": "parse_error", "error_category": "parse"},
        ],
        "blocks": [
            {
                "kind": "text",
                "segments": [
                    {"type": "text", "value": "a", "status": None},
                    {"type": "math", "value": "x^2 = 1", "status": "unchecked"},
                    {"type": "math", "value": "\\eta_{11}", "status": "unchecked"},
                    {"type": "math", "value": "u", "status": "unchecked"},
                    {"type": "math", "value": "0", "status": "unchecked"},
                    {"type": "math", "value": "y", "status": "contradicted"},
                ],
            }
        ],
    }
    s = session.Session(problem=text_problem(), backend="m")
    s.turns = [
        session.Turn("student", "q"),
        session.Turn("minerva", "r", seconds=70.0, message=message),
    ]
    s.end_reason = "student_solved"
    return s


def test_counters_and_deterministic_categories() -> None:
    c = session.counters(synthetic_session())
    assert c["tool_calls"] == 2 and c["tools"] == {"differentiate": 1, "simplify": 1}
    assert c["tool_statuses"] == {"ok": 1, "parse_error": 1} and c["tool_failures"] == 1
    assert c["accepted_results"] == 1 and c["error_categories"] == {"parse": 1}
    assert c["unchecked_formulas"] == 1 and c["unchecked_symbols"] == 3
    assert c["formula_marks"]["unchecked"] == 4 and c["contradicted_formulas"] == 1
    assert c["stop_reasons"] == {"step_limit": 1} and c["early_stops"] == 1
    assert c["student_turns"] == 1 and c["minerva_turns"] == 1 and c["max_turn_seconds"] == 70.0
    cats = session.deterministic_categories(c)
    assert {"turn_cut_short", "tool_failure", "contradicted_formula_shown", "slow_turn"} <= set(
        cats
    )
    assert "no_tool_calls" not in cats and "minerva_turn_failed" not in cats
    plain = session.Session(problem=text_problem(), backend="m")
    plain.turns = [
        session.Turn("student", "q"),
        session.Turn("minerva", "r", seconds=1.0, message={}),
    ]
    assert session.deterministic_categories(session.counters(plain)) == ["no_tool_calls"]
    failed = session.Session(problem=text_problem(), backend="m", end_reason="minerva_error")
    assert "minerva_turn_failed" in session.deterministic_categories(session.counters(failed))


def test_session_json_has_counters() -> None:
    doc = synthetic_session().to_json()
    assert doc["counters"]["tool_calls"] == 2 and doc["problem"]["id"] == "file:t-1"
    assert "SECRET" not in json.dumps(doc["problem"])


# --- metrics ----------------------------------------------------------------------------------------------


def plain_session(problem: Problem | None = None, backend: str = "m") -> session.Session:
    s = session.Session(
        problem=problem or text_problem(), backend=backend, end_reason="student_solved"
    )
    s.turns = [
        session.Turn("student", "q"),
        session.Turn(
            "minerva",
            "r",
            seconds=1.0,
            message={"stop_reason": "completed", "trace": [{"name": "t", "status": "ok"}]},
        ),
    ]
    return s


def test_score_solved_and_helped_logic() -> None:
    s = plain_session()
    assert metrics.score(s, verdict()).solved
    wrong = metrics.score(s, verdict(answer_correct="no"))
    assert not wrong.solved
    partial = metrics.score(s, verdict(answer_correct="partial"))
    assert not partial.solved
    helped = metrics.score(s, verdict(outcome="partially_helped", answer_correct="unknown"))
    assert helped.helped and not helped.solved
    not_helped = metrics.score(s, verdict(outcome="not_helped"))
    assert not not_helped.helped
    assert metrics.score(s, verdict(outcome="misled")).misled
    unjudged = metrics.score(s, None)
    assert (
        "judge_failed" in unjudged.categories
        and unjudged.outcome == "unjudged"
        and not unjudged.solved
    )
    merged = metrics.score(s, verdict(failure_categories=["wrong_math", "no_tool_when_needed"]))
    assert merged.categories == ["wrong_math", "no_tool_when_needed"]
    assert len(merged.categories) == len(set(merged.categories))


def test_wilson_known_values() -> None:
    assert metrics.wilson(0, 0) == (0.0, 0.0)
    lo, hi = metrics.wilson(5, 10)
    assert lo == pytest.approx(0.2366, abs=1e-3) and hi == pytest.approx(0.7634, abs=1e-3)
    assert metrics.wilson(0, 10)[0] == 0.0 and metrics.wilson(10, 10)[1] == 1.0


def test_sign_test() -> None:
    assert metrics.sign_test(6, 0) == pytest.approx(0.03125)
    assert metrics.sign_test(0, 0) == 1.0
    assert metrics.sign_test(3, 3) == 1.0


def entry(
    run_id: str, started: str, outcomes: dict[str, int], backend: str = "m"
) -> dict[str, Any]:
    return {
        "schema": 1,
        "run_id": run_id,
        "backend": backend,
        "started": started,
        "outcomes": outcomes,
    }


def test_compare_runs_and_previous_of() -> None:
    ids = [f"p{i}" for i in range(8)]
    before = entry("r1", "2026-01-01", {i: 0 for i in ids})
    after = entry("r2", "2026-01-02", {i: 1 for i in ids[:7]} | {ids[7]: 0})
    c = metrics.compare_runs(after, before)
    assert (c.shared, c.before, c.after, c.gained, c.lost) == (8, 0, 7, 7, 0)
    assert c.verdict == "better" and c.p_value < 0.05
    assert metrics.compare_runs(before, after).verdict == "worse"
    noise = metrics.compare_runs(
        entry("r3", "x", {"a": 1, "b": 0}), entry("r4", "y", {"a": 0, "b": 1})
    )
    assert noise.verdict == "within noise"
    other = entry("r0", "2025-12-31", {"zzz": 1})
    history = [other, before, entry("rx", "2026-01-01", {"p0": 1}, backend="other"), after]
    assert (
        metrics.previous_of(history, after) is before
    )  # skips: no shared problems, other backend, itself
    assert metrics.previous_of(history, before) is None  # `other` shares no problem with it


def scores_for(
    backends: tuple[str, ...] = ("m",), verdicts: dict[str, Verdict] | None = None
) -> list[metrics.SessionScore]:
    out = []
    for backend in backends:
        for p in prob.FileSource(FIXTURE).problems:
            v = (verdicts or {}).get(p.id, verdict())
            out.append(metrics.score(plain_session(p, backend), v))
    return out


def test_history_round_trip_leaks_nothing(tmp_path: Path) -> None:
    scores = scores_for(
        ("m",),
        {
            "file:diff-1": verdict(
                outcome="not_helped",
                failure_categories=["wrong_math"],
                summary="a summary",
                fix_suggestion="a fix",
            )
        },
    )
    meta = {
        "started": "2026-01-01T00:00:00",
        "minerva_commit": "abc",
        "backends": {"m": {"name": "mm"}},
        "seed": 1,
    }
    lines = metrics.history_entry("r1", meta, scores)
    assert len(lines) == 1 and lines[0]["model"] == {"name": "mm"} and "backends" not in lines[0]
    assert lines[0]["outcomes"] == {"file:diff-1": 0, "file:phys-1": 1, "file:prob-1": 1}
    path = tmp_path / "sub" / "history.jsonl"
    metrics.append_history(path, lines)
    metrics.append_history(path, metrics.history_entry("r2", meta, scores))
    back = metrics.read_history(path)
    assert [h["run_id"] for h in back] == ["r1", "r2"] and back[0]["overall"]["n"] == 3
    raw = path.read_text()
    assert "http" not in raw
    for p in prob.FileSource(FIXTURE).problems:
        assert p.text and p.text[:25] not in raw and (p.reference or "zzz") not in raw
    assert "a summary" not in raw and "a fix" not in raw
    assert metrics.read_history(tmp_path / "missing.jsonl") == []
    path.write_text(path.read_text() + '{"schema": 2}\n\n')
    assert len(metrics.read_history(path)) == 2


# --- report -----------------------------------------------------------------------------------------------


def render_for(
    backends: tuple[str, ...],
    history: list[dict[str, Any]] | None = None,
    verdicts: dict[str, Verdict] | None = None,
) -> str:
    scores = scores_for(backends, verdicts)
    meta = {
        "run_id": "run-now",
        "started": "2026-02-01T00:00:00",
        "minerva_commit": "c0ffee",
        "student_model": "sm",
        "judge_model": "jm",
        "seed": 1,
        "max_turns": 3,
        "backends": {b: {"base_model": f"base-{b}"} for b in backends},
    }
    entries = metrics.history_entry("run-now", meta, scores)
    return report.render(
        meta,
        metrics.summarize(scores),
        scores,
        [*(history or []), *entries],
        entries,
        {"physics": "none"},
    )


def test_report_single_backend() -> None:
    text = render_for(("alpha",))
    assert "## Results by model" in text and "| alpha | 3 | 3 |" in text
    assert "base_model base-alpha" in text and "Subjects not sampled: physics (none)" in text
    assert "Head to head" not in text
    assert "first run in the history" in text and "last 2 runs" not in text


def test_report_head_to_head_and_fix_order() -> None:
    verdicts = {
        "file:diff-1": verdict(
            outcome="not_helped",
            failure_categories=["wrong_math", "formatting"],
            fix_suggestion="check results",
        ),
        "file:prob-1": verdict(outcome="not_helped", failure_categories=["wrong_math"]),
    }
    text = render_for(("alpha", "beta"), verdicts=verdicts)
    assert (
        "### Head to head on the same problems" in text
        and "3 problems attempted by every model" in text
    )
    fix = text.split("## What to fix")[1].split("## Sessions")[0]
    assert fix.index("**wrong_math**") < fix.index("**formatting**")
    assert "Judge: check results" in fix
    assert "wrong_math**: 4 sessions (4 unsolved)" in fix


def test_report_trend_after_two_runs() -> None:
    scores = scores_for(("alpha",))
    old_meta = {"started": "2026-01-01T00:00:00", "minerva_commit": "old1234"}
    old = metrics.history_entry("run-old", old_meta, scores)
    text = render_for(("alpha",), history=old)
    assert "last 2 runs" in text and "run-old" in text and "`old1234`" in text
    assert "Against run run-old, on the 3 problems both attempted" in text


def test_report_trend_skips_history_lines_of_another_mode() -> None:
    # an explore run's history line has no solve rate: it used to crash the report (KeyError) when mixed in
    explore_line = {
        "run_id": "run-explore",
        "backend": "alpha",
        "mode": "explore",
        "overall": {"n": 21},
    }
    scores = scores_for(("alpha",))
    old = metrics.history_entry("run-old", {"started": "2026-01-01T00:00:00"}, scores)
    text = render_for(("alpha",), history=[explore_line, *old])
    assert (
        "last 2 runs" in text and "run-explore" not in text.split("## Over time")[1].split("##")[0]
    )


# --- end to end -------------------------------------------------------------------------------------------


def test_cli_dry_run_report_and_trend(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "qa"
    code = cli.main(
        ["run", "--dry-run", "--problems-file", str(FIXTURE), "--out", str(out), "--max-turns", "3"]
    )
    assert code == 0
    [folder] = [p for p in out.iterdir() if p.is_dir()]
    for name in ("problems.jsonl", "scores.jsonl", "summary.json", "report.md"):
        assert (folder / name).exists(), name
    history = out / "history.jsonl"
    assert history.exists() and len(metrics.read_history(history)) == 1
    assert len((folder / "scores.jsonl").read_text().splitlines()) == 3
    summary = json.loads((folder / "summary.json").read_text())
    assert summary["meta"]["problems"] == 3 and "scripted" in summary["summary"]
    sessions = list((folder / "sessions" / "scripted").glob("*.json"))
    assert len(sessions) == 3
    assert "http" not in history.read_text()

    (folder / "report.md").unlink()
    capsys.readouterr()
    assert cli.main(["report", str(folder), "--history", str(history)]) == 0
    assert "# Tutor QA run" in capsys.readouterr().out
    assert (folder / "report.md").exists()

    assert cli.main(["trend", "--history", str(history)]) == 0
    assert "scripted" in capsys.readouterr().out
    assert cli.main(["trend", "--history", str(tmp_path / "none.jsonl")]) == 1


def test_inprocess_scripted_backend_answers() -> None:
    from minerva_api.agent.scripted import ScriptedLLM

    backend = cli.inprocess_scripted(ScriptedLLM())

    async def go() -> Reply:
        conv = await backend.start()
        reply = await backend.send(conv, "Differentiate $x^2$ with respect to $x$.")
        await backend.close()
        return reply

    reply = asyncio.run(go())
    assert reply.error == "" and reply.message is not None and reply.text


def test_cli_rejects_unknown_subject(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        cli.main(
            [
                "run",
                "--dry-run",
                "--problems-file",
                str(FIXTURE),
                "--subjects",
                "alchemy",
                "--out",
                str(tmp_path),
            ]
        )


def test_a_replay_takes_every_problem_of_the_file_unless_asked_for_fewer(tmp_path: Path) -> None:
    """A replay used to fall back to 2 per subject and silently drop the rest of a 5-per-subject run."""
    first = json.loads(FIXTURE.read_text().splitlines()[0])
    lines = [json.dumps({**first, "id": f"file:diff-{i}"}) for i in range(1, 6)]
    replay = tmp_path / "problems.jsonl"
    replay.write_text("\n".join(lines) + "\n")

    def problems_run(*extra: str) -> int:
        out = tmp_path / f"qa{len(extra)}"
        argv = [
            "run",
            "--dry-run",
            "--problems-file",
            str(replay),
            "--out",
            str(out),
            "--max-turns",
            "1",
        ]
        assert cli.main([*argv, *extra]) == 0
        [folder] = [p for p in out.iterdir() if p.is_dir()]
        return len((folder / "problems.jsonl").read_text().splitlines())

    assert problems_run() == 5
    assert problems_run("--per-subject", "2") == 2


# --- assist mode and turn limits ----------------------------------------------------------------------------


def test_assist_mode_student_and_judge_prompts() -> None:
    client = fake_client(text_response("my step"))
    student = ClaudeStudent(client, mode="assist")
    asyncio.run(student.next_message(text_problem(), [], last=False))
    system = client.messages.calls[0]["system"]
    assert system == actors.ASSIST_STUDENT_SYSTEM and "not the solution" in system
    assert "\\int_0^1" in system  # one backslash reaches the model, as in tutor mode
    v = verdict()
    jclient = fake_client(
        SimpleNamespace(parsed_output=v, usage=SimpleNamespace(input_tokens=1, output_tokens=1))
    )
    asyncio.run(
        ClaudeJudge(jclient, mode="assist").grade(JudgeInput(problem=text_problem(), transcript=""))
    )
    assert jclient.messages.calls[0]["system"].endswith(actors.ASSIST_JUDGE_RULES)
    assert "solved_for_student" in actors.JUDGE_CATEGORIES
    assert v.gave_away_solution is None and v.student_ownership is None  # tutor-mode defaults


def test_counters_read_how_cut_turns_closed() -> None:
    s = session.Session(problem=text_problem(), backend="m")
    s.turns = [
        session.Turn("student", "q"),
        session.Turn(
            "minerva",
            "r",
            seconds=1.0,
            message={
                "stop_reason": "repeated_calls",
                "text": "x" * 120,
                "debug": {"stop_trigger": "unproductive_streak", "closing": "model_wrap_up"},
                "trace": [
                    {"name": "search_handbook", "status": "no_results"},
                    {"name": "search_handbook", "status": "skipped", "policy": "dead_end"},
                ],
            },
        ),
    ]
    c = session.counters(s)
    assert c["stop_triggers"] == {"unproductive_streak": 1}
    assert c["closings"] == {"model_wrap_up": 1} and c["cut_reply_chars"] == [120]
    assert c["empty_searches"] == 1 and c["dead_end_refusals"] == 1
    sc = metrics.score(s, verdict(gave_away_solution=True, student_ownership=2, tool_support=4))
    assert sc.cut_reply_chars == [120] and sc.gave_away_solution is True
    meta = {"run_id": "r", "backends": {}, "mode": "assist"}
    text = report.render(meta, metrics.summarize([sc]), [sc], [], [], None)
    assert "## Turn limits" in text and "model_wrap_up 1" in text and "| 120 |" in text
    assert (
        "## Assisting, not solving" in text
        and "| m | 1 | 0 (0%) | 1 (100%) | 2.00 | 4.00 |" in text
    )
    assert "mode assist" in text


def test_report_has_no_assist_or_limit_sections_without_their_data() -> None:
    text = render_for(("alpha",))
    assert "## Assisting, not solving" not in text
    assert "## Capabilities the student needed" not in text


def test_missing_capabilities_are_listed_and_stay_out_of_the_history() -> None:
    s = session.Session(problem=text_problem(), backend="m")
    s.turns = [session.Turn("student", "q"), session.Turn("minerva", "r", seconds=1.0, message={})]
    sc = metrics.score(
        s,
        verdict(
            student_ownership=4, missing_capability="Solve a linear recurrence | in closed form."
        ),
    )
    assert sc.missing_capability == "Solve a linear recurrence | in closed form."
    meta = {"run_id": "r", "backends": {}, "mode": "assist"}
    text = report.render(meta, metrics.summarize([sc]), [sc], [], [], None)
    assert "## Capabilities the student needed" in text
    assert "Solve a linear recurrence / in closed form." in text  # a bar would break the table
    history = json.dumps(metrics.history_entry("r", meta, [sc]))
    assert "recurrence" not in history


def test_previous_run_must_share_the_mode() -> None:
    a = {"backend": "m", "run_id": "1", "started": "1", "outcomes": {"p": 1}, "mode": "tutor"}
    b = {"backend": "m", "run_id": "2", "started": "2", "outcomes": {"p": 1}, "mode": "assist"}
    assert metrics.previous_of([a, b], b) is None
    assert metrics.previous_of([a, b], {**b, "mode": "tutor"}) == a


def test_data_science_subject_reads_the_ds_experimentation_and_concept_banks(
    tmp_path: Path,
) -> None:
    root = build_checkout(tmp_path)
    data = root / "services/practice/data"
    foundations = json.loads((data / "data_science_foundations.json").read_text())
    foundations.append(
        {"id": "f5", "format": "reasoning", "topic": "classification_evaluation", "question": "Q5?"}
    )
    (data / "data_science_foundations.json").write_text(json.dumps(foundations))
    (data / "product_data_science_experimentation.json").write_text(
        json.dumps(
            [
                {
                    "id": "e1",
                    "format": "calculation",
                    "text": "Power?",
                    "answer": "A",
                    "topic": "power",
                },
                {"id": "e2", "format": "design", "text": "Design a test", "topic": "design"},
            ]
        )
    )
    (data / "concept_bank.json").write_text(
        json.dumps(
            [
                {
                    "id": "c1",
                    "category": "Machine-learning",
                    "text": "Bias-variance?",
                    "answer": "B",
                },
                {"id": "c2", "category": "Tools-and-platforms", "text": "Kubernetes?"},
            ]
        )
    )
    pool = prob.LocalBankSource(root).pool()
    assert [p.id for p in pool["data-science"]] == [
        "bank:foundations:f5",
        "bank:experimentation:e1",
        "bank:concepts:c1",
    ]  # a design question without a worked answer and a tools concept are left out
    assert pool["data-science"][1].reference == "A"
    assert "data-science" in prob.SUBJECTS


def test_quantitative_banks_keep_only_questions_to_compute(tmp_path: Path) -> None:
    root = build_checkout(tmp_path)
    data = root / "services/practice/data"
    (data / "product_data_science_experimentation.json").write_text(
        json.dumps(
            [
                {"id": "e1", "format": "calculation", "text": "Power?", "answer": "A"},
                {"id": "e2", "format": "reasoning", "text": "Why?", "answer": "B"},
            ]
        )
    )
    (data / "concept_bank.json").write_text(
        json.dumps([{"id": "c1", "category": "Machine-learning", "text": "Bias-variance?"}])
    )
    pool = prob.LocalBankSource(root, quantitative=True).pool()
    assert [p.id for p in pool["probability"]] == ["bank:foundations:f1"]  # a calculation
    assert pool["statistics"] == []  # reasoning and explanation questions are left out
    assert pool["computer-science"] == []
    assert [p.id for p in pool["data-science"]] == ["bank:experimentation:e1"]


def test_problems_api_type_filter_is_sent() -> None:
    seen: list[httpx.Request] = []
    src = prob.ProblemsApiSource(
        "https://apollo.example/books-api",
        client=httpx.Client(transport=api_transport(seen)),
        kind="derivation",
    )
    src.draw("physics", 1, seed=2)
    assert dict(seen[0].url.params)["type"] == "derivation"


def test_derivations_only_skips_the_text_banks(tmp_path: Path) -> None:
    root = build_checkout(tmp_path)
    args = cli._parser().parse_args(
        ["run", "--type", "derivation", "--apollo-repo", str(root), "--dry-run"]
    )
    assert cli._sources(args) == []  # the banks have no derivations


# --- several hosts for one model ----------------------------------------------------------------------------


class FakeMember:
    def __init__(self, digest: str, label: str = "m") -> None:
        self.label, self.identity = label, {"digest": digest}
        self.started: list[str] = []
        self.sent: list[tuple[str, str]] = []

    async def start(self) -> str:
        self.started.append(f"c{len(self.started) + 1}")
        return self.started[-1]

    async def send(self, conversation: str, text: str) -> Reply:
        self.sent.append((conversation, text))
        return Reply(text="ok", message={}, error="", seconds=0.0, model=dict(self.identity))

    params = None
    limits = None

    async def close(self) -> None:
        return None


def test_a_pool_spreads_sessions_and_keeps_a_conversation_on_its_host() -> None:
    a, b = FakeMember("d1"), FakeMember("d1")
    pool = minerva.PooledMinerva([a, b])  # type: ignore[list-item]

    async def go() -> None:
        c1, c2 = await pool.start(), await pool.start()
        await pool.send(c1, "hi")
        await pool.send(c2, "there")
        pool.finished(c1)
        c3 = await pool.start()  # host 0 is free again
        assert c3.startswith("h0:")

    asyncio.run(go())
    assert a.sent == [("c1", "hi")] and b.sent == [("c1", "there")]
    assert pool.hosts == 2


def test_a_pool_refuses_hosts_with_different_weights() -> None:
    with pytest.raises(ValueError, match="same, known model digest"):
        minerva.PooledMinerva([FakeMember("d1"), FakeMember("d2")])  # type: ignore[list-item]


def test_turn_seconds_follow_the_server_default() -> None:
    args = cli._parser().parse_args(["run", "--think", "--dry-run"])
    assert args.turn_seconds is None  # resolved to 420 with --think, 180 without, in _backends


def test_lone_formula_follows_the_servers_rule_plus_numbers() -> None:
    for lone in ("u", r"\eta_{11}", "x_1", r"\dot{\phi}", "p'", "0", "-1", "+ 1", "2.5"):
        assert minerva.is_lone_formula(lone), lone
    for claim in ("x_u = 1", "x^2", "a>0", "|a|", r"\frac{1}{2}", "f(x)", "ab"):
        assert not minerva.is_lone_formula(claim), claim


def test_lone_symbols_are_not_marked_unchecked_for_the_student() -> None:
    message = {
        "blocks": [
            {
                "kind": "text",
                "segments": [
                    {"type": "math", "value": "u", "status": "unchecked"},
                    {"type": "math", "value": "u = 2", "status": "unchecked"},
                ],
            }
        ]
    }
    out = render_reply(message)
    assert "$u$ [" not in out and "$u = 2$ [not checked by Minerva]" in out


def test_scores_without_unchecked_symbols_still_load(tmp_path: Path) -> None:
    sc = metrics.score(synthetic_session(), None)
    assert sc.unchecked_symbols == 3 and sc.unchecked_formulas == 1
    import dataclasses

    old = dataclasses.asdict(sc)
    del old["unchecked_symbols"]
    loaded = metrics.SessionScore(**json.loads(json.dumps(old)))
    assert loaded.unchecked_symbols == 0
    text = report._formula_marks([sc, loaded])
    assert any("| Unchecked claims | Lone symbols |" in line for line in text)
    assert any(line.endswith("| 2 | 3 | 2 |") for line in text)


HANDBOOK_CARD = {
    "type": "entries",
    "tool": "search_handbook",
    "title": "Handbook: sheet of charge",
    "data": {
        "query": "sheet of charge",
        "entries": [
            {
                "id": "em.maxwell.gauss",
                "title": "Gauss's law (differential form, SI)",
                "kind": "equation",
                "statement_latex": r"\nabla\cdot\mathbf{E} = \frac{\rho}{\varepsilon_0}",
                "validity": "Fields differentiable; vacuum permittivity.",
                "verification": "dimensional",
                "reference": {
                    "source": "Griffiths, Introduction to Electrodynamics",
                    "locator": "chapter 7",
                    "url": None,
                },
            },
            {
                "id": "em.long",
                "title": "Long",
                "statement_latex": "x",
                "validity": "word " * 400,
                "verification": "stated",
                "reference": None,
            },
        ]
        + [{"id": f"e{i}", "title": f"Extra {i}", "statement_latex": "y"} for i in range(6)],
    },
}


def test_render_card_shows_handbook_entry_contents() -> None:
    out = minerva.render_card(HANDBOOK_CARD)
    assert "Gauss's law (differential form, SI)" in out
    assert r"$\nabla\cdot\mathbf{E} = \frac{\rho}{\varepsilon_0}$" in out
    assert "Holds when: Fields differentiable; vacuum permittivity." in out
    assert "verification level: dimensional" in out and "verification level: stated" in out
    assert "Source: Griffiths, Introduction to Electrodynamics, chapter 7" in out
    lines = out.splitlines()
    entry_lines = [ln for ln in lines if ln.startswith("- ")]
    assert len(entry_lines) == 5 + 1  # five entries and the "more entries" note
    assert all(len(ln) <= minerva.ENTRY_CHARS for ln in entry_lines)
    assert "(3 more entries not shown)" in out
    assert len(out) <= minerva.CARD_CHARS


def test_render_card_empty_search_and_row_cards() -> None:
    empty = minerva.render_card(
        {"type": "entries", "title": "Handbook: x", "data": {"entries": []}}
    )
    assert "No handbook entry matched." in empty
    lag = {
        "type": "lagrangian",
        "title": "Lagrangian",
        "data": {
            "report": {
                "status": "ok",
                "equations": [{"coordinate": "theta_1", "latex": r"\ddot{\theta_1} = 0"}],
                "momenta": [{"coordinate": "theta_1", "latex": "p = m"}],
            }
        },
    }
    out = minerva.render_card(lag)
    assert r"- theta_1: $\ddot{\theta_1} = 0$" in out and "- theta_1: $p = m$" in out
    ident = {
        "type": "identity",
        "title": "Is it an identity?",
        "data": {
            "status": "ok",
            "verdict": "not_identity",
            "lhs_latex": "a",
            "rhs_latex": "b",
            "message": "not an identity",
            "counterexample": {"point": {"x": "2"}},
        },
    }
    out = minerva.render_card(ident)
    assert (
        "Verdict: not_identity" in out
        and "Counterexample:" in out
        and "Note: not an identity" in out
    )
    ineq = {
        "type": "inequality",
        "title": "Is the inequality true?",
        "data": {
            "status": "ok",
            "verdict": "proved",
            "method_text": "exact real-root isolation",
            "domain": [{"variable": "x", "interval_latex": r"(0, \infty)"}],
        },
    }
    out = minerva.render_card(ineq)
    assert "Verdict: proved" in out and "Method: exact real-root isolation" in out
    assert r"- x: $(0, \infty)$" in out


def test_parallel_sessions_all_carry_the_final_model_label() -> None:
    """With `--parallel N` the sessions that started before sign-in finished were labelled `deployed` and the
    rest `deployed:<model>`, so one model showed as two rows. The label settles before any session starts."""
    logins = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal logins
        path = request.url.path
        if path == "/v1/auth/login":
            logins += 1
            await asyncio.sleep(0.01)
            return httpx.Response(200, json={})
        if path == "/v1/chat/status":
            return httpx.Response(200, json={"model": "qwen-x"})
        if path == "/v1/chat/conversations":
            return httpx.Response(201, json={"id": "conv-1"})
        return httpx.Response(
            200, content=sse_body().encode(), headers={"content-type": "text/event-stream"}
        )

    async def go() -> list[str]:
        backend = make_http(handler)
        try:
            await minerva.prepare_backends([backend])
            sessions = await asyncio.gather(
                *(
                    session.run_session(text_problem(), ScriptedStudent(turns=1), backend)
                    for _ in range(3)
                )
            )
            return [s.backend for s in sessions]
        finally:
            await backend.close()

    assert asyncio.run(go()) == ["deployed:qwen-x"] * 3
    assert logins == 1


def test_concurrent_first_use_signs_in_once_even_without_prepare() -> None:
    logins = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal logins
        if request.url.path == "/v1/auth/login":
            logins += 1
            await asyncio.sleep(0.01)
        return httpx.Response(200, json={"model": "m"})

    async def go() -> None:
        backend = make_http(handler)
        try:
            await asyncio.gather(*(backend.prepare() for _ in range(4)))
        finally:
            await backend.close()

    asyncio.run(go())
    assert logins == 1


def test_prepare_backends_leaves_a_failed_sign_in_to_the_session() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={})

    async def go() -> str:
        backend = make_http(handler)
        try:
            await minerva.prepare_backends([backend, FakeBackend()])  # no raise
            s = await session.run_session(text_problem(), ScriptedStudent(turns=1), backend)
            return s.end_reason
        finally:
            await backend.close()

    assert asyncio.run(go()) != "student_solved"
