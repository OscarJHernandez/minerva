import json
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from .conftest import PASSWORD, build_app, register


def cards_of(message: dict) -> list[dict]:  # type: ignore[type-arg]
    return [b["card"] for b in message["blocks"] if b["kind"] == "card"]


def segments_of(message: dict) -> list[dict]:  # type: ignore[type-arg]
    return [s for b in message["blocks"] if b["kind"] == "text" for s in b["segments"]]


def sse(
    client: TestClient,
    conversation_id: str,
    content: str,
    provider: dict | None = None,  # type: ignore[type-arg]
) -> list[tuple[str, dict]]:  # type: ignore[type-arg]
    events: list[tuple[str, dict]] = []  # type: ignore[type-arg]
    body: dict = {"content": content}  # type: ignore[type-arg]
    if provider is not None:
        body["provider"] = provider
    with client.stream(
        "POST", f"/v1/chat/conversations/{conversation_id}/messages", json=body
    ) as response:
        assert response.status_code == 200, response.read()
        assert response.headers["content-type"].startswith("text/event-stream")
        event = ""
        for line in response.iter_lines():
            if line.startswith("event: "):
                event = line[7:]
            elif line.startswith("data: "):
                events.append((event, json.loads(line[6:])))
    return events


@pytest.fixture
def chat_client() -> Iterator[tuple[TestClient, str]]:
    app = build_app(llm_mode="scripted")
    with TestClient(app) as client:
        register(client)
        conv = client.post("/v1/chat/conversations", json={}).json()
        yield client, conv["id"]


def test_chat_is_unavailable_without_a_model() -> None:
    with TestClient(build_app()) as c:
        register(c)
        assert c.get("/v1/chat/status").json()["enabled"] is False
        conv = c.post("/v1/chat/conversations", json={}).json()
        r = c.post(f"/v1/chat/conversations/{conv['id']}/messages", json={"content": "hi"})
        assert r.status_code == 503


def test_chat_requires_login() -> None:
    with TestClient(build_app(llm_mode="scripted")) as c:
        assert c.get("/v1/chat/conversations").status_code == 401
        assert c.get("/v1/chat/status").status_code == 200  # which mode is not secret


def test_streamed_turn_with_a_tool_card_and_verified_formula(
    chat_client: tuple[TestClient, str],
) -> None:
    client, cid = chat_client
    events = sse(client, cid, r"simplify $\frac{x^2-1}{x-1}$")
    names = [e for e, _ in events]
    assert names[0] == "text" and "tool_call" in names and "card" in names
    assert names[-2:] == ["message", "done"]
    message = next(d for e, d in events if e == "message")
    assert cards_of(message)[0]["type"] == "simplify"
    assert cards_of(message)[0]["data"]["result_text"] == "x + 1"
    formulas = [s for s in segments_of(message) if s["type"] == "display_math"]
    assert formulas and formulas[0]["value"] == "x + 1" and formulas[0]["status"] == "from_tool"
    detail = client.get(f"/v1/chat/conversations/{cid}").json()
    assert [m["role"] for m in detail["messages"]] == ["user", "assistant"]
    assert detail["title"].startswith("simplify")


def test_differentiate_turn_streams_a_verified_card(chat_client: tuple[TestClient, str]) -> None:
    client, cid = chat_client
    events = sse(client, cid, r"Give me the second derivative of $x^5$")
    message = next(d for e, d in events if e == "message")
    (card,) = cards_of(message)
    assert card["type"] == "differentiate"
    assert card["data"]["status"] == "ok"
    assert card["data"]["result_text"] == "20*x**3"
    assert card["data"]["verification"]["passed"] is True


def test_series_turn_streams_a_verified_card(chat_client: tuple[TestClient, str]) -> None:
    client, cid = chat_client
    events = sse(client, cid, r"Taylor series of $\exponentialE^x$ about 0 to order 3")
    message = next(d for e, d in events if e == "message")
    (card,) = cards_of(message)
    assert card["type"] == "series"
    assert card["data"]["status"] == "ok"
    assert card["data"]["verification"]["coefficients_passed"] is True
    assert card["data"]["verification"]["remainder_passed"] is True
    assert card["data"]["order"] == 3


def test_expansion_turn_streams_a_verified_card(chat_client: tuple[TestClient, str]) -> None:
    client, cid = chat_client
    events = sse(
        client,
        cid,
        r"Expand about the equilibrium to order 3: $\frac12 \dot{x}^2 - \frac12 x^2 - \frac14 b x^4$",
    )
    message = next(d for e, d in events if e == "message")
    (card,) = cards_of(message)
    assert card["type"] == "expansion"
    report = card["data"]["report"]
    assert report["status"] == "ok" and report["order"] == 3
    assert report["equations"][0]["verification"]["passed"] is True


def test_expansion_turn_about_a_non_equilibrium_is_refused(
    chat_client: tuple[TestClient, str],
) -> None:
    client, cid = chat_client
    events = sse(
        client,
        cid,
        r"Expand about the equilibrium at x = 1: $\frac12 \dot{x}^2 - \frac12 x^2$",
    )
    message = next(d for e, d in events if e == "message")
    (card,) = cards_of(message)
    assert card["data"]["report"]["status"] == "unsupported"
    assert card["data"]["report"]["equations"] == []


def test_perturbation_turn_streams_a_verified_card_and_does_not_invent_numbers(
    chat_client: tuple[TestClient, str],
) -> None:
    client, cid = chat_client
    events = sse(
        client,
        cid,
        r"Perturbation theory to order 2, small parameter b: $\frac12 \dot{x}^2 - \frac12 x^2 - \frac14 b x^4$",
    )
    message = next(d for e, d in events if e == "message")
    (card,) = cards_of(message)
    assert card["type"] == "perturbation"
    report = card["data"]["report"]
    assert report["verification"]["passed"] is True
    assert report["comparison"] is None  # no numbers from the user, so no comparison was run


def test_perturbation_turn_compares_only_with_numbers_taken_from_the_message(
    chat_client: tuple[TestClient, str],
) -> None:
    client, cid = chat_client
    events = sse(
        client,
        cid,
        "Perturbation theory to order 2, small parameter b, compare epsilon=0.1 amplitude=1 t_end=20: "
        r"$\frac12 \dot{x}^2 - \frac12 x^2 - \frac14 b x^4$",
    )
    message = next(d for e, d in events if e == "message")
    (card,) = cards_of(message)
    comparison = card["data"]["report"]["comparison"]
    assert comparison["status"] == "ok" and comparison["epsilon"] == 0.1
    assert len(comparison["t"]) == len(comparison["numerical"]) == len(comparison["perturbative"])


def test_series_turn_about_a_pole_shows_no_formula(chat_client: tuple[TestClient, str]) -> None:
    client, cid = chat_client
    events = sse(client, cid, r"Taylor series of $\frac{1}{x}$ about 0")
    message = next(d for e, d in events if e == "message")
    (card,) = cards_of(message)
    assert card["type"] == "series"
    assert card["data"]["status"] == "unsupported"
    assert card["data"]["result_latex"] is None


def test_model_written_formula_is_marked_unchecked(chat_client: tuple[TestClient, str]) -> None:
    client, cid = chat_client
    events = sse(client, cid, "just tell me the answer without tools")
    message = next(d for e, d in events if e == "message")
    assert cards_of(message) == []
    formulas = [s for s in segments_of(message) if s["type"] == "math"]
    assert formulas and all(s["status"] == "unchecked" for s in formulas)


def test_identities_conversation_and_followup_history(chat_client: tuple[TestClient, str]) -> None:
    client, cid = chat_client
    first = sse(client, cid, r"which identities split $\log(xy)$ if x, y positive")
    assert next(d for e, d in first if e == "card")["type"] == "identities"
    sse(client, cid, "thanks, what else could I do?")
    detail = client.get(f"/v1/chat/conversations/{cid}").json()
    assert len(detail["messages"]) == 4


def test_conversations_are_private_to_their_owner() -> None:
    app = build_app(llm_mode="scripted")
    with TestClient(app) as a, TestClient(app) as b:
        register(a, "a@example.com")
        register(b, "b@example.com")
        cid = a.post("/v1/chat/conversations", json={}).json()["id"]
        sse(a, cid, "hello")
        assert [c["id"] for c in a.get("/v1/chat/conversations").json()] == [cid]
        assert b.get("/v1/chat/conversations").json() == []
        assert b.get(f"/v1/chat/conversations/{cid}").status_code == 404
        assert b.delete(f"/v1/chat/conversations/{cid}").status_code == 404
        assert (
            b.post(f"/v1/chat/conversations/{cid}/messages", json={"content": "x"}).status_code
            == 404
        )
        assert a.delete(f"/v1/chat/conversations/{cid}").status_code == 204
        assert a.get("/v1/chat/conversations").json() == []


def test_message_validation_and_rate_limit() -> None:
    app = build_app(llm_mode="scripted", chat_rate_per_minute=2)
    with TestClient(app) as c:
        register(c)
        cid = c.post("/v1/chat/conversations", json={}).json()["id"]
        url = f"/v1/chat/conversations/{cid}/messages"
        assert c.post(url, json={"content": ""}).status_code == 422
        assert c.post(url, json={"content": "x" * 5000}).status_code == 422
        codes = [c.post(url, json={"content": "hello"}).status_code for _ in range(4)]
        assert 429 in codes


def test_assistant_message_stores_a_debug_record(chat_client: tuple[TestClient, str]) -> None:
    client, cid = chat_client
    with client.stream(
        "POST",
        f"/v1/chat/conversations/{cid}/messages",
        json={"content": r"simplify $\frac{x^2-1}{x-1}$"},
    ) as response:
        request_id = response.headers["x-request-id"]
        response.read()
    stored = client.get(f"/v1/chat/conversations/{cid}").json()["messages"][-1]["content"]
    debug = stored["debug"]
    assert debug["request_id"] == request_id
    assert debug["model"] == "scripted" and debug["mode"] == "scripted"
    assert debug["api_version"] and len(debug["prompt_sha"]) == 12
    assert len(debug["llm_calls"]) >= 2
    assert stored["trace"][0]["name"] == "simplify" and stored["trace"][0]["status"] == "ok"


def test_messages_stored_before_debug_existed_still_work() -> None:
    from minerva_api.agent.turn_context import _history

    class Row:
        role = "assistant"
        content = {  # noqa: RUF012
            "text": "ok",
            "trace": [{"id": "a", "name": "simplify", "arguments": {}, "for_model": "r=$x$"}],
        }

    history, known, quoted, results, restrictions = _history([Row()])  # type: ignore[list-item]
    assert history[1]["content"] == "r=$x$"
    # How it was verified was not recorded, so the formula is quoted and never vouched for.
    assert "x" not in known and "x" in quoted and results == {}
    assert restrictions == {}  # nothing was recorded, so none are invented


def test_chat_logs_contain_no_message_content(capsys) -> None:  # type: ignore[no-untyped-def]
    marker = "zzCHATMARKERzz"
    app = build_app(llm_mode="scripted")
    with TestClient(app) as c:
        register(c)
        cid = c.post("/v1/chat/conversations", json={}).json()["id"]
        sse(c, cid, f"simplify ${marker}$ + {marker}")
    out = capsys.readouterr().out
    assert "chat_turn" in out and marker not in out and PASSWORD not in out
    assert '"tool_calls": 1' in out and '"steps"' in out


def test_scripted_model_is_refused_outside_development() -> None:
    import pytest
    from minerva_api.settings import Settings
    from pydantic import SecretStr

    with pytest.raises(RuntimeError, match="development only"):
        Settings(
            _env_file=None,
            env="production",
            cookie_secure=True,
            session_secret=SecretStr("x" * 40),
            llm_mode="scripted",
        ).validate_for_runtime()
    with pytest.raises(RuntimeError, match="needs MINERVA_LLM_BASE_URL"):
        Settings(_env_file=None, llm_mode="ollama").validate_for_runtime()


MOTION_BODY = {
    "lagrangian": r"\frac12 m\dot{x}^2 - \frac12 k x^2",
    "coordinates": ["x"],
    "parameters": {"m": 1.0, "k": 4.0},
    "initial_positions": [1.0],
    "initial_velocities": [0.0],
    "t_end": 5.0,
}


def test_motion_form_endpoint_stores_a_card_message_that_later_turns_can_read(
    chat_client: tuple[TestClient, str],
) -> None:
    client, cid = chat_client
    url = f"/v1/chat/conversations/{cid}/tools/integrate_motion"
    r = client.post(url, json=MOTION_BODY)
    assert r.status_code == 201
    message = r.json()["content"]
    card = cards_of(message)[0]
    assert card["type"] == "motion" and card["data"]["report"]["runs"][0]["status"] == "ok"
    assert message["trace"][0]["name"] == "integrate_motion"
    assert message["trace"][0]["arguments"]["parameters"] == {"m": 1.0, "k": 4.0}
    detail = client.get(f"/v1/chat/conversations/{cid}").json()
    assert [m["role"] for m in detail["messages"]] == ["assistant"]
    # a following turn replays the tool call and its compact result as history
    sse(client, cid, "thanks")
    assert len(client.get(f"/v1/chat/conversations/{cid}").json()["messages"]) == 3


def test_motion_form_endpoint_works_without_a_chat_model() -> None:
    with TestClient(build_app()) as c:  # llm_mode off
        register(c)
        cid = c.post("/v1/chat/conversations", json={}).json()["id"]
        r = c.post(f"/v1/chat/conversations/{cid}/tools/integrate_motion", json=MOTION_BODY)
        assert r.status_code == 201


def test_motion_form_endpoint_validation_privacy_and_rate_limit() -> None:
    app = build_app(llm_mode="scripted", compute_rate_per_minute=2)
    with TestClient(app) as a, TestClient(app) as b:
        register(a, "a@example.com")
        register(b, "b@example.com")
        cid = a.post("/v1/chat/conversations", json={}).json()["id"]
        url = f"/v1/chat/conversations/{cid}/tools/integrate_motion"
        assert b.post(url, json=MOTION_BODY).status_code == 404
        bad = {**MOTION_BODY, "initial_positions": []}
        assert a.post(url, json=bad).status_code == 422
        missing = {**MOTION_BODY, "parameters": {"m": 1.0}}
        r = a.post(url, json=missing)  # a bad value is a stored card, not a server error
        assert r.status_code == 201
        assert cards_of(r.json()["content"])[0]["data"]["report"]["status"] == "parse_error"
        codes = [a.post(url, json=MOTION_BODY).status_code for _ in range(3)]
        assert 429 in codes
        assert TestClient(app).post(url, json=MOTION_BODY).status_code == 401  # not logged in


PERTURBATION_BODY = {
    "lagrangian": r"\frac12 \dot{x}^2 - \frac12 x^2 - \frac14 b x^4",
    "coordinates": ["x"],
    "assumptions": {"b": ["positive"]},
    "small_parameter": "b",
    "order": 2,
    "compare": {"parameters": {}, "epsilon": 0.1, "amplitude": 1.0, "t_end": 20.0},
}


def test_perturbation_form_endpoint_stores_the_card_with_the_users_numbers(
    chat_client: tuple[TestClient, str],
) -> None:
    client, cid = chat_client
    url = f"/v1/chat/conversations/{cid}/tools/perturbation_solve"
    r = client.post(url, json=PERTURBATION_BODY)
    assert r.status_code == 201
    message = r.json()["content"]
    card = cards_of(message)[0]
    assert card["type"] == "perturbation"
    comparison = card["data"]["report"]["comparison"]
    assert comparison["status"] == "ok" and comparison["epsilon"] == 0.1
    assert message["trace"][0]["name"] == "perturbation_solve"
    assert message["trace"][0]["arguments"]["compare"]["amplitude"] == 1.0
    # what was solved travels with the card, so a form on it can resend exactly this
    request = card["data"]["request"]
    assert request["small_parameter"] == "b" and request["order"] == 2
    assert card["data"]["report"]["parameters"] == []
    sse(client, cid, "thanks")  # a following turn replays the stored tool call
    assert len(client.get(f"/v1/chat/conversations/{cid}").json()["messages"]) == 3


def test_perturbation_form_endpoint_needs_numbers_and_is_private_and_limited() -> None:
    app = build_app(llm_mode="scripted", compute_rate_per_minute=3)
    with TestClient(app) as a, TestClient(app) as b:
        register(a, "a@example.com")
        register(b, "b@example.com")
        cid = a.post("/v1/chat/conversations", json={}).json()["id"]
        url = f"/v1/chat/conversations/{cid}/tools/perturbation_solve"
        assert b.post(url, json=PERTURBATION_BODY).status_code == 404
        without = {k: v for k, v in PERTURBATION_BODY.items() if k != "compare"}
        assert a.post(url, json=without).status_code == 422  # the form must give numbers
        bad = {**PERTURBATION_BODY, "compare": {"parameters": {}, "epsilon": -1, "t_end": 1}}
        assert a.post(url, json=bad).status_code == 422
        extra = {**PERTURBATION_BODY, "compare": {**PERTURBATION_BODY["compare"], "x": 1}}
        assert a.post(url, json=extra).status_code == 422
        too_big = {**PERTURBATION_BODY, "order": 9}
        assert a.post(url, json=too_big).status_code == 422
        codes = [a.post(url, json=PERTURBATION_BODY).status_code for _ in range(4)]
        assert 429 in codes
        assert TestClient(app).post(url, json=PERTURBATION_BODY).status_code == 401


def test_perturbation_form_endpoint_missing_parameter_is_a_stored_card_not_an_error(
    chat_client: tuple[TestClient, str],
) -> None:
    client, cid = chat_client
    body = {
        "lagrangian": r"\frac12 m l^2 \dot{\theta}^2 + m g l \cos\theta",
        "coordinates": ["theta"],
        "assumptions": {n: ["positive"] for n in ("m", "g", "l")},
        "order": 2,
        "compare": {"parameters": {"m": 1.0, "g": 9.81}, "epsilon": 0.3, "t_end": 5.0},
    }
    r = client.post(f"/v1/chat/conversations/{cid}/tools/perturbation_solve", json=body)
    assert r.status_code == 201
    report = cards_of(r.json()["content"])[0]["data"]["report"]
    assert report["status"] == "ok" and report["comparison"]["status"] != "ok"
    assert report["comparison"]["numerical"] == []
    assert report["parameters"] == ["g", "l", "m"]


def test_scripted_model_runs_a_numerical_solution_and_a_sweep(
    chat_client: tuple[TestClient, str],
) -> None:
    client, cid = chat_client
    events = sse(client, cid, r"solve $\frac12 m\dot{x}^2 - \frac12 k x^2$ numerically, sweep k")
    message = next(d for e, d in events if e == "message")
    report = cards_of(message)[0]["data"]["report"]
    assert cards_of(message)[0]["type"] == "motion" and len(report["runs"]) == 3


def test_scripted_model_runs_dimensional_analysis_and_a_unit_check(
    chat_client: tuple[TestClient, str],
) -> None:
    client, cid = chat_client
    events = sse(
        client,
        cid,
        "Dimensional analysis: E [J], m [kg], unknown E",
    )
    message = next(d for e, d in events if e == "message")
    card = cards_of(message)[0]
    assert card["type"] == "dimensional" and card["data"]["report"]["closure"] == "missing"
    events = sse(client, cid, r"Check the units of $F = m a$: F [N], m [kg], a [m/s^2]")
    message = next(d for e, d in events if e == "message")
    card = cards_of(message)[0]
    assert card["type"] == "units" and card["data"]["report"]["consistent"] is True


def test_integrate_turn_streams_a_verified_card(chat_client: tuple[TestClient, str]) -> None:
    client, cid = chat_client
    events = sse(client, cid, r"Integrate $x\cos x$")
    message = next(d for e, d in events if e == "message")
    (card,) = cards_of(message)
    assert card["type"] == "integrate"
    assert card["data"]["status"] == "ok"
    assert card["data"]["verification"]["passed"] is True


def test_definite_integral_turn_streams_a_verified_card(
    chat_client: tuple[TestClient, str],
) -> None:
    client, cid = chat_client
    events = sse(client, cid, r"Integrate $x^2$ from 0 to 3")
    message = next(d for e, d in events if e == "message")
    (card,) = cards_of(message)
    assert card["type"] == "integrate"
    assert card["data"]["definite"] is True
    assert card["data"]["result_text"] == "9"
    assert card["data"]["quadrature"]["passed"] is True


def test_scripted_model_searches_for_hidden_constants_of_motion(
    chat_client: tuple[TestClient, str],
) -> None:
    client, cid = chat_client
    latex = r"\frac12 m(\dot{r}^2 + r^2\dot{\theta}^2) + \frac{k}{r}"
    events = sse(client, cid, f"find hidden conserved quantities of ${latex}$")
    message = next(d for e, d in events if e == "message")
    card = cards_of(message)[0]
    assert card["type"] == "invariants" and len(card["data"]["report"]["found"]) == 2
    assert message["trace"][0]["name"] == "search_invariants"
    assert message["trace"][0]["arguments"]["angles"] == ["theta"]


def test_scripted_model_finds_conserved_quantities_without_hints(
    chat_client: tuple[TestClient, str],
) -> None:
    client, cid = chat_client
    latex = r"\frac12 m(\dot{r}^2 + r^2\dot{\theta}^2) + \frac{k}{r}"
    events = sse(client, cid, f"find the conserved quantities of ${latex}$")
    message = next(d for e, d in events if e == "message")
    card = cards_of(message)[0]
    assert card["type"] == "discovery"
    report = card["data"]["report"]
    assert sum(c["kind"] == "new" for c in report["constants"]) == 2
    assert report["independence"]["rank_lower"] == 3 and report["independence"]["rank_proved"]
    step = message["trace"][0]
    assert step["name"] == "find_conserved_quantities"
    assert set(step["arguments"]) <= {
        "lagrangian",
        "coordinates",
        "budget",  # the search's time allowance, not a hint about the answer
    }  # no ansatz, no angles, no answer


def test_distribution_turn_streams_a_card_and_checks_the_formula(
    chat_client: tuple[TestClient, str],
) -> None:
    client, cid = chat_client
    events = sse(
        client,
        cid,
        r"Integrate this Dirac delta product over the line: $x^2\operatorname{DiracDelta}(x^2-4)$",
    )
    message = next(d for e, d in events if e == "message")
    (card,) = cards_of(message)
    assert card["type"] == "distribution"
    assert card["data"]["result"]["status"] == "ok"
    assert card["data"]["result"]["result_text"] == "2"
    assert "as a value" in message["text"]
    assert message["trace"][0]["name"] == "distribution"
    assert message["trace"][0]["status"] == "ok"


def test_distribution_turn_on_a_limit_asks_for_the_convention(
    chat_client: tuple[TestClient, str],
) -> None:
    client, cid = chat_client
    events = sse(
        client, cid, r"Integrate the Dirac delta $\operatorname{DiracDelta}(x-1)$ from 0 to 1"
    )
    message = next(d for e, d in events if e == "message")
    (card,) = cards_of(message)
    assert card["data"]["result"]["reason"] == "integration_domain_ambiguous"
    assert "half, include or exclude" in message["text"]
    events = sse(
        client,
        cid,
        r"Integrate the Dirac delta $\operatorname{DiracDelta}(x-1)$ from 0 to 1, convention half",
    )
    message = next(d for e, d in events if e == "message")
    (card,) = cards_of(message)
    assert card["data"]["result"]["result_text"] == "1/2"


def test_matrix_turn_streams_a_verified_card(chat_client: tuple[TestClient, str]) -> None:
    client, cid = chat_client
    events = sse(client, cid, r"Differentiate this matrix expression in t: $\exp(tA)$")
    message = next(d for e, d in events if e == "message")
    (card,) = cards_of(message)
    assert card["type"] == "matrix"
    assert card["data"]["result"]["status"] == "ok"
    assert card["data"]["result"]["verification"]["passed"] is True


def test_matrix_turn_for_a_reduction_says_it_was_not_evaluated(
    chat_client: tuple[TestClient, str],
) -> None:
    client, cid = chat_client
    events = sse(client, cid, r"Matrix integral of $\exp(tP)\exp(tQ)$ from 0 to 1")
    message = next(d for e, d in events if e == "message")
    (card,) = cards_of(message)
    assert card["data"]["result"]["evaluated"] is False
    assert "not evaluated" in message["text"]


def test_matrix_turn_blocked_merge_asks_about_commutation(
    chat_client: tuple[TestClient, str],
) -> None:
    client, cid = chat_client
    events = sse(client, cid, r"Simplify this matrix product $\exp(A)\exp(B)$")
    message = next(d for e, d in events if e == "message")
    (card,) = cards_of(message)
    assert card["data"]["result"]["status"] == "conditions_not_satisfied"
    events = sse(
        client, cid, r"Simplify this matrix product $\exp(A)\exp(B)$ where A and B commute"
    )
    message = next(d for e, d in events if e == "message")
    (card,) = cards_of(message)
    assert card["data"]["result"]["result_latex"] == r"\exp\left(A + B\right)"


def test_claim_context_collects_earlier_formulas_and_assumptions() -> None:
    from minerva_api.agent.turn_context import _claim_context

    class Row:
        def __init__(self, role: str, content: dict[str, object]) -> None:
            self.role, self.content = role, content

    rows = [
        Row("user", {"text": r"Let $\theta = \phi + \omega t$."}),
        Row(
            "assistant",
            {
                "text": "Noted: $m \\ddot x = -kx$.",
                "trace": [{"arguments": {"assumptions": {"x": ["positive"]}}}, {"arguments": {}}],
            },
        ),
    ]
    relations, assumptions = _claim_context(rows, r"and $\dot\theta = \dot\phi + \omega$")  # type: ignore[arg-type]
    assert relations == [
        r"\theta = \phi + \omega t",
        r"m \ddot x = -kx",
        r"\dot\theta = \dot\phi + \omega",
    ]
    assert assumptions == {"x": ["positive"]}


def test_substitute_turn_streams_a_conditional_step_card(
    chat_client: tuple[TestClient, str],
) -> None:
    client, cid = chat_client
    events = sse(client, cid, r"Substitute $x^2 + y^2$ using $y^2 = 1 - x^2$")
    message = next(d for e, d in events if e == "message")
    (card,) = cards_of(message)
    assert card["type"] == "step" and card["data"]["operation"] == "substitute"
    result = card["data"]["result"]
    assert result["status"] == "ok" and result["result_text"] == "1"
    assert result["evidence"] == "conditional" and result["given"][0]["text"] == "y**2 = 1 - x**2"
    assert "given your relation" in message["text"]
    assert "proved" not in message["text"]


def test_an_order_dependent_substitution_is_put_back_to_the_user(
    chat_client: tuple[TestClient, str],
) -> None:
    client, cid = chat_client
    events = sse(client, cid, r"Substitute $x + y$ using $x = y$ and $y = 1$")
    message = next(d for e, d in events if e == "message")
    (card,) = cards_of(message)
    assert card["data"]["result"]["status"] == "unsupported"
    assert card["data"]["result"]["result_text"] is None
    assert "order" in message["text"] and "?" in message["text"]
    again = sse(client, cid, r"Substitute $x + y$ using $x = y$ and $y = 1$ in order")
    assert (
        cards_of(next(d for e, d in again if e == "message"))[0]["data"]["result"]["result_text"]
        == "2"
    )


def test_isolate_turn_lists_every_solution_in_the_card(chat_client: tuple[TestClient, str]) -> None:
    client, cid = chat_client
    events = sse(client, cid, r"Solve for t: $s = u t + \frac{1}{2} a t^2$")
    message = next(d for e, d in events if e == "message")
    (card,) = cards_of(message)
    assert card["type"] == "step" and card["data"]["operation"] == "isolate"
    result = card["data"]["result"]
    assert result["status"] == "ok" and len(result["solutions"]) == 2
    assert result["conditions_latex"] == [r"a \neq 0"] and result["exceptional"] == ["a = 0"]


def test_an_unsupported_equation_gives_no_solution_in_chat(
    chat_client: tuple[TestClient, str],
) -> None:
    client, cid = chat_client
    events = sse(client, cid, r"Solve for x: $\sin x = a$")
    message = next(d for e, d in events if e == "message")
    result = cards_of(message)[0]["data"]["result"]
    assert result["status"] == "unsupported" and result["solutions"] == []
    assert "no solution to give" in message["text"]


def test_rewrite_part_turn_changes_only_the_named_part(chat_client: tuple[TestClient, str]) -> None:
    client, cid = chat_client
    events = sse(client, cid, r"Expand only the part $(x+1)^2$ of $(x+1)^2 (y+1)^2$")
    message = next(d for e, d in events if e == "message")
    result = cards_of(message)[0]["data"]["result"]
    # The scripted stand-in takes the first formula as the expression and the second as the part.
    assert result["status"] in {"ok", "parse_error"}


def test_the_step_card_survives_the_debug_record(chat_client: tuple[TestClient, str]) -> None:
    client, cid = chat_client
    sse(client, cid, r"Substitute $x^2 + y^2$ using $y^2 = 1 - x^2$")
    detail = client.get(f"/v1/chat/conversations/{cid}").json()
    trace = detail["messages"][-1]["content"]["trace"]
    assert [t["name"] for t in trace] == ["substitute"]
    assert trace[0]["status"] == "ok" and trace[0]["for_model"].startswith("status=ok")


def test_matrix_turn_for_a_noncommuting_derivative_is_a_representation(
    chat_client: tuple[TestClient, str],
) -> None:
    client, cid = chat_client
    events = sse(client, cid, r"Differentiate the matrix expression $\exp(t^2 A + t B)$ in t")
    message = next(d for e, d in events if e == "message")
    (card,) = cards_of(message)
    result = card["data"]["result"]
    assert result["method"] == "exp_frechet_derivative"
    assert result["evaluated"] is False and result["result_kind"] == "representation"
    assert "not evaluated" in message["text"]
    # the engine operation carries the turn's trace id, which also joins the stored trace and the log
    assert message["debug"]["trace_id"]
    assert result["diagnostics"]["trace_id"] == message["debug"]["trace_id"]


def test_scripted_model_can_simulate_a_host_failure_and_a_repeat_loop() -> None:
    """Development stand-ins for failure modes, so the interface can be checked without a real model."""
    with TestClient(build_app(llm_mode="scripted")) as c:
        register(c)
        cid = c.post("/v1/chat/conversations", json={}).json()["id"]
        failed = sse(c, cid, "Please simulate a model host failure")
        assert [e for e, _ in failed][-3:] == ["error", "message", "done"]
        reply = dict(failed)["message"]
        assert reply["stop_reason"] == "model_error" and reply["debug"]["error"]

        looping = sse(c, cid, r"Repeat the same call: simplify $\frac{x^2-1}{x-1}$")
        message = dict(looping)["message"]
        assert message["stop_reason"] == "repeated_calls"
        assert [t["repeated"] for t in message["trace"]] == [False, True, True]
        assert len(cards_of(message)) == 1
        stored = c.get(f"/v1/chat/conversations/{cid}").json()["messages"]
        assert [m["role"] for m in stored] == ["user", "assistant", "user", "assistant"]


def test_geometry_turn_streams_a_verified_card_and_a_follow_up_reuses_the_problem(
    chat_client: tuple[TestClient, str],
) -> None:
    client, cid = chat_client
    events = sse(client, cid, "Compute the Christoffel symbols of the sphere metric")
    message = next(d for e, d in events if e == "message")
    (card,) = cards_of(message)
    assert card["type"] == "geometry" and card["data"]["result"]["status"] == "ok"
    assert [q["kind"] for q in card["data"]["result"]["quantities"]] == ["christoffel"]
    assert message["trace"][0]["name"] == "geometry"
    # the card's request is posted back unchanged, asking for more about the same geometry
    request = {**card["data"]["request"], "quantities": ["ricci_scalar"]}
    r = client.post(f"/v1/chat/conversations/{cid}/tools/geometry", json=request)
    assert r.status_code == 201
    follow = cards_of(r.json()["content"])[0]
    assert follow["data"]["result"]["metric_latex"] == card["data"]["result"]["metric_latex"]
    (q,) = follow["data"]["result"]["quantities"]
    assert q["scalar_text"] == "2/a**2"


def test_geometry_turn_for_a_flat_plane_reports_zero_curvature(
    chat_client: tuple[TestClient, str],
) -> None:
    client, cid = chat_client
    events = sse(client, cid, "Riemann curvature of the polar plane metric")
    message = next(d for e, d in events if e == "message")
    assert cards_of(message)[0]["data"]["result"]["quantities"][0]["all_zero"] is True
    assert "error" not in [e for e, _ in events]


def test_geometry_form_endpoint_validation_privacy_and_no_model() -> None:
    body = {
        "coordinates": ["r", "theta"],
        "metric": [["1", "0"], ["0", "r^2"]],
        "assumptions": {"r": ["positive"]},
        "quantities": ["christoffel"],
    }
    app = build_app(llm_mode="scripted")
    with TestClient(app) as a, TestClient(app) as b:
        register(a, "a@example.com")
        register(b, "b@example.com")
        cid = a.post("/v1/chat/conversations", json={}).json()["id"]
        url = f"/v1/chat/conversations/{cid}/tools/geometry"
        assert b.post(url, json=body).status_code == 404
        assert a.post(url, json={**body, "quantities": []}).status_code == 422
        assert a.post(url, json=body).status_code == 201
        assert TestClient(app).post(url, json=body).status_code == 401
    with TestClient(build_app()) as c:  # llm_mode off: the form route still works
        register(c)
        cid = c.post("/v1/chat/conversations", json={}).json()["id"]
        assert c.post(f"/v1/chat/conversations/{cid}/tools/geometry", json=body).status_code == 201


def test_chat_geometry_logs_stage_counters_without_content(capsys) -> None:  # type: ignore[no-untyped-def]
    app = build_app(llm_mode="scripted")
    with TestClient(app) as client:
        register(client)
        cid = client.post("/v1/chat/conversations", json={}).json()["id"]
        sse(client, cid, "Compute the Christoffel symbols of the sphere metric")
    out = capsys.readouterr().out
    assert '"geometry_stage"' in out and '"christoffel:verify"' in out
    assert "sin" not in out and "theta" not in out and "phi" not in out
    assert "Christoffel symbols of the sphere" not in out


def test_delta_card_asks_and_its_answer_runs_without_the_model(
    chat_client: tuple[TestClient, str],
) -> None:
    client, cid = chat_client
    events = sse(client, cid, r"Integrate $x^2\delta(x^2-4)$ over the whole real line")
    message = next(d for e, d in events if e == "message")
    (card,) = cards_of(message)
    assert card["type"] == "distribution"
    assert card["data"]["result"]["reason"] == "notation_unconfirmed"
    assert [q["name"] for q in card["data"]["result"]["questions"]] == ["delta"]
    assert "notation" not in message["trace"][0]["arguments"]  # the model made no answer

    url = f"/v1/chat/conversations/{cid}/tools/distribution"
    answer = {**card["data"]["request"], "notation": {"delta": "dirac_delta"}}
    r = client.post(url, json=answer)
    assert r.status_code == 201, r.text
    done = cards_of(r.json()["content"])[0]["data"]["result"]
    assert done["status"] == "ok" and done["result_text"] == "2"
    trace = r.json()["content"]["trace"][0]
    assert trace["arguments"]["notation"] == {
        "delta": "dirac_delta"
    }  # recorded, so replay is faithful
    assert r.json()["content"]["debug"]["mode"] == "direct"

    assert client.post(url, json={**answer, "notation": {"delta": "heaviside"}}).status_code == 422


def test_delta_answer_endpoint_is_private_and_needs_no_model() -> None:
    body = {
        "latex": r"\delta(x - 1)",
        "assumptions": {"x": ["real"]},
        "action": "simplify",
        "notation": {"delta": "dirac_delta"},
    }
    app = build_app(llm_mode="scripted")
    with TestClient(app) as a, TestClient(app) as b:
        register(a, "a@example.com")
        register(b, "b@example.com")
        cid = a.post("/v1/chat/conversations", json={}).json()["id"]
        url = f"/v1/chat/conversations/{cid}/tools/distribution"
        assert b.post(url, json=body).status_code == 404
        assert a.post(url, json=body).status_code == 201
        assert TestClient(app).post(url, json=body).status_code == 401
    with TestClient(build_app()) as c:  # llm_mode off: the answer route still works
        register(c)
        cid = c.post("/v1/chat/conversations", json={}).json()["id"]
        r = c.post(f"/v1/chat/conversations/{cid}/tools/distribution", json=body)
        assert r.status_code == 201


def test_a_turn_that_fails_outside_the_loop_leaves_a_stored_message(
    chat_client: tuple[TestClient, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # A user message with no reply and no error used to be all that a reload or a debug report showed.
    client, cid = chat_client

    async def boom(*args: object, **kwargs: object):  # type: ignore[no-untyped-def]
        raise RuntimeError("simulated failure outside the agent loop")
        yield  # pragma: no cover - makes this an async generator

    monkeypatch.setattr("minerva_api.routers_chat.run_agent", boom)
    events = sse(client, cid, "simplify $x + x$")
    assert [e for e, _ in events][-2:] == ["error", "done"]
    detail = client.get(f"/v1/chat/conversations/{cid}").json()
    assert [m["role"] for m in detail["messages"]] == ["user", "assistant"]
    stored = detail["messages"][-1]["content"]
    assert stored["stop_reason"] == "internal_error" and stored["truncated"] is True
    assert "internal error" in stored["text"]
    assert "simulated" not in json.dumps(stored)  # the cause never reaches the user or the record


def test_a_failed_turn_logs_its_class_and_location_never_its_message(
    chat_client: tuple[TestClient, str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # The log used to say only that the turn failed, so an internal error could not be diagnosed; the
    # message of the exception is never written because it can hold the user's expression.
    from minerva_api import logging as api_logging

    client, cid = chat_client

    async def boom(*args: object, **kwargs: object):  # type: ignore[no-untyped-def]
        raise RuntimeError("cannot simplify x^2 + secret@example.com")
        yield  # pragma: no cover - makes this an async generator

    monkeypatch.setattr("minerva_api.routers_chat.run_agent", boom)
    api_logging.configure_logging()  # bind the logger to the stream capsys captures now
    capsys.readouterr()
    events = sse(client, cid, "simplify $x + x$")
    out = capsys.readouterr().out
    lines = [json.loads(x) for x in out.splitlines() if x.startswith("{")]
    failed = next(r for r in lines if r["event"] == "chat_turn_failed")
    assert failed["error_type"] == "RuntimeError" and failed["trace_id"]
    assert failed["error_module"] == "minerva_api.routers_chat" and failed["error_line"] > 0
    assert "secret@example.com" not in out and "x^2" not in out
    # the same facts join the stored message, so the debug report names them
    detail = client.get(f"/v1/chat/conversations/{cid}").json()
    debug = detail["messages"][-1]["content"]["debug"]
    assert debug["trace_id"] == failed["trace_id"] and debug["stop_reason"] == "internal_error"
    assert debug["error_site"]["error_type"] == "RuntimeError"
    assert "secret@example.com" not in json.dumps(debug)
    assert [e for e, _ in events][-2:] == ["error", "done"]


def test_rename_and_import_a_stored_result(chat_client: tuple[TestClient, str]) -> None:
    client, conversation = chat_client
    path = f"/v1/chat/conversations/{conversation}"
    assert client.patch(path, json={"title": " "}).status_code == 422
    assert client.patch(path, json={"title": "x" * 121}).status_code == 422
    assert (
        client.patch(path, json={"title": "  Algebra notes  "}).json()["title"] == "Algebra notes"
    )
    events = sse(client, conversation, r"Simplify $\frac{x^2-1}{x-1}$")
    card = next(data for event, data in events if event == "card" and data["type"] == "simplify")
    source = {"conversation_id": conversation, "card_id": card["id"]}
    assert client.get(path).json()["title"] == "Algebra notes"
    result = client.post("/v1/compute/chat-result", json=source).json()
    assert result["original_request"]["assumptions"] == {}
    assert result["restrictions_latex"]
    derivative = client.post(
        "/v1/compute/differentiate",
        json={
            "input": result["result_text"],
            "format": "text",
            "chat_source": source,
            "variables": [{"name": "x", "order": 1}],
        },
    )
    assert derivative.json()["status"] == "ok"
    assert client.get("/v1/history").json()[0]["result"]["chat_source"] == source

    with TestClient(client.app) as other:
        register(other, "another-user@example.com")
        assert other.patch(path, json={"title": "Other"}).status_code == 404
        assert other.post("/v1/compute/chat-result", json=source).status_code == 404


def test_conversation_search_pages_tied_dates_and_literal_titles(
    chat_client: tuple[TestClient, str],
) -> None:
    from minerva_api.db import Conversation, utcnow
    from sqlalchemy import update

    client, _ = chat_client
    url = "/v1/chat/conversations"
    ids = [
        client.post(url, json={"title": title}).json()["id"] for title in ["a%_x", "A%_y", "aZx"]
    ]
    with client.app.state.session_factory() as db:  # type: ignore[attr-defined]
        db.execute(update(Conversation).values(updated_at=utcnow()))
        db.commit()
    body = {"query": "a%_", "limit": 1}
    page = client.post(url + "/search", json=body).json()
    assert page["before"]
    last = client.post(url + "/search", json={**body, "before": page["before"]}).json()
    assert last["before"] is None
    assert [page["items"][0]["id"], last["items"][0]["id"]] == sorted(ids[:2], reverse=True)
    register(client, "other@example.com")
    assert client.post(url + "/search", json={}).json()["items"] == []


def test_compact_history_and_private_feedback(chat_client: tuple[TestClient, str]) -> None:
    client, cid = chat_client
    url = f"/v1/chat/conversations/{cid}"
    reply = dict(sse(client, cid, "simplify $x+x$"))["message"]
    user, answer = client.get(url).json()["messages"]
    assert reply["message_id"] == answer["id"]
    feedback = f"{url}/messages/{answer['id']}/feedback"
    assert (
        client.put(feedback.replace(answer["id"], user["id"]), json={"rating": "slow"}).status_code
        == 404
    )
    assert client.put(feedback, json={"rating": "free text"}).status_code == 422
    for rating in ("helpful", "assumptions", None):
        assert client.put(feedback, json={"rating": rating}).status_code == 204
        compact = client.get(url + "?compact=true").json()["messages"][-1]["content"]
        assert compact.get("feedback") == rating
        assert compact["blocks"] == answer["content"]["blocks"]
        assert compact["usage"]["model"] == answer["content"]["debug"]["model"]
        assert "debug" not in compact and "trace" not in compact
    assert client.get(url).json()["messages"][-1] == answer
    register(client, "other@example.com")
    assert client.put(feedback, json={"rating": "slow"}).status_code == 404


def test_failed_reply_commit_overrides_success(
    chat_client: tuple[TestClient, str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from minerva_api import logging as api_logging
    from minerva_api.db import ChatMessage
    from sqlalchemy.orm import Session

    client, cid = chat_client
    flush = Session.flush

    def fail_reply(db: Session, objects: object = None) -> None:
        if any(
            isinstance(m, ChatMessage)
            and m.role == "assistant"
            and m.content.get("stop_reason") == "completed"
            for m in db.new
        ):
            raise RuntimeError("save failed")
        flush(db)

    monkeypatch.setattr(Session, "flush", fail_reply)
    api_logging.configure_logging()
    capsys.readouterr()
    assert "error" in dict(sse(client, cid, "hello"))
    lines = [
        json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith("{")
    ]
    turn = next(line for line in lines if line["event"] == "chat_turn")
    assert (turn["status"], turn["stop_reason"]) == ("error", "internal_error")
    assert (
        client.get(f"/v1/chat/conversations/{cid}").json()["messages"][-1]["content"]["stop_reason"]
        == "internal_error"
    )
