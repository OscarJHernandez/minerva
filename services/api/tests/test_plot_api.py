"""POST /v1/compute/plot: sampled curves, refusals with a reason, nothing stored, nothing logged but enums."""

from fastapi.testclient import TestClient

from .conftest import build_app, register

PLOT = "/v1/compute/plot"


def test_plot_requires_authentication(client: TestClient) -> None:
    body = {
        "curves": [{"expression": "x", "variable": "x"}],
        "window": {"lower": "0", "upper": "1"},
    }
    assert client.post(PLOT, json=body).status_code == 401


def test_a_function_and_a_density_are_sampled(authed: TestClient) -> None:
    r = authed.post(
        PLOT,
        json={
            "curves": [{"expression": "1/x", "variable": "x"}],
            "window": {"lower": "-1", "upper": "1"},
        },
    )
    assert r.status_code == 200, r.text
    curve = r.json()["curves"][0]
    assert curve["kind"] == "function" and len(curve["segments"]) == 2
    assert curve["excluded"] == [{"x": 0.0, "reason": "pole"}]
    density = authed.post(
        PLOT, json={"curves": [{"family": "normal", "parameters": {"mu": "0", "sigma": "1"}}]}
    ).json()["curves"][0]
    assert density["kind"] == "density" and density["window_chosen_by_engine"] is True
    assert 0 < density["tail_mass"] < 2e-6


def test_refusals_carry_a_reason_and_no_curve(authed: TestClient) -> None:
    for body, reason in (
        ({"curves": [{"expression": "x^2", "variable": "x"}]}, "window_missing"),
        (
            {"curves": [{"family": "normal", "parameters": {"mu": "m", "sigma": "1"}}]},
            "not_numeric",
        ),
        ({"curves": [{"family": "normal", "parameters": {"mu": "0"}}]}, "parameter_missing"),
    ):
        out = authed.post(PLOT, json=body).json()
        assert out["status"] != "ok" and out["reason"] == reason and out["curves"] == []


def test_nothing_is_stored_and_the_log_never_holds_the_input(capsys) -> None:  # type: ignore[no-untyped-def]
    marker = "zzmarkerzz"
    app = build_app()
    with TestClient(app) as c:
        register(c)
        body = {
            "curves": [{"expression": f"{marker}*x", "variable": "x"}],
            "window": {"lower": "0", "upper": "1"},
        }
        assert c.post(PLOT, json=body).status_code == 200
        assert c.get("/v1/history").json() == [] or all(
            row.get("operation") != "plot" for row in c.get("/v1/history").json()
        )
    out = capsys.readouterr().out
    assert marker not in out
    assert '"operation": "plot"' in out or "operation=plot" in out or '"plot"' in out
