import json
import time

import pytest
from fastapi.testclient import TestClient
from minerva_api.logging import ALLOWED_FIELDS
from minerva_engine import sandbox

from .conftest import PASSWORD, build_app, register


def test_compute_requires_authentication(client: TestClient) -> None:
    r = client.post("/v1/compute/simplify", json={"input": "x"})
    assert r.status_code == 401


def test_simplify_and_history(authed: TestClient) -> None:
    r = authed.post("/v1/compute/simplify", json={"input": r"\sin^2 x + \cos^2 x"})
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["result_text"] == "1"
    assert body["verification"]["passed"] is True
    history = authed.get("/v1/history").json()
    assert len(history) == 1
    assert history[0]["operation"] == "simplify"
    assert history[0]["input"] == r"\sin^2 x + \cos^2 x"
    assert history[0]["id"] == body["calculation_id"]


def test_simplify_reports_the_identities_behind_a_chain(authed: TestClient) -> None:
    body = authed.post(
        "/v1/compute/simplify", json={"input": r"\sin^2 x + \cos^2 x + \tan^2 x"}
    ).json()
    assert body["status"] == "ok"
    assert [s["name"] for s in body["steps"]] == ["trig.pythagorean", "trig.tan_secant"]
    assert body["steps"][0]["verification"]["passed"] is True
    assert body["entries"]["trig.tan_secant"]["title"]
    assert body["verification"]["numeric_points_checked"] >= 4
    assert "not a proof" in body["message"]


def test_simplify_goal_and_target(authed: TestClient) -> None:
    expanded = authed.post(
        "/v1/compute/simplify", json={"input": r"(x+y)^3", "goal": "expand"}
    ).json()
    assert expanded["status"] == "ok" and expanded["steps"][0]["name"] == "alg.binomial_cube_sum"
    rewritten = authed.post(
        "/v1/compute/simplify",
        json={"input": r"\tan x\cos x", "goal": "rewrite", "target": ["sin", "cos"]},
    ).json()
    assert rewritten["result_text"] == "sin(x)"
    bad = authed.post("/v1/compute/simplify", json={"input": "x", "goal": "integrate"})
    assert bad.status_code == 422
    needs_target = authed.post(
        "/v1/compute/simplify", json={"input": "x", "goal": "rewrite"}
    ).json()
    assert needs_target["status"] == "unsupported"


def test_blocked_identity_names_its_conditions_and_assumptions_unlock_it(
    authed: TestClient,
) -> None:
    blocked = authed.post("/v1/compute/simplify", json={"input": r"\log x + \log y"}).json()
    assert blocked["status"] == "conditions_not_satisfied"
    assert blocked["steps"] == []
    unmet = {c["variable"] for c in blocked["blocked"][0]["unmet_conditions"]}
    assert unmet == {"a", "b"}
    assert {c["symbol"] for c in blocked["blocked"][0]["unmet_conditions"]} == {"x", "y"}
    unlocked = authed.post(
        "/v1/compute/simplify",
        json={"input": r"\log x + \log y", "assumptions": {"x": ["positive"], "y": ["positive"]}},
    ).json()
    assert unlocked["status"] == "ok" and unlocked["steps"][0]["name"] == "log.product"


def test_save_false_is_not_stored(authed: TestClient) -> None:
    authed.post("/v1/compute/simplify", json={"input": "x+1", "format": "text", "save": False})
    assert authed.get("/v1/history").json() == []


def test_parse_error_is_reported_not_guessed(authed: TestClient) -> None:
    body = authed.post("/v1/compute/simplify", json={"input": r"\nonsense"}).json()
    assert body["status"] == "parse_error"
    assert body["result_latex"] is None


def test_assumption_changes_result(authed: TestClient) -> None:
    plain = authed.post("/v1/compute/simplify", json={"input": r"\sqrt{x^2}"}).json()
    pos = authed.post(
        "/v1/compute/simplify",
        json={"input": r"\sqrt{x^2}", "assumptions": {"x": ["positive"]}},
    ).json()
    # Without assumptions the handbook's sqrt(a**2) identities match but are not applied: the
    # response says so (conditions_not_satisfied) instead of a bare "unchanged", and the input comes back.
    assert plain["status"] == "conditions_not_satisfied"
    assert plain["result_latex"] == plain["input_latex"]
    assert {b["rule_id"] for b in plain["blocked"]} == {
        "radical.sqrt_square_abs",
        "radical.sqrt_square_nonneg",
    }
    assert pos["result_text"] == "x"


def test_unknown_assumption_rejected(authed: TestClient) -> None:
    r = authed.post("/v1/compute/simplify", json={"input": "x", "assumptions": {"x": ["evil"]}})
    assert r.status_code == 422


def test_oversized_input_rejected(authed: TestClient) -> None:
    r = authed.post("/v1/compute/simplify", json={"input": "x+" * 3000 + "x"})
    assert r.status_code == 422


def test_differentiate_and_history(authed: TestClient) -> None:
    r = authed.post(
        "/v1/compute/differentiate",
        json={"input": "x**5", "format": "text", "variables": [{"name": "x", "order": 2}]},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["result_text"] == "20*x**3"
    assert body["verification"]["passed"] is True
    assert [s["latex"] for s in body["steps"]] == ["5 x^{4}", "20 x^{3}"]
    (item,) = authed.get("/v1/history").json()
    assert item["operation"] == "differentiate"
    assert item["id"] == body["calculation_id"]
    assert item["result"]["variables"] == [{"name": "x", "order": 2}]


def test_integrate_and_history(authed: TestClient) -> None:
    r = authed.post(
        "/v1/compute/integrate", json={"input": "x*cos(x)", "format": "text", "variable": "x"}
    )
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["verification"]["passed"] is True
    (item,) = authed.get("/v1/history").json()
    assert item["operation"] == "integrate"
    assert item["id"] == body["calculation_id"]
    assert item["result"]["variable"] == "x"


def test_integrate_failure_is_saved_with_its_variable(authed: TestClient) -> None:
    body = authed.post(
        "/v1/compute/integrate", json={"input": "exp(x**x)", "format": "text", "variable": "x"}
    ).json()
    assert body["status"] == "unsupported"
    assert body["result_latex"] is None
    assert (
        authed.post("/v1/compute/integrate", json={"input": "x", "variable": ""}).status_code == 422
    )


def test_integrate_requires_authentication(client: TestClient) -> None:
    body = {"input": "x", "format": "text", "variable": "x"}
    assert client.post("/v1/compute/integrate", json=body).status_code == 401


def test_differentiate_mixed_partial_and_assumptions(authed: TestClient) -> None:
    mixed = authed.post(
        "/v1/compute/differentiate",
        json={
            "input": "x**2*y**3",
            "format": "text",
            "variables": [{"name": "x"}, {"name": "y"}],
        },
    ).json()
    assert mixed["result_text"] == "6*x*y**2"
    plain = authed.post(
        "/v1/compute/differentiate",
        json={"input": "abs(x)", "format": "text", "variables": [{"name": "x"}]},
    ).json()
    assert plain["status"] == "unsupported"
    assert plain["result_latex"] is None
    real = authed.post(
        "/v1/compute/differentiate",
        json={
            "input": "abs(x)",
            "format": "text",
            "assumptions": {"x": ["real"]},
            "variables": [{"name": "x"}],
        },
    ).json()
    assert real["result_text"] == "sign(x)"
    assert real["restrictions_latex"] == [r"x \neq 0"]


def test_differentiate_validation(authed: TestClient) -> None:
    url = "/v1/compute/differentiate"
    for variables in ([], [{"name": "x", "order": 11}], [{"name": "x", "order": 0}]):
        r = authed.post(url, json={"input": "x", "variables": variables})
        assert r.status_code == 422
    five = [{"name": n} for n in "abcde"]
    assert authed.post(url, json={"input": "x", "variables": five}).status_code == 422
    too_deep = [{"name": "x", "order": 6}, {"name": "y", "order": 5}]
    body = authed.post(url, json={"input": "x*y", "format": "text", "variables": too_deep}).json()
    assert body["status"] == "unsupported"
    assert (
        authed.post(url, json={"input": "x" * 3000, "variables": [{"name": "x"}]}).status_code
        == 422
    )
    parse = authed.post(url, json={"input": r"\nonsense", "variables": [{"name": "x"}]}).json()
    assert parse["status"] == "parse_error"


def test_differentiate_requires_authentication(client: TestClient) -> None:
    body = {"input": "x", "variables": [{"name": "x"}]}
    assert client.post("/v1/compute/differentiate", json=body).status_code == 401


def test_identities_endpoint(authed: TestClient) -> None:
    r = authed.post("/v1/compute/identities", json={"input": r"\log(xy)"})
    assert r.status_code == 200
    matches = {m["entry"]["id"]: m["application"] for m in r.json()["matches"]}
    assert matches["log.product"]["applicability"] == "conditions_not_satisfied"
    r2 = authed.post(
        "/v1/compute/identities",
        json={"input": r"\log(xy)", "assumptions": {"x": ["positive"], "y": ["positive"]}},
    )
    matches2 = {m["entry"]["id"]: m["application"] for m in r2.json()["matches"]}
    assert matches2["log.product"]["applicability"] == "applicable"


def test_identities_endpoint_offers_the_triple_angle_not_a_halved_double_angle(
    authed: TestClient,
) -> None:
    """Handbook growth and the matcher fix, seen through the real endpoint."""
    r = authed.post("/v1/compute/identities", json={"input": r"\sin(3x)"})
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    applicable = {
        m["entry"]["id"]: m
        for m in body["matches"]
        if m["application"]["applicability"] == "applicable"
    }
    assert "trig.triple_sin" in applicable
    assert "trig.double_sin" not in applicable  # would need a = 3x/2
    triple = applicable["trig.triple_sin"]
    assert triple["entry"]["verification"] in {"symbolic", "numeric"}
    assert triple["entry"]["reference"]["source"] == "DLMF"
    assert triple["application"]["verification"]["passed"] is True


def test_tensor_endpoint(authed: TestClient) -> None:
    r = authed.post(
        "/v1/compute/tensor/canonicalize",
        json={
            "input": "S(a,b)*A(-a,-b)",
            "tensors": {
                "S": {"rank": 2, "symmetry": "symmetric"},
                "A": {"rank": 2, "symmetry": "antisymmetric"},
            },
        },
    )
    assert r.status_code == 200
    assert r.json()["result_text"] == "0"


def _slow_worker(*args: object) -> None:
    time.sleep(30)


def test_resource_limit_surfaces_as_status(monkeypatch: pytest.MonkeyPatch) -> None:
    app = build_app(compute_timeout_seconds=2.0, compute_max_concurrency=1)
    with TestClient(app) as c:
        register(c)
        # Exercise the real child timeout and slot release independently of SymPy's speed.
        with monkeypatch.context() as patch:
            patch.setattr(sandbox, "_child_main", _slow_worker)
            body = c.post("/v1/compute/simplify", json={"input": "x+y"}).json()
        assert body["status"] == "resource_limit"
        # the server is still healthy afterwards
        assert c.post("/v1/compute/simplify", json={"input": "x+y"}).json()["status"] == "unchanged"


def test_history_is_isolated_per_user(app) -> None:  # type: ignore[no-untyped-def]
    with TestClient(app) as a, TestClient(app) as b:
        register(a, "a@example.com")
        register(b, "b@example.com")
        created = a.post("/v1/compute/simplify", json={"input": "x*x", "format": "text"}).json()
        cid = created["calculation_id"]
        assert len(a.get("/v1/history").json()) == 1
        assert b.get("/v1/history").json() == []
        assert b.get(f"/v1/history/{cid}").status_code == 404
        assert b.delete(f"/v1/history/{cid}").status_code == 404
        assert a.get(f"/v1/history/{cid}").status_code == 200
        assert a.delete(f"/v1/history/{cid}").status_code == 200
        assert a.get("/v1/history").json() == []


def test_clear_history(authed: TestClient) -> None:
    for expr in ("x+1", "y+1"):
        authed.post("/v1/compute/simplify", json={"input": expr, "format": "text"})
    assert len(authed.get("/v1/history").json()) == 2
    assert authed.delete("/v1/history").status_code == 204
    assert authed.get("/v1/history").json() == []


def test_logs_never_contain_user_input(capsys) -> None:  # type: ignore[no-untyped-def]
    marker = "zzMARKERzz"
    app = build_app()  # created now so logs hit capsys
    with TestClient(app) as c:
        register(c)
        c.post("/v1/compute/simplify", json={"input": f"{marker} + 1", "format": "text"})
        c.post(
            "/v1/compute/differentiate",
            json={"input": f"{marker} * x", "format": "text", "variables": [{"name": "x"}]},
        )
        c.post("/v1/auth/login", json={"email": "ada@example.com", "password": PASSWORD})
    out = capsys.readouterr().out
    assert "compute" in out  # something was logged
    assert marker not in out
    assert PASSWORD not in out
    assert "ada@example.com" not in out


def test_series_and_history(authed: TestClient) -> None:
    r = authed.post(
        "/v1/compute/series",
        json={"input": "exp(x)", "format": "text", "variable": "x", "order": 3},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["result_text"] == "x**3/6 + x**2/2 + x + 1"
    assert body["verification"]["passed"] is True
    assert [t["power"] for t in body["terms"]] == [0, 1, 2, 3]
    (item,) = authed.get("/v1/history").json()
    assert item["operation"] == "series"
    assert item["id"] == body["calculation_id"]
    assert item["result"]["order"] == 3 and item["result"]["variable"] == "x"


def test_series_about_a_point_and_failures_keep_the_request(authed: TestClient) -> None:
    url = "/v1/compute/series"
    shifted = authed.post(
        url,
        json={
            "input": "log(x)",
            "format": "text",
            "variable": "x",
            "point": "1",
            "order": 2,
            "assumptions": {"x": ["positive"]},
        },
    ).json()
    assert shifted["status"] == "ok"
    pole = authed.post(
        url, json={"input": "1/x", "format": "text", "variable": "x", "order": 3}
    ).json()
    assert pole["status"] == "unsupported" and pole["result_latex"] is None
    items = authed.get("/v1/history").json()
    failed = next(i for i in items if i["status"] == "unsupported")
    assert failed["result"]["variable"] == "x" and failed["result"]["order"] == 3


def test_series_validation(authed: TestClient) -> None:
    url = "/v1/compute/series"
    for extra in ({"order": 0}, {"order": 13}, {"variable": ""}):
        body = {"input": "x", "variable": "x", **extra}
        assert authed.post(url, json=body).status_code == 422
    assert authed.post(url, json={"input": "x" * 3000, "variable": "x"}).status_code == 422
    parse = authed.post(url, json={"input": r"\nonsense", "variable": "x"}).json()
    assert parse["status"] == "parse_error"
    infinity = authed.post(
        url, json={"input": "x", "format": "text", "variable": "x", "point": "oo"}
    ).json()
    assert infinity["status"] == "unsupported"


def test_series_requires_authentication(client: TestClient) -> None:
    body = {"input": "x", "variable": "x"}
    assert client.post("/v1/compute/series", json=body).status_code == 401


def test_integrate_definite_and_history(authed: TestClient) -> None:
    r = authed.post(
        "/v1/compute/integrate",
        json={"input": "sin(x)", "format": "text", "variable": "x", "lower": "0", "upper": "pi"},
    )
    body = r.json()
    assert r.status_code == 200 and body["status"] == "ok"
    assert body["definite"] is True and body["result_text"] == "2"
    assert body["quadrature"]["passed"] is True
    (item,) = authed.get("/v1/history").json()
    assert item["result"]["lower_latex"] == "0" and item["result"]["variable"] == "x"
    half = authed.post(
        "/v1/compute/integrate",
        json={"input": "x", "format": "text", "variable": "x", "lower": "0"},
    ).json()
    assert half["status"] == "parse_error"


MATRIX_REGRESSION = {
    "input": r"\exp(wA)\exp(-wB)",
    "matrices": [
        {"name": "A", "entries": [["1", "0"], ["0", "2"]]},
        {"name": "B", "entries": [["0", "1"], ["0", "0"]]},
    ],
    "action": "integrate",
    "variable": "w",
    "lower": "0",
    "upper": "1",
}


def test_matrix_calculus_regression_and_history(authed: TestClient) -> None:
    r = authed.post("/v1/compute/matrix", json=MATRIX_REGRESSION)
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["result_kind"] == "explicit" and body["evaluated"] is True
    assert body["result_entries"][0][1] == "-1"
    assert body["verification"]["passed"] is True
    assert body["method"] == "sylvester_reduction"
    (item,) = authed.get("/v1/history").json()
    assert item["operation"] == "matrix_calculus"
    assert item["id"] == body["calculation_id"]
    # the declarations are stored so that the workbench can restore the form
    assert item["result"]["request"]["variable"] == "w"
    assert [m["name"] for m in item["result"]["request"]["matrices"]] == ["A", "B"]


def test_matrix_calculus_reports_a_reduction_as_not_evaluated(authed: TestClient) -> None:
    body = authed.post(
        "/v1/compute/matrix",
        json={
            "input": r"\exp(tP)\exp(tQ)",
            "matrices": [{"name": "P", "rows": 2}, {"name": "Q", "rows": 2}],
            "action": "integrate",
            "variable": "t",
            "lower": "0",
            "upper": "1",
        },
    ).json()
    assert body["status"] == "ok"
    assert body["evaluated"] is False and body["result_kind"] == "representation"
    assert body["equation_latex"]


def test_matrix_calculus_failures_and_validation(authed: TestClient) -> None:
    mats = [{"name": "A", "rows": 2}, {"name": "B", "rows": 2}]
    body = authed.post(
        "/v1/compute/matrix", json={"input": r"\exp(A)\exp(B)", "matrices": mats}
    ).json()
    assert body["status"] == "conditions_not_satisfied" and body["result_latex"] is None
    body = authed.post(
        "/v1/compute/matrix",
        json={"input": "AB", "matrices": [{"name": "A", "rows": 2, "cols": 3}, mats[1]]},
    ).json()
    assert body["status"] == "parse_error"
    assert authed.post("/v1/compute/matrix", json={"input": "A", "matrices": []}).status_code == 422
    assert (
        authed.post(
            "/v1/compute/matrix", json={"input": "A", "matrices": [{"name": "A"}]}
        ).status_code
        == 422
    )
    assert (
        authed.post(
            "/v1/compute/matrix",
            json={"input": "A", "matrices": mats, "action": "invert"},
        ).status_code
        == 422
    )


def test_matrix_calculus_requires_authentication(client: TestClient) -> None:
    assert client.post("/v1/compute/matrix", json=MATRIX_REGRESSION).status_code == 401


def test_matrix_calculus_logs_no_user_input(capsys) -> None:  # type: ignore[no-untyped-def]
    marker = "zzMATRIXMARKERzz"
    app = build_app()
    with TestClient(app) as c:
        register(c)
        c.post(
            "/v1/compute/matrix",
            json={"input": rf"\exp(t{marker})", "matrices": [{"name": marker, "rows": 2}]},
        )
    out = capsys.readouterr().out
    assert "compute" in out and marker not in out


# -- matrix calculus: Frechet derivative, Duhamel integral, evolution operator, diagnostics ---------
def test_matrix_frechet_derivative_and_trace_id(authed: TestClient) -> None:
    r = authed.post(
        "/v1/compute/matrix",
        json={
            "input": r"\exp(t^2 A + t B)",
            "matrices": [{"name": "A", "rows": 2}, {"name": "B", "rows": 2}],
            "action": "differentiate",
            "variable": "t",
            "trace_id": "client-supplied-id",  # never accepted from the client
        },
    )
    body = r.json()
    assert body["status"] == "ok" and body["method"] == "exp_frechet_derivative"
    assert body["result_kind"] == "representation" and body["evaluated"] is False
    assert body["blocked"] and body["verification"]["passed"] is True
    diagnostics = body["diagnostics"]
    assert diagnostics["trace_id"] == r.headers["X-Request-ID"] != "client-supplied-id"
    assert diagnostics["method"] == "exp_frechet_derivative"
    assert [m["id"] for m in diagnostics["methods_tried"]][-1] == "exp_frechet_derivative"


def test_matrix_duhamel_and_time_dependent_requests(authed: TestClient) -> None:
    mats = [{"name": "A", "rows": 2}, {"name": "B", "rows": 2}]
    r = authed.post(
        "/v1/compute/matrix",
        json={
            "input": r"\exp((t-s)A) B \exp(sA)",
            "matrices": mats,
            "commuting": [["A", "B"]],
            "action": "integrate",
            "variable": "s",
            "lower": "0",
            "upper": "t",
        },
    ).json()
    assert r["status"] == "ok" and r["method"] == "duhamel" and r["result_kind"] == "expression"
    r = authed.post(
        "/v1/compute/matrix",
        json={
            "input": r"\exp(A(t))",
            "matrices": [{"name": "A", "rows": 2, "depends_on": "t"}],
            "self_commuting": ["A"],
            "action": "differentiate",
            "variable": "t",
        },
    ).json()
    assert r["status"] == "ok" and r["method"] == "exp_derivative"
    r = authed.post(
        "/v1/compute/matrix",
        json={
            "input": r"A(t)",
            "matrices": [{"name": "A", "entries": [["0", "t"], ["-1", "0"]]}],
            "action": "evolve",
            "variable": "t",
            "upper": "1",
            "save": True,
        },
    ).json()
    assert r["status"] == "ok" and r["result_kind"] == "numeric" and r["evaluated"] is False
    assert r["verification"]["symbolic_zero"] is None  # never described as proved
    assert r["diagnostics"]["verification"] == "rk4+backward+liouville"
    item = next(i for i in authed.get("/v1/history").json() if i["id"] == r["calculation_id"])
    assert item["result"]["request"]["action"] == "evolve"
    assert "trace_id" not in item["result"]["request"]
    # the end of the span is never chosen for the user
    r = authed.post(
        "/v1/compute/matrix",
        json={
            "input": r"A(t)",
            "matrices": [{"name": "A", "entries": [["0", "t"], ["-1", "0"]]}],
            "action": "evolve",
            "variable": "t",
        },
    ).json()
    assert r["status"] == "unsupported" and "end time" in r["message"]


def test_matrix_calculus_checks_links_like_the_other_operations(authed: TestClient) -> None:
    r = authed.post(
        "/v1/compute/matrix",
        json={
            "input": "A",
            "matrices": [{"name": "A", "rows": 2}],
            "save": True,
            "derivation_id": "00000000-0000-0000-0000-000000000000",
        },
    )
    assert r.status_code in (404, 422)


def test_matrix_calculus_logs_diagnostic_counters_only(capsys) -> None:  # type: ignore[no-untyped-def]
    marker = "zzDIAGMARKERzz"
    app = build_app()
    with TestClient(app) as c:
        register(c)
        response = c.post(
            "/v1/compute/matrix",
            json={
                "input": f"exp(t**2*{marker} + t*B)",
                "format": "text",
                "matrices": [{"name": marker, "rows": 2}, {"name": "B", "rows": 2}],
                "action": "differentiate",
                "variable": "t",
            },
        )
    out = capsys.readouterr().out
    assert response.json()["status"] == "ok" and marker not in out
    compute = next(
        json.loads(line)
        for line in out.splitlines()
        if line.startswith("{") and '"event": "compute"' in line
    )
    assert compute["matrix_method"] == "exp_frechet_derivative"
    assert compute["result_kind"] == "representation" and compute["commutation"] == "not_used"
    assert compute["trace_id"] == response.headers["X-Request-ID"]
    assert isinstance(compute["verify_ms"], int)
    assert set(compute) <= ALLOWED_FIELDS


def test_conserved_quantities_endpoint_and_search_logs(capsys) -> None:  # type: ignore[no-untyped-def]
    marker = "zzMARKERzz"
    # The search takes about 7 s here and 20 s or more on a loaded CI runner; the 30 s default of the
    # test app turned that into `resource_limit`. The search itself is unchanged.
    app = build_app(compute_timeout_seconds=90.0)
    with TestClient(app) as c:
        register(c)
        r = c.post(
            "/v1/compute/conserved",
            json={
                "function": rf"\frac{{1}}{{2}}m(\dot{{r}}^2+r^2\dot{{\theta}}^2)+\frac{{k_{{{marker}}}}}{{r}}",
                "coordinates": ["r", "theta"],
                "budget": "thorough",  # the search's own wall-clock limit must not depend on runner load
            },
        )
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["status"] == "ok"
        assert sum(k["kind"] == "new" for k in body["constants"]) == 2
        assert body["independence"]["rank_lower"] == 3
        # Four coordinates are searched since issue #152; five are a validation error.
        four = c.post(
            "/v1/compute/conserved",
            json={
                "function": r"\frac{1}{2}(\dot{a}^2+\dot{b}^2+\dot{c}^2+\dot{d}^2-a^2-b^2-c^2-d^2)",
                "coordinates": ["a", "b", "c", "d"],
                "budget": "quick",
            },
        )
        assert four.status_code == 200, four.text
        assert four.json()["status"] == "ok" and len(four.json()["constants"]) == 7
        bad = c.post(
            "/v1/compute/conserved",
            json={"function": "x", "coordinates": ["a", "b", "c", "d", "e"]},
        )
        assert bad.status_code == 422
    out = capsys.readouterr().out
    assert "invariant_search.started" in out and "invariant_search.completed" in out
    assert "invariant_search.nullspace_computed" in out and '"rank"' in out
    assert marker not in out and "theta" not in out and "\\frac" not in out
    assert "request_id" in out  # the trace id that ties the stages together
    assert "ada@example.com" not in out


def test_conserved_quantities_requires_login(client: TestClient) -> None:
    r = client.post("/v1/compute/conserved", json={"function": "x", "coordinates": ["x"]})
    assert r.status_code == 401


GEOMETRY_POLAR = {
    "coordinates": ["r", "theta"],
    "metric": [["1", "0"], ["0", "r^2"]],
    "format": "text",
    "assumptions": {"r": ["positive"]},
    "quantities": ["christoffel", "ricci_scalar", "geodesics"],
}


def test_geometry_regression_and_history(authed: TestClient) -> None:
    r = authed.post("/v1/compute/geometry", json=GEOMETRY_POLAR)
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["dimension"] == 2
    by_kind = {q["kind"]: q for q in body["quantities"]}
    assert by_kind["ricci_scalar"]["scalar_text"] == "0"
    assert {c["text"] for c in by_kind["geodesics"]["components"]} == {
        "r_ddot = r*theta_dot**2",
        "theta_ddot = -2*r_dot*theta_dot/r",
    }
    assert all(q["verification"]["numeric_passed"] for q in body["quantities"])
    assert body["conventions"] and body["diagnostics"]
    (item,) = authed.get("/v1/history").json()
    assert item["operation"] == "geometry" and item["id"] == body["calculation_id"]
    # the whole problem is stored so that the workbench can restore the form
    assert item["result"]["request"]["metric"] == GEOMETRY_POLAR["metric"]
    assert item["result"]["request"]["coordinates"] == ["r", "theta"]
    assert "save" not in item["result"]["request"]


def test_geometry_the_same_problem_can_be_sent_again_for_other_quantities(
    authed: TestClient,
) -> None:
    first = authed.post("/v1/compute/geometry", json=GEOMETRY_POLAR).json()
    again = authed.post(
        "/v1/compute/geometry", json={**GEOMETRY_POLAR, "quantities": ["riemann", "einstein"]}
    ).json()
    assert again["status"] == "ok" and again["metric_latex"] == first["metric_latex"]
    assert [q["kind"] for q in again["quantities"]] == ["riemann", "einstein"]


def test_geometry_failures_are_statuses_and_bad_shapes_are_422(authed: TestClient) -> None:
    degenerate = {**GEOMETRY_POLAR, "metric": [["1", "0"], ["0", "0"]]}
    body = authed.post("/v1/compute/geometry", json=degenerate).json()
    assert body["status"] == "unsupported" and "degenerate" in body["message"]
    asymmetric = {**GEOMETRY_POLAR, "metric": [["1", "x"], ["0", "1"]]}
    assert authed.post("/v1/compute/geometry", json=asymmetric).json()["status"] == "parse_error"
    undeclared = {**GEOMETRY_POLAR, "metric": [["f(r)", "0"], ["0", "1"]]}
    assert authed.post("/v1/compute/geometry", json=undeclared).json()["status"] == "parse_error"
    for bad in (
        {**GEOMETRY_POLAR, "quantities": []},
        {**GEOMETRY_POLAR, "quantities": ["levitation"]},
        {**GEOMETRY_POLAR, "coordinates": []},
        {**GEOMETRY_POLAR, "metric": [["x" * 400, "0"], ["0", "1"]]},
    ):
        assert authed.post("/v1/compute/geometry", json=bad).status_code == 422


def test_geometry_supports_declared_functions_and_tensor_fields(authed: TestClient) -> None:
    body = authed.post(
        "/v1/compute/geometry",
        json={
            "coordinates": ["t", "x"],
            "metric": [["-1", "0"], ["0", "a(t)^2"]],
            "format": "text",
            "functions": [{"name": "a", "args": ["t"]}],
            "quantities": ["ricci_scalar", "covariant_derivative"],
            "tensor": {"variance": ["up"], "components": ["1", "0"]},
        },
    ).json()
    assert body["status"] == "ok"
    kinds = {q["kind"]: q for q in body["quantities"]}
    assert kinds["covariant_derivative"]["components"][0]["indices"] == [1, 1]


def test_geometry_does_not_save_into_another_users_derivation(
    authed: TestClient, client: TestClient
) -> None:
    other = TestClient(client.app)
    register(other, "grace@example.com")
    derivation = other.post("/v1/derivations", json={}).json()["id"]
    r = authed.post("/v1/compute/geometry", json={**GEOMETRY_POLAR, "derivation_id": derivation})
    assert r.status_code == 404


def test_geometry_requires_authentication(client: TestClient) -> None:
    assert client.post("/v1/compute/geometry", json=GEOMETRY_POLAR).status_code == 401


def test_geometry_logs_no_user_input(capsys) -> None:  # type: ignore[no-untyped-def]
    marker = "zzGEOMARKERzz"
    app = build_app()
    with TestClient(app) as c:
        register(c)
        c.post(
            "/v1/compute/geometry",
            json={
                "coordinates": ["x", marker],
                "metric": [["1", "0"], ["0", f"({marker})^2 + 1"]],
                "format": "text",
                "quantities": ["christoffel"],
                "functions": [{"name": "fzzFUNCzz", "args": [marker]}],
            },
        )
    out = capsys.readouterr().out
    assert "compute" in out and marker not in out and "fzzFUNCzz" not in out


def _events(out: str) -> list[dict]:  # type: ignore[type-arg]
    import json

    events = []
    for line in out.splitlines():
        try:
            events.append(json.loads(line))
        except ValueError:
            continue
    return events


def test_geometry_logs_one_event_per_stage_with_counters_only(capsys) -> None:  # type: ignore[no-untyped-def]
    from minerva_api.logging import ALLOWED_FIELDS

    marker = "zzGEOSTAGEzz"
    with TestClient(build_app()) as c:
        register(c)
        c.post(
            "/v1/compute/geometry",
            json={
                "coordinates": ["r", "theta"],
                "metric": [["1", "0"], ["0", f"r^2 + 0*{marker}"]],
                "format": "text",
                "assumptions": {"r": ["positive"]},
                "quantities": ["christoffel", "riemann"],
            },
        )
    out = capsys.readouterr().out
    assert marker not in out and "theta" not in out and "r^2" not in out
    events = _events(out)
    stages = [e for e in events if e.get("event") == "geometry_stage"]
    names = {e["stage"] for e in stages}
    assert {"setup", "determinant", "christoffel", "christoffel:verify", "riemann"} <= names
    for e in stages:
        assert set(e) <= ALLOWED_FIELDS  # nothing outside the allow-list reaches the log
        assert e["operation"] == "geometry" and e["dimension"] == 2
        assert isinstance(e["duration_ms"], int) and e["status"] in {"ok", "failed", "skipped"}
        assert e.get("request_id")  # the stage can be tied to the request
    summary = next(e for e in events if e.get("event") == "geometry")
    assert summary["quantities"] == ["christoffel", "riemann"] and summary["dimension"] == 2


def test_a_failed_stage_is_logged_with_its_failure_category(capsys) -> None:  # type: ignore[no-untyped-def]
    with TestClient(build_app()) as c:
        register(c)
        c.post(
            "/v1/compute/geometry",
            json={
                "coordinates": ["x", "y"],
                "metric": [["1", "0"], ["0", "0"]],
                "format": "text",
                "quantities": ["christoffel"],
            },
        )
    stages = [e for e in _events(capsys.readouterr().out) if e.get("event") == "geometry_stage"]
    failed = [e for e in stages if e["status"] == "failed"]
    assert (
        failed and failed[0]["stage"] == "inverse_metric" and failed[0]["failure"] == "unsupported"
    )


def test_inspect_converts_only_when_parser_and_exclusions_agree(authed: TestClient) -> None:
    def inspect(source: str, format: str, target: str) -> dict:  # type: ignore[type-arg]
        response = authed.post(
            "/v1/compute/inspect",
            json={
                "input": source,
                "format": format,
                "target": target,
            },
        )
        assert response.status_code == 200
        return response.json()  # type: ignore[no-any-return]

    exact = inspect(r"x^2 + \pi", "latex", "text")
    assert exact["status"] == "ok"
    assert exact["converted"] == "x**2 + pi"
    assert inspect(r"\frac{x-1}{x-1}", "latex", "text")["converted"] is None
    assert inspect("I + 1", "text", "latex")["converted"] is not None
    assert inspect(r"\frac{x}{", "latex", "text")["status"] == "parse_error"
    assert authed.get("/v1/history").json() == []


@pytest.mark.parametrize(
    ("operation", "first_request"),
    [
        ("simplify", {"input": "(x**2-1)/(x-1)"}),
        (
            "differentiate",
            {
                "input": "(x+abs(x))/2",
                "assumptions": {"x": ["real"]},
                "variables": [{"name": "x"}],
            },
        ),
    ],
)
def test_continuation_carries_restrictions_and_blocks_integration(
    authed: TestClient, operation: str, first_request: dict[str, object]
) -> None:
    derivation = authed.post("/v1/derivations").json()["id"]
    source = authed.post(
        f"/v1/compute/{operation}",
        json={
            **first_request,
            "format": "text",
            "derivation_id": derivation,
        },
    ).json()
    assert source["restrictions_latex"]
    payload = {
        "input": source["result_text"],
        "format": "text",
        "assumptions": first_request.get("assumptions", {}),
        "derivation_id": derivation,
        "parent_id": source["calculation_id"],
    }
    blocked = authed.post("/v1/compute/integrate", json={**payload, "variable": "x"})
    assert blocked.status_code == 422
    derivative = authed.post(
        "/v1/compute/differentiate",
        json={
            **payload,
            "variables": [{"name": "y", "order": 1}],
        },
    ).json()
    assert derivative["status"] == "ok"
    saved = authed.get(f"/v1/derivations/{derivation}").json()["steps"][-1]
    assert saved["result"]["inherited_domain"]["restrictions_latex"] == source["restrictions_latex"]
