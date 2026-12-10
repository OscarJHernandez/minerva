"""The finite Gaussian computation is available from the API and registered chat tool."""

from fastapi.testclient import TestClient
from minerva_api.agent.tools import ToolContext, execute
from minerva_engine import Engine
from minerva_knowledge import KnowledgeBase

PREDICT = {
    "action": "predict",
    "mean": ["1"],
    "covariance": [["2"]],
    "matrix": [["2"]],
    "offset": ["1"],
    "noise_covariance": [["3"]],
    "independent_noise": True,
}


def test_linear_gaussian_api(authed: TestClient) -> None:
    response = authed.post("/v1/compute/linear-gaussian", json=PREDICT)
    assert response.status_code == 200
    output = response.json()
    assert output["status"] == "ok" and output["checks"][0]["passed"]
    assert output["mean_text"] == ["3"] and output["covariance_text"] == [["11"]]


def test_nested_json_numbers_are_read_as_decimals(authed: TestClient) -> None:
    response = authed.post(
        "/v1/compute/linear-gaussian",
        json={**PREDICT, "mean": [0.1], "matrix": [[2]], "offset": [0.2]},
    )
    assert response.status_code == 200 and response.json()["mean_text"] == ["2/5"]


def test_registered_chat_tool_exposes_reusable_prediction_and_verified_card() -> None:
    ctx = ToolContext(engine=Engine(), kb=KnowledgeBase.load())
    prediction = execute("linear_gaussian", PREDICT, ctx)
    assert prediction.status == "ok" and prediction.card.type == "field_tool"
    assert '"mean": ["3"], "covariance": [["11"]]' in prediction.for_model
    assert prediction.evidence and prediction.evidence.check == "numeric"
    posterior = execute(
        "linear_gaussian",
        {
            **PREDICT,
            "action": "condition",
            "matrix": [["3"]],
            "offset": ["-1"],
            "noise_covariance": [["4"]],
            "observation": ["10"],
            "mean": prediction.card.data["mean_text"],
            "covariance": prediction.card.data["covariance_text"],
        },
        ctx,
    )
    assert posterior.status == "ok"
    assert posterior.card.data["mean_text"] == ["375/103"]
    assert posterior.card.data["covariance_text"] == [["44/103"]]
    rows = {row["label"]: row["latex"] for row in posterior.card.data["rows"]}
    assert r"\frac{103}{44}" in rows["quadratic coefficient (posterior precision)"]
    assert r"\frac{375}{44}" in rows["information vector in the prior times likelihood"]
    assert posterior.card.data["innovation_text"] == ["2"]
