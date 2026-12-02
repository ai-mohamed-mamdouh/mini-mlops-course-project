from unittest.mock import Mock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from mini_mlopscourse_project import main
from mini_mlopscourse_project.core.exceptions import ModelLoadError

URL = "/predict/iris/predict"


@pytest.fixture
def startup(monkeypatch, stats):
    """Use actual lifespan and pipeline; isolate external registry access."""
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    dotenv = Mock()
    tracking = Mock()
    model = Mock()
    model.predict.return_value = np.array([[4.0, 1.0, 0.0]], dtype=np.float32)
    create = Mock(return_value=model)
    monkeypatch.setattr(main, "load_dotenv", dotenv)
    monkeypatch.setattr(main.mlflow, "set_tracking_uri", tracking)
    monkeypatch.setattr(main.ModelFactory, "create", create)
    return model, create, tracking, dotenv


def test_startup_tracking_before_model_load(startup):
    _, create, tracking, dotenv = startup
    trace = Mock()
    trace.attach_mock(dotenv, "dotenv")
    trace.attach_mock(tracking, "tracking")
    trace.attach_mock(create, "create")
    with TestClient(main.app) as client:
        assert client.get("/predict/").json() == "hello from iris router"
        assert main.app.state.iris_service is not None
    assert [c[0] for c in trace.mock_calls[:3]] == ["dotenv", "tracking", "create"]
    tracking.assert_called_once_with("http://localhost:5000")
    create.assert_called_once_with("mlflow")


def test_predict_reuses_model(startup, features):
    model, create, _, _ = startup
    with TestClient(main.app) as client:
        for _ in range(2):
            response = client.post(URL, json={"features": features[:1]})
            assert response.status_code == 200
            data = response.json()
            assert len(data) == 1
            assert data[0]["preds"] == [0]
            np.testing.assert_allclose(sum(data[0]["proba"][0]), 1.0, rtol=1e-6)
    create.assert_called_once()
    assert model.predict.call_count == 2


def test_predict_batch(startup, features):
    model, *_ = startup
    model.predict.return_value = np.array([[4.0, 1.0, 0.0], [0.0, 1.0, 4.0]])
    with TestClient(main.app) as client:
        result = client.post(URL, json={"features": features})
    assert result.status_code == 200
    assert [row["preds"] for row in result.json()] == [[0], [2]]


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"features": None},
        {"features": [1.0, 2.0, 3.0, 4.0]},
        {"features": [["bad"]]},
    ],
)
def test_invalid_payload_returns_422(startup, body):
    model, *_ = startup
    with TestClient(main.app) as client:
        response = client.post(URL, json=body)
    assert response.status_code == 422
    model.predict.assert_not_called()


def test_prediction_exception_handler(startup, features):
    model, *_ = startup
    # Use the actual exception class registered by main.py.
    model.predict.side_effect = main.PredictionError("private details")
    with TestClient(main.app) as client:
        response = client.post(URL, json={"features": features[:1]})
    assert response.status_code == 500
    assert response.json() == {
        "error": "PREDICTION_ERROR",
        "message": "Prediction failed",
    }


def test_startup_fails_if_model_unavailable(startup):
    _, create, *_ = startup
    create.side_effect = ModelLoadError("registry unavailable")
    with (
        pytest.raises(ModelLoadError, match="registry unavailable"),
        TestClient(main.app),
    ):
        pytest.fail("Application started despite model load failure")


def test_openapi_and_unknown_route(startup):
    with TestClient(main.app) as client:
        assert client.get("/openapi.json").status_code == 200
        assert URL in client.get("/openapi.json").json()["paths"]
        assert client.get("/does-not-exist").status_code == 404
