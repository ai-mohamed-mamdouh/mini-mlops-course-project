"""Regression targets: these are expected to fail on the supplied source.

Use pytest --runxfail to expose them as normal failing tests while fixing bugs.
"""

from unittest.mock import Mock

import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from mini_mlopscourse_project import main
from mini_mlopscourse_project.core.exceptions import (
    PostprocessingError,
    PreprocessingError,
)
from mini_mlopscourse_project.models.model import ONNXModel
from mini_mlopscourse_project.processors import PostprocessingStep, PreprocessingStep
from mini_mlopscourse_project.schemas import InputSchema


@pytest.mark.parametrize(
    "features",
    [
        [],
        [[1.0]],
        [[1.0, 2.0, 3.0]],
        [[1.0, 2.0, 3.0, 4.0], [1.0]],
        [[float("nan"), 2.0, 3.0, 4.0]],
        [[float("inf"), 2.0, 3.0, 4.0]],
    ],
)
def test_invalid_iris_features_should_be_rejected(features):
    try:
        InputSchema(features=features)
    except ValidationError:
        return
    assert False, "InputSchema accepted invalid Iris features"


def test_zero_std_should_not_return_nonfinite(stats):
    preprocessor = PreprocessingStep()
    preprocessor.std[0] = 0
    with np.errstate(divide="ignore", invalid="ignore"):
        try:
            result = preprocessor.run(InputSchema(features=[[7.0, 3.0, 1.0, 0.0]]))
        except PreprocessingError:
            return
    assert np.isfinite(result.features).all()


def test_nonfinite_logits_should_be_rejected():
    with np.errstate(invalid="ignore"):
        try:
            PostprocessingStep.run(np.array([[float("nan"), 1.0, 0.0]]))
        except PostprocessingError:
            return
    assert False, "Nonfinite logits were accepted"


def test_real_model_exception_should_reach_registered_handler(
    monkeypatch, stats, session
):
    session.run.side_effect = RuntimeError("inference failed")
    monkeypatch.setattr(main, "load_dotenv", Mock())
    monkeypatch.setattr(main.mlflow, "set_tracking_uri", Mock())
    monkeypatch.setattr(
        main.ModelFactory, "create", Mock(return_value=ONNXModel(session))
    )
    with TestClient(main.app, raise_server_exceptions=False) as client:
        response = client.post(
            "/predict/iris/predict", json={"features": [[5.1, 3.5, 1.4, 0.2]]}
        )
    assert response.status_code == 500
    assert response.headers["content-type"].startswith("application/json")
    assert response.json()["error"] == "PREDICTION_ERROR"


def test_shutdown_should_release_app_state(monkeypatch, stats):
    monkeypatch.setattr(main, "load_dotenv", Mock())
    monkeypatch.setattr(main.mlflow, "set_tracking_uri", Mock())
    monkeypatch.setattr(main.ModelFactory, "create", Mock())
    with TestClient(main.app):
        assert main.app.state.iris_service is not None
    assert getattr(main.app.state, "iris_service", None) is None
