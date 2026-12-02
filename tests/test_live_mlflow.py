"""Optional smoke test against the actual registered model and Iris statistics."""

import os
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from mini_mlopscourse_project import main


@pytest.mark.skipif(
    os.getenv("RUN_LIVE_MLFLOW") != "1",
    reason="Opt in with RUN_LIVE_MLFLOW=1; requires registry and real artifacts",
)
def test_live_registered_iris_model(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(root)
    for filename in ("mean.npy", "std.npy"):
        assert (root / "artifacts" / "iris" / filename).is_file(), (
            f"Missing Iris statistics: {filename}"
        )
    # Real FastAPI startup, actual localhost MLflow, actual ONNX Runtime.
    with TestClient(main.app) as client:
        response = client.post(
            "/predict/iris/predict", json={"features": [[5.1, 3.5, 1.4, 0.2]]}
        )
        assert response.status_code == 200, response.text
    result = response.json()
    assert len(result) == 1
    assert len(result[0]["preds"]) == 1
    assert result[0]["preds"][0] in (0, 1, 2)
    probabilities = np.asarray(result[0]["proba"])
    assert probabilities.shape == (1, 3)
    assert np.isfinite(probabilities).all()
    np.testing.assert_allclose(probabilities.sum(axis=1), [1.0], rtol=1e-6)
    assert result[0]["preds"][0] == int(probabilities.argmax(axis=1)[0])
