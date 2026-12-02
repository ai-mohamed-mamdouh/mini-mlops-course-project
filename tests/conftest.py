"""Deterministic settings and reusable test data; no live services required."""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
# Support the src layout and the current main.py's src.* import.
for path in (ROOT, ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

TEST_ENV = {
    "MODEL_SOURCE": "mlflow",
    "MODEL_PATH": "artifacts/iris/iris.onnx",
    "MODEL_URI": "models:/iris_onnx@production",
    "MLFLOW_TRACKING_URI": "http://localhost:5000",
}
_settings_env = pytest.MonkeyPatch()


def pytest_configure(config):
    # Settings() is constructed during package import, before normal fixtures.
    for key, value in TEST_ENV.items():
        _settings_env.setenv(key, value)


def pytest_unconfigure(config):
    _settings_env.undo()


@pytest.fixture
def stats(tmp_path, monkeypatch):
    """Create real .npy files at the paths used by the current preprocessor."""
    monkeypatch.chdir(tmp_path)
    directory = tmp_path / "artifacts" / "iris"
    directory.mkdir(parents=True)
    mean = np.array([5.0, 3.0, 1.0, 0.0], dtype=np.float32)
    std = np.array([2.0, 1.0, 2.0, 0.5], dtype=np.float32)
    np.save(directory / "mean.npy", mean)
    np.save(directory / "std.npy", std)
    return mean, std


@pytest.fixture
def features():
    return [[5.1, 3.5, 1.4, 0.2], [7.0, 4.0, 5.0, 1.0]]


@pytest.fixture
def session():
    fake = Mock(name="onnx_session")
    fake.get_inputs.return_value = [SimpleNamespace(name="features_v2")]
    fake.get_outputs.return_value = [SimpleNamespace(name="logits_v2")]
    fake.run.return_value = [np.array([[4.0, 1.0, -1.0]], dtype=np.float32)]
    return fake
